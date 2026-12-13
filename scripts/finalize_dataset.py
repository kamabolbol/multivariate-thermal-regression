#!/usr/bin/env python
"""Finalise le dataset : split, scaler train-only, couche normalisée.

Usage
-----
    uv run python scripts/finalize_dataset.py
    uv run python scripts/finalize_dataset.py --no-tracking
    uv run python scripts/finalize_dataset.py --force   # recalcule le normalisé

Le scaler est ajusté **exclusivement** sur les batchs de train (1–28). La
validation (29–34) est transformée avec ce scaler. Le test (35–40) n'est ni
lu, ni transformé au Sprint 2.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from coenergy.config import PROJECT_ROOT, load_project_config
from coenergy.data.dataset import (
    is_partition_valid,
    iter_partitions,
    write_partition,
)
from coenergy.data.manifest import build_partition_manifest
from coenergy.data.normalization import (
    fit_standard_scaler,
    save_scaler,
    transform_frame,
)
from coenergy.data.schema import N_PER_BATCH, TRAIN_BATCHES, VAL_BATCHES
from coenergy.data.splits import build_split_manifest, write_split_manifest
from coenergy.features.quality import FeatureAccumulator
from coenergy.features.schema import FEATURE_NAMES, FEATURE_VERSION

DEFAULT_ROOT = PROJECT_ROOT / "data" / "processed" / "features" / FEATURE_VERSION


def check_raw_partitions(root: Path, dataset_version: str) -> list[int]:
    missing = [
        batch_id
        for batch_id in list(TRAIN_BATCHES) + list(VAL_BATCHES)
        if not is_partition_valid(
            root,
            batch_id,
            dataset_version=dataset_version,
            feature_version=FEATURE_VERSION,
            expected_rows=N_PER_BATCH,
            layer="raw",
            verify_hash=True,
        )
    ]
    if missing:
        raise SystemExit(
            f"Partitions brutes manquantes ou invalides ({len(missing)}) : {missing}\n"
            f"Lancer d'abord : uv run python scripts/build_features.py"
        )
    return list(TRAIN_BATCHES) + list(VAL_BATCHES)


def measure_leak(root: Path, dataset_version: str) -> dict:
    """Compare le scaler train-only à un ajustement train+validation.

    Diagnostic uniquement : aucun ajustement sur validation n'est écrit.
    """

    train_acc = FeatureAccumulator(FEATURE_NAMES, (), sample_per_batch=1)
    train_val_acc = FeatureAccumulator(FEATURE_NAMES, (), sample_per_batch=1)
    for batch_id, frame in iter_partitions(
        root, list(TRAIN_BATCHES) + list(VAL_BATCHES), columns=list(FEATURE_NAMES), layer="raw"
    ):
        train_val_acc.add_frame(batch_id, frame)
        if batch_id in TRAIN_BATCHES:
            train_acc.add_frame(batch_id, frame)

    train_mean = train_acc.global_mean()
    train_std = train_acc.global_std()
    tv_mean = train_val_acc.global_mean()
    tv_std = train_val_acc.global_std()
    mean_delta = (train_mean - tv_mean).abs()
    std_delta = (train_std - tv_std).abs()
    return {
        "train_rows": int(train_acc.count),
        "train_val_rows": int(train_val_acc.count),
        "max_abs_mean_delta": float(mean_delta.max()),
        "max_rel_mean_delta": float((mean_delta / train_mean.abs().replace(0.0, np.nan)).max()),
        "max_abs_std_delta": float(std_delta.max()),
        "max_rel_std_delta": float((std_delta / train_std.replace(0.0, np.nan)).max()),
    }


def run(args: argparse.Namespace) -> int:
    config = load_project_config()
    dataset_version = config.data.dataset_version
    root = Path(args.root)

    print(f"Dataset      : {dataset_version}")
    print(f"Features     : {FEATURE_VERSION} ({len(FEATURE_NAMES)})")
    print(f"Racine       : {root}")

    batches = check_raw_partitions(root, dataset_version)
    print(f"Partitions   : {len(batches)} brutes valides (train + validation)")

    # --- Split --------------------------------------------------------------
    split_manifest = build_split_manifest(
        seed=config.training.seed,
        dataset_version=dataset_version,
        feature_version=FEATURE_VERSION,
    )
    split_path = write_split_manifest(split_manifest)
    print(f"Split        : {split_path}")

    # --- Scaler train-only --------------------------------------------------
    started = time.perf_counter()
    scaler, scaler_meta = fit_standard_scaler(root, list(TRAIN_BATCHES), FEATURE_NAMES, layer="raw")
    scaler_path = save_scaler(scaler, scaler_meta)
    fit_duration = time.perf_counter() - started
    print(
        f"Scaler       : {scaler_meta['n_rows_fit']:,} lignes de train, "
        f"{len(FEATURE_NAMES)} features, {fit_duration:.1f}s"
    )
    print(f"Sauvegardé   : {scaler_path}")

    # --- Couche normalisée --------------------------------------------------
    normalized_written: list[int] = []
    started = time.perf_counter()
    for batch_id, frame in iter_partitions(
        root, list(TRAIN_BATCHES) + list(VAL_BATCHES), layer="raw"
    ):
        if not args.force and is_partition_valid(
            root,
            batch_id,
            dataset_version=dataset_version,
            feature_version=FEATURE_VERSION,
            expected_rows=N_PER_BATCH,
            layer="normalized",
            verify_hash=args.verify_hashes,
        ):
            continue
        transformed = transform_frame(frame, scaler, FEATURE_NAMES)
        write_partition(
            transformed,
            root,
            batch_id,
            layer="normalized",
            dataset_version=dataset_version,
            feature_version=FEATURE_VERSION,
            extra_metadata={
                "scaler_version": scaler_meta["scaler_version"],
                "split": str(frame["split"].iloc[0]),
            },
        )
        normalized_written.append(batch_id)
    transform_duration = time.perf_counter() - started

    normalized_manifest = build_partition_manifest(
        root,
        batches,
        dataset_version=dataset_version,
        feature_version=FEATURE_VERSION,
        layer="normalized",
    )
    normalized_manifest["scaler_version"] = scaler_meta["scaler_version"]
    (root / "normalized_manifest.json").write_text(
        json.dumps(normalized_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # --- Diagnostic anti-fuite ---------------------------------------------
    leak = measure_leak(root, dataset_version)
    leak["n_zero_scale_features"] = int(np.count_nonzero(scaler.scale_ == 0))
    print("\n=== Anti-fuite (diagnostic) ===")
    print(f"Lignes train           : {leak['train_rows']:,}")
    print(f"Lignes train+validation: {leak['train_val_rows']:,}")
    print(f"Écart max moyenne      : {leak['max_abs_mean_delta']:.6f}")
    print(f"Écart max écart-type   : {leak['max_abs_std_delta']:.6f}")
    if leak["max_abs_mean_delta"] == 0.0 and leak["max_abs_std_delta"] == 0.0:
        print("ALERTE : le scaler semble avoir été ajusté sur train+validation.")

    # --- MLflow -------------------------------------------------------------
    if not args.no_tracking:
        log_to_mlflow(
            config=config,
            scaler_meta=scaler_meta,
            scaler_path=scaler_path,
            split_path=split_path,
            normalized_manifest=normalized_manifest,
            leak=leak,
            fit_duration=fit_duration,
            transform_duration=transform_duration,
            normalized_written=normalized_written,
            root=root,
        )

    print("\n=== Bilan ===")
    print(f"Normalisés : {len(normalized_written)} partitions recalculées")
    print(f"Manifeste  : {root / 'normalized_manifest.json'}")
    print(f"Split      : {split_path}")
    print(f"Scaler     : {scaler_path}")
    return 0


def log_to_mlflow(
    *,
    config,
    scaler_meta: dict,
    scaler_path: Path,
    split_path: Path,
    normalized_manifest: dict,
    leak: dict,
    fit_duration: float,
    transform_duration: float,
    normalized_written: list[int],
    root: Path,
) -> None:
    from coenergy.tracking import start_pipeline_run

    run_name = f"{config.experiment.run_naming['features']}_normalization"
    with start_pipeline_run(
        "sprint2_features",
        run_name,
        extra_tags={"pipeline": "normalization", "feature_version": FEATURE_VERSION},
    ):
        import mlflow

        mlflow.log_params(
            {
                "dataset_version": config.data.dataset_version,
                "split_version": config.data.split_version,
                "feature_version": FEATURE_VERSION,
                "scaler_version": scaler_meta["scaler_version"],
                "scaler_method": scaler_meta["method"],
                "n_scaler_columns": len(scaler_meta["columns"]),
                # La liste complète des colonnes est dans standard_v001.json.
                "scaler_train_batches": (
                    f"{TRAIN_BATCHES[0]}-{TRAIN_BATCHES[-1]}"
                    if list(TRAIN_BATCHES) == list(range(TRAIN_BATCHES[0], TRAIN_BATCHES[-1] + 1))
                    else ",".join(str(b) for b in TRAIN_BATCHES)
                ),
                "targets_normalized": str(scaler_meta["targets_normalized"]),
                "seed": config.training.seed,
            }
        )
        mlflow.log_metrics(
            {
                "n_rows_fit": scaler_meta["n_rows_fit"],
                "n_features": len(FEATURE_NAMES),
                "n_partitions_normalized": len(normalized_manifest["partitions"]),
                "n_partitions_written": len(normalized_written),
                "fit_duration_seconds": round(fit_duration, 3),
                "transform_duration_seconds": round(transform_duration, 3),
                "leak_max_abs_mean_delta": leak["max_abs_mean_delta"],
                "leak_max_abs_std_delta": leak["max_abs_std_delta"],
                "n_zero_scale_features": leak["n_zero_scale_features"],
            }
        )
        for path in (
            scaler_path,
            split_path,
            root / "normalized_manifest.json",
            root / "manifest.json",
        ):
            if Path(path).is_file():
                mlflow.log_artifact(str(path))
        print("Run MLflow :", mlflow.active_run().info.run_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split + normalisation train-only.")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
