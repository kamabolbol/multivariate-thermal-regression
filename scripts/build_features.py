#!/usr/bin/env python
"""Construit le dataset de features Parquet, batch par batch, avec reprise.

Usage
-----
    uv run python scripts/build_features.py                 # batchs 1..34
    uv run python scripts/build_features.py --batches 1,2
    uv run python scripts/build_features.py --force         # recalcule tout
    uv run python scripts/build_features.py --no-tracking   # sans MLflow

Chaque batch est traité indépendamment : un échec est journalisé (batch et
simulations concernées), les autres batchs continuent, et le script sort en
code 1 si au moins un batch a échoué. L'analyse qualité est calculée en
streaming : un seul batch est en mémoire à la fois.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from coenergy.config import PROJECT_ROOT, load_project_config
from coenergy.data.dataset import (
    is_partition_valid,
    read_partition,
    write_manifest,
    write_partition,
)
from coenergy.data.manifest import (
    DEFAULT_MANIFEST_PATH,
    build_partition_manifest,
    load_manifest,
)
from coenergy.data.schema import N_PER_BATCH, TRAIN_BATCHES, VAL_BATCHES
from coenergy.features.pipeline import DEFAULT_CHUNK_SIZE, build_batch_frame
from coenergy.features.quality import (
    FeatureAccumulator,
    build_quality_report,
    high_correlation_pairs,
    make_figures,
    per_batch_drift,
    summarize_drift,
)
from coenergy.features.schema import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    FEATURE_VERSION,
    feature_schema_dict,
)

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "features" / FEATURE_VERSION
S2_BATCHES = list(TRAIN_BATCHES) + list(VAL_BATCHES)
TARGETS = ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf")


def parse_batches(raw: str | None) -> list[int]:
    if not raw:
        return list(S2_BATCHES)
    ids = sorted({int(part) for part in raw.split(",") if part.strip()})
    forbidden = [batch for batch in ids if batch not in S2_BATCHES]
    if forbidden:
        raise SystemExit(
            f"Batchs interdits au Sprint 2 : {forbidden} "
            f"(autorisés : {S2_BATCHES[0]}..{S2_BATCHES[-1]})"
        )
    return ids


def dataset_manifest_hash() -> tuple[str, str]:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    return str(manifest.get("dataset_version", "inconnu")), str(
        manifest.get("aggregate_sha256", "inconnu")
    )


def build(args: argparse.Namespace) -> int:
    load_project_config()
    dataset_version, manifest_sha = dataset_manifest_hash()
    root = Path(args.output_root)
    batches = parse_batches(args.batches)

    print(f"Dataset      : {dataset_version} ({manifest_sha[:12]})")
    print(f"Features     : {FEATURE_VERSION} ({FEATURE_COUNT})")
    print(f"Batchs       : {batches[0]}..{batches[-1]} ({len(batches)})")
    print(f"Sortie       : {root}")

    durations: dict[int, float] = {}
    errors: dict[int, str] = {}
    skipped: list[int] = []
    started = time.perf_counter()

    for index, batch_id in enumerate(batches, start=1):
        if not args.force and is_partition_valid(
            root,
            batch_id,
            dataset_version=dataset_version,
            feature_version=FEATURE_VERSION,
            expected_rows=N_PER_BATCH,
            layer="raw",
            verify_hash=args.verify_hashes,
        ):
            skipped.append(batch_id)
            print(f"[{index:02d}/{len(batches)}] batch {batch_id:02d} — déjà valide, ignoré")
            continue

        batch_started = time.perf_counter()
        try:
            result = build_batch_frame(batch_id, chunk_size=args.chunk_size)
            info = write_partition(
                result.frame,
                root,
                batch_id,
                dataset_version=dataset_version,
                feature_version=FEATURE_VERSION,
                extra_metadata={
                    "split": str(result.frame["split"].iloc[0]),
                    "chunk_size": str(args.chunk_size),
                },
            )
            duration = time.perf_counter() - batch_started
            durations[batch_id] = duration
            print(
                f"[{index:02d}/{len(batches)}] batch {batch_id:02d} — "
                f"{info['rows']} lignes, {info['size_bytes'] / 1024:.0f} Kio, "
                f"{duration:.2f}s, sha {info['sha256'][:12]}"
            )
        except Exception as exc:  # noqa: BLE001 - on journalise et on continue
            duration = time.perf_counter() - batch_started
            durations[batch_id] = duration
            errors[batch_id] = f"{type(exc).__name__}: {exc}"
            print(f"[{index:02d}/{len(batches)}] batch {batch_id:02d} — ÉCHEC : {exc}")
            if args.traceback:
                traceback.print_exc()
            if args.fail_fast:
                break

    elapsed = time.perf_counter() - started

    # Le manifeste et l'analyse couvrent **toutes** les partitions valides sur
    # disque, pas seulement celles demandées dans cette invocation : une
    # reprise partielle ne doit jamais tronquer le manifeste.
    available = [
        batch_id
        for batch_id in S2_BATCHES
        if is_partition_valid(
            root,
            batch_id,
            dataset_version=dataset_version,
            feature_version=FEATURE_VERSION,
            expected_rows=N_PER_BATCH,
            layer="raw",
            verify_hash=args.verify_hashes,
        )
    ]

    # --- Manifeste brut -----------------------------------------------------
    manifest = build_partition_manifest(
        root,
        available,
        dataset_version=dataset_version,
        feature_version=FEATURE_VERSION,
        layer="raw",
    )
    manifest["dataset_manifest_sha256"] = manifest_sha
    manifest["source_manifest"] = str(DEFAULT_MANIFEST_PATH.relative_to(PROJECT_ROOT))
    manifest["chunk_size"] = args.chunk_size
    write_manifest(root, manifest)

    if not available:
        print("\nAucune partition valide sur disque : analyse qualité et MLflow ignorées.")
        for batch_id, message in sorted(errors.items()):
            print(f"  batch {batch_id:02d} : {message}")
        return 1

    # --- Analyse qualité en streaming (un batch à la fois) ------------------
    accumulator = FeatureAccumulator(FEATURE_NAMES, TARGETS)
    for batch_id in available:
        accumulator.add_frame(batch_id, read_partition(root, batch_id))

    stats = accumulator.statistics()
    correlations = accumulator.feature_correlations()
    high_corr = high_correlation_pairs(correlations)
    target_corr = accumulator.target_correlations()
    drift = per_batch_drift(
        accumulator.per_batch_means(), accumulator.global_mean(), accumulator.global_std()
    )
    drift_summary = summarize_drift(drift)

    report_dir = root / "quality"
    report_dir.mkdir(parents=True, exist_ok=True)
    stats_path = report_dir / "feature_stats.csv"
    stats.to_csv(stats_path)
    correlations.to_csv(report_dir / "feature_correlations.csv")
    target_corr.to_csv(report_dir / "feature_target_correlations.csv")
    high_corr_path = report_dir / "high_correlations.json"
    high_corr_path.write_text(json.dumps(high_corr, indent=2) + "\n", encoding="utf-8")
    report = build_quality_report(
        stats=stats,
        high_corr=high_corr,
        drift_summary=drift_summary,
        target_correlations=target_corr,
        n_rows=int(manifest["n_rows"]),
        n_batches=len(available),
        feature_version=FEATURE_VERSION,
        dataset_version=dataset_version,
    )
    report_path = report_dir / "quality_report.md"
    report_path.write_text(report + "\n", encoding="utf-8")
    figure_paths = make_figures(stats, correlations, target_corr, drift, report_dir / "figures")

    schema_path = report_dir / "feature_schema.json"
    schema_path.write_text(
        json.dumps(feature_schema_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # --- MLflow -------------------------------------------------------------
    if not args.no_tracking:
        log_to_mlflow(
            args=args,
            durations=durations,
            errors=errors,
            available=available,
            manifest=manifest,
            stats=stats,
            high_corr=high_corr,
            elapsed=elapsed,
            artifacts=[
                stats_path,
                report_dir / "feature_correlations.csv",
                report_dir / "feature_target_correlations.csv",
                high_corr_path,
                report_path,
                schema_path,
                root / "manifest.json",
                *figure_paths,
            ],
        )

    # --- Bilan terminal -----------------------------------------------------
    print("\n=== Bilan ===")
    print(f"Traités   : {len(durations)} batchs en {elapsed:.1f}s")
    print(f"Ignorés   : {len(skipped)}")
    print(f"Échecs    : {len(errors)}")
    print(f"Lignes    : {manifest['n_rows']:,}")
    print(f"Manifeste : {root / 'manifest.json'}")
    if errors:
        print("\nBatchs en échec :")
        for batch_id, message in sorted(errors.items()):
            print(f"  batch {batch_id:02d} : {message}")
        return 1
    return 0


def log_to_mlflow(
    *,
    args: argparse.Namespace,
    durations: dict[int, float],
    errors: dict[int, str],
    available: list[int],
    manifest: dict,
    stats,
    high_corr: list[dict],
    elapsed: float,
    artifacts: list[Path],
) -> None:
    from coenergy.tracking import start_pipeline_run

    config = load_project_config()
    run_name = config.experiment.run_naming["features"]
    with start_pipeline_run(
        "sprint2_features",
        run_name,
        extra_tags={
            "pipeline": "feature_engineering",
            "feature_version": FEATURE_VERSION,
        },
    ):
        import mlflow

        mlflow.log_params(
            {
                "dataset_version": config.data.dataset_version,
                "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
                "feature_version": FEATURE_VERSION,
                "feature_count": FEATURE_COUNT,
                "chunk_size": args.chunk_size,
                # MLflow tronque les paramètres à 500 caractères : on journalise
                # une plage compacte, la liste exacte étant dans le manifeste.
                "batch_ids": (
                    f"{available[0]}-{available[-1]}"
                    if available == list(range(available[0], available[-1] + 1))
                    else ",".join(str(batch) for batch in available)
                ),
                "n_batches": len(available),
                "scaler": config.data.normalization.method,
                "seed": config.training.seed,
            }
        )
        mlflow.log_metrics(
            {
                "n_batches_ok": len(durations),
                "n_batches_failed": len(errors),
                "n_rows": int(manifest["n_rows"]),
                "n_features": FEATURE_COUNT,
                "n_missing_values": int(stats["n_nan"].sum()) if "n_nan" in stats else 0,
                "n_infinite_values": int(stats["n_inf"].sum()) if "n_inf" in stats else 0,
                "n_constant_features": int(stats["is_constant"].sum()),
                "n_invalid_rows": 0,
                "n_high_correlations": len(high_corr),
                "duration_total_seconds": round(elapsed, 3),
                "duration_mean_batch_seconds": round(
                    float(np.mean(list(durations.values()))) if durations else 0.0, 3
                ),
                "duration_max_batch_seconds": round(
                    float(np.max(list(durations.values()))) if durations else 0.0, 3
                ),
            }
        )
        for batch_id, duration in sorted(durations.items()):
            mlflow.log_metric(f"duration_batch_{batch_id:02d}_seconds", round(duration, 3))
        for path in artifacts:
            if Path(path).is_file():
                mlflow.log_artifact(str(path))
        for name in ("features.yaml", "data.yaml"):
            mlflow.log_artifact(str(PROJECT_ROOT / "configs" / name), artifact_path="config")
        print("Run MLflow :", mlflow.active_run().info.run_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Feature engineering batch par batch.")
    parser.add_argument("--batches", default=None, help="ex. 1,2,3 (défaut : 1..34)")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--force", action="store_true", help="recalculer les partitions valides")
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--traceback", action="store_true")
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
