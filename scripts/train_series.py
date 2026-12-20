#!/usr/bin/env python
"""Entraînement générique M3 GRU / M4 CNN1D-GRU sur split interne 1–28.

Par défaut le script est en **dry-run** : il valide la configuration et le
manifeste de split, puis affiche le plan d'exécution sans lire les données,
sans créer de run MLflow et sans écrire de checkpoint. Passer ``--execute``
pour lancer réellement l'entraînement.

Les batches 29–34 (validation historique) et 35–40 (test verrouillé) ne sont
jamais utilisés pour l'entraînement, la validation ou la sélection. Les batches
35–40 sont refusés avant tout accès disque par le dataset et les gardes de
configuration.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.config import (
    ConfigError,
    SeriesConfig,
    load_series_config,
)
from coenergy.data.internal_splits import (
    InternalSplitError,
    normalization_binding_hash,
    selection_from_manifest_with_data,
    split_batches,
    validate_internal_split,
)
from coenergy.data.schema import TARGET_LABELS, TEST_BATCHES
from coenergy.data.series_normalization import (
    NormalizationError,
    load_or_fit_series_normalization,
)
from coenergy.execution import (
    ExecutionError,
    ExecutionResourceError,
    apply_execution_profile,
    check_profile_resources,
    detect_resources,
    load_execution_profile,
    profile_path_for_environment,
)
from coenergy.models.factory import model_metadata

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "models" / "m3_gru.yaml"
SMOKE_MAX_ROWS_PER_BATCH = 64
DEFAULT_EVAL_BATCH_SIZE = 2048


class SeriesCLIError(RuntimeError):
    """Argument ou plan d'exécution invalide."""


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_manifest(path: str | Path) -> dict[str, Any]:
    source = _resolve_project_path(path)
    if not source.is_file():
        raise SeriesCLIError(f"Manifeste de split introuvable : {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SeriesCLIError(f"Manifeste JSON illisible : {source} ({exc})") from exc
    if not isinstance(payload, dict):
        raise SeriesCLIError("Le manifeste de split doit être un objet JSON.")
    try:
        validate_internal_split(payload)
    except InternalSplitError as exc:
        raise SeriesCLIError(f"Manifeste de split interne invalide : {exc}") from exc
    return payload


def _apply_overrides(
    config: SeriesConfig, args: argparse.Namespace
) -> tuple[SeriesConfig, int | None]:
    if args.epochs is not None and args.epochs <= 0:
        raise SeriesCLIError("--epochs doit être > 0.")
    if args.batch_size is not None and args.batch_size <= 0:
        raise SeriesCLIError("--batch-size doit être > 0.")
    if args.patience is not None and args.patience < 0:
        raise SeriesCLIError("--patience doit être >= 0.")
    if args.seed is not None and args.seed < 0:
        raise SeriesCLIError("--seed doit être >= 0.")
    if args.num_workers != 0:
        raise SeriesCLIError(
            "--num-workers doit valoir 0 : chargement mono-processus, un seul batch en RAM."
        )
    if args.max_rows_per_batch is not None and args.max_rows_per_batch <= 0:
        raise SeriesCLIError("--max-rows-per-batch doit être > 0.")

    epochs = (
        args.epochs
        if args.epochs is not None
        else (1 if args.smoke_test else config.training.epochs)
    )
    max_rows = args.max_rows_per_batch
    if max_rows is None and args.smoke_test:
        max_rows = SMOKE_MAX_ROWS_PER_BATCH

    training = dataclasses.replace(
        config.training,
        epochs=int(epochs),
        patience=args.patience if args.patience is not None else config.training.patience,
        batch_size=(args.batch_size if args.batch_size is not None else config.training.batch_size),
        seed=args.seed if args.seed is not None else config.training.seed,
        device=args.device if args.device is not None else config.training.device,
    )
    updates: dict[str, Any] = {"training": training}
    if args.output_dir is not None:
        updates["checkpoint_root"] = _resolve_project_path(args.output_dir)
    updated = dataclasses.replace(config, **updates)
    return updated, max_rows


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_plan(
    config: SeriesConfig,
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    max_rows_per_batch: int | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Plan sérialisable, sans lecture de données ni accès disque aux batches."""

    if sorted(config.data.test_batch_ids) != sorted(TEST_BATCHES):
        raise SeriesCLIError("test_batch_ids doit rester strictement 35–40 (jamais utilisé).")
    if manifest.get("test_batches_accessed") is not False:
        raise SeriesCLIError("Le manifeste doit déclarer test_batches_accessed=false.")
    source = {int(value) for value in manifest.get("source_batches", [])}
    if not source <= set(range(1, 29)):
        raise SeriesCLIError("Le split interne doit être strictement inclus dans 1–28.")
    train_ids, val_ids = split_batches(manifest)
    metadata = model_metadata(config.model.key)
    if not metadata["implemented"]:
        raise SeriesCLIError(f"Modèle non implémenté : {config.model.key}.")
    return {
        "dry_run": True,
        "test_used": False,
        "test_batches_used": False,
        "historical_29_34_used": False,
        "model": {
            "key": config.model.key,
            "model_id": metadata["model_id"],
            "name": metadata["name"],
            "input_layout": config.model.input_layout,
            "requested_kwargs": config.model.model_kwargs(),
        },
        "config_path": str(config.source_path),
        "config_sha256": _file_sha256(Path(config.source_path)),
        "split_manifest_path": str(manifest_path),
        "split_manifest_hash": str(manifest["hash"]),
        "split_sha256": _file_sha256(manifest_path),
        "split_version": manifest["split_version"],
        "split_strategy": manifest["strategy"],
        "normalization_hash_in_manifest": manifest.get("normalization_hash"),
        "normalization_binding_manifest_hash": normalization_binding_hash(manifest),
        "dataset_fingerprint_in_manifest": manifest.get("dataset_fingerprint"),
        "train_batch_ids": train_ids,
        "val_batch_ids": val_ids,
        "n_train_rows": manifest["n_train_rows"],
        "n_val_rows": manifest["n_val_rows"],
        "declared_n_train_rows": manifest["n_train_rows"],
        "declared_n_val_rows": manifest["n_val_rows"],
        "max_rows_per_batch": max_rows_per_batch,
        "epochs": int(config.training.epochs),
        "batch_size": int(config.training.batch_size),
        "seed": int(config.training.seed),
        "device": config.training.device,
        "execution_environment": config.execution_environment,
        "execution_profile": str(
            (getattr(config, "resource_policy", {}) or {}).get("profile_source", "inline")
        ),
        "execution_profile_environment": str(
            (getattr(config, "resource_policy", {}) or {}).get(
                "profile_environment", config.execution_environment
            )
        ),
        "checkpoint_root": str(config.checkpoint_root),
        "resume_checkpoint": (
            str(_resolve_project_path(args.resume_checkpoint))
            if args.resume_checkpoint is not None
            else None
        ),
        "resources_detected": detect_resources(),
        "parameters_modified_by_environment": False,
        "smoke_test": bool(args.smoke_test),
        "normalization": {
            "method": config.normalization.method,
            "fit_on": config.normalization.fit_on,
            "ddof": config.normalization.ddof,
            "epsilon": config.normalization.epsilon,
        },
    }


def execute(
    args: argparse.Namespace, config: SeriesConfig, manifest: dict[str, Any], manifest_path: Path
) -> int:
    profile_path = (getattr(config, "resource_policy", {}) or {}).get("profile_source")
    profile = load_execution_profile(str(profile_path)) if profile_path else None
    if profile is not None:
        check_profile_resources(profile)
    if args.data_dir is not None:
        data_dir = _resolve_project_path(args.data_dir)
    elif profile is not None:
        data_dir = profile.data_dir
    else:
        raise SeriesCLIError("--data-dir est requis avec --execute.")
    if args.resume_checkpoint is not None:
        resume_path = _resolve_project_path(args.resume_checkpoint)
        if not resume_path.is_file():
            raise SeriesCLIError(f"Checkpoint de reprise introuvable : {resume_path}")
    else:
        resume_path = None
    max_rows = args.max_rows_per_batch
    if args.smoke_test and max_rows is None:
        max_rows = SMOKE_MAX_ROWS_PER_BATCH

    lengths = manifest.get("batch_lengths", {})
    if max_rows is not None:
        too_long = sorted(
            int(batch_id) for batch_id, length in lengths.items() if int(length) > int(max_rows)
        )
        if too_long:
            raise SeriesCLIError(
                "max_rows_per_batch inférieur aux longueurs déclarées du manifeste pour "
                f"les batches {too_long} : utiliser un manifeste de test synthétique dédié."
            )

    train_ids, _ = split_batches(manifest)
    try:
        train_selection, _ = selection_from_manifest_with_data(manifest, data_dir)
    except InternalSplitError as exc:
        raise SeriesCLIError(f"Sélection de lignes non reconstructible : {exc}") from exc

    if args.smoke_test and args.normalization_path is None:
        normalization_path: Path | None = None
    elif args.normalization_path is not None:
        normalization_path = _resolve_project_path(args.normalization_path)
    else:
        normalization_path = config.checkpoint_root / "series_normalization.json"

    try:
        normalization, normalization_source = load_or_fit_series_normalization(
            data_dir,
            train_ids,
            path=normalization_path,
            refit=bool(args.refit_normalization),
            ddof=config.normalization.ddof,
            epsilon=config.normalization.epsilon,
            max_rows_per_batch=max_rows,
            row_selection=train_selection,
            split_manifest_hash=normalization_binding_hash(manifest),
        )
    except (NormalizationError, FileNotFoundError, PermissionError) as exc:
        raise SeriesCLIError(f"Préparation du normalizer impossible : {exc}") from exc

    from coenergy.training.series_experiment import run_series_experiment

    run_name = args.run_name
    if run_name is None:
        run_name = config.default_run_name + ("_smoke" if args.smoke_test else "")
    reports_root = (
        _resolve_project_path(args.reports_dir)
        if args.reports_dir
        else (profile.reports_root if profile is not None else None)
    )
    previous_tracking = os.environ.get("COENERGY_MLFLOW_TRACKING_URI")
    previous_artifact_root = os.environ.get("COENERGY_MLFLOW_ARTIFACT_ROOT")
    if profile is not None:
        os.environ["COENERGY_MLFLOW_TRACKING_URI"] = profile.mlflow_tracking_uri
        if profile.mlflow_artifact_root:
            os.environ["COENERGY_MLFLOW_ARTIFACT_ROOT"] = profile.mlflow_artifact_root
    try:
        outcome = run_series_experiment(
            config.model.key,
            config,
            manifest,
            data_dir=data_dir,
            normalization=normalization,
            normalization_source=normalization_source,
            checkpoint_root=config.checkpoint_root,
            reports_root=reports_root,
            eval_batch_size=DEFAULT_EVAL_BATCH_SIZE,
            max_rows_per_batch=max_rows,
            run_name=run_name,
            experiment_name=args.experiment_name,
            smoke_test=bool(args.smoke_test),
            resume_checkpoint=resume_path,
            command=" ".join(["uv", "run", "python", "scripts/train_series.py", *args.argv]),
        )
    except Exception as exc:
        raise SeriesCLIError(f"Échec de l'expérience séries : {exc}") from exc
    finally:
        if profile is not None:
            if previous_tracking is None:
                os.environ.pop("COENERGY_MLFLOW_TRACKING_URI", None)
            else:
                os.environ["COENERGY_MLFLOW_TRACKING_URI"] = previous_tracking
            if previous_artifact_root is None:
                os.environ.pop("COENERGY_MLFLOW_ARTIFACT_ROOT", None)
            else:
                os.environ["COENERGY_MLFLOW_ARTIFACT_ROOT"] = previous_artifact_root

    result = outcome.result
    metadata = model_metadata(config.model.key)
    print(f"\nRun ID            : {outcome.run_id}")
    print(f"Répertoire        : {outcome.run_dir}")
    print(f"Checkpoint        : {outcome.checkpoint_path}")
    print(f"Normalizer        : {normalization_source}")
    print(f"Normalizer hash   : {outcome.normalization_hash}")
    print(f"Split hash        : {outcome.split_manifest_hash}")
    print(f"Checkpoint SHA256 : {outcome.checkpoint_sha256}")
    print(f"Meilleure epoch   : {result.best_epoch} (val_loss={result.best_val_loss:.5f})")
    print(
        f"Epochs exécutées  : {result.epochs_run} / {config.training.epochs} "
        f"(arrêt={result.stop_reason})"
    )
    print(f"Durée             : {result.elapsed_seconds:.1f} s")
    print(f"Modèle            : {metadata['model_id']} — {metadata['name']}")
    print("Métriques physiques de validation interne 1–28 :")
    for target in TARGET_LABELS:
        print(
            f"  {target:8s} MAE={result.metrics[f'mae_{target}']:.4f} "
            f"RMSE={result.metrics[f'rmse_{target}']:.4f} "
            f"R²={result.metrics[f'r2_{target}']:.4f} "
            f"NMBE={result.metrics[f'nmbe_{target}']:.3f}"
        )
    nan = [name for name, value in outcome.combined_metrics.items() if not math.isfinite(value)]
    print(f"NaN                : {nan or 'aucun'}")
    print(f"Artefacts          : {sorted(path.name for path in outcome.run_dir.iterdir())}")
    return 0


def train(args: argparse.Namespace) -> int:
    try:
        if args.dry_run and args.execute:
            raise SeriesCLIError("--dry-run et --execute sont mutuellement exclusifs.")
        config = load_series_config(args.config)
        config, max_rows = _apply_overrides(config, args)
        profile = None
        if args.execution_config is not None or args.environment is not None:
            if args.execution_config is not None:
                profile = load_execution_profile(args.execution_config)
            else:
                profile = load_execution_profile(
                    profile_path_for_environment(str(args.environment))
                )
            if (
                args.environment is not None
                and profile.environment != str(args.environment).lower()
            ):
                raise SeriesCLIError(
                    "L'environnement demandé ne correspond pas au profil d'exécution."
                )
            config = apply_execution_profile(config, profile)
        manifest_path = _resolve_project_path(
            args.split_manifest if args.split_manifest is not None else config.data.split_manifest
        )
        manifest = _load_manifest(manifest_path)
        if sorted(config.data.test_batch_ids) != sorted(TEST_BATCHES):
            raise SeriesCLIError("test_batch_ids doit valoir 35–40 (jamais utilisé).")
        if not args.execute:
            plan = build_plan(
                config,
                manifest_path,
                manifest,
                max_rows_per_batch=max_rows,
                args=args,
            )
            if profile is not None:
                plan["execution_profile_requirements"] = {
                    "require_cuda": profile.require_cuda,
                    "min_ram_gb": profile.min_ram_gb,
                    "check_only_no_parameter_change": profile.check_only_no_parameter_change,
                    "mlflow_tracking_uri": profile.mlflow_tracking_uri,
                    "mlflow_artifact_root": profile.mlflow_artifact_root,
                }
            print(json.dumps(plan, indent=2, ensure_ascii=False, sort_keys=True))
            return 0
        return execute(args, config, manifest, manifest_path)
    except (
        ConfigError,
        SeriesCLIError,
        InternalSplitError,
        ExecutionError,
        ExecutionResourceError,
    ) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-rows-per-batch", type=int, default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--reports-dir", default=None)
    parser.add_argument("--normalization-path", default=None)
    parser.add_argument("--refit-normalization", action="store_true")
    parser.add_argument(
        "--execution-config",
        type=Path,
        default=None,
        help="Profil d'exécution explicite local/Kaggle (chemins centralisés).",
    )
    parser.add_argument(
        "--environment",
        choices=("local", "kaggle"),
        default=None,
        help="Sélectionne le profil d'exécution par défaut pour cet environnement.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Checkpoint (last_model.pt) pour reprendre l'entraînement.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan seul (défaut).")
    parser.add_argument("--execute", action="store_true", help="Exécute réellement l'entraînement.")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    args.argv = raw_argv
    return args


def main(argv: list[str] | None = None) -> int:
    return train(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
