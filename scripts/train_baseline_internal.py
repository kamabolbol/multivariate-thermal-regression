#!/usr/bin/env python
"""M0 — Mean Baseline sur split interne 1–28 (dry-run par défaut).

La baseline apprend la moyenne de chaque cible uniquement sur les lignes
d'entraînement du split interne ``internal_v001`` (jamais validation, jamais
29–34, jamais 35–40), puis prédit des constantes sur les lignes de validation
internes. ``HLC`` est reconstruit comme ``mean(HLC_mit) + mean(HLC_ext)``.

``--execute`` écrit les artefacts versionnés du run et publie le run MLflow
SQLite via les modules partagés (:class:`ResilientModelRun`,
:class:`ArtifactWriter`, ``evaluate_predictions``, ``finalize_run_publication``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch

from coenergy.config import ConfigError, SeriesConfig, load_series_config
from coenergy.data.internal_splits import (
    InternalSplitError,
    normalization_binding_hash,
    selection_from_manifest_with_data,
    split_batches,
    validate_internal_split,
)
from coenergy.data.loader import load_batch
from coenergy.data.schema import TARGET_LABELS, TARGET_UNITS, TEST_BATCHES
from coenergy.data.series_dataset import resolve_batch_path
from coenergy.data.series_normalization import NormalizationError, fit_series_normalization
from coenergy.evaluation.evaluator import evaluate_predictions
from coenergy.execution import (
    ExecutionError,
    ExecutionResourceError,
    check_profile_resources,
    load_execution_profile,
)
from coenergy.lineage import git_snapshot
from coenergy.models.factory import model_metadata
from coenergy.tracking import get_env_tags, start_model_run
from coenergy.training.artifact_contract import canonical_git_dirty
from coenergy.training.artifacts import ArtifactWriter
from coenergy.training.publication import ResilientModelRun, finalize_run_publication
from coenergy.utils.environment import collect_environment
from coenergy.utils.serialization import utc_now

MODEL_KEY = "mean_baseline"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/models/m0_mean_baseline_internal_v001.yaml"
DEFAULT_SPLIT = PROJECT_ROOT / "configs/splits/internal_v001.json"
REQUIRED_ARTIFACTS = [
    "config.yaml",
    "metrics.json",
    "normalization.json",
    "split_manifest.json",
    "model_summary.txt",
    "validation_predictions.csv",
    "validation_residuals.csv",
    "evaluation_summary.json",
    "environment.json",
    "lineage.json",
]


class BaselineCLIError(RuntimeError):
    """Argument ou exécution M0 interne invalide."""


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: str | Path) -> tuple[Path, dict[str, Any]]:
    source = _resolve_project_path(path)
    if not source.is_file():
        raise BaselineCLIError(f"Manifeste de split introuvable : {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BaselineCLIError("Le manifeste de split doit être un objet JSON.")
    try:
        validate_internal_split(payload)
    except InternalSplitError as exc:
        raise BaselineCLIError(f"Manifeste de split interne invalide : {exc}") from exc
    return source, payload


def build_plan(config: SeriesConfig, manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if sorted(config.data.test_batch_ids) != sorted(TEST_BATCHES):
        raise BaselineCLIError("test_batch_ids doit rester strictement 35–40.")
    if manifest.get("test_batches_accessed") is not False:
        raise BaselineCLIError("Le manifeste doit déclarer test_batches_accessed=false.")
    if {int(v) for v in manifest.get("source_batches", [])} - set(range(1, 29)):
        raise BaselineCLIError("Le split interne doit rester dans 1–28.")
    train_ids, val_ids = split_batches(manifest)
    metadata = model_metadata(config.model.key)
    return {
        "schema_version": "coenergy_kaggle_m0_plan_v1",
        "dry_run": True,
        "test_used": False,
        "test_batches_used": False,
        "historical_29_34_used_for_selection": False,
        "model": {
            "key": config.model.key,
            "model_id": metadata["model_id"],
            "name": metadata["name"],
            "family": metadata["family"],
        },
        "config_path": str(config.source_path),
        "config_sha256": _sha256(Path(config.source_path)),
        "split_manifest_path": str(manifest_path),
        "split_manifest_hash": str(manifest["hash"]),
        "split_sha256": _sha256(manifest_path),
        "split_version": manifest["split_version"],
        "split_strategy": manifest["strategy"],
        "train_batch_ids": train_ids,
        "val_batch_ids": val_ids,
        "n_train_rows": manifest["n_train_rows"],
        "n_val_rows": manifest["n_val_rows"],
        "seed": int(config.training.seed),
        "execution_environment": config.execution_environment,
        "normalization": {
            "method": config.normalization.method,
            "fit_on": config.normalization.fit_on,
            "ddof": config.normalization.ddof,
            "epsilon": config.normalization.epsilon,
        },
        "parameters_modified_by_environment": False,
    }


def _collect_targets(
    data_dir: Path,
    batch_ids: list[int],
    selection: dict[int, list[int]] | None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    collected: dict[str, list[np.ndarray]] = {name: [] for name in TARGET_LABELS}
    batch_column: list[np.ndarray] = []
    for batch_id in batch_ids:
        batch_path = resolve_batch_path(data_dir, batch_id)
        batch = load_batch(batch_id, batch_path.parent, allow_test=False)
        hb = batch.Hb.detach().cpu().to(torch.float32)
        cdt = batch.CDT.detach().cpu().to(torch.float32)
        hlc = batch.HLC.detach().cpu().to(torch.float32)
        if hlc.ndim == 2 and hlc.shape[1] == 1:
            hlc = hlc[:, 0]
        if hlc.ndim != 1:
            raise BaselineCLIError(f"Dimensions HLC invalides pour le batch {batch_id}.")
        values = {
            "HLC": hlc.numpy().astype(np.float64),
            "HLC_mit": hb[:, 0].numpy().astype(np.float64),
            "HLC_ext": hb[:, 1].numpy().astype(np.float64),
            "tau_b": cdt[:, 0].numpy().astype(np.float64),
            "tau_n": cdt[:, 1].numpy().astype(np.float64),
            "tau_inf": cdt[:, 2].numpy().astype(np.float64),
        }
        if selection is None:
            rows = list(range(values["HLC"].size))
        else:
            rows = list(selection.get(batch_id, []))
        if not rows:
            raise BaselineCLIError(f"Sélection vide pour le batch {batch_id}.")
        if max(rows) >= values["HLC"].size or min(rows) < 0:
            raise BaselineCLIError(f"Sélection hors bornes pour le batch {batch_id}.")
        index = np.asarray(rows, dtype=np.int64)
        for name in TARGET_LABELS:
            collected[name].append(values[name][index])
        batch_column.append(np.full(index.size, batch_id, dtype=np.int64))
    truths = {name: np.concatenate(parts) for name, parts in collected.items()}
    batch_ids_column = np.concatenate(batch_column)
    if truths["HLC"].size == 0:
        raise BaselineCLIError("Aucune cible collectée.")
    return truths, batch_ids_column


def execute(
    args: argparse.Namespace,
    config: SeriesConfig,
    manifest_path: Path,
    manifest: dict[str, Any],
    plan: dict[str, Any],
) -> int:
    profile = load_execution_profile(str(args.execution_config)) if args.execution_config else None
    if profile is not None:
        check_profile_resources(profile)
        data_dir = _resolve_project_path(args.data_dir) if args.data_dir else profile.data_dir
        reports_root = _resolve_project_path(args.reports_dir) if args.reports_dir else profile.reports_root
    else:
        if not args.data_dir:
            raise BaselineCLIError("--data-dir est requis avec --execute.")
        data_dir = _resolve_project_path(args.data_dir)
        reports_root = _resolve_project_path(args.reports_dir) if args.reports_dir else (PROJECT_ROOT / "reports")
    if not data_dir.is_dir():
        raise BaselineCLIError(f"Répertoire de données introuvable : {data_dir}")

    previous_tracking = os.environ.get("COENERGY_MLFLOW_TRACKING_URI")
    previous_artifact_root = os.environ.get("COENERGY_MLFLOW_ARTIFACT_ROOT")
    if profile is not None:
        os.environ["COENERGY_MLFLOW_TRACKING_URI"] = profile.mlflow_tracking_uri
        if profile.mlflow_artifact_root:
            os.environ["COENERGY_MLFLOW_ARTIFACT_ROOT"] = profile.mlflow_artifact_root

    started = time.perf_counter()
    try:
        train_ids, val_ids = split_batches(manifest)
        try:
            train_selection, val_selection = selection_from_manifest_with_data(manifest, data_dir)
        except InternalSplitError as exc:
            raise BaselineCLIError(f"Sélection de lignes non reconstructible : {exc}") from exc
        normalization = fit_series_normalization(
            data_dir,
            train_ids,
            ddof=config.normalization.ddof,
            epsilon=config.normalization.epsilon,
            row_selection=train_selection,
            split_manifest_hash=normalization_binding_hash(manifest),
        )
        y_true, batch_column = _collect_targets(data_dir, val_ids, val_selection)
        means = {name: float(normalization["targets"][name]["mean"]) for name in TARGET_LABELS}
        hlc_component_sum = means["HLC_mit"] + means["HLC_ext"]
        if abs(hlc_component_sum - means["HLC"]) >= 1e-3:
            raise BaselineCLIError(
                "Incohérence des moyennes HLC : mean(HLC) ≠ mean(HLC_mit)+mean(HLC_ext)."
            )
        predictions = {
            "HLC": np.full_like(y_true["HLC"], hlc_component_sum),
            "HLC_mit": np.full_like(y_true["HLC_mit"], means["HLC_mit"]),
            "HLC_ext": np.full_like(y_true["HLC_ext"], means["HLC_ext"]),
            "tau_b": np.full_like(y_true["tau_b"], means["tau_b"]),
            "tau_n": np.full_like(y_true["tau_n"], means["tau_n"]),
            "tau_inf": np.full_like(y_true["tau_inf"], means["tau_inf"]),
        }
        evaluation = evaluate_predictions(y_true, predictions)
        if not evaluation.hlc_consistency["ok"]:
            raise BaselineCLIError("Reconstruction HLC incohérente pour M0.")
        elapsed = time.perf_counter() - started

        lineage = git_snapshot()
        env = collect_environment(tags=get_env_tags(lineage_snapshot=lineage))
        metadata = model_metadata(MODEL_KEY)
        run_name = args.run_name or config.default_run_name
        extra_tags = {
            "phase": "phase_m0",
            "stage": "baseline",
            "split": "internal_validation_1_28",
            "normalization": "train_only",
            "test_used": "false",
            "dataset_hash": str(normalization["metadata"]["dataset_fingerprint"]),
            "normalizer_hash": str(normalization["hash"]),
            "split_manifest_hash": str(manifest["hash"]),
            "seed": str(config.training.seed),
            "execution_environment": config.execution_environment,
            "model_id_label": str(metadata["model_id"]),
        }
        tracker = ResilientModelRun(
            MODEL_KEY,
            run_name=run_name,
            extra_tags=extra_tags,
            experiment_name=config.mlflow_experiment_name,
            start_fn=start_model_run,
        )
        with tracker as run:
            run_id = run.info.run_id
            run_dir = reports_root / run_id
            writer = ArtifactWriter(run_dir, mandatory=REQUIRED_ARTIFACTS, contract=MODEL_KEY)
            config_payload = {
                "schema_version": "coenergy_m0_internal_run_v1",
                "model": {
                    "id": metadata["model_id"],
                    "name": metadata["name"],
                    "family": metadata["family"],
                    "key": MODEL_KEY,
                    "version": metadata["version"],
                    "prediction": "mean_train_per_target; HLC = mean(HLC_mit) + mean(HLC_ext)",
                    "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
                },
                "data": {
                    "dataset_id": config.data.dataset_id,
                    "dataset_version": config.data.dataset_version,
                    "split_name": config.data.split_name,
                    "split_manifest_hash": str(manifest["hash"]),
                    "split_version": manifest["split_version"],
                    "split_strategy": manifest["strategy"],
                    "train_batch_ids": train_ids,
                    "val_batch_ids": val_ids,
                    "test_batch_ids": list(config.data.test_batch_ids),
                    "test_batches_used": False,
                    "historical_29_34_used_for_selection": False,
                    "n_train_rows": manifest["n_train_rows"],
                    "n_val_rows": manifest["n_val_rows"],
                    "n_validation_rows_evaluated": evaluation.n_rows,
                    "data_dir": str(data_dir),
                },
                "normalization": {
                    "method": config.normalization.method,
                    "fit_on": config.normalization.fit_on,
                    "ddof": config.normalization.ddof,
                    "epsilon": config.normalization.epsilon,
                    "hash": normalization["hash"],
                    "dataset_fingerprint": normalization["metadata"]["dataset_fingerprint"],
                },
                "training": {
                    "seed": config.training.seed,
                    "epochs": 0,
                    "optimizer": None,
                    "note": "Aucun paramètre entraînable : moyennes train-only.",
                },
                "test_batches_used": False,
                "execution_environment": config.execution_environment,
                "execution_profile": (
                    str(_resolve_project_path(args.execution_config))
                    if args.execution_config
                    else "inline"
                ),
                "git_commit": str(lineage["commit"]),
                "git_parent_commit": str(lineage["parent_commit"]),
                "git_branch": str(lineage["branch"]),
                "git_dirty": str(env["tags"]["git_dirty"]),
                "provenance_source": str(lineage["provenance_source"]),
                "command": " ".join(["uv", "run", "python", "scripts/train_baseline_internal.py", *args.argv]),
            }
            writer.write_config(config_payload)
            writer.write_metrics(evaluation.metrics)
            writer.write_json(normalization, "normalization.json")
            writer.write_json(manifest, "split_manifest.json")
            writer.write_text(
                "\n".join(
                    [
                        "M0 — MeanBaseline (split interne 1–28)",
                        "",
                        "Aucun paramètre entraînable.",
                        "Prédiction par cible = moyenne des lignes train du split interne.",
                        "HLC reconstruit = mean(HLC_mit) + mean(HLC_ext).",
                        "Paramètres totaux : 0",
                        f"Valeurs moyennes : {json.dumps(means, sort_keys=True)}",
                        "",
                    ]
                ),
                "model_summary.txt",
            )
            writer.write_predictions(predictions, y_true, batch_id=batch_column, precision=12)
            writer.write_json(
                {
                    "schema_version": "coenergy_m0_evaluation_summary_v1",
                    "generated_at": utc_now(),
                    "model": run_name,
                    "model_id": metadata["model_id"],
                    "split_manifest_hash": str(manifest["hash"]),
                    "normalization_hash": str(normalization["hash"]),
                    "seed": config.training.seed,
                    "n_rows": evaluation.n_rows,
                    "n_metrics": len(evaluation.metrics),
                    "nan_metrics": evaluation.nan_metrics,
                    "per_target": evaluation.per_target,
                    "target_units": dict(TARGET_UNITS),
                    "hlc_consistency": evaluation.hlc_consistency,
                    "residuals": evaluation.residuals,
                    "prediction_means": means,
                    "hlc_prediction": "mean(HLC_mit) + mean(HLC_ext)",
                    "train_only_normalization": True,
                    "test_batches_used": False,
                    "historical_29_34_used_for_selection": False,
                    "elapsed_seconds": elapsed,
                    "row_origin": "validation_sequence",
                },
                "evaluation_summary.json",
            )
            writer.write_json(env, "environment.json")
            writer.write_json(lineage, "lineage.json")
            writer.write_git_diff(lineage)
            writer.assert_complete()
            artifact_manifest = writer.write_manifest(
                run_id=run_id,
                model_key=MODEL_KEY,
                git_commit=str(lineage["commit"]),
                git_dirty=canonical_git_dirty(lineage),
                split_version=str(manifest["split_version"]),
                split_hash=str(manifest["hash"]),
                normalization_hash=str(normalization["hash"]),
                seed=config.training.seed,
                training_completed=True,
                test_used=False,
            )
            tracker.log_params(
                {
                    "model_id": metadata["model_id"],
                    "model_name": metadata["name"],
                    "model_family": metadata["family"],
                    "model_key": MODEL_KEY,
                    "seed": config.training.seed,
                    "split_name": config.data.split_name,
                    "split_manifest_hash": str(manifest["hash"]),
                    "split_strategy": manifest["strategy"],
                    "normalizer_hash": str(normalization["hash"]),
                    "dataset_hash": str(normalization["metadata"]["dataset_fingerprint"]),
                    "n_train_rows": manifest["n_train_rows"],
                    "n_val_rows": manifest["n_val_rows"],
                    "n_validation_rows_evaluated": evaluation.n_rows,
                    "test_used": "false",
                    "historical_29_34_used_for_selection": "false",
                    "execution_environment": config.execution_environment,
                    "git_commit": str(lineage["commit"]),
                    "git_dirty": str(env["tags"]["git_dirty"]),
                }
            )
            tracker.log_params({f"mean_{name}": value for name, value in means.items()})
            tracker.log_metrics(
                {f"val_{name}": value for name, value in evaluation.metrics.items() if math.isfinite(value)}
            )
            tracker.set_tag("artifact_status", "complete")
            tracker.set_tag("phase", "phase_m0")
            tracker.set_tag("split", "internal_validation_1_28")
            for name in writer.files():
                tracker.log_artifact(str(writer.path(name)), artifact_path="reports")
        finalize_run_publication(
            run_dir,
            contract=MODEL_KEY,
            manifest=artifact_manifest,
            tracker=tracker,
            training_completed=True,
            artifacts_written=True,
        )
    except Exception as exc:
        raise BaselineCLIError(f"Échec de l'exécution M0 interne : {exc}") from exc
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

    print(f"Run ID            : {run_id}")
    print(f"Répertoire        : {run_dir}")
    print(f"Split hash        : {manifest['hash']}")
    print(f"Normalizer hash   : {normalization['hash']}")
    print(f"Lignes évaluées   : {evaluation.n_rows:,}")
    print(f"Durée             : {elapsed:.2f} s")
    print("Métriques principales :")
    for target in TARGET_LABELS:
        print(
            f"  {target:8s} MAE={evaluation.metrics[f'mae_{target}']:.4f} "
            f"RMSE={evaluation.metrics[f'rmse_{target}']:.4f} "
            f"R²={evaluation.metrics[f'r2_{target}']:.4f} "
            f"NMBE={evaluation.metrics[f'nmbe_{target}']:.3f}"
        )
    print(f"NaN               : {evaluation.nan_metrics or 'aucun'}")
    print("Test batches used : False")
    summary = {
        "execution_status": "EXECUTED_REAL_INTERNAL_SPLIT",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "elapsed_seconds": round(elapsed, 3),
        "split_manifest_hash": str(manifest["hash"]),
        "normalization_hash": str(normalization["hash"]),
        "n_rows": evaluation.n_rows,
        "metrics": {k: float(v) for k, v in evaluation.metrics.items() if math.isfinite(v)},
        "prediction_means": means,
        "artifacts": sorted(writer.files()),
        "test_batches_used": False,
    }
    print("M0_SUMMARY_JSON=" + json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--execution-config", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        config = load_series_config(_resolve_project_path(args.config))
        manifest_path, manifest = _load_manifest(args.split_manifest)
        plan = build_plan(config, manifest_path, manifest)
        if not args.execute:
            print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        return execute(args, config, manifest_path, manifest, plan)
    except (
        ConfigError,
        BaselineCLIError,
        ExecutionError,
        ExecutionResourceError,
        NormalizationError,
        OSError,
        ValueError,
    ) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
