#!/usr/bin/env python
"""M0 — baseline de moyenne (point d'entrée mince).

Prédit, pour chaque cible, la moyenne observée sur le train (batchs 1–28).
``HLC`` est reconstruit à partir des moyennes de ``HLC_mit`` et ``HLC_ext``.
Le jeu de validation (29–34) est parcouru batch par batch ; le jeu de test
(35–40) n'est jamais chargé.

Les artefacts et la validation passent par les modules partagés
(:class:`ArtifactWriter`, :func:`evaluate_predictions`, ``collect_environment``).
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from coenergy.config import load_project_config
from coenergy.data.normalization import load_normalization
from coenergy.data.paths import NORMALIZATION_PATH, REPORTS_DIR
from coenergy.data.schema import TARGET_LABELS, TEST_BATCHES, TRAIN_BATCHES, VAL_BATCHES
from coenergy.data.torch_dataset import ThermalSimulationDataset
from coenergy.evaluation.evaluator import evaluate_predictions
from coenergy.lineage import git_snapshot
from coenergy.tracking import get_env_tags, start_model_run
from coenergy.training.artifact_contract import (
    canonical_git_dirty,
    compute_split_hash,
    sha256_file,
)
from coenergy.training.artifacts import ArtifactWriter
from coenergy.training.publication import (
    ResilientModelRun,
    finalize_run_publication,
)
from coenergy.utils.environment import collect_environment
from coenergy.utils.serialization import utc_now

MODEL_KEY = "mean_baseline"
EXPERIMENT_KEY = "sprint1_baselines"
DEFAULT_RUN_NAME = "M0_MeanBaseline"
VALIDATION_BATCH_SIZE = 8192
MANDATORY_ARTIFACTS = [
    "config.yaml",
    "metrics.json",
    "normalization.json",
    "evaluation_summary.json",
    "environment.json",
    "lineage.json",
]


def _collect_validation_targets(normalization: dict) -> dict[str, np.ndarray]:
    if not set(VAL_BATCHES).isdisjoint(TRAIN_BATCHES):
        raise RuntimeError("Les batchs de validation chevauchent le train.")
    if any(batch_id in TEST_BATCHES for batch_id in VAL_BATCHES):
        raise RuntimeError("Un batch de test a été introduit dans la validation.")

    dataset = ThermalSimulationDataset(list(VAL_BATCHES), normalization, source="parquet")
    collected: dict[str, list[np.ndarray]] = {name: [] for name in TARGET_LABELS}
    for batch in dataset.iter_batches(batch_size=VALIDATION_BATCH_SIZE, shuffle=False):
        for name in TARGET_LABELS:
            collected[name].append(batch["targets_physical"][name].numpy().astype(np.float64))

    y_true = {name: np.concatenate(parts) for name, parts in collected.items()}
    if any(array.size == 0 for array in y_true.values()):
        raise RuntimeError("Validation vide : aucune cible collectée.")
    return y_true


def build_predictions(normalization: dict, y_true: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    means = {name: float(normalization["targets"][name]["mean"]) for name in TARGET_LABELS}
    hlc_from_components = means["HLC_mit"] + means["HLC_ext"]
    if abs(hlc_from_components - means["HLC"]) >= 1e-3:
        raise RuntimeError("Incohérence des moyennes HLC dans la normalisation.")
    return {
        "HLC": np.full_like(y_true["HLC"], hlc_from_components),
        "HLC_mit": np.full_like(y_true["HLC_mit"], means["HLC_mit"]),
        "HLC_ext": np.full_like(y_true["HLC_ext"], means["HLC_ext"]),
        "tau_b": np.full_like(y_true["tau_b"], means["tau_b"]),
        "tau_n": np.full_like(y_true["tau_n"], means["tau_n"]),
        "tau_inf": np.full_like(y_true["tau_inf"], means["tau_inf"]),
    }


def run_baseline(run_name: str) -> int:
    config = load_project_config()
    if config.data.dataset_version != "v001":
        raise RuntimeError(f"Dataset inattendu : {config.data.dataset_version}")
    if list(config.data.train_batch_ids) != list(TRAIN_BATCHES):
        raise RuntimeError("La configuration train ne correspond pas au split.")
    if list(config.data.val_batch_ids) != list(VAL_BATCHES):
        raise RuntimeError("La configuration validation ne correspond pas au split.")

    normalization = load_normalization(NORMALIZATION_PATH)
    if normalization["metadata"]["batch_ids"] != list(TRAIN_BATCHES):
        raise RuntimeError("La normalisation n'a pas été ajustée sur les batchs 1–28.")

    started = time.perf_counter()
    y_true = _collect_validation_targets(normalization)
    predictions = build_predictions(normalization, y_true)
    evaluation = evaluate_predictions(y_true, predictions)
    elapsed = time.perf_counter() - started
    if not evaluation.hlc_consistency["ok"]:
        raise RuntimeError("La reconstruction HLC de la baseline est incohérente.")

    lineage_snapshot = git_snapshot()
    env = collect_environment(
        tags=get_env_tags(lineage_snapshot=lineage_snapshot)
    )
    provenance_source = str(lineage_snapshot["provenance_source"])
    git_available = bool(lineage_snapshot["git_available"])
    git_history_included = bool(lineage_snapshot["git_history_included"])
    parent_verification = str(lineage_snapshot["parent_verification"])
    source_tree_clean = bool(lineage_snapshot["source_tree_clean"])
    git_commit = str(lineage_snapshot["commit"])
    git_parent_commit = str(lineage_snapshot["parent_commit"])
    git_branch = str(lineage_snapshot["branch"])
    normalization_digest = normalization.get("hash")
    if not isinstance(normalization_digest, str) or len(normalization_digest) != 64:
        normalization_digest = sha256_file(NORMALIZATION_PATH)
    split_version = config.data.split_version
    split_hash = compute_split_hash(
        split_version=split_version,
        dataset_id=config.data.project,
        dataset_version=config.data.dataset_version,
        train_batch_ids=TRAIN_BATCHES,
        val_batch_ids=VAL_BATCHES,
    )

    tracker = ResilientModelRun(
        MODEL_KEY,
        experiment_key=EXPERIMENT_KEY,
        run_name=run_name,
        extra_tags={
            "phase": "phase2",
            "stage": "baseline",
            "split": "validation",
            "normalization": "train_only",
            "test_used": "false",
            "dataset_hash": normalization["metadata"]["dataset_hash"],
            "feature_version": normalization["features"]["feature_version"],
        },
        experiment_name=config.tracking.experiment_name(EXPERIMENT_KEY),
        start_fn=start_model_run,
    )
    with tracker as run:
        run_id = run.info.run_id
        run_dir = REPORTS_DIR / run_id
        writer = ArtifactWriter(
            run_dir, mandatory=MANDATORY_ARTIFACTS, contract=MODEL_KEY
        )

        writer.write_config(
            {
                "model": {"id": "M0", "name": run_name, "family": "baseline"},
                "seed": config.training.seed,
                "split": {"train": list(TRAIN_BATCHES), "validation": list(VAL_BATCHES)},
                "n_train_batches": len(TRAIN_BATCHES),
                "n_val_batches": len(VAL_BATCHES),
                "normalization": "train_only",
                "prediction": "mean_train_per_target; HLC = mean(HLC_mit) + mean(HLC_ext)",
                "test_batches_used": False,
                "git_commit": git_commit,
                "git_parent_commit": git_parent_commit,
                "git_branch": git_branch,
                "git_dirty": str(env["tags"]["git_dirty"]),
                "provenance_source": provenance_source,
                "git_available": git_available,
                "git_history_included": git_history_included,
                "parent_verification": parent_verification,
                "source_tree_clean": source_tree_clean,
                "command": "uv run python scripts/train_baseline.py",
            }
        )
        writer.write_metrics(evaluation.metrics)
        writer.copy(NORMALIZATION_PATH, "normalization.json", required=True)
        writer.write_json(
            {
                "generated_at": utc_now(),
                "model": run_name,
                "split": "validation",
                "n_rows": evaluation.n_rows,
                "n_metrics": len(evaluation.metrics),
                "nan_metrics": evaluation.nan_metrics,
                "per_target": evaluation.per_target,
                "hlc_mean": float(np.mean(predictions["HLC"])),
                "hlc_reconstruction": "mean(HLC_mit) + mean(HLC_ext)",
                "hlc_consistency": evaluation.hlc_consistency,
                "residual_mean": {
                    target: evaluation.residuals[target]["mean"] for target in TARGET_LABELS
                },
                "residual_std": {
                    target: evaluation.residuals[target]["std"] for target in TARGET_LABELS
                },
                "elapsed_seconds": elapsed,
                "test_batches_used": False,
            },
            "evaluation_summary.json",
        )
        writer.write_json(env, "environment.json")
        writer.write_json(lineage_snapshot, "lineage.json")
        writer.write_git_diff(lineage_snapshot)
        writer.assert_complete()
        manifest = writer.write_manifest(
            run_id=run_id,
            model_key=MODEL_KEY,
            git_commit=git_commit,
            git_dirty=canonical_git_dirty(lineage_snapshot),
            split_version=split_version,
            split_hash=split_hash,
            normalization_hash=normalization_digest,
            seed=config.training.seed,
            training_completed=True,
            test_used=False,
        )

        tracker.log_params(
            {
                "model_id": "M0",
                "model_name": run_name,
                "model_family": "baseline",
                "seed": config.training.seed,
                "n_train_batches": len(TRAIN_BATCHES),
                "n_val_batches": len(VAL_BATCHES),
                "n_val_rows": evaluation.n_rows,
                "normalization": "train_only",
                "dataset_hash": normalization["metadata"]["dataset_hash"],
                "feature_version": normalization["features"]["feature_version"],
                "git_commit": env["tags"]["git_commit"],
                "git_dirty": env["tags"]["git_dirty"],
                "cuda_available": env["cuda_available"],
                "hlc_prediction": "HLC_mit_mean + HLC_ext_mean",
            }
        )
        tracker.log_metrics(
            {
                f"val_{name}": value
                for name, value in evaluation.metrics.items()
                if math.isfinite(value)
            }
        )
        tracker.set_tag("artifact_status", "complete")
        for name in writer.files():
            tracker.log_artifact(str(writer.path(name)), artifact_path="reports")

    finalize_run_publication(
        run_dir,
        contract=MODEL_KEY,
        manifest=manifest,
        tracker=tracker,
        training_completed=True,
        artifacts_written=True,
    )

    print(f"Run ID      : {run_id}")
    print(f"Répertoire  : {writer.run_dir}")
    print(f"Lignes val. : {evaluation.n_rows:,}")
    print(f"Durée       : {elapsed:.2f} s")
    print("Métriques principales :")
    for target in TARGET_LABELS:
        print(
            f"  {target:8s} MAE={evaluation.metrics[f'mae_{target}']:.4f} "
            f"RMSE={evaluation.metrics[f'rmse_{target}']:.4f} "
            f"R²={evaluation.metrics[f'r2_{target}']:.4f} "
            f"NMBE={evaluation.metrics[f'nmbe_{target}']:.3f}"
        )
    print(f"NaN         : {evaluation.nan_metrics or 'aucun'}")
    print(f"Artefacts   : {writer.files()}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M0 — baseline de moyenne.")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_project_config()
    run_name = args.run_name or config.experiment.run_naming.get("m0", DEFAULT_RUN_NAME)
    return run_baseline(run_name)


if __name__ == "__main__":
    raise SystemExit(main())
