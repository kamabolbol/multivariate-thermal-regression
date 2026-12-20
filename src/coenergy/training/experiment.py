"""Orchestration d'une expérience d'entraînement supervisée.

Ce module est le seul à combiner Trainer, MLflow et ArtifactWriter. Les
scripts d'entraînement se limitent à lire les arguments et à appeler
:func:`run_training_experiment`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from coenergy.config import ProjectConfig
from coenergy.data.paths import (
    DATASET_MANIFEST_PATH,
    FEATURE_SCHEMA_PATH,
    NORMALIZATION_PATH,
    SPLIT_MANIFEST_PATH,
)
from coenergy.data.schema import TARGET_LABELS, TEST_BATCHES
from coenergy.data.torch_dataset import ThermalSimulationDataset
from coenergy.lineage import git_snapshot
from coenergy.models.factory import build_model, model_metadata
from coenergy.tracking import get_env_tags, start_model_run
from coenergy.training.artifact_contract import (
    canonical_git_dirty,
    compute_split_hash,
    get_artifact_contract,
    sha256_file,
)
from coenergy.training.artifacts import ArtifactWriter
from coenergy.training.loop import (
    LossWeights,
    build_target_statistics,
    plot_training_curves,
)
from coenergy.training.publication import (
    ResilientModelRun,
    finalize_run_publication,
    log_training_epochs,
)
from coenergy.training.seeding import seed_everything
from coenergy.training.trainer import RunContext, Trainer, TrainingResult
from coenergy.utils.environment import collect_environment
from coenergy.utils.serialization import utc_now


class ExperimentError(RuntimeError):
    """Configuration d'expérience invalide ou incohérente."""


@dataclass
class ExperimentOutcome:
    run_id: str
    run_dir: Path
    result: TrainingResult
    context: RunContext


def _validate_splits(
    train_batch_ids: Sequence[int],
    val_batch_ids: Sequence[int],
    normalization: dict,
) -> None:
    train = list(train_batch_ids)
    validation = list(val_batch_ids)
    if set(train) & set(validation):
        raise ExperimentError("Fuite train/validation détectée.")
    forbidden = sorted((set(train) | set(validation)) & set(TEST_BATCHES))
    if forbidden:
        raise ExperimentError(f"Batchs de test interdits dans l'entraînement : {forbidden}.")
    if normalization["metadata"]["batch_ids"] != train:
        raise ExperimentError("La normalisation n'est pas ajustée sur le train attendu.")


def _build_optimizer(model: nn.Module, config: ProjectConfig) -> tuple[torch.optim.Optimizer, Any]:
    training = config.training
    if training.optimizer != "AdamW":
        raise ExperimentError(f"Optimiseur non pris en charge : {training.optimizer}.")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training.lr, weight_decay=training.weight_decay
    )
    if training.scheduler != "ReduceLROnPlateau":
        raise ExperimentError(f"Scheduler non pris en charge : {training.scheduler}.")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=training.scheduler_factor,
        patience=training.scheduler_patience,
    )
    return optimizer, scheduler


def _loss_weights(config: ProjectConfig) -> LossWeights:
    weights = config.training.loss_weights
    missing = {"HLC", "Hb", "CDT"} - set(weights)
    if missing:
        raise ExperimentError(f"Poids de perte manquants : {sorted(missing)}.")
    return LossWeights(hlc=weights["HLC"], hb=weights["Hb"], cdt=weights["CDT"])


def _model_summary(model: nn.Module, metadata: dict[str, Any]) -> str:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    architecture = model.architecture_config() if hasattr(model, "architecture_config") else {}
    return "\n".join(
        [
            f"{metadata['model_id']} — {metadata['name']}",
            "",
            str(model),
            "",
            f"Paramètres totaux       : {total:,}",
            f"Paramètres entraînables : {trainable:,}",
            "",
            "HLC reconstruit : HLC = HLC_mit + HLC_ext",
            f"Architecture : {architecture}",
            "",
        ]
    )


def run_training_experiment(
    *,
    project_config: ProjectConfig,
    model_key: str,
    experiment_key: str,
    run_name: str,
    normalization: dict,
    train_batch_ids: Sequence[int],
    val_batch_ids: Sequence[int],
    model_kwargs: dict[str, Any],
    checkpoint_root: str | Path,
    eval_batch_size: int = 4096,
    extra_tags: dict[str, Any] | None = None,
    command: str = "uv run python scripts/train_mlp.py",
) -> ExperimentOutcome:
    """Entraîne, évalue et journalise un modèle dans un run MLflow."""

    _validate_splits(train_batch_ids, val_batch_ids, normalization)
    metadata = model_metadata(model_key)
    training = project_config.training
    device = seed_everything(training.seed, device=training.device)

    train_dataset = ThermalSimulationDataset(
        list(train_batch_ids), normalization, source="parquet", seed=training.seed
    )
    val_dataset = ThermalSimulationDataset(
        list(val_batch_ids), normalization, source="parquet", seed=training.seed
    )

    model = build_model(model_key, device=device, **model_kwargs)
    optimizer, scheduler = _build_optimizer(model, project_config)
    weights = _loss_weights(project_config)
    if training.loss_name not in {"smooth_l1", "SmoothL1Loss"}:
        raise ExperimentError(f"Perte non prise en charge : {training.loss_name}.")
    criterion = nn.SmoothL1Loss(beta=training.loss_beta)
    statistics = build_target_statistics(normalization, device)

    lineage_snapshot = git_snapshot()
    env = collect_environment(tags=get_env_tags(lineage_snapshot=lineage_snapshot))
    git_commit = str(lineage_snapshot["commit"])
    dataset_hash = normalization["metadata"]["dataset_hash"]
    feature_version = normalization["features"]["feature_version"]

    base_tags = {
        "phase": "phase2",
        "stage": "training",
        "split": "validation",
        "normalization": "train_only",
        "test_used": "false",
        "dataset_hash": dataset_hash,
        "feature_version": feature_version,
        "seed": str(training.seed),
    }
    base_tags.update(extra_tags or {})

    tracker = ResilientModelRun(
        model_key,
        run_name=run_name,
        experiment_key=experiment_key,
        extra_tags=base_tags,
        start_fn=start_model_run,
    )
    with tracker as run:
        run_id = run.info.run_id
        run_dir = Path(project_config.experiment.paths["reports"]) / run_id
        if not run_dir.is_absolute():
            from coenergy.data.paths import PROJECT_ROOT

            run_dir = PROJECT_ROOT / run_dir
        checkpoint_dir = Path(checkpoint_root) / run_id

        context = RunContext(
            run_id=run_id,
            experiment_id=str(run.info.experiment_id),
            model_id=str(metadata["model_id"]),
            model_key=model_key,
            seed=training.seed,
            git_sha=str(git_commit),
            git_branch=str(env["tags"].get("git_branch", "unknown")),
            git_dirty=bool(env["tags"].get("git_dirty") == "True"),
            output_dir=run_dir,
            checkpoint_dir=checkpoint_dir,
            dataset_hash=str(dataset_hash),
            feature_version=str(feature_version),
            test_used=False,
        )

        config_payload = {
            "model": {
                "id": metadata["model_id"],
                "name": metadata["name"],
                "family": metadata["family"],
                "architecture": model.architecture_config()
                if hasattr(model, "architecture_config")
                else {},
            },
            "seed": training.seed,
            "epochs": training.epochs,
            "patience": training.patience,
            "batch_size": training.batch_size,
            "optimizer": training.optimizer,
            "lr": training.lr,
            "weight_decay": training.weight_decay,
            "scheduler": {
                "name": training.scheduler,
                "factor": training.scheduler_factor,
                "patience": training.scheduler_patience,
            },
            "loss": {
                "name": "SmoothL1Loss",
                "beta": training.loss_beta,
                "weights": dict(training.loss_weights),
            },
            "grad_clip": training.grad_clip,
            "split": {"train": list(train_batch_ids), "validation": list(val_batch_ids)},
            "test_batches_used": False,
            "normalization": "train_only",
            "dataset_hash": dataset_hash,
            "feature_version": feature_version,
            "git_commit": git_commit,
            "git_dirty": env["tags"]["git_dirty"],
            "device": str(device),
            "command": command,
        }

        contract = get_artifact_contract(model_key)
        split_version = project_config.data.split_version
        split_hash = compute_split_hash(
            split_version=split_version,
            dataset_id=project_config.data.project,
            dataset_version=project_config.data.dataset_version,
            train_batch_ids=train_batch_ids,
            val_batch_ids=val_batch_ids,
        )
        mandatory_artifacts = list(
            dict.fromkeys(
                (*contract.mandatory, *project_config.experiment.mandatory_artifacts)
            )
        )
        writer = ArtifactWriter(run_dir, mandatory=mandatory_artifacts, contract=contract)
        writer.write_config(config_payload)
        writer.write_text(_model_summary(model, metadata), "model_summary.txt")
        writer.copy(NORMALIZATION_PATH, "normalization.json", required=True)
        writer.copy(SPLIT_MANIFEST_PATH, "split_manifest.json", required=True)
        writer.copy(DATASET_MANIFEST_PATH, "data_manifest.json", required=True)
        writer.copy(FEATURE_SCHEMA_PATH, "feature_schema.json", required=True)
        writer.write_json(env, "environment.json")
        writer.write_json(lineage_snapshot, "lineage.json")
        writer.write_git_diff(lineage_snapshot)
        normalization_digest = normalization.get("hash")
        if not isinstance(normalization_digest, str) or len(normalization_digest) != 64:
            normalization_digest = sha256_file(writer.path("normalization.json"))

        params_payload: dict[str, Any] = {
            "model_id": metadata["model_id"],
            "model_name": metadata["name"],
            "model_family": metadata["family"],
            "seed": training.seed,
            "batch_size": training.batch_size,
            "epochs": training.epochs,
            "patience": training.patience,
            "optimizer": training.optimizer,
            "lr": training.lr,
            "weight_decay": training.weight_decay,
            "scheduler": training.scheduler,
            "scheduler_factor": training.scheduler_factor,
            "scheduler_patience": training.scheduler_patience,
            "loss": "SmoothL1Loss",
            "loss_beta": training.loss_beta,
            "loss_weight_hlc": weights.hlc,
            "loss_weight_hb": weights.hb,
            "loss_weight_cdt": weights.cdt,
            "grad_clip": training.grad_clip,
            "n_train_batches": len(train_batch_ids),
            "n_val_batches": len(val_batch_ids),
            "n_train_rows": len(train_dataset),
            "n_val_rows": len(val_dataset),
            "normalization": "train_only",
            "dataset_hash": dataset_hash,
            "feature_version": feature_version,
            "git_commit": git_commit,
            "git_dirty": env["tags"]["git_dirty"],
            "device": str(device),
        }

        trainer = Trainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            statistics=statistics,
            weights=weights,
            device=device,
            checkpoint_dir=checkpoint_dir,
            normalization=normalization,
            seed=training.seed,
            git_commit=str(git_commit),
            batch_size=training.batch_size,
            eval_batch_size=eval_batch_size,
            grad_clip=training.grad_clip,
            patience=training.patience,
            logger=lambda epoch, row: _log_epoch(epoch, row),
        )
        result = trainer.fit(training.epochs, run_config=config_payload)

        writer.copy(result.checkpoint_path, "best_model.pt", required=True)
        writer.write_history(result.history)
        writer.write_predictions(result.predictions, result.truths)
        writer.write_metrics(result.metrics)
        writer.write_json(
            _evaluation_summary(result, metadata, val_batch_ids, device),
            "evaluation_summary.json",
        )
        writer.write_json(collect_environment(tags=env["tags"]), "environment.json")
        curves = plot_training_curves(result.history, run_dir / "training_curves.png")
        writer.written.add(curves.name)

        writer.assert_complete()
        manifest = writer.write_manifest(
            run_id=run_id,
            model_key=model_key,
            git_commit=git_commit,
            git_dirty=canonical_git_dirty(lineage_snapshot),
            split_version=split_version,
            split_hash=split_hash,
            normalization_hash=str(normalization_digest),
            seed=training.seed,
            training_completed=True,
            test_used=False,
        )

        tracker.log_params(params_payload)
        log_training_epochs(tracker, result.history)
        tracker.log_metrics(
            {f"val_{name}": value for name, value in result.metrics.items() if _finite(value)}
        )
        tracker.log_metrics(
            {
                "best_val_loss": result.best_val_loss,
                "best_epoch": result.best_epoch,
                "elapsed_seconds": result.elapsed_seconds,
                "n_parameters": result.n_parameters,
            }
        )
        tracker.set_tag("artifact_status", "complete")

        for name in writer.files():
            if name == "best_model.pt":
                tracker.log_artifact(str(writer.path(name)), artifact_path="checkpoint")
            else:
                tracker.log_artifact(str(writer.path(name)), artifact_path="reports")

        tracker.log_model_pickle(
            model,
            artifact_path="model",
            input_example=torch.zeros(1, project_config.model.input_dim),
        )

    finalize_run_publication(
        run_dir,
        contract=contract,
        manifest=manifest,
        tracker=tracker,
        training_completed=True,
        artifacts_written=True,
    )

    return ExperimentOutcome(run_id=run_id, run_dir=run_dir, result=result, context=context)


def _finite(value: float) -> bool:
    import math

    return math.isfinite(float(value))


def _log_epoch(epoch: int, row: dict[str, float]) -> None:
    print(
        f"  epoch {epoch:03d} train={row['train_loss']:.5f} val={row['val_loss']:.5f} "
        f"lr={row['lr']:.2e} grad={row['grad_norm']:.3f} {row['epoch_seconds']:.1f}s",
        flush=True,
    )


def _evaluation_summary(
    result: TrainingResult,
    metadata: dict[str, Any],
    val_batch_ids: Sequence[int],
    device: torch.device,
) -> dict[str, Any]:
    evaluation = result.evaluation
    return {
        "generated_at": utc_now(),
        "model": metadata["name"],
        "split": "validation",
        "batches": list(val_batch_ids),
        "n_rows": evaluation.n_rows,
        "n_metrics": len(evaluation.metrics),
        "nan_metrics": evaluation.nan_metrics,
        "per_target": evaluation.per_target,
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "elapsed_seconds": result.elapsed_seconds,
        "device": str(device),
        "test_batches_used": False,
        "residual_mean": {target: evaluation.residuals[target]["mean"] for target in TARGET_LABELS},
        "residual_std": {target: evaluation.residuals[target]["std"] for target in TARGET_LABELS},
        "hlc_consistency": evaluation.hlc_consistency,
    }


__all__ = ["ExperimentError", "ExperimentOutcome", "run_training_experiment"]
