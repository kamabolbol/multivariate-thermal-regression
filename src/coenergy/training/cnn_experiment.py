"""Orchestration d'une expérience d'entraînement M2 — CNN1D sur séries brutes.

Ce module combine :class:`coenergy.training.trainer.Trainer`,
:mod:`coenergy.training.loop`, :mod:`coenergy.tracking` et
:class:`coenergy.training.artifacts.ArtifactWriter`. Il réutilise les
conventions scientifiques de M1 (loss Smooth L1 en espace normalisé, poids
``HLC=1 / Hb=1 / CDT=2``, 66 métriques physiques) tout en chargeant les séries
brutes ``(N, 2, 240)`` et un normalizer temporel train-only dédié.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
from torch import nn

from coenergy.config import M2Config, load_project_config
from coenergy.data.paths import PROJECT_ROOT
from coenergy.data.schema import TARGET_LABELS, TEST_BATCHES
from coenergy.data.series_dataset import SeriesSimulationDataset
from coenergy.data.series_normalization import normalization_hash
from coenergy.lineage import git_snapshot, write_git_diff
from coenergy.models.factory import build_model, model_metadata
from coenergy.tracking import log_model_pickle, start_model_run
from coenergy.training.artifacts import ArtifactWriter
from coenergy.training.loop import (
    LossWeights,
    build_target_statistics,
    plot_training_curves,
)
from coenergy.training.seeding import seed_everything
from coenergy.training.trainer import Trainer, TrainingResult
from coenergy.utils.environment import collect_environment
from coenergy.utils.serialization import utc_now

MODEL_KEY = "cnn1d"

M2_MANDATORY_ARTIFACTS: tuple[str, ...] = (
    "config.yaml",
    "metrics.json",
    "normalization.json",
    "model_summary.txt",
    "environment.json",
    "lineage.json",
    "training_history.csv",
    "training_curves.png",
    "validation_predictions.csv",
    "validation_residuals.csv",
    "best_model.pt",
    "evaluation_summary.json",
)


class CNNExperimentError(RuntimeError):
    """Configuration d'expérience M2 invalide ou incohérente."""


@dataclass
class CNNExperimentOutcome:
    run_id: str
    run_dir: Path
    result: TrainingResult
    normalization: dict[str, Any]
    normalization_hash: str
    checkpoint_sha256: str
    checkpoint_path: Path
    combined_metrics: dict[str, float]
    extra_metrics: dict[str, float]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_splits(
    train_batch_ids: Sequence[int],
    val_batch_ids: Sequence[int],
    normalization: dict[str, Any],
) -> None:
    train = [int(value) for value in train_batch_ids]
    validation = [int(value) for value in val_batch_ids]
    if not train or not validation:
        raise CNNExperimentError("Les splits train et validation doivent être non vides.")
    if set(train) & set(validation):
        raise CNNExperimentError("Fuite train/validation détectée.")
    forbidden = sorted((set(train) | set(validation)) & set(TEST_BATCHES))
    if forbidden:
        raise CNNExperimentError(f"Batchs de test interdits dans l'entraînement : {forbidden}.")
    metadata = normalization.get("metadata", {})
    if metadata.get("batch_ids") != train:
        raise CNNExperimentError(
            "Le normalizer n'est pas ajusté sur le split train attendu "
            f"(metadata.batch_ids={metadata.get('batch_ids')})."
        )
    if metadata.get("fit_on") != "train_only":
        raise CNNExperimentError("Le normalizer doit déclarer fit_on='train_only'.")


def _build_optimizer(model: nn.Module, training: Any) -> tuple[torch.optim.Optimizer, Any]:
    if training.optimizer != "AdamW":
        raise CNNExperimentError(f"Optimiseur non pris en charge : {training.optimizer}.")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training.lr, weight_decay=training.weight_decay
    )
    if training.scheduler == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=training.scheduler_factor,
            patience=training.scheduler_patience,
        )
        return optimizer, scheduler
    if training.scheduler in {"none", "None", ""}:
        return optimizer, None
    raise CNNExperimentError(f"Scheduler non pris en charge : {training.scheduler}.")


def _loss_weights(training: Any) -> LossWeights:
    weights = training.loss_weights
    missing = {"HLC", "Hb", "CDT"} - set(weights)
    if missing:
        raise CNNExperimentError(f"Poids de perte manquants : {sorted(missing)}.")
    return LossWeights(hlc=weights["HLC"], hb=weights["Hb"], cdt=weights["CDT"])


def _criterion(training: Any) -> nn.Module:
    if training.loss_name not in {"smooth_l1", "SmoothL1Loss"}:
        raise CNNExperimentError(f"Perte non prise en charge : {training.loss_name}.")
    return nn.SmoothL1Loss(beta=training.loss_beta)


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


def compute_extra_metrics(
    predictions: dict[str, np.ndarray],
) -> dict[str, float]:
    """Métriques M2 explicites : positivité et cohérence physique HLC."""

    extra: dict[str, float] = {}
    for target in TARGET_LABELS:
        values = np.asarray(predictions[target], dtype=np.float64).reshape(-1)
        if values.size == 0:
            extra[f"pct_positive_{target}"] = float("nan")
        else:
            extra[f"pct_positive_{target}"] = float(100.0 * (values >= 0.0).mean())
    hlc = np.asarray(predictions["HLC"], dtype=np.float64).reshape(-1)
    hlc_mit = np.asarray(predictions["HLC_mit"], dtype=np.float64).reshape(-1)
    hlc_ext = np.asarray(predictions["HLC_ext"], dtype=np.float64).reshape(-1)
    residual = hlc - hlc_mit - hlc_ext
    if residual.size == 0:
        extra["hlc_residual_max_abs"] = float("nan")
        extra["hlc_residual_mae"] = float("nan")
    else:
        extra["hlc_residual_max_abs"] = float(np.max(np.abs(residual)))
        extra["hlc_residual_mae"] = float(np.mean(np.abs(residual)))
    return extra


def _finite(value: float) -> bool:
    return math.isfinite(float(value))


def _log_epoch(epoch: int, row: dict[str, float]) -> None:
    mlflow.log_metrics(
        {
            "train_loss": row["train_loss"],
            "val_loss": row["val_loss"],
            "grad_norm": row["grad_norm"],
            "lr": row["lr"],
            "epoch_seconds": row["epoch_seconds"],
        },
        step=epoch,
    )
    print(
        f"  epoch {epoch:03d} train={row['train_loss']:.5f} val={row['val_loss']:.5f} "
        f"lr={row['lr']:.2e} grad={row['grad_norm']:.3f} {row['epoch_seconds']:.1f}s",
        flush=True,
    )


def _resolve_reports_base(reports_root: str | Path | None) -> Path:
    if reports_root is not None:
        base = Path(reports_root)
        return base if base.is_absolute() else PROJECT_ROOT / base
    project = load_project_config()
    configured = Path(project.experiment.paths["reports"])
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


def _evaluation_summary(
    result: TrainingResult,
    metadata: dict[str, Any],
    val_batch_ids: Sequence[int],
    device: torch.device,
    *,
    config: M2Config,
    normalization: dict[str, Any],
    normalization_sha256: str,
    checkpoint_sha256: str,
    extra_metrics: dict[str, float],
) -> dict[str, Any]:
    evaluation = result.evaluation
    epoch_seconds = [float(row["epoch_seconds"]) for row in result.history]
    return {
        "generated_at": utc_now(),
        "model": metadata["name"],
        "model_id": metadata["model_id"],
        "model_key": MODEL_KEY,
        "dataset_id": config.data.dataset_id,
        "dataset_version": config.data.dataset_version,
        "split_name": config.data.split_name,
        "split": "validation",
        "batches": list(val_batch_ids),
        "n_rows": evaluation.n_rows,
        "n_metrics": len(evaluation.metrics),
        "nan_metrics": evaluation.nan_metrics,
        "per_target": evaluation.per_target,
        "extra_metrics": extra_metrics,
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "elapsed_seconds": result.elapsed_seconds,
        "mean_epoch_seconds": float(np.mean(epoch_seconds)) if epoch_seconds else float("nan"),
        "device": str(device),
        "test_used": False,
        "residual_mean": {target: evaluation.residuals[target]["mean"] for target in TARGET_LABELS},
        "residual_std": {target: evaluation.residuals[target]["std"] for target in TARGET_LABELS},
        "hlc_consistency": evaluation.hlc_consistency,
        "normalization_hash": normalization_sha256,
        "normalization_fit_on": normalization.get("metadata", {}).get("fit_on"),
        "checkpoint_sha256": checkpoint_sha256,
    }


def run_cnn_experiment(
    *,
    config: M2Config,
    data_dir: str | Path,
    normalization: dict[str, Any],
    normalization_source: str = "fit_train_only",
    train_batch_ids: Sequence[int] | None = None,
    val_batch_ids: Sequence[int] | None = None,
    model_kwargs: dict[str, Any] | None = None,
    checkpoint_root: str | Path | None = None,
    reports_root: str | Path | None = None,
    eval_batch_size: int = 2048,
    max_rows_per_batch: int | None = None,
    run_name: str | None = None,
    experiment_name: str | None = None,
    smoke_test: bool = False,
    extra_tags: dict[str, Any] | None = None,
    command: str = "uv run python scripts/train_cnn1d.py",
) -> CNNExperimentOutcome:
    """Entraîne le CNN1D, évalue sur validation et journalise le run MLflow."""

    train_ids = list(train_batch_ids or config.data.train_batch_ids)
    val_ids = list(val_batch_ids or config.data.val_batch_ids)
    _validate_splits(train_ids, val_ids, normalization)

    training = config.training
    metadata = model_metadata(MODEL_KEY)
    stored_hash = normalization.get("hash")
    computed_hash = normalization_hash(normalization)
    if stored_hash is not None and stored_hash != computed_hash:
        raise CNNExperimentError("Hash du normalizer incohérent avec son contenu.")
    normalizer_hash = computed_hash

    device = seed_everything(training.seed, device=training.device)

    train_dataset = SeriesSimulationDataset(
        data_dir,
        train_ids,
        normalization,
        seed=training.seed,
        sequence_length=config.model.sequence_length,
        input_channels=config.model.input_channels,
        max_rows_per_batch=max_rows_per_batch,
    )
    val_dataset = SeriesSimulationDataset(
        data_dir,
        val_ids,
        normalization,
        seed=training.seed,
        sequence_length=config.model.sequence_length,
        input_channels=config.model.input_channels,
        max_rows_per_batch=max_rows_per_batch,
    )

    kwargs = config.model.model_kwargs()
    targets = normalization["targets"]
    kwargs.update(
        {
            "hb_means": (float(targets["HLC_mit"]["mean"]), float(targets["HLC_ext"]["mean"])),
            "cdt_means": (
                float(targets["tau_b"]["mean"]),
                float(targets["tau_n"]["mean"]),
                float(targets["tau_inf"]["mean"]),
            ),
        }
    )
    if model_kwargs:
        kwargs.update(model_kwargs)
    model = build_model(MODEL_KEY, device=device, **kwargs)
    optimizer, scheduler = _build_optimizer(model, training)
    criterion = _criterion(training)
    weights = _loss_weights(training)
    statistics = build_target_statistics(normalization, device)

    reports_base = _resolve_reports_base(reports_root)
    checkpoint_base = (
        Path(checkpoint_root) if checkpoint_root is not None else config.checkpoint_root
    )
    if not checkpoint_base.is_absolute():
        checkpoint_base = PROJECT_ROOT / checkpoint_base
    n_parameters = int(sum(parameter.numel() for parameter in model.parameters()))

    env = collect_environment()
    git_commit = str(env["tags"]["git_commit"])
    git_dirty = str(env["tags"]["git_dirty"])
    dataset_hash = str(normalization.get("metadata", {}).get("dataset_fingerprint", "unknown"))

    base_tags: dict[str, Any] = {
        "phase": "phase2",
        "stage": "training",
        "split": "validation",
        "normalization": "train_only",
        "test_used": "false",
        "dataset_id": config.data.dataset_id,
        "dataset_version": config.data.dataset_version,
        "dataset_hash": dataset_hash,
        "normalizer_hash": normalizer_hash,
        "split_name": config.data.split_name,
        "seed": str(training.seed),
        "smoke_test": str(bool(smoke_test)),
    }
    base_tags.update(extra_tags or {})

    effective_experiment_name = experiment_name or config.mlflow_experiment_name
    with start_model_run(
        MODEL_KEY,
        run_name=run_name or config.default_run_name,
        extra_tags=base_tags,
        experiment_name=effective_experiment_name,
    ) as run:
        run_id = run.info.run_id
        run_dir = reports_base / run_id
        checkpoint_dir = checkpoint_base / run_id

        n_train_rows = len(train_dataset)
        n_val_rows = len(val_dataset)
        architecture = model.architecture_config()

        config_payload: dict[str, Any] = {
            "model": {
                "id": metadata["model_id"],
                "name": metadata["name"],
                "family": metadata["family"],
                "key": MODEL_KEY,
                "version": metadata["version"],
                "architecture": architecture,
            },
            "data": {
                "dataset_id": config.data.dataset_id,
                "dataset_version": config.data.dataset_version,
                "split_name": config.data.split_name,
                "train_batch_ids": train_ids,
                "val_batch_ids": val_ids,
                "test_batch_ids": list(config.data.test_batch_ids),
                "test_batches_used": False,
                "n_train_rows": n_train_rows,
                "n_val_rows": n_val_rows,
                "data_dir": str(data_dir),
                "max_rows_per_batch": max_rows_per_batch,
            },
            "training": {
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
                "grad_clip": training.grad_clip,
                "device": str(device),
                "deterministic": training.deterministic,
            },
            "loss": {
                "name": "SmoothL1Loss" if training.loss_name == "smooth_l1" else training.loss_name,
                "beta": training.loss_beta,
                "weights": dict(training.loss_weights),
            },
            "normalization": {
                "method": config.normalization.method,
                "fit_on": config.normalization.fit_on,
                "ddof": config.normalization.ddof,
                "epsilon": config.normalization.epsilon,
                "source": normalization_source,
                "hash": normalizer_hash,
                "dataset_fingerprint": dataset_hash,
                "n_rows_fit": normalization.get("metadata", {}).get("n_rows_fit"),
            },
            "smoke_test": bool(smoke_test),
            "test_batches_used": False,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "command": command,
            "config_source": config.source_path,
        }

        writer = ArtifactWriter(run_dir, mandatory=M2_MANDATORY_ARTIFACTS)
        writer.write_config(config_payload)
        writer.write_text(_model_summary(model, metadata), "model_summary.txt")
        writer.write_json(normalization, "normalization.json")
        writer.write_json(env, "environment.json")
        writer.write_json(git_snapshot(), "lineage.json")
        write_git_diff(writer.path("git_diff.patch"))

        mlflow.log_params(
            {
                "model_id": metadata["model_id"],
                "model_name": metadata["name"],
                "model_family": metadata["family"],
                "model_key": MODEL_KEY,
                "architecture_config": json.dumps(architecture, sort_keys=True),
                "input_channels": config.model.input_channels,
                "sequence_length": config.model.sequence_length,
                "conv_channels": str(list(config.model.conv_channels)),
                "kernels": str(list(config.model.kernels)),
                "paddings": str(list(config.model.paddings)),
                "pool_sizes": str(list(config.model.pool_sizes)),
                "dropout": config.model.dropout,
                "output_dim": config.model.output_dim,
                "hb_dim": config.model.hb_dim,
                "cdt_dim": config.model.cdt_dim,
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
                "grad_clip": training.grad_clip,
                "loss": "SmoothL1Loss",
                "loss_beta": training.loss_beta,
                "loss_weight_hlc": weights.hlc,
                "loss_weight_hb": weights.hb,
                "loss_weight_cdt": weights.cdt,
                "normalization": config.normalization.method,
                "normalization_fit_on": config.normalization.fit_on,
                "normalization_source": normalization_source,
                "normalizer_hash": normalizer_hash,
                "dataset_id": config.data.dataset_id,
                "dataset_version": config.data.dataset_version,
                "dataset_hash": dataset_hash,
                "split_name": config.data.split_name,
                "n_train_batches": len(train_ids),
                "n_val_batches": len(val_ids),
                "n_train_rows": n_train_rows,
                "n_val_rows": n_val_rows,
                "max_rows_per_batch": max_rows_per_batch
                if max_rows_per_batch is not None
                else "all",
                "n_parameters": n_parameters,
                "test_used": "false",
                "smoke_test": str(bool(smoke_test)),
                "git_commit": git_commit,
                "git_dirty": git_dirty,
                "device": str(device),
                "config_source": config.source_path,
            }
        )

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
            git_commit=git_commit,
            batch_size=training.batch_size,
            eval_batch_size=eval_batch_size,
            grad_clip=training.grad_clip,
            patience=training.patience,
            logger=lambda epoch, row: _log_epoch(epoch, row),
            input_key="series",
            feature_normalization=normalization["targets"],
        )
        result = trainer.fit(training.epochs, run_config=config_payload)

        checkpoint_sha256 = sha256_file(result.checkpoint_path)
        extra_metrics = compute_extra_metrics(result.predictions)
        combined_metrics = {**result.metrics, **extra_metrics}

        writer.copy(result.checkpoint_path, "best_model.pt", required=True)
        writer.write_history(result.history)
        writer.write_predictions(result.predictions, result.truths)
        writer.write_metrics(combined_metrics)
        writer.write_json(
            _evaluation_summary(
                result,
                metadata,
                val_ids,
                device,
                config=config,
                normalization=normalization,
                normalization_sha256=normalizer_hash,
                checkpoint_sha256=checkpoint_sha256,
                extra_metrics=extra_metrics,
            ),
            "evaluation_summary.json",
        )
        writer.write_json(collect_environment(tags=env["tags"]), "environment.json")
        curves = plot_training_curves(result.history, run_dir / "training_curves.png")
        writer.written.add(curves.name)

        epoch_seconds = [float(row["epoch_seconds"]) for row in result.history]
        final_train_loss = float(result.history[-1]["train_loss"])
        final_val_loss = float(result.history[-1]["val_loss"])
        mlflow.log_params(
            {
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_path": str(result.checkpoint_path),
            }
        )
        mlflow.set_tag("checkpoint_sha256", checkpoint_sha256)
        mlflow.log_metrics(
            {f"val_{name}": value for name, value in combined_metrics.items() if _finite(value)}
        )
        mlflow.log_metrics(
            {
                "best_val_loss": float(result.best_val_loss),
                "best_epoch": float(result.best_epoch),
                "elapsed_seconds": float(result.elapsed_seconds),
                "n_parameters": float(result.n_parameters),
                "final_train_loss": final_train_loss,
                "final_val_loss": final_val_loss,
                "mean_epoch_seconds": (
                    float(np.mean(epoch_seconds)) if epoch_seconds else float("nan")
                ),
            }
        )

        writer.assert_complete()
        mlflow.set_tag("artifact_status", "complete")

        for name in writer.files():
            if name == "best_model.pt":
                mlflow.log_artifact(str(writer.path(name)), artifact_path="checkpoint")
            else:
                mlflow.log_artifact(str(writer.path(name)), artifact_path="reports")

        log_model_pickle(
            model,
            artifact_path="model",
            input_example=torch.zeros(1, config.model.input_channels, config.model.sequence_length),
        )

    return CNNExperimentOutcome(
        run_id=run_id,
        run_dir=run_dir,
        result=result,
        normalization=normalization,
        normalization_hash=normalizer_hash,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_path=Path(result.checkpoint_path),
        combined_metrics=combined_metrics,
        extra_metrics=extra_metrics,
    )


__all__ = [
    "M2_MANDATORY_ARTIFACTS",
    "MODEL_KEY",
    "CNNExperimentError",
    "CNNExperimentOutcome",
    "compute_extra_metrics",
    "run_cnn_experiment",
    "sha256_file",
]
