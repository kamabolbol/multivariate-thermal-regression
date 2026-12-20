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

import numpy as np
import torch
from torch import nn

from coenergy.config import M2Config, load_project_config
from coenergy.data.normalization import NormalizationError
from coenergy.data.paths import PROJECT_ROOT
from coenergy.data.schema import (
    TARGET_LABELS,
    TARGET_UNITS,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
)
from coenergy.data.series_dataset import SeriesSimulationDataset
from coenergy.data.series_normalization import (
    normalization_hash,
    validate_series_normalization_payload,
)
from coenergy.lineage import git_snapshot, resolve_run_name
from coenergy.models.factory import build_model, model_metadata
from coenergy.tracking import get_env_tags, start_model_run
from coenergy.training.artifact_contract import (
    canonical_git_dirty,
    compute_split_hash,
    get_artifact_contract,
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
from coenergy.training.trainer import Trainer, TrainingResult
from coenergy.utils.environment import collect_environment
from coenergy.utils.serialization import utc_now

MODEL_KEY = "cnn1d"

M2_MANDATORY_ARTIFACTS: tuple[str, ...] = get_artifact_contract(MODEL_KEY).mandatory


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
    lineage: dict[str, Any]
    last_checkpoint_sha256: str | None = None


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
    invalid_train = sorted(set(train) - set(TRAIN_BATCHES))
    if invalid_train:
        raise CNNExperimentError(
            f"Batches hors plage d'entraînement {TRAIN_BATCHES[0]}..{TRAIN_BATCHES[-1]} : "
            f"{invalid_train}."
        )
    invalid_val = sorted(set(validation) - set(VAL_BATCHES))
    if invalid_val:
        raise CNNExperimentError(
            f"Batches hors plage de validation {VAL_BATCHES[0]}..{VAL_BATCHES[-1]} : {invalid_val}."
        )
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
        if values.size == 0 or not np.isfinite(values).all():
            extra[f"pct_positive_{target}"] = float("nan")
        else:
            extra[f"pct_positive_{target}"] = float(100.0 * (values > 0.0).mean())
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
    print(
        f"  epoch {epoch:03d} train={row['train_loss']:.5f} val={row['val_loss']:.5f} "
        f"lr={row['lr']:.2e} grad={row['grad_norm']:.3f} {row['epoch_seconds']:.1f}s "
        f"best={row['best_epoch']} pat={row['patience_counter']}",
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
    last_checkpoint_sha256: str | None,
    extra_metrics: dict[str, float],
    provenance: dict[str, Any],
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
        "evaluation_ok": bool(evaluation.ok),
        "units": dict(TARGET_UNITS),
        "per_target": evaluation.per_target,
        "extra_metrics": extra_metrics,
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "epochs_configured": int(config.training.epochs),
        "epochs_run": int(result.epochs_run),
        "early_stopped": bool(result.stopped_early),
        "stop_reason": result.stop_reason,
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
        "last_checkpoint_sha256": last_checkpoint_sha256,
        "git_commit": provenance["commit"],
        "git_parent_commit": provenance["parent_commit"],
        "git_branch": provenance["branch"],
        "git_dirty": (
            "unknown" if provenance.get("dirty") is None else str(bool(provenance["dirty"]))
        ),
        "git_available": bool(provenance["git_available"]),
        "provenance_source": provenance["provenance_source"],
        "git_history_included": bool(provenance["git_history_included"]),
        "parent_verification": provenance["parent_verification"],
        "source_tree_clean": bool(provenance["source_tree_clean"]),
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

    try:
        validate_series_normalization_payload(
            normalization,
            require_hash=True,
            validate_hash=True,
        )
    except NormalizationError as exc:
        raise CNNExperimentError(f"Normalizer invalide ou incomplet : {exc}") from exc

    train_ids = list(train_batch_ids or config.data.train_batch_ids)
    val_ids = list(val_batch_ids or config.data.val_batch_ids)
    _validate_splits(train_ids, val_ids, normalization)

    metadata_obj = normalization["metadata"]
    if metadata_obj.get("ddof") != config.normalization.ddof:
        raise CNNExperimentError(
            "ddof du normalizer incohérent avec la configuration "
            f"({metadata_obj.get('ddof')} ≠ {config.normalization.ddof})."
        )
    if float(metadata_obj.get("epsilon")) != float(config.normalization.epsilon):
        raise CNNExperimentError(
            "epsilon du normalizer incohérent avec la configuration "
            f"({metadata_obj.get('epsilon')} ≠ {config.normalization.epsilon})."
        )

    training = config.training
    metadata = model_metadata(MODEL_KEY)
    normalizer_hash = normalization_hash(normalization)

    device = seed_everything(
        training.seed,
        device=training.device,
        deterministic=training.deterministic,
    )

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

    lineage_snapshot = git_snapshot()
    env = collect_environment(tags=get_env_tags(lineage_snapshot=lineage_snapshot))
    git_commit = str(lineage_snapshot["commit"])
    git_parent_commit = str(lineage_snapshot["parent_commit"])
    git_branch = str(lineage_snapshot["branch"])
    git_dirty = str(env["tags"]["git_dirty"])
    provenance_source = str(lineage_snapshot["provenance_source"])
    git_available = bool(lineage_snapshot["git_available"])
    git_history_included = bool(lineage_snapshot["git_history_included"])
    parent_verification = str(lineage_snapshot["parent_verification"])
    source_tree_clean = bool(lineage_snapshot["source_tree_clean"])
    dataset_hash = str(normalization.get("metadata", {}).get("dataset_fingerprint", "unknown"))
    resolved_run_name = resolve_run_name(
        run_name or config.default_run_name,
        commit=git_commit,
    )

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
    split_version = config.data.split_name
    split_hash = compute_split_hash(
        split_version=split_version,
        dataset_id=config.data.dataset_id,
        dataset_version=config.data.dataset_version,
        train_batch_ids=train_ids,
        val_batch_ids=val_ids,
    )
    tracker = ResilientModelRun(
        MODEL_KEY,
        run_name=resolved_run_name,
        extra_tags=base_tags,
        experiment_name=effective_experiment_name,
        start_fn=start_model_run,
    )
    with tracker as run:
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
            "run_name": resolved_run_name,
            "git_commit": git_commit,
            "git_parent_commit": git_parent_commit,
            "git_branch": git_branch,
            "git_dirty": git_dirty,
            "provenance_source": provenance_source,
            "git_available": git_available,
            "git_history_included": git_history_included,
            "parent_verification": parent_verification,
            "source_tree_clean": source_tree_clean,
            "command": command,
            "config_source": config.source_path,
            "checkpoint_root": str(checkpoint_base),
            "save_last": bool(config.save_last),
        }

        mandatory_artifacts = list(M2_MANDATORY_ARTIFACTS)
        if config.save_last:
            mandatory_artifacts.append("last_model.pt")
        writer = ArtifactWriter(
            run_dir, mandatory=mandatory_artifacts, contract=MODEL_KEY
        )
        writer.write_config(config_payload)
        writer.write_text(_model_summary(model, metadata), "model_summary.txt")
        writer.write_json(normalization, "normalization.json")
        writer.write_json(env, "environment.json")
        writer.write_json(lineage_snapshot, "lineage.json")
        writer.write_git_diff(lineage_snapshot)

        params_payload: dict[str, Any] = {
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
            "git_parent_commit": git_parent_commit,
            "git_branch": git_branch,
            "git_dirty": git_dirty,
            "provenance_source": provenance_source,
            "git_available": str(git_available),
            "git_history_included": str(git_history_included),
            "parent_verification": parent_verification,
            "source_tree_clean": str(source_tree_clean),
            "run_name": resolved_run_name,
            "device": str(device),
            "config_source": config.source_path,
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
            git_commit=git_commit,
            batch_size=training.batch_size,
            eval_batch_size=eval_batch_size,
            grad_clip=training.grad_clip,
            patience=training.patience,
            logger=lambda epoch, row: _log_epoch(epoch, row),
            input_key="series",
            feature_normalization=normalization["targets"],
            save_last=config.save_last,
            compute_epoch_metrics=True,
        )
        result = trainer.fit(training.epochs, run_config=config_payload)

        checkpoint_sha256 = sha256_file(result.checkpoint_path)
        last_checkpoint_sha256: str | None = None
        if config.save_last:
            if result.last_checkpoint_path is None or not result.last_checkpoint_path.is_file():
                raise CNNExperimentError("Checkpoint last_model.pt manquant malgré save_last=true.")
            writer.copy(result.last_checkpoint_path, "last_model.pt", required=True)
            last_checkpoint_sha256 = sha256_file(result.last_checkpoint_path)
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
                last_checkpoint_sha256=last_checkpoint_sha256,
                extra_metrics=extra_metrics,
                provenance=lineage_snapshot,
            ),
            "evaluation_summary.json",
        )
        writer.write_json(collect_environment(tags=env["tags"]), "environment.json")
        curves = plot_training_curves(result.history, run_dir / "training_curves.png")
        writer.written.add(curves.name)

        epoch_seconds = [float(row["epoch_seconds"]) for row in result.history]
        final_train_loss = float(result.history[-1]["train_loss"])
        final_val_loss = float(result.history[-1]["val_loss"])

        writer.assert_complete()
        manifest = writer.write_manifest(
            run_id=run_id,
            model_key=MODEL_KEY,
            git_commit=git_commit,
            git_dirty=canonical_git_dirty(lineage_snapshot),
            split_version=split_version,
            split_hash=split_hash,
            normalization_hash=normalizer_hash,
            seed=training.seed,
            training_completed=True,
            test_used=False,
        )

        tracker.log_params(params_payload)
        tracker.log_params(
            {
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_path": str(result.checkpoint_path),
                "last_checkpoint_sha256": last_checkpoint_sha256 or "disabled",
                "last_checkpoint_path": (
                    str(result.last_checkpoint_path)
                    if result.last_checkpoint_path is not None
                    else "disabled"
                ),
                "epochs_run": int(result.epochs_run),
                "stop_reason": result.stop_reason,
                "early_stopped": str(bool(result.stopped_early)),
            }
        )
        tracker.set_tag("checkpoint_sha256", checkpoint_sha256)
        tracker.set_tag("stop_reason", result.stop_reason)
        tracker.set_tag("early_stopped", str(bool(result.stopped_early)))
        if last_checkpoint_sha256 is not None:
            tracker.set_tag("last_checkpoint_sha256", last_checkpoint_sha256)
        log_training_epochs(tracker, result.history, include_diagnostics=True)
        tracker.log_metrics(
            {f"val_{name}": value for name, value in combined_metrics.items() if _finite(value)}
        )
        tracker.log_metrics(
            {
                "best_val_loss": float(result.best_val_loss),
                "best_epoch": float(result.best_epoch),
                "epochs_run": float(result.epochs_run),
                "elapsed_seconds": float(result.elapsed_seconds),
                "n_parameters": float(result.n_parameters),
                "final_train_loss": final_train_loss,
                "final_val_loss": final_val_loss,
                "mean_epoch_seconds": (
                    float(np.mean(epoch_seconds)) if epoch_seconds else float("nan")
                ),
            }
        )
        tracker.set_tag("artifact_status", "complete")

        for name in writer.files():
            if name in {"best_model.pt", "last_model.pt"}:
                tracker.log_artifact(str(writer.path(name)), artifact_path="checkpoint")
            else:
                tracker.log_artifact(str(writer.path(name)), artifact_path="reports")

        tracker.log_model_pickle(
            model,
            artifact_path="model",
            input_example=torch.zeros(1, config.model.input_channels, config.model.sequence_length),
        )

    finalize_run_publication(
        run_dir,
        contract=MODEL_KEY,
        manifest=manifest,
        tracker=tracker,
        training_completed=True,
        artifacts_written=True,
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
        lineage=lineage_snapshot,
        last_checkpoint_sha256=last_checkpoint_sha256,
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
