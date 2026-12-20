"""Moteur générique d'entraînement séries sur split interne 1–28 (M3/M4).

Le moteur consomme un :class:`coenergy.config.SeriesConfig` et un manifeste de
split interne validé (``configs/splits/internal_v001.json``). Il n'accepte
jamais les batches 29–34 ni 35–40 pour l'entraînement, la validation ou la
sélection. ``run_cnn_experiment`` reste disponible inchangé pour M2.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from coenergy.config import SeriesConfig, load_project_config
from coenergy.data.internal_splits import (
    InternalSplitError,
    normalization_binding_hash,
    selection_from_manifest_with_data,
    validate_internal_split,
)
from coenergy.data.paths import PROJECT_ROOT
from coenergy.data.schema import TARGET_LABELS, TARGET_UNITS, TEST_BATCHES
from coenergy.data.series_dataset import SeriesSimulationDataset
from coenergy.data.series_normalization import (
    NormalizationError,
    fit_series_normalization,
    normalization_hash,
    validate_series_normalization_payload,
)
from coenergy.evaluation.diagnostics import summarize_target_diagnostics
from coenergy.explainability.adapters import prepare_model_input
from coenergy.lineage import git_snapshot, resolve_run_name
from coenergy.models.factory import build_model, model_metadata
from coenergy.tracking import get_env_tags, start_model_run
from coenergy.training.artifact_contract import (
    canonical_git_dirty,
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

LOGGER = logging.getLogger(__name__)

SERIES_MANDATORY_ARTIFACTS: tuple[str, ...] = (
    "config.yaml",
    "metrics.json",
    "normalization.json",
    "split_manifest.json",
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


class SeriesExperimentError(RuntimeError):
    """Configuration ou exécution d'expérience séries invalide."""


@dataclass
class SeriesExperimentOutcome:
    run_id: str
    run_dir: Path
    result: TrainingResult
    normalization: dict[str, Any]
    normalization_hash: str
    split_manifest_hash: str
    checkpoint_sha256: str
    checkpoint_path: Path
    combined_metrics: dict[str, float]
    extra_metrics: dict[str, float]
    lineage: dict[str, Any]
    last_checkpoint_sha256: str | None = None
    execution_environment: str = "local"
    resumed_from: str | None = None


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_manifest_splits(
    manifest: Mapping[str, Any], normalization: Mapping[str, Any]
) -> None:
    try:
        validate_internal_split(manifest)
    except InternalSplitError as exc:
        raise SeriesExperimentError(f"Manifeste de split interne invalide : {exc}") from exc
    if manifest.get("test_batches_accessed") is not False:
        raise SeriesExperimentError("Le manifeste doit déclarer test_batches_accessed=false.")
    source = {int(value) for value in manifest.get("source_batches", [])}
    if source & set(range(34, 41)) or source - set(range(1, 29)):
        raise SeriesExperimentError("Le split interne doit être strictement inclus dans 1–28.")
    metadata = normalization.get("metadata", {})
    if metadata.get("fit_on") != "train_only":
        raise SeriesExperimentError("Le normalizer doit déclarer fit_on='train_only'.")
    split_hash = metadata.get("split_manifest_hash")
    expected_binding_hash = normalization_binding_hash(manifest)
    if split_hash is not None and split_hash != expected_binding_hash:
        raise SeriesExperimentError(
            "Le normalizer n'a pas été ajusté avec le manifeste de split fourni."
        )


def _normalization_for_split(
    config: SeriesConfig,
    *,
    data_dir: str | Path,
    manifest: Mapping[str, Any],
    train_batch_ids: Sequence[int],
    train_selection: Mapping[int, Sequence[int]] | None,
    normalization: dict[str, Any] | None,
    normalization_source: str,
    max_rows_per_batch: int | None,
) -> tuple[dict[str, Any], str]:
    if normalization is not None:
        try:
            validate_series_normalization_payload(
                normalization, require_hash=True, validate_hash=True
            )
        except NormalizationError as exc:
            raise SeriesExperimentError(f"Normalizer invalide ou incomplet : {exc}") from exc
        metadata = normalization.get("metadata", {})
        if list(metadata.get("batch_ids", [])) != sorted(int(value) for value in train_batch_ids):
            raise SeriesExperimentError(
                "metadata.batch_ids du normalizer incohérent avec le split interne train."
            )
        binding_hash = normalization_binding_hash(manifest)
        if metadata.get("split_manifest_hash") not in {None, binding_hash}:
            raise SeriesExperimentError("split_manifest_hash du normalizer incohérent.")
        return normalization, normalization_source
    try:
        fitted = fit_series_normalization(
            data_dir,
            train_batch_ids,
            ddof=config.normalization.ddof,
            epsilon=config.normalization.epsilon,
            max_rows_per_batch=max_rows_per_batch,
            row_selection=train_selection,
            split_manifest_hash=normalization_binding_hash(manifest),
        )
    except NormalizationError as exc:
        raise SeriesExperimentError(
            f"Échec de l'ajustement du normalizer train-only : {exc}"
        ) from exc
    return fitted, "fitted_train_only"


def _build_optimizer(model: nn.Module, training: Any) -> tuple[torch.optim.Optimizer, Any]:
    if training.optimizer != "AdamW":
        raise SeriesExperimentError(f"Optimiseur non pris en charge : {training.optimizer}.")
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
    raise SeriesExperimentError(f"Scheduler non pris en charge : {training.scheduler}.")


def _loss_weights(training: Any) -> LossWeights:
    weights = training.loss_weights
    missing = {"HLC", "Hb", "CDT"} - set(weights)
    if missing:
        raise SeriesExperimentError(f"Poids de perte manquants : {sorted(missing)}.")
    return LossWeights(hlc=weights["HLC"], hb=weights["Hb"], cdt=weights["CDT"])


def _criterion(training: Any) -> nn.Module:
    if training.loss_name not in {"smooth_l1", "SmoothL1Loss"}:
        raise SeriesExperimentError(f"Perte non prise en charge : {training.loss_name}.")
    return nn.SmoothL1Loss(beta=training.loss_beta)


def compute_extra_metrics(predictions: dict[str, np.ndarray]) -> dict[str, float]:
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


def _model_summary(model: nn.Module, metadata: Mapping[str, Any]) -> str:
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


def _log_epoch(epoch: int, row: dict[str, float]) -> None:
    print(
        f"  epoch {epoch:03d} train={row['train_loss']:.5f} val={row['val_loss']:.5f} "
        f"lr={row['lr']:.2e} grad={row['grad_norm']:.3f} {row['epoch_seconds']:.1f}s "
        f"best={row['best_epoch']} pat={row['patience_counter']}",
        flush=True,
    )


def _resolve_base(value: str | Path | None, default: Path) -> Path:
    if value is None:
        return default
    candidate = Path(value)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _reports_base(reports_root: str | Path | None) -> Path:
    if reports_root is not None:
        return _resolve_base(reports_root, PROJECT_ROOT / "reports")
    project = load_project_config()
    return _resolve_base(project.experiment.paths["reports"], PROJECT_ROOT / "reports")


def _execution_resources(
    environment: str,
    device: torch.device,
    device_requested: str,
    resource_policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from coenergy.execution import detect_resources

    cuda_available = torch.cuda.is_available()
    detected = detect_resources()
    payload: dict[str, Any] = {
        "environment": environment,
        "device_requested": device_requested,
        "device_resolved": str(device),
        "cuda_available": bool(cuda_available),
        "cpu_count": detected.get("cpu_count"),
        "gpu_name": detected.get("gpu_name"),
        "gpu_vram_bytes": detected.get("gpu_vram_bytes"),
        "ram_total_bytes": detected.get("ram_total_bytes"),
        "ram_available_bytes": detected.get("ram_available_bytes"),
        "python_version": detected.get("python_version"),
        "torch_version": str(torch.__version__),
        "cuda_version": getattr(torch.version, "cuda", None),
        "resource_policy": dict(resource_policy or {}),
        "resources": detected,
    }
    if cuda_available and payload["gpu_name"] is None:
        try:
            payload["gpu_name"] = str(torch.cuda.get_device_name(0))
            payload["gpu_vram_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
        except Exception as exc:  # noqa: BLE001 - diagnostic GPU best effort
            LOGGER.debug("Nom/mémoire GPU indisponible : %s", exc)
    return payload


def _evaluation_summary(
    result: TrainingResult,
    metadata: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    config: SeriesConfig,
    normalization_hash_value: str,
    checkpoint_sha256: str,
    last_checkpoint_sha256: str | None,
    extra_metrics: dict[str, float],
    provenance: Mapping[str, Any],
    device: torch.device,
    execution: Mapping[str, Any],
    split_batches_info: Mapping[str, Any],
) -> dict[str, Any]:
    evaluation = result.evaluation
    epoch_seconds = [float(row["epoch_seconds"]) for row in result.history]
    return {
        "generated_at": utc_now(),
        "model": metadata["name"],
        "model_id": metadata["model_id"],
        "model_key": config.model.key,
        "dataset_id": config.data.dataset_id,
        "dataset_version": config.data.dataset_version,
        "split_name": config.data.split_name,
        "split": "internal_validation_1_28",
        "split_manifest_hash": manifest["hash"],
        "split_version": manifest["split_version"],
        "split_strategy": manifest["strategy"],
        "split_info": dict(split_batches_info),
        "historical_29_34_used_for_selection": False,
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
        "execution_environment": config.execution_environment,
        "execution": dict(execution),
        "test_used": False,
        "residual_mean": {target: evaluation.residuals[target]["mean"] for target in TARGET_LABELS},
        "residual_std": {target: evaluation.residuals[target]["std"] for target in TARGET_LABELS},
        "hlc_consistency": evaluation.hlc_consistency,
        "residual_diagnostics": summarize_target_diagnostics(result.predictions, result.truths),
        "has_batch_id": result.batch_ids is not None,
        "normalization_hash": normalization_hash_value,
        "normalization_fit_on": "train_only",
        "checkpoint_sha256": checkpoint_sha256,
        "last_checkpoint_sha256": last_checkpoint_sha256,
        "git_commit": provenance["commit"],
        "git_parent_commit": provenance["parent_commit"],
        "git_branch": provenance["branch"],
        "git_dirty": "unknown"
        if provenance.get("dirty") is None
        else str(bool(provenance["dirty"])),
        "git_available": bool(provenance["git_available"]),
        "provenance_source": provenance["provenance_source"],
        "git_history_included": bool(provenance["git_history_included"]),
        "parent_verification": provenance["parent_verification"],
        "source_tree_clean": bool(provenance["source_tree_clean"]),
    }


def run_series_experiment(
    model_key: str,
    config: SeriesConfig,
    split_manifest: Mapping[str, Any],
    *,
    data_dir: str | Path,
    normalization: dict[str, Any] | None = None,
    normalization_source: str = "fit_train_only",
    checkpoint_root: str | Path | None = None,
    reports_root: str | Path | None = None,
    eval_batch_size: int = 2048,
    max_rows_per_batch: int | None = None,
    run_name: str | None = None,
    experiment_name: str | None = None,
    smoke_test: bool = False,
    extra_tags: dict[str, Any] | None = None,
    command: str = "uv run python scripts/train_series.py",
    extra_params: Mapping[str, Any] | None = None,
    resume_checkpoint: str | Path | None = None,
) -> SeriesExperimentOutcome:
    """Entraîne un modèle séries (GRU/CNN-GRU) sur validation interne 1–28."""

    if str(model_key) != str(config.model.key):
        raise SeriesExperimentError(
            f"model_key={model_key!r} incohérent avec config.model.key={config.model.key!r}."
        )
    manifest = dict(split_manifest)
    _validate_manifest_splits(manifest, normalization or {"metadata": {"fit_on": "train_only"}})
    if set(config.data.test_batch_ids) != set(TEST_BATCHES):
        raise SeriesExperimentError("test_batch_ids doit rester 35–40 et n'est jamais utilisé.")
    if "test_batch_ids" in manifest and sorted(
        int(v) for v in manifest["test_batch_ids"]
    ) != sorted(TEST_BATCHES):
        raise SeriesExperimentError("Manifeste avec test_batch_ids inattendu.")

    train_batch_ids, val_batch_ids = (
        list(manifest["train_batch_ids"]),
        list(manifest.get("val_batch_ids") or []),
    )
    if manifest["strategy"] == "batch_holdout":
        train_selection = None
        val_selection = None
        if not val_batch_ids:
            raise SeriesExperimentError("Manifeste batch_holdout sans val_batch_ids.")
    else:
        train_batch_ids = list(manifest["source_batches"])
        val_batch_ids = list(manifest["source_batches"])
        try:
            train_selection, val_selection = selection_from_manifest_with_data(manifest, data_dir)
        except InternalSplitError as exc:
            raise SeriesExperimentError(f"Sélection interne non reconstructible : {exc}") from exc

    normalization_payload, normalization_source_effective = _normalization_for_split(
        config,
        data_dir=data_dir,
        manifest=manifest,
        train_batch_ids=train_batch_ids,
        train_selection=train_selection,
        normalization=normalization,
        normalization_source=normalization_source,
        max_rows_per_batch=max_rows_per_batch,
    )
    _validate_manifest_splits(manifest, normalization_payload)
    metadata_obj = normalization_payload["metadata"]
    if metadata_obj.get("ddof") != config.normalization.ddof:
        raise SeriesExperimentError("ddof du normalizer incohérent avec la configuration.")
    if float(metadata_obj.get("epsilon")) != float(config.normalization.epsilon):
        raise SeriesExperimentError("epsilon du normalizer incohérent avec la configuration.")
    if (
        manifest.get("dataset_fingerprint")
        and metadata_obj.get("dataset_fingerprint")
        and manifest["dataset_fingerprint"] != metadata_obj["dataset_fingerprint"]
    ):
        raise SeriesExperimentError(
            "dataset_fingerprint du normalizer incohérent avec le manifeste de split."
        )

    training = config.training
    metadata = model_metadata(model_key)
    normalizer_hash = normalization_hash(normalization_payload)
    if manifest.get("normalization_hash") and manifest["normalization_hash"] != normalizer_hash:
        raise SeriesExperimentError(
            "normalization_hash du manifeste incohérent avec le normalizer effectif."
        )

    device = seed_everything(
        training.seed,
        device=training.device,
        deterministic=training.deterministic,
    )
    execution = _execution_resources(
        config.execution_environment,
        device,
        training.device,
        getattr(config, "resource_policy", {}) or {},
    )
    resumed_from: str | None = None
    if resume_checkpoint is not None:
        resume_path = Path(resume_checkpoint)
        if not resume_path.is_file():
            raise SeriesExperimentError(f"Checkpoint de reprise introuvable : {resume_path}")
        resumed_from = str(resume_path)

    train_dataset = SeriesSimulationDataset(
        data_dir,
        train_batch_ids,
        normalization_payload,
        seed=training.seed,
        max_rows_per_batch=max_rows_per_batch,
        row_selection=train_selection,
    )
    val_dataset = SeriesSimulationDataset(
        data_dir,
        val_batch_ids,
        normalization_payload,
        seed=training.seed,
        max_rows_per_batch=max_rows_per_batch,
        row_selection=val_selection,
    )

    kwargs = config.model.model_kwargs()
    targets = normalization_payload["targets"]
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
    try:
        model = build_model(model_key, device=device, **kwargs)
    except Exception as exc:
        raise SeriesExperimentError(
            f"Construction du modèle {model_key} impossible : {exc}"
        ) from exc
    optimizer, scheduler = _build_optimizer(model, training)
    criterion = _criterion(training)
    weights = _loss_weights(training)
    statistics = build_target_statistics(normalization_payload, device)
    reports_base = _reports_base(reports_root)
    checkpoint_base = _resolve_base(checkpoint_root, config.checkpoint_root)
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
    dataset_hash = str(normalization_payload["metadata"]["dataset_fingerprint"])
    resolved_run_name = resolve_run_name(run_name or config.default_run_name, commit=git_commit)
    layout = config.model.input_layout

    phase_by_model = {"gru": "phase3", "cnn_gru": "phase4", "lstm": "phase5"}
    base_tags: dict[str, Any] = {
        "phase": phase_by_model.get(model_key, "phase_series"),
        "stage": "training",
        "split": "internal_validation_1_28",
        "normalization": "train_only",
        "test_used": "false",
        "execution_profile": str(
            (getattr(config, "resource_policy", {}) or {}).get("profile_source", "inline")
        ),
        "resumed_from": "none" if resumed_from is None else "checkpoint",
        "dataset_id": config.data.dataset_id,
        "dataset_version": config.data.dataset_version,
        "dataset_hash": dataset_hash,
        "normalizer_hash": normalizer_hash,
        "split_name": config.data.split_name,
        "split_manifest_hash": str(manifest["hash"]),
        "seed": str(training.seed),
        "smoke_test": str(bool(smoke_test)),
        "execution_environment": config.execution_environment,
        "input_layout": layout,
    }
    base_tags.update(extra_tags or {})
    effective_experiment_name = experiment_name or config.mlflow_experiment_name
    split_version = str(manifest.get("split_version") or config.data.split_name)
    split_hash = str(manifest["hash"])
    tracker = ResilientModelRun(
        model_key,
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
                "key": model_key,
                "version": metadata["version"],
                "input_layout": layout,
                "architecture": architecture,
                "requested_kwargs": config.model.model_kwargs(),
            },
            "data": {
                "dataset_id": config.data.dataset_id,
                "dataset_version": config.data.dataset_version,
                "split_name": config.data.split_name,
                "split_manifest_hash": str(manifest["hash"]),
                "split_version": manifest["split_version"],
                "split_strategy": manifest["strategy"],
                "train_batch_ids": train_batch_ids,
                "val_batch_ids": val_batch_ids,
                "test_batch_ids": list(config.data.test_batch_ids),
                "test_batches_used": False,
                "historical_29_34_used_for_selection": False,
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
                "source": normalization_source_effective,
                "hash": normalizer_hash,
                "dataset_fingerprint": dataset_hash,
                "n_rows_fit": metadata_obj.get("n_rows_fit"),
            },
            "smoke_test": bool(smoke_test),
            "test_batches_used": False,
            "execution": execution,
            "execution_environment": config.execution_environment,
            "resumed_from": resumed_from,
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

        mandatory_artifacts = list(SERIES_MANDATORY_ARTIFACTS)
        if config.save_last:
            mandatory_artifacts.append("last_model.pt")
        writer = ArtifactWriter(
            run_dir, mandatory=mandatory_artifacts, contract=model_key
        )
        writer.write_config(config_payload)
        writer.write_text(_model_summary(model, metadata), "model_summary.txt")
        writer.write_json(normalization_payload, "normalization.json")
        writer.write_json(manifest, "split_manifest.json")
        writer.write_json(env, "environment.json")
        writer.write_json(lineage_snapshot, "lineage.json")
        writer.write_git_diff(lineage_snapshot)

        params: dict[str, Any] = {
            "model_id": metadata["model_id"],
            "model_name": metadata["name"],
            "model_family": metadata["family"],
            "model_key": model_key,
            "input_layout": layout,
            "architecture_config": json.dumps(architecture, sort_keys=True),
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
            "normalization_source": normalization_source_effective,
            "normalizer_hash": normalizer_hash,
            "dataset_id": config.data.dataset_id,
            "dataset_version": config.data.dataset_version,
            "dataset_hash": dataset_hash,
            "split_name": config.data.split_name,
            "split_manifest_hash": str(manifest["hash"]),
            "split_version": manifest["split_version"],
            "split_strategy": manifest["strategy"],
            "n_train_batches": len(train_batch_ids),
            "n_val_batches": len(val_batch_ids),
            "n_train_rows": n_train_rows,
            "n_val_rows": n_val_rows,
            "max_rows_per_batch": (max_rows_per_batch if max_rows_per_batch is not None else "all"),
            "n_parameters": n_parameters,
            "test_used": "false",
            "smoke_test": str(bool(smoke_test)),
            "execution_environment": config.execution_environment,
            "execution_profile": str(
                (getattr(config, "resource_policy", {}) or {}).get("profile_source", "inline")
            ),
            "resumed_from": "none" if resumed_from is None else "checkpoint",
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
        if extra_params:
            params.update(dict(extra_params))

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
            normalization=normalization_payload,
            seed=training.seed,
            git_commit=git_commit,
            batch_size=training.batch_size,
            eval_batch_size=eval_batch_size,
            grad_clip=training.grad_clip,
            patience=training.patience,
            logger=lambda epoch, row: _log_epoch(epoch, row),
            input_key="series",
            input_transform=(lambda tensor: prepare_model_input(tensor, layout))
            if layout == "NTC"
            else None,
            feature_normalization=normalization_payload["targets"],
            save_last=config.save_last,
            compute_epoch_metrics=True,
            resume_checkpoint=resumed_from,
        )
        result = trainer.fit(training.epochs, run_config=config_payload)

        checkpoint_sha256 = sha256_file(result.checkpoint_path)
        last_checkpoint_sha256: str | None = None
        if config.save_last:
            if result.last_checkpoint_path is None or not result.last_checkpoint_path.is_file():
                raise SeriesExperimentError(
                    "Checkpoint last_model.pt manquant malgré save_last=true."
                )
            writer.copy(result.last_checkpoint_path, "last_model.pt", required=True)
            last_checkpoint_sha256 = sha256_file(result.last_checkpoint_path)
        extra_metrics = compute_extra_metrics(result.predictions)
        combined_metrics = {**result.metrics, **extra_metrics}
        writer.copy(result.checkpoint_path, "best_model.pt", required=True)
        writer.write_history(result.history)
        writer.write_predictions(
            result.predictions,
            result.truths,
            batch_id=result.batch_ids,
            precision=12,
        )
        writer.write_metrics(combined_metrics)
        writer.write_json(
            _evaluation_summary(
                result,
                metadata,
                manifest,
                config=config,
                normalization_hash_value=normalizer_hash,
                checkpoint_sha256=checkpoint_sha256,
                last_checkpoint_sha256=last_checkpoint_sha256,
                extra_metrics=extra_metrics,
                provenance=lineage_snapshot,
                device=device,
                execution=execution,
                split_batches_info={
                    "train_batch_ids": train_batch_ids,
                    "val_batch_ids": val_batch_ids,
                    "n_train_rows": n_train_rows,
                    "n_val_rows": n_val_rows,
                    "row_key_definition": manifest["row_key_definition"],
                },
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
        artifact_manifest = writer.write_manifest(
            run_id=run_id,
            model_key=model_key,
            git_commit=git_commit,
            git_dirty=canonical_git_dirty(lineage_snapshot),
            split_version=split_version,
            split_hash=split_hash,
            normalization_hash=normalizer_hash,
            seed=training.seed,
            training_completed=True,
            test_used=False,
        )

        tracker.log_params(params)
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
            input_example=(torch.zeros(1, 240, 2) if layout == "NTC" else torch.zeros(1, 2, 240)),
        )

    finalize_run_publication(
        run_dir,
        contract=model_key,
        manifest=artifact_manifest,
        tracker=tracker,
        training_completed=True,
        artifacts_written=True,
    )

    return SeriesExperimentOutcome(
        run_id=run_id,
        run_dir=run_dir,
        result=result,
        normalization=normalization_payload,
        normalization_hash=normalizer_hash,
        split_manifest_hash=str(manifest["hash"]),
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_path=Path(result.checkpoint_path),
        combined_metrics=combined_metrics,
        extra_metrics=extra_metrics,
        lineage=lineage_snapshot,
        last_checkpoint_sha256=last_checkpoint_sha256,
        execution_environment=config.execution_environment,
        resumed_from=resumed_from,
    )


__all__ = [
    "SERIES_MANDATORY_ARTIFACTS",
    "SeriesExperimentError",
    "SeriesExperimentOutcome",
    "compute_extra_metrics",
    "run_series_experiment",
    "sha256_file",
]
