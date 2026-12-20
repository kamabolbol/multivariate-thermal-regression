#!/usr/bin/env python
"""M1 — MLP sur features_30_v002, split interne 1–28 (dry-run par défaut).

Les 30 features sont extraites des séries brutes ``(T_int, U)``, puis
standardisées avec des statistiques ajustées uniquement sur les lignes
d'entraînement du split interne. Les cibles sont normalisées train-only via le
normalizer séries partagé. Aucun batch 29–34 ni 35–40 n'est utilisé.

``--dry-run`` : valide configuration et manifeste, affiche le plan.
``--execute`` : précharge les features des batches 1–28 (sélection train/val
du manifeste), entraîne M1 via :class:`coenergy.training.trainer.Trainer` et
publie les artefacts versionnés + run MLflow SQLite.
"""

from __future__ import annotations

import argparse
import json
import math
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
from coenergy.data.series_normalization import (
    NormalizationError,
    fit_series_normalization,
    normalization_hash,
)
from coenergy.execution import (
    ExecutionError,
    ExecutionResourceError,
    check_profile_resources,
    load_execution_profile,
)
from coenergy.features.extraction import extract_features
from coenergy.features.schema import FEATURE_NAMES, FEATURE_VERSION, feature_schema_dict
from coenergy.lineage import git_snapshot
from coenergy.models.factory import build_model, model_metadata
from coenergy.tracking import get_env_tags, start_model_run
from coenergy.training.artifact_contract import canonical_git_dirty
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
from coenergy.training.series_experiment import compute_extra_metrics, sha256_file
from coenergy.training.trainer import Trainer
from coenergy.utils.environment import collect_environment
from coenergy.utils.serialization import utc_now

MODEL_KEY = "mlp"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/models/m1_mlp_internal_v001.yaml"
DEFAULT_SPLIT = PROJECT_ROOT / "configs/splits/internal_v001.json"
REQUIRED_ARTIFACTS = [
    "config.yaml",
    "metrics.json",
    "normalization.json",
    "split_manifest.json",
    "data_manifest.json",
    "feature_schema.json",
    "model_summary.txt",
    "environment.json",
    "lineage.json",
    "training_history.csv",
    "training_curves.png",
    "validation_predictions.csv",
    "validation_residuals.csv",
    "best_model.pt",
    "last_model.pt",
    "evaluation_summary.json",
]
FEATURE_CHUNK = 4096


class MLPCLIError(RuntimeError):
    """Argument ou exécution M1 interne invalide."""


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_manifest(path: str | Path) -> tuple[Path, dict[str, Any]]:
    source = _resolve_project_path(path)
    if not source.is_file():
        raise MLPCLIError(f"Manifeste de split introuvable : {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise MLPCLIError("Le manifeste de split doit être un objet JSON.")
    try:
        validate_internal_split(payload)
    except InternalSplitError as exc:
        raise MLPCLIError(f"Manifeste de split interne invalide : {exc}") from exc
    if payload.get("test_batches_accessed") is not False:
        raise MLPCLIError("Le manifeste doit déclarer test_batches_accessed=false.")
    if {int(v) for v in payload.get("source_batches", [])} - set(range(1, 29)):
        raise MLPCLIError("Le split interne doit rester strictement dans 1–28.")
    return source, payload


def build_plan(config: SeriesConfig, manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if sorted(int(v) for v in config.data.test_batch_ids) != sorted(TEST_BATCHES):
        raise MLPCLIError("test_batch_ids doit rester strictement 35–40.")
    if config.model.key != MODEL_KEY:
        raise MLPCLIError(f"model.key doit valoir {MODEL_KEY!r}.")
    kwargs = config.model.model_kwargs()
    if int(kwargs.get("input_dim", 0)) != len(FEATURE_NAMES):
        raise MLPCLIError(f"model.input_dim doit valoir {len(FEATURE_NAMES)}.")
    train_ids, val_ids = split_batches(manifest)
    metadata = model_metadata(MODEL_KEY)
    return {
        "schema_version": "coenergy_kaggle_m1_plan_v1",
        "dry_run": True,
        "test_used": False,
        "test_batches_used": False,
        "historical_29_34_used_for_selection": False,
        "model": {
            "key": config.model.key,
            "model_id": metadata["model_id"],
            "name": metadata["name"],
            "family": metadata["family"],
            "feature_version": FEATURE_VERSION,
            "feature_count": len(FEATURE_NAMES),
            "requested_kwargs": kwargs,
        },
        "config_path": config.source_path,
        "config_sha256": sha256_file(Path(config.source_path)),
        "split_manifest_path": str(manifest_path),
        "split_manifest_hash": str(manifest["hash"]),
        "split_sha256": sha256_file(manifest_path),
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
            "scope": "features_and_targets_train_only",
        },
        "parameters_modified_by_environment": False,
    }


def _extract_flat_features(raw_series: torch.Tensor) -> np.ndarray:
    """Calcule ``features_30_v002`` pour un lot ``(n, 2, 240)``."""

    n_rows = int(raw_series.shape[0])
    temperature = raw_series[:, 0, :].contiguous()
    power = raw_series[:, 1, :].contiguous()
    parts: dict[str, list[np.ndarray]] = {name: [] for name in FEATURE_NAMES}
    for start in range(0, n_rows, FEATURE_CHUNK):
        stop = min(start + FEATURE_CHUNK, n_rows)
        extracted = extract_features(temperature[start:stop], power[start:stop])
        for name in FEATURE_NAMES:
            parts[name].append(extracted[name].detach().cpu().numpy().astype(np.float32))
    columns = [np.concatenate(parts[name]) for name in FEATURE_NAMES]
    matrix = np.stack(columns, axis=1).astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise MLPCLIError("Features extraites non finies.")
    return matrix


def _load_partition_arrays(
    data_dir: Path,
    batch_id: int,
    *,
    row_selection: dict[int, list[int]] | None,
    normalization: dict[str, Any],
    raw_features: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Charge un batch (sélection interne) et retourne features/cibles."""

    batch_path = resolve_batch_path(data_dir, batch_id)
    batch = load_batch(batch_id, batch_path.parent, allow_test=False)
    temperature = batch.indoor_temperature.detach().cpu().to(torch.float32)
    power = batch.indoor_U.detach().cpu().to(torch.float32)
    hb = batch.Hb.detach().cpu().to(torch.float32)
    cdt = batch.CDT.detach().cpu().to(torch.float32)
    hlc = batch.HLC.detach().cpu().to(torch.float32)
    if hlc.ndim == 2 and hlc.shape[1] == 1:
        hlc = hlc[:, 0]
    rows = (
        sorted(int(v) for v in row_selection.get(batch_id, []))
        if row_selection is not None
        else list(range(int(temperature.shape[0])))
    )
    if not rows:
        raise MLPCLIError(f"Sélection vide pour le batch {batch_id}.")
    if rows[0] < 0 or rows[-1] >= int(temperature.shape[0]):
        raise MLPCLIError(f"Sélection hors bornes pour le batch {batch_id}.")
    index = torch.as_tensor(rows, dtype=torch.int64)
    series = torch.stack(
        [temperature.index_select(0, index), power.index_select(0, index)], dim=1
    ).contiguous()
    if raw_features is None:
        features = _extract_flat_features(series)
    else:
        features = raw_features.detach().cpu().numpy().astype(np.float32, copy=False)
    targets_physical = {
        "HLC": hlc.index_select(0, index).numpy().astype(np.float32),
        "HLC_mit": hb.index_select(0, index)[:, 0].numpy().astype(np.float32),
        "HLC_ext": hb.index_select(0, index)[:, 1].numpy().astype(np.float32),
        "tau_b": cdt.index_select(0, index)[:, 0].numpy().astype(np.float32),
        "tau_n": cdt.index_select(0, index)[:, 1].numpy().astype(np.float32),
        "tau_inf": cdt.index_select(0, index)[:, 2].numpy().astype(np.float32),
    }
    return {
        "batch_id": batch_id,
        "rows": np.asarray(rows, dtype=np.int64),
        "features_raw": features,
        "targets_physical": targets_physical,
    }


def _feature_statistics(raw_parts: list[np.ndarray], *, ddof: int, epsilon: float) -> dict[str, Any]:
    stacked = np.concatenate(raw_parts, axis=0).astype(np.float64, copy=False)
    n_rows = int(stacked.shape[0])
    mean = stacked.mean(axis=0)
    variance = stacked.var(axis=0, ddof=ddof)
    std = np.maximum(np.sqrt(np.maximum(variance, 0.0)), float(epsilon))
    return {
        "feature_version": FEATURE_VERSION,
        "names": list(FEATURE_NAMES),
        "fit_on": "train_only",
        "n_rows_fit": n_rows,
        "ddof": int(ddof),
        "epsilon": float(epsilon),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
    }


def _materialize_split(
    data_dir: Path,
    partitions: list[dict[str, Any]],
    feature_stats: dict[str, Any],
    normalization: dict[str, Any],
) -> dict[str, Any]:
    features_raw = np.concatenate([p["features_raw"] for p in partitions], axis=0)
    feature_mean = np.asarray(feature_stats["mean"], dtype=np.float32)
    feature_std = np.asarray(feature_stats["std"], dtype=np.float32)
    features = ((features_raw - feature_mean) / feature_std).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise MLPCLIError("Features normalisées non finies.")
    targets_norm: dict[str, np.ndarray] = {}
    targets_physical: dict[str, np.ndarray] = {}
    for name in TARGET_LABELS:
        physical = np.concatenate([p["targets_physical"][name] for p in partitions], axis=0)
        mean = float(normalization["targets"][name]["mean"])
        std = float(normalization["targets"][name]["std"])
        targets_norm[name] = ((physical - mean) / std).astype(np.float32, copy=False)
        targets_physical[name] = physical.astype(np.float32, copy=False)
    batch_ids = np.concatenate(
        [np.full(p["rows"].size, int(p["batch_id"]), dtype=np.int64) for p in partitions]
    )
    rows = np.concatenate([p["rows"] for p in partitions])
    return {
        "features": torch.from_numpy(features),
        "targets": {k: torch.from_numpy(v) for k, v in targets_norm.items()},
        "targets_physical": {k: torch.from_numpy(v) for k, v in targets_physical.items()},
        "batch_id": batch_ids,
        "rows": rows,
    }


class TabularBatchDataset:
    """Dataset tabulaire en mémoire, même contrat ``iter_batches`` que les séries."""

    def __init__(self, materialized: dict[str, Any], *, seed: int) -> None:
        self.features: torch.Tensor = materialized["features"]
        self.targets: dict[str, torch.Tensor] = materialized["targets"]
        self.targets_physical: dict[str, torch.Tensor] = materialized["targets_physical"]
        self.batch_id: np.ndarray = materialized["batch_id"]
        self.rows: np.ndarray = materialized["rows"]
        self.seed = int(seed)
        self._length = int(self.features.shape[0])
        if self._length == 0:
            raise MLPCLIError("Dataset tabulaire vide.")
        self._shuffle_generator = torch.Generator().manual_seed(self.seed)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        return {
            "features": self.features[index],
            "targets": {name: self.targets[name][index] for name in TARGET_LABELS},
            "targets_physical": {
                name: self.targets_physical[name][index] for name in TARGET_LABELS
            },
            "batch_id": int(self.batch_id[index]),
            "row": int(self.rows[index]),
        }

    def iter_batches(
        self,
        batch_size: int = 256,
        *,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size doit être > 0.")
        rng = generator if generator is not None else self._shuffle_generator
        indices = (
            torch.randperm(self._length, generator=rng)
            if shuffle
            else torch.arange(self._length, dtype=torch.int64)
        )
        for start in range(0, self._length, batch_size):
            selected = indices[start : start + batch_size]
            yield {
                "features": self.features.index_select(0, selected),
                "targets": {
                    name: self.targets[name].index_select(0, selected) for name in TARGET_LABELS
                },
                "targets_physical": {
                    name: self.targets_physical[name].index_select(0, selected)
                    for name in TARGET_LABELS
                },
                "batch_id": self.batch_id[selected.numpy()],
                "row": self.rows[selected.numpy()],
            }


def _build_optimizer(model: torch.nn.Module, training: Any):
    if training.optimizer != "AdamW":
        raise MLPCLIError(f"Optimiseur non pris en charge : {training.optimizer}.")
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
    raise MLPCLIError(f"Scheduler non pris en charge : {training.scheduler}.")


def _criterion(training: Any) -> torch.nn.Module:
    if training.loss_name == "smooth_l1":
        return torch.nn.SmoothL1Loss(beta=float(training.loss_beta))
    raise MLPCLIError(f"Fonction de perte non prise en charge : {training.loss_name}.")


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
        reports_root = (
            _resolve_project_path(args.reports_dir) if args.reports_dir else profile.reports_root
        )
    else:
        if not args.data_dir:
            raise MLPCLIError("--data-dir est requis avec --execute.")
        data_dir = _resolve_project_path(args.data_dir)
        reports_root = (
            _resolve_project_path(args.reports_dir)
            if args.reports_dir
            else (PROJECT_ROOT / "reports")
        )
    if not data_dir.is_dir():
        raise MLPCLIError(f"Répertoire de données introuvable : {data_dir}")

    import os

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
            raise MLPCLIError(f"Sélection interne non reconstructible : {exc}") from exc
        normalization_payload = fit_series_normalization(
            data_dir,
            train_ids,
            ddof=config.normalization.ddof,
            epsilon=config.normalization.epsilon,
            row_selection=train_selection,
            split_manifest_hash=normalization_binding_hash(manifest),
        )
        prep_started = time.perf_counter()
        train_partitions = [
            _load_partition_arrays(
                data_dir,
                batch_id,
                row_selection=train_selection,
                normalization=normalization_payload,
            )
            for batch_id in train_ids
        ]
        feature_stats = _feature_statistics(
            [p["features_raw"] for p in train_partitions],
            ddof=config.normalization.ddof,
            epsilon=config.normalization.epsilon,
        )
        val_partitions = [
            _load_partition_arrays(
                data_dir,
                batch_id,
                row_selection=val_selection,
                normalization=normalization_payload,
            )
            for batch_id in val_ids
        ]
        normalization_payload["features"] = feature_stats
        normalization_payload["hash"] = normalization_hash(normalization_payload)
        normalizer_hash = str(normalization_payload["hash"])
        train_mat = _materialize_split(
            data_dir, train_partitions, feature_stats, normalization_payload
        )
        val_mat = _materialize_split(
            data_dir, val_partitions, feature_stats, normalization_payload
        )
        prep_seconds = time.perf_counter() - prep_started
        del train_partitions, val_partitions

        training = config.training
        metadata = model_metadata(MODEL_KEY)
        device = seed_everything(
            training.seed,
            device=training.device,
            deterministic=training.deterministic,
        )
        train_dataset = TabularBatchDataset(train_mat, seed=training.seed)
        val_dataset = TabularBatchDataset(val_mat, seed=training.seed)

        kwargs = config.model.model_kwargs()
        targets = normalization_payload["targets"]
        kwargs.update(
            {
                "hb_means": (
                    float(targets["HLC_mit"]["mean"]),
                    float(targets["HLC_ext"]["mean"]),
                ),
                "cdt_means": (
                    float(targets["tau_b"]["mean"]),
                    float(targets["tau_n"]["mean"]),
                    float(targets["tau_inf"]["mean"]),
                ),
            }
        )
        model = build_model(MODEL_KEY, device=device, **kwargs)
        optimizer, scheduler = _build_optimizer(model, training)
        criterion = _criterion(training)
        weights = LossWeights(
            hlc=float(training.loss_weights.get("HLC", 1.0)),
            hb=float(training.loss_weights.get("Hb", 1.0)),
            cdt=float(training.loss_weights.get("CDT", 2.0)),
        )
        statistics = build_target_statistics(normalization_payload, device)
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
        run_name = args.run_name or config.default_run_name
        split_version = str(manifest.get("split_version") or config.data.split_name)
        split_hash = str(manifest["hash"])
        checkpoint_base = _resolve_project_path(config.checkpoint_root)

        base_tags: dict[str, Any] = {
            "phase": "phase_m1",
            "stage": "training",
            "split": "internal_validation_1_28",
            "normalization": "train_only",
            "test_used": "false",
            "execution_profile": str(
                (getattr(config, "resource_policy", {}) or {}).get(
                    "profile_source", "inline"
                )
            ),
            "dataset_id": config.data.dataset_id,
            "dataset_version": config.data.dataset_version,
            "dataset_hash": dataset_hash,
            "normalizer_hash": normalizer_hash,
            "split_name": config.data.split_name,
            "split_manifest_hash": split_hash,
            "seed": str(training.seed),
            "execution_environment": config.execution_environment,
            "input_layout": "tabular_30_features",
        }
        tracker = ResilientModelRun(
            MODEL_KEY,
            run_name=run_name,
            extra_tags=base_tags,
            experiment_name=config.mlflow_experiment_name,
            start_fn=start_model_run,
        )
        with tracker as run:
            run_id = run.info.run_id
            run_dir = reports_root / run_id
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
                    "input_layout": "tabular_30_features",
                    "architecture": architecture,
                    "requested_kwargs": config.model.model_kwargs(),
                },
                "features": {
                    "version": FEATURE_VERSION,
                    "names": list(FEATURE_NAMES),
                    "extraction": "coenergy.features.extraction.extract_features",
                    "normalization": "standard train_only",
                    "stats": feature_stats,
                },
                "data": {
                    "dataset_id": config.data.dataset_id,
                    "dataset_version": config.data.dataset_version,
                    "split_name": config.data.split_name,
                    "split_manifest_hash": split_hash,
                    "split_version": manifest["split_version"],
                    "split_strategy": manifest["strategy"],
                    "train_batch_ids": train_ids,
                    "val_batch_ids": val_ids,
                    "test_batch_ids": list(config.data.test_batch_ids),
                    "test_batches_used": False,
                    "historical_29_34_used_for_selection": False,
                    "n_train_rows": n_train_rows,
                    "n_val_rows": n_val_rows,
                    "data_dir": str(data_dir),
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
                    "name": "SmoothL1Loss"
                    if training.loss_name == "smooth_l1"
                    else training.loss_name,
                    "beta": training.loss_beta,
                    "weights": dict(training.loss_weights),
                },
                "normalization": {
                    "method": config.normalization.method,
                    "fit_on": config.normalization.fit_on,
                    "ddof": config.normalization.ddof,
                    "epsilon": config.normalization.epsilon,
                    "source": "fitted_train_only",
                    "hash": normalizer_hash,
                    "dataset_fingerprint": dataset_hash,
                    "features": feature_stats,
                    "targets_stats": normalization_payload["targets"],
                },
                "test_batches_used": False,
                "execution_environment": config.execution_environment,
                "feature_prep_seconds": prep_seconds,
                "git_commit": git_commit,
                "git_parent_commit": git_parent_commit,
                "git_branch": git_branch,
                "git_dirty": git_dirty,
                "provenance_source": provenance_source,
                "command": " ".join(
                    ["uv", "run", "python", "scripts/train_mlp_internal.py", *args.argv]
                ),
                "config_source": config.source_path,
                "checkpoint_root": str(checkpoint_base),
            }
            writer = ArtifactWriter(run_dir, mandatory=REQUIRED_ARTIFACTS, contract=MODEL_KEY)
            writer.write_config(config_payload)
            writer.write_json(normalization_payload, "normalization.json")
            writer.write_json(manifest, "split_manifest.json")
            data_manifest_payload = {
                "manifest_version": "coenergy_internal_data_manifest_v1",
                "dataset_id": config.data.dataset_id,
                "dataset_version": config.data.dataset_version,
                "dataset_fingerprint": dataset_hash,
                "split_name": config.data.split_name,
                "split_manifest_hash": split_hash,
                "split_version": manifest.get("split_version"),
                "split_strategy": manifest.get("strategy"),
                "source_batches": list(manifest.get("source_batches", [])),
                "train_batch_ids": list(train_ids),
                "val_batch_ids": list(val_ids),
                "n_train_rows": manifest.get("n_train_rows"),
                "n_val_rows": manifest.get("n_val_rows"),
                "n_timesteps": 240,
                "input_channels": ["T_int", "U"],
                "target_labels": list(TARGET_LABELS),
                "row_key_definition": manifest.get("row_key_definition"),
                "test_batches_excluded": list(TEST_BATCHES),
                "historical_29_34_used_for_selection": False,
                "dataset_sha256": dataset_hash,
            }
            writer.write_json(data_manifest_payload, "data_manifest.json")
            feature_schema_payload = feature_schema_dict()
            writer.write_json(feature_schema_payload, "feature_schema.json")
            writer.write_json(env, "environment.json")
            writer.write_json(lineage_snapshot, "lineage.json")
            writer.write_git_diff(lineage_snapshot)

            params: dict[str, Any] = {
                "model_id": metadata["model_id"],
                "model_name": metadata["name"],
                "model_family": metadata["family"],
                "model_key": MODEL_KEY,
                "input_layout": "tabular_30_features",
                "feature_version": FEATURE_VERSION,
                "feature_count": len(FEATURE_NAMES),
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
                "normalization_source": "fitted_train_only",
                "normalizer_hash": normalizer_hash,
                "dataset_id": config.data.dataset_id,
                "dataset_version": config.data.dataset_version,
                "dataset_hash": dataset_hash,
                "split_name": config.data.split_name,
                "split_manifest_hash": split_hash,
                "split_version": manifest["split_version"],
                "split_strategy": manifest["strategy"],
                "n_train_batches": len(train_ids),
                "n_val_batches": len(val_ids),
                "n_train_rows": n_train_rows,
                "n_val_rows": n_val_rows,
                "n_parameters": n_parameters,
                "test_used": "false",
                "execution_environment": config.execution_environment,
                "git_commit": git_commit,
                "git_parent_commit": git_parent_commit,
                "git_branch": git_branch,
                "git_dirty": git_dirty,
                "provenance_source": provenance_source,
                "git_available": str(git_available),
                "git_history_included": str(git_history_included),
                "parent_verification": parent_verification,
                "source_tree_clean": str(source_tree_clean),
                "run_name": run_name,
                "device": str(device),
                "config_source": config.source_path,
                "feature_prep_seconds": prep_seconds,
            }

            def _logger(epoch: int, row: dict[str, float]) -> None:
                print(
                    f"  epoch {epoch:03d} train={row['train_loss']:.5f} "
                    f"val={row['val_loss']:.5f} lr={row['lr']:.2e} "
                    f"grad={row['grad_norm']:.3f} {row['epoch_seconds']:.1f}s "
                    f"best={row['best_epoch']} pat={row['patience_counter']}",
                    flush=True,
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
                normalization=normalization_payload,
                seed=training.seed,
                git_commit=git_commit,
                batch_size=training.batch_size,
                eval_batch_size=8192,
                grad_clip=training.grad_clip,
                patience=training.patience,
                logger=_logger,
                input_key="features",
                feature_normalization=normalization_payload["targets"],
                save_last=config.save_last,
                compute_epoch_metrics=True,
            )
            result = trainer.fit(training.epochs, run_config=config_payload)
            if len(result.history) == 0:
                raise MLPCLIError("Historique d'entraînement vide.")
            checkpoint_sha256 = sha256_file(result.checkpoint_path)
            last_checkpoint_sha256: str | None = None
            if config.save_last:
                if result.last_checkpoint_path is None or not result.last_checkpoint_path.is_file():
                    raise MLPCLIError("Checkpoint last_model.pt manquant malgré save_last=true.")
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
            writer.write_text(
                "\n".join(
                    [
                        f"{metadata['model_id']} — {metadata['name']}",
                        "",
                        str(model),
                        "",
                        f"Paramètres totaux       : {n_parameters:,}",
                        f"Paramètres entraînables : {n_parameters:,}",
                        "",
                        "HLC reconstruit : HLC = HLC_mit + HLC_ext",
                        f"Features : {FEATURE_VERSION} ({len(FEATURE_NAMES)})",
                        f"Architecture : {architecture}",
                        "",
                    ]
                ),
                "model_summary.txt",
            )
            evaluation_summary = {
                "generated_at": utc_now(),
                "model": metadata["name"],
                "model_id": metadata["model_id"],
                "model_key": MODEL_KEY,
                "dataset_id": config.data.dataset_id,
                "dataset_version": config.data.dataset_version,
                "split_name": config.data.split_name,
                "split": "internal_validation_1_28",
                "split_manifest_hash": split_hash,
                "split_version": manifest["split_version"],
                "split_strategy": manifest["strategy"],
                "split_info": {
                    "train_batch_ids": train_ids,
                    "val_batch_ids": val_ids,
                    "n_train_rows": n_train_rows,
                    "n_val_rows": n_val_rows,
                    "row_key_definition": manifest.get("row_key_definition"),
                },
                "historical_29_34_used_for_selection": False,
                "n_rows": result.evaluation.n_rows,
                "n_metrics": len(result.evaluation.metrics),
                "nan_metrics": result.evaluation.nan_metrics,
                "evaluation_ok": bool(result.evaluation.ok),
                "units": dict(TARGET_UNITS),
                "per_target": result.evaluation.per_target,
                "extra_metrics": extra_metrics,
                "best_epoch": result.best_epoch,
                "best_val_loss": result.best_val_loss,
                "epochs_configured": int(config.training.epochs),
                "epochs_run": int(result.epochs_run),
                "early_stopped": bool(result.stopped_early),
                "stop_reason": result.stop_reason,
                "elapsed_seconds": result.elapsed_seconds,
                "feature_prep_seconds": prep_seconds,
                "mean_epoch_seconds": float(
                    np.mean([float(row["epoch_seconds"]) for row in result.history])
                ),
                "device": str(device),
                "execution_environment": config.execution_environment,
                "feature_version": FEATURE_VERSION,
                "feature_normalization": {
                    "fit_on": "train_only",
                    "n_rows_fit": feature_stats["n_rows_fit"],
                    "ddof": feature_stats["ddof"],
                    "epsilon": feature_stats["epsilon"],
                },
                "checkpoint_sha256": checkpoint_sha256,
                "last_checkpoint_sha256": last_checkpoint_sha256,
                "test_used": False,
                "residual_mean": {
                    target: result.evaluation.residuals[target]["mean"]
                    for target in TARGET_LABELS
                },
                "residual_std": {
                    target: result.evaluation.residuals[target]["std"]
                    for target in TARGET_LABELS
                },
                "hlc_consistency": result.evaluation.hlc_consistency,
            }
            writer.write_json(evaluation_summary, "evaluation_summary.json")
            curves = plot_training_curves(result.history, run_dir / "training_curves.png")
            writer.written.add(curves.name)
            writer.assert_complete()
            artifact_manifest = writer.write_manifest(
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
            tracker.log_params(params)
            tracker.log_params(
                {
                    "checkpoint_sha256": checkpoint_sha256,
                    "checkpoint_path": str(result.checkpoint_path),
                    "last_checkpoint_sha256": last_checkpoint_sha256 or "disabled",
                    "epochs_run": int(result.epochs_run),
                    "stop_reason": result.stop_reason,
                    "early_stopped": str(bool(result.stopped_early)),
                }
            )
            tracker.set_tag("checkpoint_sha256", checkpoint_sha256)
            tracker.set_tag("stop_reason", result.stop_reason)
            tracker.set_tag("early_stopped", str(bool(result.stopped_early)))
            log_training_epochs(tracker, result.history, include_diagnostics=True)
            tracker.log_metrics(
                {f"val_{name}": value for name, value in combined_metrics.items() if math.isfinite(value)}
            )
            tracker.log_metrics(
                {
                    "best_val_loss": float(result.best_val_loss),
                    "best_epoch": float(result.best_epoch),
                    "epochs_run": float(result.epochs_run),
                    "elapsed_seconds": float(result.elapsed_seconds),
                    "n_parameters": float(n_parameters),
                }
            )
            tracker.set_tag("artifact_status", "complete")
            tracker.set_tag("phase", "phase_m1")
            for name in writer.files():
                if name in {"best_model.pt", "last_model.pt"}:
                    tracker.log_artifact(str(writer.path(name)), artifact_path="checkpoint")
                else:
                    tracker.log_artifact(str(writer.path(name)), artifact_path="reports")
            tracker.log_model_pickle(
                model, artifact_path="model", input_example=torch.zeros(1, len(FEATURE_NAMES))
            )
        finalize_run_publication(
            run_dir,
            contract=MODEL_KEY,
            manifest=artifact_manifest,
            tracker=tracker,
            training_completed=True,
            artifacts_written=True,
        )
    except Exception as exc:
        raise MLPCLIError(f"Échec de l'exécution M1 interne : {exc}") from exc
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

    elapsed_total = time.perf_counter() - started
    print(f"Run ID            : {run_id}")
    print(f"Répertoire        : {run_dir}")
    print(f"Split hash        : {manifest['hash']}")
    print(f"Normalizer hash   : {normalizer_hash}")
    print(f"Lignes évaluées   : {result.evaluation.n_rows:,}")
    print(f"Meilleure epoch   : {result.best_epoch} (val_loss={result.best_val_loss:.5f})")
    print(f"Durée             : {result.elapsed_seconds:.2f} s (prep {prep_seconds:.1f} s)")
    print("Métriques principales :")
    for target in TARGET_LABELS:
        print(
            f"  {target:8s} MAE={result.metrics[f'mae_{target}']:.4f} "
            f"RMSE={result.metrics[f'rmse_{target}']:.4f} "
            f"R²={result.metrics[f'r2_{target}']:.4f} "
            f"NMBE={result.metrics[f'nmbe_{target}']:.3f}"
        )
    print(f"NaN               : {result.evaluation.nan_metrics or 'aucun'}")
    print("Test batches used : False")
    summary = {
        "execution_status": "EXECUTED_REAL_INTERNAL_SPLIT",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "elapsed_seconds": round(result.elapsed_seconds, 3),
        "total_seconds": round(elapsed_total, 3),
        "feature_prep_seconds": round(prep_seconds, 3),
        "split_manifest_hash": split_hash,
        "normalization_hash": normalizer_hash,
        "n_rows": result.evaluation.n_rows,
        "metrics": {k: float(v) for k, v in result.metrics.items() if math.isfinite(v)},
        "best_epoch": int(result.best_epoch),
        "epochs_run": int(result.epochs_run),
        "artifacts": sorted(writer.files()),
        "test_batches_used": False,
    }
    print("M1_SUMMARY_JSON=" + json.dumps(summary, ensure_ascii=False, sort_keys=True))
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
        MLPCLIError,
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
