"""Chargement et validation des configurations Optuna P7."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coenergy.config import PROJECT_ROOT, ConfigError, load_series_config, load_yaml
from coenergy.data.schema import TARGET_LABELS
from coenergy.tuning.spaces import (
    MODEL_SPACES,
    TuningError,
    validate_search_space,
    validate_targets,
)

TUNING_SCHEMA = "coenergy_optuna_tuning_v1"


@dataclass(frozen=True)
class TuningConfig:
    model_key: str
    base_config_path: Path
    split_manifest_path: Path
    n_folds: int
    seed: int
    targets: list[str]
    metric: str
    direction: str
    n_trials: int
    timeout_seconds: float | None
    search_space: dict[str, dict[str, Any]]
    training_overrides: dict[str, Any]
    storage_uri: str
    reports_root: Path
    experiment_name: str
    max_rows_per_batch: int | None
    protocol_version: str
    source_path: str
    source_sha256: str


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tuning_config(path: str | Path) -> TuningConfig:
    source = _resolve(path)
    try:
        raw = load_yaml(source)
    except ConfigError as exc:
        raise TuningError(f"Configuration de tuning invalide : {exc}") from exc
    if raw.get("schema_version") != TUNING_SCHEMA:
        raise TuningError(f"schema_version attendu : {TUNING_SCHEMA}.")
    model_key = str(raw.get("model_key", ""))
    if model_key not in MODEL_SPACES:
        raise TuningError(f"model_key non pris en charge : {model_key!r}.")
    base_config_path = _resolve(str(raw.get("base_config", "")))
    if not base_config_path.is_file():
        raise TuningError(f"Config modèle de base introuvable : {base_config_path}")
    base_config = load_series_config(base_config_path)
    if base_config.model.key != model_key:
        raise TuningError(
            f"base_config.model.key={base_config.model.key!r} ≠ model_key={model_key!r}."
        )
    split_manifest_path = _resolve(str(raw.get("split_manifest", base_config.data.split_manifest)))
    if not split_manifest_path.is_file():
        raise TuningError(f"Manifeste de split introuvable : {split_manifest_path}")
    n_folds = raw.get("n_folds", 5)
    if not isinstance(n_folds, int) or isinstance(n_folds, bool) or n_folds < 2:
        raise TuningError("n_folds doit être un entier >= 2.")
    seed = raw.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise TuningError("seed doit être un entier >= 0.")
    targets = validate_targets(raw.get("targets", list(TARGET_LABELS)))
    metric = str(raw.get("metric", "mae")).lower()
    if metric not in {"mae", "rmse"}:
        raise TuningError("metric doit valoir 'mae' ou 'rmse' (jamais un R² global).")
    direction = str(raw.get("direction", "minimize")).lower()
    if direction != "minimize":
        raise TuningError("direction doit valoir 'minimize'.")
    budget = raw.get("budget") or {}
    if not isinstance(budget, Mapping):
        raise TuningError("budget doit être un mapping.")
    n_trials = int(budget.get("n_trials", 20))
    if n_trials <= 0:
        raise TuningError("budget.n_trials doit être > 0.")
    timeout = budget.get("timeout_seconds")
    if timeout is not None and float(timeout) <= 0:
        raise TuningError("budget.timeout_seconds doit être > 0 ou null.")
    search_space = validate_search_space(model_key, raw.get("search_space", {}))
    training_raw = raw.get("training_overrides") or {}
    if not isinstance(training_raw, Mapping):
        raise TuningError("training_overrides doit être un mapping.")
    allowed_training = {"epochs", "patience"}
    unknown_training = sorted(set(training_raw) - allowed_training)
    if unknown_training:
        raise TuningError(
            f"training_overrides non autorisé(s) : {unknown_training} "
            f"(autorisés : {sorted(allowed_training)})."
        )
    training_overrides: dict[str, Any] = {}
    if "epochs" in training_raw:
        epochs = int(training_raw["epochs"])
        if epochs <= 0:
            raise TuningError("training_overrides.epochs doit être > 0.")
        training_overrides["epochs"] = epochs
    if "patience" in training_raw:
        patience = int(training_raw["patience"])
        if patience < 0:
            raise TuningError("training_overrides.patience doit être >= 0.")
        training_overrides["patience"] = patience
    default_storage = (
        f"sqlite:///{PROJECT_ROOT / 'checkpoints' / 'tuning' / f'optuna_{model_key}.db'}"
    )
    storage_uri = str(raw.get("storage_uri") or default_storage)
    if not storage_uri.startswith("sqlite:///"):
        raise TuningError("storage_uri doit pointer vers une base SQLite locale (sqlite:///...).")
    storage_path = storage_uri[len("sqlite:///") :]
    if storage_path and not Path(storage_path).is_absolute():
        storage_uri = f"sqlite:///{PROJECT_ROOT / storage_path}"
    reports_root = _resolve(str(raw.get("reports_root", f"reports/tuning/{model_key}")))
    experiment_name = str(raw.get("experiment_name", f"CoEnergy-Optuna-{model_key}"))
    max_rows = raw.get("max_rows_per_batch")
    if max_rows is not None and int(max_rows) <= 0:
        raise TuningError("max_rows_per_batch doit être > 0 ou null.")
    return TuningConfig(
        model_key=model_key,
        base_config_path=base_config_path,
        split_manifest_path=split_manifest_path,
        n_folds=n_folds,
        seed=seed,
        targets=targets,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        timeout_seconds=None if timeout is None else float(timeout),
        search_space=search_space,
        training_overrides=training_overrides,
        storage_uri=storage_uri,
        reports_root=reports_root,
        experiment_name=experiment_name,
        max_rows_per_batch=None if max_rows is None else int(max_rows),
        protocol_version=str(raw.get("protocol_version", "optuna_v001")),
        source_path=str(source),
        source_sha256=_sha256(source),
    )


__all__ = ["TUNING_SCHEMA", "TuningConfig", "load_tuning_config"]
