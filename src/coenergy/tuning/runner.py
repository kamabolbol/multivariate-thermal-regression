"""Planification et exécution des études Optuna P7 (import paresseux)."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from coenergy.config import PROJECT_ROOT, SeriesConfig, load_series_config
from coenergy.data.internal_splits import InternalSplitError, validate_internal_split
from coenergy.data.schema import TARGET_LABELS, TEST_BATCHES
from coenergy.tuning.config import TuningConfig
from coenergy.tuning.folds import (
    TuningFoldError,
    aggregate_fold_objectives,
    build_tuning_folds,
    validate_folds,
)
from coenergy.tuning.spaces import MODEL_KEYS, suggest_parameters


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    if not source.is_file():
        raise TuningFoldError(f"Manifeste de split introuvable : {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TuningFoldError(f"Manifeste JSON illisible : {exc}") from exc
    if not isinstance(payload, dict):
        raise TuningFoldError("Le manifeste de split doit être un objet JSON.")
    try:
        validate_internal_split(payload)
    except InternalSplitError as exc:
        raise TuningFoldError(f"Manifeste de split interne invalide : {exc}") from exc
    return payload


def study_name_for(config: TuningConfig, target: str) -> str:
    return f"coenergy_{config.model_key}_{config.protocol_version}_{target}"


def build_tuning_plan(config: TuningConfig, manifest: Mapping[str, Any]) -> dict[str, Any]:
    folds = build_tuning_folds(manifest, n_folds=config.n_folds, seed=config.seed)
    fold_report = validate_folds(
        folds, expected_source=[int(v) for v in manifest.get("source_batches", [])]
    )
    if any(
        int(batch_id) in set(TEST_BATCHES) for fold in folds for batch_id in fold["source_batches"]
    ):
        raise PermissionError("Batch de test 35–40 détecté dans un fold de tuning.")
    base_config = load_series_config(config.base_config_path)
    return {
        "dry_run": True,
        "protocol_version": config.protocol_version,
        "model_key": config.model_key,
        "base_config": str(config.base_config_path),
        "base_config_seed": int(base_config.training.seed),
        "source_config": config.source_path,
        "source_config_sha256": config.source_sha256,
        "split_manifest": str(config.split_manifest_path),
        "split_manifest_hash": str(manifest["hash"]),
        "source_split_version": str(manifest.get("split_version")),
        "source_split_strategy": str(manifest.get("strategy")),
        "tuning_fold_strategy": "batch_holdout",
        "fold_strategy_distinction": (
            "Les folds de tuning sont des batch_holdout disjoints par groupes de batches "
            "dans 1–28 ; ils ne réutilisent pas la stratégie row_random du manifeste "
            "internal_v001 (split par lignes). La normalisation est réajustée sur le train "
            "de chaque fold."
        ),
        "n_folds": config.n_folds,
        "folds": [
            {
                "index": index + 1,
                "hash": fold["hash"],
                "split_version": fold["split_version"],
                "train_batch_ids": list(fold["train_batch_ids"]),
                "val_batch_ids": list(fold["val_batch_ids"]),
                "n_train_rows": fold["n_train_rows"],
                "n_val_rows": fold["n_val_rows"],
            }
            for index, fold in enumerate(folds)
        ],
        "fold_summary": fold_report,
        "targets": list(config.targets),
        "metric": config.metric,
        "direction": config.direction,
        "objective": (
            "Une étude Optuna par cible : minimiser la moyenne des folds de "
            f"{config.metric}_<cible> ; aucun score global unique, aucun R² agrégé."
        ),
        "search_space": config.search_space,
        "training_overrides": dict(config.training_overrides),
        "n_trials": config.n_trials,
        "timeout_seconds": config.timeout_seconds,
        "storage_uri": config.storage_uri,
        "resume": "load_if_exists=true sur stockage SQLite ; budget de trials repris explicitement.",
        "studies": [
            {"target": target, "study_name": study_name_for(config, target)}
            for target in config.targets
        ],
        "n_studies": len(config.targets),
        "optuna_available": importlib.util.find_spec("optuna") is not None,
        "optuna_imported": False,
        "test_used": False,
        "test_batches_used": False,
        "historical_29_34_used_for_selection": False,
        "normalization": "train_only_per_fold",
    }


def _apply_trial_overrides(
    base_config: SeriesConfig,
    config: TuningConfig,
    params: Mapping[str, Any],
) -> SeriesConfig:
    model_keys = MODEL_KEYS[config.model_key]
    model_kwargs = dict(base_config.model.model_kwargs())
    for name in model_keys:
        if name in params:
            model_kwargs[name] = params[name]
    training_kwargs: dict[str, Any] = {}
    if "lr" in params:
        training_kwargs["lr"] = float(params["lr"])
    if "weight_decay" in params:
        training_kwargs["weight_decay"] = float(params["weight_decay"])
    training_kwargs.update(config.training_overrides)
    training = dataclasses.replace(base_config.training, **training_kwargs)
    model = dataclasses.replace(base_config.model, kwargs=model_kwargs)
    return dataclasses.replace(base_config, model=model, training=training)


def _fold_metrics_dict(metrics: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(key): float(value)
        for key, value in metrics.items()
        if any(str(key).startswith(f"{name}_") for name in ("mae", "rmse", "r2"))
    }


def run_study(
    config: TuningConfig,
    manifest: Mapping[str, Any],
    *,
    target: str,
    data_dir: str | Path,
    optuna_module: Any,
    n_trials: int | None = None,
    storage_uri: str | None = None,
) -> dict[str, Any]:
    """Exécute (ou reprend) une étude Optuna pour une seule cible."""

    from coenergy.training.series_experiment import run_series_experiment

    if target not in TARGET_LABELS or target not in config.targets:
        raise TuningFoldError(f"Cible hors étude : {target!r}.")
    folds = build_tuning_folds(manifest, n_folds=config.n_folds, seed=config.seed)
    validate_folds(folds, expected_source=[int(v) for v in manifest.get("source_batches", [])])
    base_config = load_series_config(config.base_config_path)
    trials = int(config.n_trials if n_trials is None else n_trials)
    if trials <= 0:
        raise TuningFoldError("n_trials doit être > 0.")
    storage = str(storage_uri or config.storage_uri)
    study_name = study_name_for(config, target)
    sampler = optuna_module.samplers.TPESampler(seed=config.seed)
    study = optuna_module.create_study(
        study_name=study_name,
        storage=storage,
        direction=config.direction,
        sampler=sampler,
        load_if_exists=True,
    )
    completed = [
        trial for trial in study.trials if trial.state == optuna_module.trial.TrialState.COMPLETE
    ]
    remaining = max(0, trials - len(completed))

    def objective(trial: Any) -> float:
        params = suggest_parameters(trial, config.search_space)
        trial_config = _apply_trial_overrides(base_config, config, params)
        fold_metrics: list[dict[str, float]] = []
        for index, fold in enumerate(folds):
            run_name = f"optuna_{config.model_key}_{target}_t{trial.number:04d}_f{index + 1:02d}"
            outcome = run_series_experiment(
                config.model_key,
                trial_config,
                fold,
                data_dir=data_dir,
                normalization=None,
                normalization_source="fit_train_only_per_fold",
                checkpoint_root=config.reports_root.parent
                / "checkpoints"
                / f"{config.model_key}_{target}_trial{trial.number:04d}",
                reports_root=config.reports_root
                / f"{config.model_key}_{target}_trial{trial.number:04d}",
                max_rows_per_batch=config.max_rows_per_batch,
                run_name=run_name,
                experiment_name=config.experiment_name,
                smoke_test=False,
                extra_tags={
                    "stage": "optuna_tuning",
                    "tuning_protocol": config.protocol_version,
                    "tuning_target": target,
                    "tuning_trial": str(trial.number),
                    "tuning_fold": str(index + 1),
                    "test_used": "false",
                },
                extra_params={
                    "tuning_protocol": config.protocol_version,
                    "tuning_target": target,
                    "tuning_trial": int(trial.number),
                    "tuning_fold": int(index + 1),
                    "tuning_params": json.dumps(params, sort_keys=True),
                },
            )
            fold_metrics.append(_fold_metrics_dict(outcome.combined_metrics))
        aggregated = aggregate_fold_objectives(fold_metrics, target=target, metric=config.metric)
        trial.set_user_attr("tuning_params", json.dumps(params, sort_keys=True))
        trial.set_user_attr("objective_target", target)
        trial.set_user_attr("objective_metric", config.metric)
        trial.set_user_attr("single_global_score", False)
        trial.set_user_attr("fold_metrics", json.dumps(fold_metrics, sort_keys=True))
        trial.set_user_attr(
            "per_target_means",
            json.dumps(
                {
                    label: {name: values["mean"] for name, values in metrics.items()}
                    for label, metrics in aggregated["per_target"].items()
                },
                sort_keys=True,
            ),
        )
        return float(aggregated["objective_value"])

    if remaining > 0:
        study.optimize(
            objective,
            n_trials=remaining,
            timeout=config.timeout_seconds,
            gc_after_trial=True,
        )
    completed = [
        trial for trial in study.trials if trial.state == optuna_module.trial.TrialState.COMPLETE
    ]
    best = study.best_trial if completed else None
    return {
        "study_name": study_name,
        "target": target,
        "metric": config.metric,
        "direction": config.direction,
        "storage_uri": storage,
        "n_trials_requested": trials,
        "n_trials_completed": len(completed),
        "best_trial_number": None if best is None else int(best.number),
        "best_value": None if best is None else float(best.value),
        "best_params": None if best is None else dict(best.params),
        "single_global_score": False,
        "test_used": False,
    }


def run_all_studies(
    config: TuningConfig,
    manifest: Mapping[str, Any],
    *,
    data_dir: str | Path,
    optuna_module: Any,
    targets: list[str] | None = None,
    n_trials: int | None = None,
    storage_uri: str | None = None,
) -> dict[str, Any]:
    selected = list(config.targets if targets is None else targets)
    unknown = sorted(set(selected) - set(config.targets))
    if unknown:
        raise TuningFoldError(f"Cibles inconnues pour cette étude : {unknown}.")
    results = [
        run_study(
            config,
            manifest,
            target=target,
            data_dir=data_dir,
            optuna_module=optuna_module,
            n_trials=n_trials,
            storage_uri=storage_uri,
        )
        for target in selected
    ]
    summary = {
        "protocol_version": config.protocol_version,
        "model_key": config.model_key,
        "split_manifest_hash": str(manifest["hash"]),
        "results": results,
        "single_global_score": False,
        "test_used": False,
        "historical_29_34_used_for_selection": False,
    }
    config.reports_root.mkdir(parents=True, exist_ok=True)
    summary_path = config.reports_root / "optuna_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {**summary, "summary_path": str(summary_path)}


__all__ = [
    "build_tuning_plan",
    "load_split_manifest",
    "run_all_studies",
    "run_study",
    "study_name_for",
]
