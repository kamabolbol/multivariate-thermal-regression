"""Tests P7 — Optuna encadré : folds disjoints 1–28, cibles, dry-run."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from coenergy.data.internal_splits import manifest_hash, validate_internal_split
from coenergy.data.schema import TARGET_LABELS
from coenergy.tuning.config import load_tuning_config
from coenergy.tuning.folds import (
    TuningFoldError,
    aggregate_fold_objectives,
    build_tuning_folds,
    validate_folds,
)
from coenergy.tuning.spaces import TuningError, suggest_parameters, validate_search_space

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((PROJECT_ROOT / "configs/splits/internal_v001.json").read_text())


class FakeTrial:
    """Trial minimal compatible avec suggest_parameters (sans Optuna)."""

    def __init__(self):
        self.calls = []

    def suggest_int(self, name, low, high, step=1):
        self.calls.append(("int", name, low, high, step))
        return low

    def suggest_float(self, name, low, high, log=False, step=None):
        self.calls.append(("float", name, low, high, log, step))
        return low

    def suggest_categorical(self, name, choices):
        self.calls.append(("categorical", name, tuple(choices)))
        return choices[0]


def test_tuning_configs_validate_without_optuna():
    for name, model_key in (("gru_v001.yaml", "gru"), ("cnn_gru_v001.yaml", "cnn_gru")):
        config = load_tuning_config(PROJECT_ROOT / "configs/tuning" / name)
        assert config.model_key == model_key
        assert config.n_folds == 5
        assert config.seed == 42
        assert set(config.targets) == set(TARGET_LABELS)
        assert config.metric == "mae"
        assert config.direction == "minimize"
        assert config.storage_uri.startswith("sqlite:///")
        assert "single" not in config.search_space and "global_r2" not in config.search_space
        assert config.training_overrides == {"epochs": 30, "patience": 6}


def test_tuning_config_rejects_global_r2_and_forbidden_space(tmp_path: Path):
    raw = yaml.safe_load((PROJECT_ROOT / "configs/tuning/gru_v001.yaml").read_text())
    bad = copy.deepcopy(raw)
    bad["metric"] = "r2"
    path = tmp_path / "bad_metric.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(TuningError, match="R²"):
        load_tuning_config(path)

    bad = copy.deepcopy(raw)
    bad["search_space"]["hlc_reconstruction"] = {
        "type": "categorical",
        "choices": ["HLC = HLC_mit + HLC_ext"],
    }
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(TuningError, match="non autorisés"):
        load_tuning_config(path)

    bad = copy.deepcopy(raw)
    bad["targets"] = ["HLC"]
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(TuningError, match="six cibles"):
        load_tuning_config(path)

    with pytest.raises(TuningError, match="non pris en charge"):
        validate_search_space("mlp", {"lr": {"type": "float", "low": 1e-4, "high": 1e-2}})


def test_folds_are_disjoint_and_strictly_within_1_28():
    folds = build_tuning_folds(MANIFEST, n_folds=5, seed=42)
    report = validate_folds(folds, expected_source=list(range(1, 29)))
    assert report["n_folds"] == 5
    assert report["disjoint_validation_batches"] is True
    assert report["coverage_complete"] is True
    assert report["test_batches_used"] is False
    assert report["historical_29_34_used"] is False
    all_val = set()
    for fold in folds:
        validate_internal_split(fold)
        assert fold["strategy"] == "batch_holdout"
        assert set(fold["source_batches"]) <= set(range(1, 29))
        assert fold["normalization_hash"] is None
        assert fold["test_batches_accessed"] is False
        val = set(fold["val_batch_ids"])
        train = set(fold["train_batch_ids"])
        assert val.isdisjoint(train)
        assert val | train == set(fold["source_batches"])
        assert all_val.isdisjoint(val)
        all_val |= val
    assert all_val == set(range(1, 29))
    assert len({fold["hash"] for fold in folds}) == 5

    # Déterminisme : même seed ⇒ mêmes folds.
    assert [fold["hash"] for fold in build_tuning_folds(MANIFEST, n_folds=5, seed=42)] == [
        fold["hash"] for fold in folds
    ]


def test_folds_refuse_test_batches_and_invalid_counts():
    tampered = copy.deepcopy(MANIFEST)
    tampered["source_batches"] = [1, 35]
    tampered["batch_lengths"] = {"1": 100, "35": 100}
    tampered["hash"] = manifest_hash(tampered)
    with pytest.raises((PermissionError, TuningFoldError)):
        build_tuning_folds(tampered, n_folds=2, seed=42)

    with pytest.raises(TuningFoldError, match=">= 2"):
        build_tuning_folds(MANIFEST, n_folds=1, seed=42)
    with pytest.raises(TuningFoldError, match="dépasser"):
        build_tuning_folds(MANIFEST, n_folds=29, seed=42)

    folds = build_tuning_folds(MANIFEST, n_folds=3, seed=42)
    overlapping = copy.deepcopy(folds)
    overlapping[1]["val_batch_ids"] = overlapping[0]["val_batch_ids"]
    overlapping[1]["hash"] = manifest_hash(overlapping[1])
    with pytest.raises(TuningFoldError, match="Fuite"):
        validate_folds(overlapping)


def test_suggest_parameters_respects_space_and_rejects_unknown_keys():
    for name in ("gru_v001.yaml", "cnn_gru_v001.yaml"):
        config = load_tuning_config(PROJECT_ROOT / "configs/tuning" / name)
        trial = FakeTrial()
        params = suggest_parameters(trial, config.search_space)
        assert set(params) == set(config.search_space)
        assert params["dropout"] == 0.0
        if config.model_key == "cnn_gru":
            assert params["conv_channels"] == [16]
        assert all(call[1] in config.search_space for call in trial.calls)

    with pytest.raises(TuningError, match="dropout"):
        validate_search_space("gru", {"dropout": {"type": "float", "low": 0.0, "high": 1.0}})
    with pytest.raises(TuningError, match="log"):
        validate_search_space(
            "gru", {"lr": {"type": "float", "low": 0.0, "high": 1.0, "log": True}}
        )


def test_aggregate_fold_objectives_is_per_target_without_global_score():
    fold_metrics = []
    for fold_index in range(3):
        row = {}
        for target in TARGET_LABELS:
            row[f"mae_{target}"] = 1.0 + fold_index
            row[f"rmse_{target}"] = 2.0 + fold_index
            row[f"r2_{target}"] = 0.5
        fold_metrics.append(row)
    result = aggregate_fold_objectives(fold_metrics, target="HLC", metric="mae")
    assert result["objective_target"] == "HLC"
    assert result["objective_value"] == pytest.approx(2.0)
    assert result["fold_values"] == [1.0, 2.0, 3.0]
    assert result["single_global_score"] is False
    assert set(result["per_target"]) == set(TARGET_LABELS)
    assert result["per_target"]["HLC"]["mae"]["mean"] == pytest.approx(2.0)
    assert not {"global_r2", "global_score", "single_score", "r2_global"} & set(result)

    with pytest.raises(TuningFoldError, match="Cible inconnue"):
        aggregate_fold_objectives(fold_metrics, target="global", metric="mae")
    with pytest.raises(TuningFoldError, match="non autorisée"):
        aggregate_fold_objectives(fold_metrics, target="HLC", metric="global_r2")
    with pytest.raises(TuningFoldError, match="absente"):
        aggregate_fold_objectives([{"mae_HLC": 1.0}], target="tau_n")
    with pytest.raises(TuningFoldError, match="non finie"):
        aggregate_fold_objectives([{"mae_HLC": float("nan")}], target="HLC")


def test_optuna_script_dry_run_is_offline_and_lazy(capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_optuna_under_test", PROJECT_ROOT / "scripts/run_optuna_study.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    for model_key, expected_studies in (("gru", 6), ("cnn_gru", 6)):
        assert module.main(["--model", model_key, "--dry-run"]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["dry_run"] is True
        assert plan["model_key"] == model_key
        assert plan["test_used"] is False
        assert plan["test_batches_used"] is False
        assert plan["historical_29_34_used_for_selection"] is False
        assert plan["optuna_imported"] is False
        assert plan["n_studies"] == expected_studies
        assert len(plan["studies"]) == expected_studies
        assert plan["objective"].startswith("Une étude Optuna par cible")
        assert plan["fold_summary"]["disjoint_validation_batches"] is True
        assert all(study["target"] in TARGET_LABELS for study in plan["studies"])
        assert "single_global_score" not in plan

    # --execute sans data-dir est refusé avant tout import Optuna.
    assert module.main(["--model", "gru", "--execute"]) == 2
    assert "data-dir" in capsys.readouterr().err

    assert module.main(["--model", "gru", "--dry-run", "--execute"]) == 2
    capsys.readouterr()


def test_optuna_plan_distinguishes_internal_row_random_and_batch_holdout():
    from coenergy.tuning.runner import build_tuning_plan, load_split_manifest

    config = load_tuning_config(PROJECT_ROOT / "configs/tuning/gru_v001.yaml")
    manifest = load_split_manifest(config.split_manifest_path)
    assert manifest["strategy"] == "row_random"
    first = build_tuning_plan(config, manifest)
    second = build_tuning_plan(config, load_split_manifest(config.split_manifest_path))
    assert first["source_split_strategy"] == "row_random"
    assert first["tuning_fold_strategy"] == "batch_holdout"
    assert first["source_split_version"] == "internal_v001"
    assert "row_random" in first["fold_strategy_distinction"]
    assert "batch_holdout" in first["fold_strategy_distinction"]
    assert first["fold_summary"]["disjoint_validation_batches"] is True
    assert first["folds"] == second["folds"]
    assert first["source_config_sha256"] == second["source_config_sha256"]


def test_optuna_dry_run_rejects_non_sqlite_storage_without_creating_db(tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_optuna_storage_under_test", PROJECT_ROOT / "scripts/run_optuna_study.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    bad_db = tmp_path / "forbidden.db"
    code = module.main(
        [
            "--model",
            "gru",
            "--dry-run",
            "--storage",
            f"postgresql://example/{bad_db.name}",
        ]
    )
    assert code == 2
    assert "sqlite" in capsys.readouterr().err
    assert not bad_db.exists()
