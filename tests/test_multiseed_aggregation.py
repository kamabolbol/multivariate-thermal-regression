"""Tests P10 — agrégation multi-seeds, bootstrap apparié, refus test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from coenergy.evaluation.multiseed import (
    MultiSeedError,
    aggregate_seed_metrics,
    bootstrap_ci,
    paired_bootstrap_difference,
    summarize_values,
)


def test_summarize_bootstrap_and_aggregate_are_deterministic():
    values = [1.0, 2.0, 3.0]
    summary = summarize_values(values)
    assert summary["mean"] == pytest.approx(2.0)
    assert summary["std"] == pytest.approx(np.std(values))
    assert summary["min"] == 1.0 and summary["max"] == 3.0
    first = bootstrap_ci(values, n_resamples=200, seed=7)
    second = bootstrap_ci(values, n_resamples=200, seed=7)
    assert first == second
    assert first["low"] <= first["mean"] <= first["high"]
    metrics = {
        42: {"mae_HLC": 1.0, "mae_tau_n": 0.2},
        43: {"mae_HLC": 1.2, "mae_tau_n": 0.25},
        44: {"mae_HLC": 0.8, "mae_tau_n": 0.21},
    }
    aggregate = aggregate_seed_metrics(metrics, n_resamples=200, seed=42)
    assert aggregate["n_seeds"] == 3
    assert aggregate["per_metric"]["mae_HLC"]["mean"] == pytest.approx(1.0)
    assert aggregate["per_metric"]["mae_HLC"]["ci95_low"] <= 1.0 <= aggregate["per_metric"]["mae_HLC"]["ci95_high"]
    assert aggregate["per_metric"]["mae_tau_n"]["per_seed"]["44"] == 0.21
    assert "preuve statistique" in aggregate["note"]


def test_paired_difference_and_errors():
    left = {42: 1.0, 43: 2.0, 44: 3.0}
    right = {42: 0.5, 43: 1.5, 44: 2.5}
    result = paired_bootstrap_difference(left, right, n_resamples=100, seed=42)
    assert result["mean_difference"] == pytest.approx(0.5)
    assert result["ci_low"] == pytest.approx(0.5)
    assert result["ci_high"] == pytest.approx(0.5)
    with pytest.raises(MultiSeedError, match="appariés"):
        paired_bootstrap_difference(left, {42: 1.0})
    with pytest.raises(MultiSeedError):
        aggregate_seed_metrics({})
    with pytest.raises(MultiSeedError):
        bootstrap_ci([1.0], confidence=1.5)
    non_finite = summarize_values([float("nan"), 2.0])
    assert non_finite["n_finite"] == 1.0 and non_finite["mean"] == 2.0


def test_multiseed_protocol_dry_run_and_seeds_refused(capsys):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_multiseed_under_test", root / "scripts/run_multiseed_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert module.main(["--config", str(root / "configs/protocols/multiseed_v001.yaml"), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["test_used"] is False
    assert plan["seeds"] == [42, 43, 44]
    assert plan["n_planned_runs"] == 6
    assert all(item["seed"] in {42, 43, 44} for item in plan["planned_runs"])

    config = {
        "protocol_version": "test",
        "seeds": [42, 43],
        "models": {"gru": {"config": "configs/models/m3_gru.yaml"}},
    }
    manifest = json.loads((root / "configs/splits/internal_v001.json").read_text())
    bad = dict(manifest)
    bad["seeds"] = []
    config_bad = dict(config, seeds=[])
    with pytest.raises(module.MultiSeedCLIError):
        module.build_plan(config_bad, manifest)
    config_many = dict(config, seeds=[1, 2, 3, 4, 5, 6], budget={"max_seeds": 5})
    with pytest.raises(module.MultiSeedCLIError, match="budget"):
        module.build_plan(config_many, manifest)
