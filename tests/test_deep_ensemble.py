"""Tests P11 — Deep Ensembles, intervalles empiriques, refus test et déterminisme."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from coenergy.data.schema import TARGET_LABELS
from coenergy.uncertainty.ensembles import (
    DeepEnsembleError,
    aggregate_ensemble,
    ensemble_interval_coverage,
    summarize_ensemble,
)


def _members(n=12, seed=5):
    rng = np.random.default_rng(seed)
    truth = {target: rng.uniform(2, 8, n) for target in TARGET_LABELS}
    members = []
    for offset in (-0.1, 0.0, 0.1):
        member = {
            target: truth[target] + offset + rng.normal(0, 0.01, n)
            for target in TARGET_LABELS
        }
        member["HLC"] = member["HLC_mit"] + member["HLC_ext"]
        members.append(member)
    return members, truth


def test_aggregate_mean_variance_quantiles_and_hlc_consistency():
    members, _ = _members()
    aggregate = aggregate_ensemble(members, quantile_levels=(0.1, 0.5, 0.9))
    assert aggregate["n_members"] == 3
    assert aggregate["hlc_mean_consistency_max_abs"] < 1e-9
    for target in TARGET_LABELS:
        entry = aggregate["per_target"][target]
        stacked = np.stack([member[target] for member in members], axis=0)
        assert np.allclose(entry["mean"], stacked.mean(axis=0))
        assert np.allclose(entry["variance"], stacked.var(axis=0))
        assert np.allclose(entry["median"], np.quantile(stacked, 0.5, axis=0))
        assert set(entry["quantiles"]) == {"0.1", "0.5", "0.9"}
    assert "non calibré" in aggregate["nomenclature"]["ensemble_variance"]
    assert "non estimé" in aggregate["nomenclature"]["aleatory"]


def test_summary_coverage_width_and_validation():
    members, truth = _members()
    report = summarize_ensemble(members, truth, lower_quantile=0.05, upper_quantile=0.95)
    assert report.get("test_used", True)
    for target in TARGET_LABELS:
        coverage = report["per_target"][target]["coverage"]
        assert 0.0 <= coverage["empirical_coverage"] <= 1.0
        assert coverage["mean_width"] >= 0.0
        assert coverage["nominal_coverage"] == pytest.approx(0.9)
    assert "pas une garantie" in report["note"] or "validation interne" in report["note"]
    with pytest.raises(DeepEnsembleError):
        aggregate_ensemble(members[:1])
    bad = [dict(member) for member in members]
    bad[0]["HLC"] = bad[0]["HLC"].copy()
    bad[0]["HLC"][0] = np.nan
    with pytest.raises(DeepEnsembleError, match="non fini"):
        aggregate_ensemble(bad)
    broken_hlc = [dict(member) for member in members]
    broken_hlc[0]["HLC"] = broken_hlc[0]["HLC"] + 0.5
    with pytest.raises(DeepEnsembleError, match="HLC"):
        aggregate_ensemble(broken_hlc)
    intervals = {
        target: {
            "lower": np.zeros_like(truth[target]),
            "upper": np.full_like(truth[target], 100.0),
        }
        for target in TARGET_LABELS
    }
    coverage = ensemble_interval_coverage(intervals, truth)
    assert all(entry["empirical_coverage"] == 1.0 for entry in coverage["per_target"].values())
    bad_intervals = {target: {"lower": np.ones_like(truth[target]), "upper": np.zeros_like(truth[target])} for target in TARGET_LABELS}
    with pytest.raises(DeepEnsembleError, match="inférieur"):
        ensemble_interval_coverage(bad_intervals, truth)


def test_deep_ensemble_cli_dry_run_and_execute_synthetic(tmp_path, capsys):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("evaluate_deep_ensemble_under_test", root / "scripts/evaluate_deep_ensemble.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert module.main(["--config", str(root / "configs/protocols/deep_ensemble_v001.yaml"), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True and plan["n_members"] == 3 and plan["test_used"] is False

    import yaml

    from coenergy.evaluation.residuals import write_predictions_csv
    members, truth = _members()
    member_cfg = []
    for index, member in enumerate(members):
        path = tmp_path / f"member_{index}.csv"
        write_predictions_csv(member, truth, path, batch_id=[1] * len(truth["HLC"]), precision=12)
        member_cfg.append({"id": f"seed{42+index}", "predictions": str(path)})
    config = {
        "protocol_version": "test_ensemble",
        "split_manifest": str(root / "configs/splits/internal_v001.json"),
        "interval_quantiles": [0.05, 0.5, 0.95],
        "members": member_cfg,
    }
    config_path = tmp_path / "ensemble.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "out"
    assert module.main(["--config", str(config_path), "--output-dir", str(output), "--execute"]) == 0
    payload = json.loads((output / "deep_ensemble_summary.json").read_text())
    assert payload["n_members"] == 3
    assert payload["test_used"] is False
    for target in TARGET_LABELS:
        assert 0.0 <= payload["per_target"][target]["coverage"]["empirical_coverage"] <= 1.0
