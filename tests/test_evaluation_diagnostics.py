"""Tests P1 — diagnostics descriptifs (calibration, queues, HLC_mit)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.diagnostics import (
    calibration_stats,
    decile_error_table,
    hlc_mit_accounting,
    input_target_correlations,
    regime_diagnostics,
    summarize_target_diagnostics,
    tail_error_share,
)


def _toy():
    true = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    pred = true + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])
    return true, pred


def test_calibration_formulas_and_sign_convention():
    true, pred = _toy()
    stats = calibration_stats(true, pred)
    assert stats["n"] == 10.0
    assert stats["mae"] == pytest.approx(0.5)
    assert stats["rmse"] == pytest.approx(math.sqrt(2.5))
    assert stats["bias"] == pytest.approx(0.5)
    # NMBE = 100 * sum(true - pred) / sum(true)
    assert stats["nmbe"] == pytest.approx(100.0 * (-5.0) / 55.0)
    assert stats["median_residual"] == pytest.approx(0.0)
    assert stats["std_true"] == pytest.approx(np.std(true))
    assert stats["variance_ratio"] == pytest.approx(np.var(pred) / np.var(true))
    assert stats["ols_slope"] > 0.99
    assert stats["pearson_r"] > 0.94


def test_empty_constant_nan_cases_return_nan_not_invented_values():
    empty = calibration_stats([], [])
    assert empty["n"] == 0.0
    assert all(math.isnan(empty[key]) for key in ("mae", "r2", "ols_slope", "pearson_r"))
    constant = calibration_stats([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
    assert math.isnan(constant["r2"])
    assert math.isnan(constant["variance_ratio"])
    assert math.isnan(constant["ols_slope"])
    assert math.isnan(constant["pearson_r"])
    non_finite = calibration_stats([1.0, np.nan], [1.0, 2.0])
    assert math.isnan(non_finite["ols_slope"])
    assert math.isnan(non_finite["pearson_r"])


def test_decile_error_table_and_tail_shares():
    true, pred = _toy()
    rows = decile_error_table(true, pred, n_deciles=5)
    assert [row["decile"] for row in rows] == [1, 2, 3, 4, 5]
    assert sum(int(row["n"]) for row in rows) == 10
    assert rows[4]["mae"] == pytest.approx(2.5)
    assert rows[4]["overprediction_rate"] == pytest.approx(0.5)
    tails = tail_error_share(true, pred, tails=(0.1,))
    # Seule la dernière erreur (5) contribue : 100 % des erreurs.
    assert tails["0.1"]["absolute_error_share"] == pytest.approx(1.0)
    assert tails["0.1"]["squared_error_share"] == pytest.approx(1.0)
    assert tails["0.1"]["n"] == 1.0


def _targets(scale=1.0):
    rng = np.random.default_rng(3)
    n = 20
    hb = rng.uniform(1, 5, (n, 2))
    cdt = rng.uniform(1, 3, (n, 3))
    truths = {
        "HLC": hb.sum(1),
        "HLC_mit": hb[:, 0],
        "HLC_ext": hb[:, 1],
        "tau_b": cdt[:, 0],
        "tau_n": cdt[:, 1],
        "tau_inf": cdt[:, 2],
    }
    predictions = {
        "HLC_mit": truths["HLC_mit"] + rng.normal(0, 0.1, n) * scale,
        "HLC_ext": truths["HLC_ext"] + rng.normal(0, 0.1, n) * scale,
        "tau_b": truths["tau_b"] + 0.1,
        "tau_n": truths["tau_n"] - 0.1,
        "tau_inf": truths["tau_inf"] + 0.05,
    }
    predictions["HLC"] = predictions["HLC_mit"] + predictions["HLC_ext"]
    return predictions, truths


def test_hlc_mit_accounting_identity_and_shares_sum_to_one():
    predictions, truths = _targets()
    accounting = hlc_mit_accounting(predictions, truths)
    assert accounting["identity_max_abs"] == pytest.approx(0.0, abs=1e-12)
    total = (
        accounting["share_var_HLC_mit"]
        + accounting["share_var_HLC_ext"]
        + accounting["share_var_2cov"]
    )
    assert total == pytest.approx(1.0, abs=1e-10)
    assert accounting["var_residual_HLC"] > 0


def test_summarize_and_correlations_and_regimes():
    predictions, truths = _targets()
    summary = summarize_target_diagnostics(predictions, truths)
    assert set(summary["per_target"]) == set(TARGET_LABELS)
    assert set(summary["deciles"]) == set(TARGET_LABELS)
    assert set(summary["tails"]) == set(TARGET_LABELS)
    assert summary["sign_convention"] == "r = pred - true"
    series = np.random.default_rng(4).normal(size=(20, 2, 12))
    correlations = input_target_correlations(series, truths)
    assert set(correlations) == set(TARGET_LABELS)
    assert math.isfinite(correlations["HLC_mit"]["T_int_mean"])
    regimes = np.array(["a"] * 10 + ["b"] * 10)
    by_regime = regime_diagnostics(regimes, truths["HLC_mit"], predictions["HLC_mit"])
    assert by_regime["a"]["n"] == 10.0
    assert math.isfinite(by_regime["b"]["mae"])


def test_missing_targets_rejected():
    predictions, truths = _targets()
    predictions.pop("tau_inf")
    with pytest.raises(ValueError, match="Cibles manquantes"):
        hlc_mit_accounting(predictions, truths)
    with pytest.raises(ValueError, match="Cibles manquantes"):
        summarize_target_diagnostics(predictions, truths)


def test_analyze_script_provenance_and_hypotheses(tmp_path):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "analyze_hlc_mit_under_test", root / "scripts" / "analyze_hlc_mit.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    predictions, truths = _targets()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    from coenergy.evaluation.residuals import write_predictions_csv

    write_predictions_csv(predictions, truths, run_dir / "validation_predictions.csv")
    report = module.analyze_hlc_mit(run_dir)
    assert report["provenance"]["observed_split"]["independent_validation"] is False
    assert report["measured"]["per_target"]["HLC_mit"]["mae"] > 0
    assert report["hypotheses_to_test"]
    assert any("35–40" in item for item in report["limitations"])
    output = tmp_path / "out"
    markdown = module.render_markdown(report)
    assert "Hypothèses" in markdown and "n.d." in markdown
    output.mkdir()
