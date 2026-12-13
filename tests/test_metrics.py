"""Tests analytiques des 66 métriques physiques."""

from __future__ import annotations

import math

import numpy as np
import pytest

from coenergy.training.metrics import (
    METRIC_NAMES,
    TARGETS,
    bias,
    count_invalid,
    cv_rmse,
    evaluate_all,
    mae,
    max_abs_error,
    nmbe,
    p90_abs_error,
    p95_abs_error,
    p99_abs_error,
    r2,
    residual_std,
    rmse,
)


def test_known_values():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])

    assert mae(y_true, y_pred) == pytest.approx(1.0 / 3.0)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(1.0 / 3.0))
    assert r2(y_true, y_pred) == pytest.approx(0.5)
    assert cv_rmse(y_true, y_pred) == pytest.approx(100.0 * math.sqrt(1.0 / 3.0) / 2.0)
    assert nmbe(y_true, y_pred) == pytest.approx(-100.0 / 6.0)
    assert bias(y_true, y_pred) == pytest.approx(1.0 / 3.0)
    assert residual_std(y_true, y_pred) == pytest.approx(math.sqrt(2.0 / 9.0))
    assert p90_abs_error(y_true, y_pred) == pytest.approx(0.8)
    assert p95_abs_error(y_true, y_pred) == pytest.approx(0.9)
    assert p99_abs_error(y_true, y_pred) == pytest.approx(0.98)
    assert max_abs_error(y_true, y_pred) == pytest.approx(1.0)


def test_r2_is_nan_for_constant_target():
    assert math.isnan(r2([5.0, 5.0, 5.0], [4.0, 5.0, 6.0]))


def test_cv_and_nmbe_are_nan_for_zero_mean():
    assert math.isnan(cv_rmse([-1.0, 1.0], [0.0, 0.0]))
    assert math.isnan(nmbe([-1.0, 1.0], [0.0, 0.0]))


def test_empty_arrays_return_nan():
    for function in (
        mae,
        rmse,
        r2,
        cv_rmse,
        nmbe,
        bias,
        residual_std,
        p90_abs_error,
        p95_abs_error,
        p99_abs_error,
        max_abs_error,
    ):
        assert math.isnan(function([], []))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="Dimensions"):
        mae([1.0, 2.0], [1.0])


def test_nan_input_propagates_to_nan():
    assert math.isnan(mae([1.0, float("nan")], [0.0, 1.0]))
    assert math.isnan(r2([1.0, float("nan")], [0.0, 1.0]))


def test_count_invalid():
    assert count_invalid(np.array([1.0, np.nan, np.inf, 2.0])) == 2


def test_evaluate_all_returns_66_keys():
    y_true = {target: np.array([1.0, 2.0, 3.0]) for target in TARGETS}
    y_pred = {target: np.array([1.0, 2.0, 4.0]) for target in TARGETS}
    metrics = evaluate_all(y_true, y_pred)

    assert len(METRIC_NAMES) == 11
    assert len(metrics) == 66
    assert set(metrics) == {f"{metric}_{target}" for target in TARGETS for metric in METRIC_NAMES}
    assert metrics["mae_HLC"] == pytest.approx(1.0 / 3.0)
    assert metrics["r2_tau_inf"] == pytest.approx(0.5)
    assert metrics["bias_HLC"] == pytest.approx(1.0 / 3.0)
    assert metrics["p99_abs_error_tau_n"] == pytest.approx(0.98)


def test_evaluate_all_rejects_missing_target():
    y_true = {target: np.array([1.0]) for target in TARGETS}
    y_pred = {target: np.array([1.0]) for target in TARGETS[:-1]}
    with pytest.raises(KeyError, match="Cibles manquantes"):
        evaluate_all(y_true, y_pred)
