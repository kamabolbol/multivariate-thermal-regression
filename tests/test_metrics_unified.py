"""Contrat unifié des métriques : 11 métriques × 6 cibles = 66 valeurs.

Vérifie que ``training.metrics`` est l'unique source et que l'inspecteur CQAF
consomme exactement ces valeurs, sans recalcul local divergent.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from coenergy.data.schema import TARGET_LABELS
from coenergy.quality.inspectors.model import ModelQualityInspector, compare_models
from coenergy.quality.types import Status
from coenergy.training.metrics import (
    METRIC_NAMES,
    TARGETS,
    bias,
    evaluate_all,
    p99_abs_error,
    residual_std,
)


def test_metric_names_contract() -> None:
    assert len(METRIC_NAMES) == 11
    assert METRIC_NAMES == (
        "mae",
        "rmse",
        "r2",
        "cv_rmse",
        "nmbe",
        "bias",
        "residual_std",
        "p90_abs_error",
        "p95_abs_error",
        "p99_abs_error",
        "max_abs_error",
    )


def test_evaluate_all_returns_66_values() -> None:
    y_true = {target: np.array([1.0, 2.0, 3.0]) for target in TARGETS}
    y_pred = {target: np.array([1.0, 2.0, 4.0]) for target in TARGETS}

    metrics = evaluate_all(y_true, y_pred)

    assert len(metrics) == 66
    assert set(metrics) == {f"{metric}_{target}" for metric in METRIC_NAMES for target in TARGETS}


def test_known_values_on_small_tensor() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 4.0, 4.0])

    assert bias(y_true, y_pred) == pytest.approx(0.25)
    assert residual_std(y_true, y_pred) == pytest.approx(math.sqrt(0.1875))
    assert p99_abs_error(y_true, y_pred) == pytest.approx(0.97)


def test_nan_policies() -> None:
    assert math.isnan(bias([], []))
    assert math.isnan(residual_std([], []))
    assert math.isnan(p99_abs_error([], []))


def _frame(seed: int = 0, offset: float = 0.1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 40
    truth = {target: rng.uniform(5.0, 80.0, n) for target in TARGET_LABELS}
    truth["HLC"] = truth["HLC_mit"] + truth["HLC_ext"]
    prediction = {target: values + offset for target, values in truth.items()}
    prediction["HLC"] = prediction["HLC_mit"] + prediction["HLC_ext"]
    rows = []
    for index in range(n):
        for target in TARGET_LABELS:
            rows.append(
                {
                    "simulation_id": index,
                    "target": target,
                    "y_true": float(truth[target][index]),
                    "y_pred": float(prediction[target][index]),
                }
            )
    return pd.DataFrame(rows)


def _result(report, rule_id):
    return next(result for result in report.results if result.spec.rule_id == rule_id)


def test_cqaf_consumes_canonical_metrics() -> None:
    frame = _frame()
    expected = evaluate_all(
        {target: frame.loc[frame["target"] == target, "y_true"].to_numpy() for target in TARGETS},
        {target: frame.loc[frame["target"] == target, "y_pred"].to_numpy() for target in TARGETS},
    )

    report = ModelQualityInspector().inspect(predictions=frame)
    result = _result(report, "ML-006")

    assert result.status == Status.PASS
    assert result.observed["n_metrics"] == 66
    assert result.observed["source"] == "coenergy.training.metrics.evaluate_all"
    for key, value in expected.items():
        assert result.observed["metrics"][key] == pytest.approx(value), key


def test_compare_models_uses_canonical_keys() -> None:
    payload = compare_models({"m0": _frame(seed=1), "m1": _frame(seed=2, offset=0.2)})

    assert set(payload["models"]) == {"m0", "m1"}
    metrics = payload["models"]["m0"]["metrics"]
    for metric in METRIC_NAMES:
        assert f"{metric}_HLC" in metrics
    assert set(payload["best_mae_by_target"]) == set(TARGET_LABELS)
