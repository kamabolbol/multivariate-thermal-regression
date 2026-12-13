"""Tests de l'inspecteur de modele sur predictions synthetiques."""

from __future__ import annotations

import numpy as np
import pandas as pd

from coenergy.data.schema import TARGET_LABELS
from coenergy.quality.inspectors.model import ModelQualityInspector, compare_models
from coenergy.quality.types import Status

N = 120


def _predictions(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    true = {target: rng.uniform(5.0, 80.0, N) for target in TARGET_LABELS if target not in {"HLC"}}
    true["HLC_mit"] = rng.uniform(5.0, 40.0, N)
    true["HLC_ext"] = rng.uniform(2.0, 25.0, N)
    true["HLC"] = true["HLC_mit"] + true["HLC_ext"]
    pred = {
        target: np.maximum(values + rng.normal(0, 0.5, N), 1.0e-3)
        for target, values in true.items()
    }
    pred["HLC"] = pred["HLC_mit"] + pred["HLC_ext"]
    rows = []
    for index in range(N):
        for target in TARGET_LABELS:
            rows.append(
                {
                    "simulation_id": index,
                    "batch_id": 1 if index < N // 2 else 2,
                    "split": "train" if index < 3 * N // 4 else "validation",
                    "target": target,
                    "y_true": float(true[target][index]),
                    "y_pred": float(pred[target][index]),
                }
            )
    return pd.DataFrame(rows)


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "epoch": range(1, 6),
            "train_loss": [10.0, 8.0, 6.0, 5.0, 4.0],
            "val_loss": [11.0, 9.0, 7.0, 6.0, 5.0],
        }
    )


def _result(report, rule_id):
    return next(result for result in report.results if result.spec.rule_id == rule_id)


def test_valid_predictions_pass_physics_and_metrics() -> None:
    report = ModelQualityInspector().inspect(predictions=_predictions(), history=_history())
    for rule_id in ("ML-002", "ML-005", "ML-006", "ML-007", "ML-008", "ML-009", "ML-010"):
        assert _result(report, rule_id).status == Status.PASS, rule_id


def test_non_positive_prediction_fails() -> None:
    predictions = _predictions()
    predictions.loc[predictions["target"] == TARGET_LABELS[0], "y_pred"] = 0.0
    report = ModelQualityInspector().inspect(predictions=predictions)
    assert _result(report, "ML-007").status == Status.FAIL


def test_incoherent_predicted_hlc_fails() -> None:
    predictions = _predictions()
    mask = predictions["target"] == "HLC"
    predictions.loc[mask, "y_pred"] += 10.0
    report = ModelQualityInspector().inspect(predictions=predictions)
    assert _result(report, "ML-008").status == Status.FAIL


def test_non_finite_prediction_fails() -> None:
    predictions = _predictions()
    predictions.loc[0, "y_pred"] = float("nan")
    report = ModelQualityInspector().inspect(predictions=predictions)
    assert _result(report, "ML-010").status == Status.FAIL


def test_missing_target_fails_schema() -> None:
    predictions = _predictions()
    predictions = predictions[predictions["target"] != TARGET_LABELS[-1]]
    report = ModelQualityInspector().inspect(predictions=predictions)
    assert _result(report, "ML-005").status == Status.FAIL


def test_diverging_history_warns() -> None:
    history = _history()
    history["val_loss"] = [1.0, 2.0, 4.0, 8.0, 16.0]
    report = ModelQualityInspector().inspect(predictions=_predictions(), history=history)
    assert _result(report, "ML-003").status == Status.WARNING


def test_missing_checkpoint_is_skipped_or_failed_by_context() -> None:
    inspector = ModelQualityInspector()
    lax = inspector.inspect(predictions=_predictions())
    strict = inspector.inspect(predictions=_predictions(), require_release=True)
    assert _result(lax, "ML-001").status == Status.SKIPPED
    assert _result(strict, "ML-001").status == Status.FAIL


def test_comparison_requires_two_models() -> None:
    inspector = ModelQualityInspector()
    report = inspector.inspect(predictions=_predictions(), comparison={"m0": _predictions()})
    assert _result(report, "ML-014").status == Status.WARNING


def test_compare_models_reports_per_target_best() -> None:
    payload = compare_models({"m0": _predictions(1), "m1": _predictions(2)})
    assert set(payload["models"]) == {"m0", "m1"}
    assert payload["best_mae_by_target"]
