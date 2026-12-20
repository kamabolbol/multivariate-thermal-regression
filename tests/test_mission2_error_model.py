"""Tests Mission 2 — clé composite, table analytique, modèles d'erreur."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.mission2 import (
    FEATURE_NAMES,
    Mission2Error,
    assemble_analytic_table,
    build_error_models,
    descriptive_error_summary,
    regression_metrics,
    render_mission2_markdown,
    series_row_features,
    solicitation_row_features,
    split_internal_batches,
    validate_predictions_table,
)


def _synthetic_predictions(batches=(1, 2), rows_per_batch=40, seed=0):
    rng = np.random.default_rng(seed)
    records = []
    for batch_id in batches:
        for row in range(rows_per_batch):
            true_hlc_mit = 100.0 + row * 0.3 + batch_id
            true_hlc_ext = 50.0 + row * 0.1
            true = {
                "HLC": true_hlc_mit + true_hlc_ext,
                "HLC_mit": true_hlc_mit,
                "HLC_ext": true_hlc_ext,
                "tau_b": 10.0 + row * 0.2,
                "tau_n": 5.0 + row * 0.1,
                "tau_inf": 20.0 + row * 0.4,
            }
            pred = {key: value + rng.normal(0, 0.2) for key, value in true.items()}
            mit_err = pred["HLC_mit"] - true["HLC_mit"]
            ext_err = pred["HLC_ext"] - true["HLC_ext"]
            pred["HLC"] = pred["HLC_mit"] + pred["HLC_ext"]
            record = {"batch_id": batch_id, "row": row}
            for target in TARGET_LABELS:
                record[f"true_{target}"] = true[target]
                record[f"pred_{target}"] = pred[target]
            assert abs(mit_err) >= 0 and abs(ext_err) >= 0
            records.append(record)
    return pd.DataFrame(records)


def _synthetic_features(predictions: pd.DataFrame, seed=1):
    rng = np.random.default_rng(seed)
    n = len(predictions)
    return pd.DataFrame({
        "batch_id": predictions["batch_id"].to_numpy(),
        "row": predictions["row"].to_numpy(),
        **{name: rng.normal(size=n) for name in FEATURE_NAMES},
    })


def test_validate_predictions_rejects_missing_duplicate_and_forbidden_batch():
    table = _synthetic_predictions()
    validated = validate_predictions_table(table)
    assert len(validated) == len(table)
    duplicate = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    with pytest.raises(Mission2Error, match="Doublons"):
        validate_predictions_table(duplicate)
    forbidden = table.copy()
    forbidden.loc[0, "batch_id"] = 35
    with pytest.raises(PermissionError, match="interdits"):
        validate_predictions_table(forbidden)
    missing = table.drop(columns=["pred_tau_n"])
    with pytest.raises(Mission2Error, match="manquantes"):
        validate_predictions_table(missing)
    nan_table = table.copy()
    nan_table.loc[0, "true_HLC"] = np.nan
    with pytest.raises(Mission2Error, match="non finies"):
        validate_predictions_table(nan_table)


def test_series_and_solicitation_features_shapes_and_values():
    series = np.zeros((3, 2, 240))
    series[0, 0, :] = np.linspace(10, 20, 240)
    series[0, 1, :] = np.full(240, 2.0)
    features = series_row_features(series)
    assert set(features) == {
        "T_int_mean", "T_int_std", "T_int_min", "T_int_max", "T_int_last",
        "T_int_range", "T_int_mean_abs_diff", "U_mean", "U_std", "U_min",
        "U_max", "U_last", "U_range", "U_mean_abs_diff",
    }
    assert np.isclose(features["T_int_mean"][0], 15.0)
    assert np.isclose(features["T_int_last"][0], 20.0)
    assert np.isclose(features["U_min"][0], 2.0)
    solicitation = np.array([[4000.0, 1.0, 2.0, 0.5], [5000.0, 1.5, 2.5, 0.7]])
    names = ["max_power_wat", "prbs_min_duration_hours", "prbs_max_duration_hours", "prbs_probability_on"]
    sol = solicitation_row_features(solicitation, names)
    assert np.isclose(sol["max_power_wat"][1], 5000.0)
    with pytest.raises(Mission2Error, match="incohérentes"):
        solicitation_row_features(solicitation, ["max_power_wat"])
    with pytest.raises(Mission2Error, match="manquants"):
        solicitation_row_features(
            solicitation,
            ["max_power_wat", "prbs_min_duration_hours", "prbs_max_duration_hours", "autre"],
        )


def test_assemble_analytic_table_join_key_and_consistency():
    predictions = _synthetic_predictions(batches=(1, 2))
    features = _synthetic_features(predictions)
    table = assemble_analytic_table(predictions, [features])
    assert len(table) == len(predictions)
    assert not table.duplicated(subset=["batch_id", "row"]).any()
    for target in TARGET_LABELS:
        assert np.allclose(table[f"residual_{target}"], table[f"pred_{target}"] - table[f"true_{target}"])
    assert table.attrs["hlc_consistency_max_abs_error"] < 1e-3
    missing_features = features.iloc[:-1].copy()
    with pytest.raises(Mission2Error, match="sans caractéristiques"):
        assemble_analytic_table(predictions, [missing_features])
    duplicate_features = pd.concat([features, features.iloc[[0]]], ignore_index=True)
    with pytest.raises(Mission2Error, match="Doublons"):
        assemble_analytic_table(predictions, [duplicate_features])


def test_split_and_error_models_train_only_on_internal_batches():
    predictions = _synthetic_predictions(batches=(1, 2, 3), rows_per_batch=60)
    features = _synthetic_features(predictions)
    table = assemble_analytic_table(predictions, [features])
    fit, evaluation = split_internal_batches(table, fit_batch_max=2, eval_batch_min=3)
    assert set(fit["batch_id"]) == {1, 2}
    assert set(evaluation["batch_id"]) == {3}
    result = build_error_models(
        table, fit_batch_max=2, eval_batch_min=3, include_hist_gradient=True
    )
    assert result["fit_batches"] == [1, 2]
    assert result["eval_batches"] == [3]
    for target in TARGET_LABELS:
        for kind in ("abs_error", "signed_residual"):
            models = result["models"][target][kind]
            assert set(models) == {"mean_baseline", "ridge", "hist_gradient_boosting"}
            for metrics in models.values():
                assert np.isfinite(metrics["mae"])
                assert np.isfinite(metrics["rmse"])
                assert np.isfinite(metrics["r2"])
            assert len(models["ridge"]["coefficients"]) == len(FEATURE_NAMES)
    summary = descriptive_error_summary(table)
    assert summary["causal_claim"] is False
    assert summary["n_rows"] == len(table)
    md = render_mission2_markdown({"execution_status": "TEST", "n_rows": 1, "feature_names": [], "error_models": result, "limits": []})
    assert "Mission 2" in md
    with pytest.raises(Mission2Error, match="Bornes"):
        split_internal_batches(table, fit_batch_max=3, eval_batch_min=2)
    with pytest.raises(Mission2Error, match="internes"):
        split_internal_batches(table.assign(batch_id=29), fit_batch_max=2, eval_batch_min=3)


def test_regression_metrics_known_values():
    metrics = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert metrics["mae"] == 0.0 and metrics["rmse"] == 0.0 and metrics["r2"] == 1.0
    bad = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0]))
    assert np.isclose(bad["mae"], 1.0)
    assert np.isclose(bad["rmse"], 1.0)
