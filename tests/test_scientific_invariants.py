"""Tests des invariants scientifiques non négociables.

Ils protègent les contrats qui ne doivent jamais être modifiés par un
refactoring : ordre des cibles, 30 features, 66 métriques, reconstruction HLC,
positivité, normalisation train-only et verrouillage du jeu de test.
"""

from __future__ import annotations

import numpy as np
import pytest

from coenergy.config import load_project_config
from coenergy.data.normalization import load_normalization
from coenergy.data.paths import NORMALIZATION_PATH
from coenergy.data.schema import TEST_BATCHES, TRAIN_BATCHES, VAL_BATCHES
from coenergy.evaluation.evaluator import EvaluationError, evaluate_predictions
from coenergy.evaluation.metrics import METRIC_NAMES, TARGETS, evaluate_all
from coenergy.features.schema import FEATURE_NAMES
from coenergy.training.experiment import ExperimentError, _validate_splits


def _synthetic(n: int = 24) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    truths = {target: rng.uniform(0.5, 10.0, n) for target in TARGETS}
    predictions = {target: np.abs(truths[target] + rng.normal(0, 0.05, n)) for target in TARGETS}
    # Reconstruction exacte de HLC.
    predictions["HLC"] = predictions["HLC_mit"] + predictions["HLC_ext"]
    return truths, predictions


def test_target_order_is_canonical():
    assert tuple(TARGETS) == ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf")


def test_feature_contract_is_30_features():
    assert len(FEATURE_NAMES) == 30
    assert len(set(FEATURE_NAMES)) == 30


def test_metrics_contract_is_66_values():
    truths, predictions = _synthetic()
    metrics = evaluate_all(truths, predictions)
    assert len(METRIC_NAMES) == 11
    assert len(metrics) == 66
    assert set(metrics) == {f"{metric}_{target}" for metric in METRIC_NAMES for target in TARGETS}


def test_hlc_consistency_tolerates_float32_roundoff():
    """Des valeurs physiques ~1e3 ne doivent pas être déclarées incohérentes."""

    n = 64
    rng = np.random.default_rng(7)
    hlc_mit = rng.uniform(400.0, 600.0, n).astype(np.float32)
    hlc_ext = rng.uniform(200.0, 400.0, n).astype(np.float32)
    hlc = (hlc_mit + hlc_ext).astype(np.float32)
    predictions = {
        "HLC": hlc.astype(np.float64),
        "HLC_mit": hlc_mit.astype(np.float64),
        "HLC_ext": hlc_ext.astype(np.float64),
        "tau_b": np.ones(n),
        "tau_n": np.ones(n),
        "tau_inf": np.ones(n),
    }
    truths = {target: np.ones(n) for target in TARGETS}
    result = evaluate_predictions(truths, predictions)
    assert result.hlc_consistency["ok"]


def test_evaluation_accepts_consistent_predictions():
    truths, predictions = _synthetic()
    result = evaluate_predictions(truths, predictions)
    assert result.n_rows == 24
    assert result.ok
    assert result.hlc_consistency["ok"]


def test_evaluation_rejects_negative_predictions():
    truths, predictions = _synthetic()
    predictions["HLC"] = predictions["HLC"].copy()
    predictions["HLC"][0] = -1.0
    with pytest.raises(EvaluationError, match="négatives"):
        evaluate_predictions(truths, predictions)


def test_evaluation_rejects_missing_target():
    truths, predictions = _synthetic()
    predictions.pop("tau_n")
    with pytest.raises(EvaluationError, match="cibles"):
        evaluate_predictions(truths, predictions)


def test_evaluation_rejects_non_finite_values():
    truths, predictions = _synthetic()
    truths["tau_b"] = truths["tau_b"].copy()
    truths["tau_b"][3] = np.nan
    with pytest.raises(EvaluationError, match="non finies"):
        evaluate_predictions(truths, predictions)


def test_splits_are_disjoint_and_test_is_locked():
    assert set(TRAIN_BATCHES).isdisjoint(VAL_BATCHES)
    assert set(TRAIN_BATCHES).isdisjoint(TEST_BATCHES)
    assert set(VAL_BATCHES).isdisjoint(TEST_BATCHES)
    config = load_project_config()
    assert config.data.test_used_in_sprint_1 is False


@pytest.mark.skipif(not NORMALIZATION_PATH.is_file(), reason="normalisation locale absente")
def test_normalization_is_train_only():
    normalization = load_normalization()
    assert normalization["metadata"]["batch_ids"] == list(TRAIN_BATCHES)


@pytest.mark.skipif(not NORMALIZATION_PATH.is_file(), reason="normalisation locale absente")
def test_validate_splits_rejects_test_batches():
    normalization = load_normalization()
    with pytest.raises(ExperimentError, match="test"):
        _validate_splits(list(TRAIN_BATCHES) + [TEST_BATCHES[0]], VAL_BATCHES, normalization)


@pytest.mark.skipif(not NORMALIZATION_PATH.is_file(), reason="normalisation locale absente")
def test_validate_splits_rejects_leakage():
    normalization = load_normalization()
    with pytest.raises(ExperimentError, match="Fuite"):
        _validate_splits(TRAIN_BATCHES, [TRAIN_BATCHES[0]], normalization)
