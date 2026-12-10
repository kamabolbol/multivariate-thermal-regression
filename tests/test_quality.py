"""Tests de l'accumulateur streaming (analyse qualité sans tout charger en RAM)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coenergy.features.quality import (
    FeatureAccumulator,
    high_correlation_pairs,
    summarize_drift,
)

FEATURES = ("a", "b", "c")
TARGETS = ("y1", "y2")


def _frame(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "a": rng.normal(size=rows),
            "b": rng.normal(loc=2.0, size=rows),
            "c": rng.random(rows),
            "y1": rng.normal(size=rows),
            "y2": rng.normal(size=rows),
        }
    )


def test_statistiques_exactes_vs_pandas():
    first = _frame(500, 1)
    second = _frame(300, 2)
    combined = pd.concat([first, second], ignore_index=True)

    accumulator = FeatureAccumulator(FEATURES, TARGETS, sample_per_batch=100)
    accumulator.add_frame(1, first)
    accumulator.add_frame(2, second)
    stats = accumulator.statistics()

    for name in FEATURES:
        assert stats.loc[name, "mean"] == pytest.approx(combined[name].mean())
        assert stats.loc[name, "std"] == pytest.approx(combined[name].std(ddof=0))
        assert stats.loc[name, "min"] == pytest.approx(combined[name].min())
        assert stats.loc[name, "max"] == pytest.approx(combined[name].max())
        assert stats.loc[name, "n_zero"] == int((combined[name] == 0).sum())


def test_correlations_exactes_vs_pandas():
    first = _frame(400, 3)
    second = _frame(250, 4)
    combined = pd.concat([first, second], ignore_index=True)

    accumulator = FeatureAccumulator(FEATURES, TARGETS, sample_per_batch=100)
    accumulator.add_frame(1, first)
    accumulator.add_frame(2, second)

    expected = combined[list(FEATURES)].corr()
    assert np.allclose(accumulator.feature_correlations().to_numpy(), expected.to_numpy())

    targets = combined[list(FEATURES) + list(TARGETS)].corr().loc[list(FEATURES), list(TARGETS)]
    assert np.allclose(accumulator.target_correlations().to_numpy(), targets.to_numpy())


def test_paires_fortement_correlees():
    correlations = pd.DataFrame(
        [[1.0, 0.99, 0.1], [0.99, 1.0, 0.2], [0.1, 0.2, 1.0]],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )
    pairs = high_correlation_pairs(correlations)
    assert pairs == [{"feature_a": "a", "feature_b": "b", "pearson_r": 0.99}]


def test_drift_tolere_les_features_constantes():
    drift = pd.DataFrame(
        {
            "constant": [np.nan, np.nan],
            "varying": [1.0, -2.0],
        },
        index=[1, 2],
    )
    summary = summarize_drift(drift)
    assert pd.isna(summary.loc["constant", "batch_of_max"])
    assert summary.loc["varying", "batch_of_max"] == 2


def test_accumulateur_vide_refuse():
    accumulator = FeatureAccumulator(FEATURES, TARGETS)
    with pytest.raises(ValueError):
        accumulator.statistics()
