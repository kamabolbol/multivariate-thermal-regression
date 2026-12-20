"""Tests Mission 2 complète — analyses A–J synthétiques et garde-fous."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.mission2 import FEATURE_NAMES, Mission2Error
from coenergy.evaluation.mission2_complete import (
    TARGETS,
    benjamini_hochberg,
    compact_metrics_json,
    compute_correlations,
    compute_error_matrices,
    compute_identifiability,
    compute_quintiles,
    render_complete_report,
    render_recommendations_markdown,
    run_analyses,
    sha256_file,
)


def _synthetic_analytic_table(*, batches=(1, 2, 3, 4, 5), rows_per_batch=40, seed=7):
    rng = np.random.default_rng(seed)
    records = []
    for batch_id in batches:
        for row in range(rows_per_batch):
            true_mit = 100.0 + rng.normal(0.0, 12.0)
            true_ext = 50.0 + rng.normal(0.0, 10.0)
            true = {
                "HLC": true_mit + true_ext,
                "HLC_mit": true_mit,
                "HLC_ext": true_ext,
                "tau_b": 30.0 + rng.normal(0.0, 5.0),
                "tau_n": 10.0 + rng.normal(0.0, 2.0),
                "tau_inf": 25.0 + rng.normal(0.0, 4.0),
            }
            pred = {
                key: value + rng.normal(0.0, 1.5) for key, value in true.items()
            }
            pred["HLC"] = pred["HLC_mit"] + pred["HLC_ext"]
            features = {
                name: float(rng.uniform(1.0, 100.0)) for name in FEATURE_NAMES
            }
            features["max_power_wat"] = features["U_max"]
            features["prbs_max_duration_hours"] = (
                2.0 * features["prbs_min_duration_hours"]
            )
            record = {
                "batch_id": int(batch_id),
                "row": int(row),
                **{f"true_{key}": value for key, value in true.items()},
                **{f"pred_{key}": value for key, value in pred.items()},
                **features,
            }
            for target in TARGET_LABELS:
                residual = record[f"pred_{target}"] - record[f"true_{target}"]
                record[f"residual_{target}"] = residual
                record[f"abs_error_{target}"] = abs(residual)
            records.append(record)
    return pd.DataFrame(records)


def test_benjamini_hochberg_monotone_and_bounded():
    q = benjamini_hochberg([0.001, 0.02, 0.03, 0.2, 0.5])
    assert np.all(np.diff(q) >= -1e-12)
    assert q.min() >= 0.0 and q.max() <= 1.0
    nan_q = benjamini_hochberg([float("nan"), 0.01])
    assert np.isfinite(nan_q).all()


def test_correlations_count_ci_and_error_matrices():
    table = _synthetic_analytic_table()
    correlations = compute_correlations(table)
    assert len(correlations) == 3 * 6 * len(FEATURE_NAMES) * 2
    assert (correlations["n"] == len(table)).all()
    assert correlations["ci95_low"].le(correlations["correlation"]).all()
    assert correlations["correlation"].le(correlations["ci95_high"]).all()
    assert correlations["p_bh"].between(0.0, 1.0).all()

    matrices = compute_error_matrices(table)
    matrix = matrices["matrices"]["abs_error_spearman"]
    assert matrix.shape == (6, 6)
    assert np.allclose(np.diag(matrix.to_numpy(dtype=np.float64)), 1.0)
    assert np.allclose(
        matrix.to_numpy(dtype=np.float64),
        matrix.to_numpy(dtype=np.float64).T,
    )
    decomp = matrices["hlc_decomposition"]
    assert abs(
        decomp["share_var_HLC_mit"]
        + decomp["share_var_HLC_ext"]
        + decomp["share_var_2cov"]
        - 1.0
    ) < 1e-9
    assert decomp["identity_residual_max_abs"] == pytest.approx(0.0, abs=1e-12)


def test_quintiles_and_identifiability_descriptive():
    table = _synthetic_analytic_table()
    quintiles, contrasts, metadata = compute_quintiles(table)
    assert len(quintiles) == 2 * len(TARGETS) * 5
    assert len(contrasts) == 2 * len(TARGETS)
    assert all(
        count * 5 == len(table) for count in metadata["features"]["T_int_mean"]["counts"].values()
    )
    assert (quintiles["n"].sum() == 2 * len(TARGETS) * len(table))

    ident, meta = compute_identifiability(table, fit_batch_max=3, eval_batch_min=4)
    assert len(ident) == len(TARGETS)
    assert meta["feature_collinearity"]["rank_standardized_matrix"] < len(FEATURE_NAMES)
    duplicate_pairs = {
        (item["feature_a"], item["feature_b"])
        for item in meta["feature_collinearity"]["exact_duplicate_pairs"]
    }
    assert ("U_max", "max_power_wat") in duplicate_pairs
    assert meta["split"]["fit_batches"] == [1, 2, 3]
    assert meta["split"]["eval_batches"] == [4, 5]


def test_run_analyses_complete_and_reports():
    table = _synthetic_analytic_table()
    analyses = run_analyses(table, fit_batch_max=3, eval_batch_min=4)
    for key in (
        "correlations",
        "nonlinear",
        "error_matrices",
        "tradeoffs",
        "tradeoff_summary",
        "quintiles",
        "quintile_contrasts",
        "families",
        "family_summary",
        "pareto",
        "batch_metrics",
        "batch_summary",
        "identifiability",
        "recommendations",
    ):
        assert key in analyses
    assert analyses["n_rows"] == len(table)
    assert analyses["recommendations"]["causal_claim"] is False
    assert analyses["recommendations"]["test_batches_accessed"] is False
    metrics = compact_metrics_json(analyses)
    assert metrics["n_rows"] == len(table)
    assert metrics["analysis_J"]["supported_facts_count"] >= 1
    report = render_complete_report(metrics)
    assert "Mission 2 complète" in report
    assert "causal_claim=false" in report
    markdown = render_recommendations_markdown(analyses["recommendations"])
    assert "Constats soutenus" in markdown
    assert "Hypothèses non démontrées" in markdown


def test_run_analyses_rejects_forbidden_and_duplicate_keys():
    table = _synthetic_analytic_table()
    forbidden = table.copy()
    forbidden.loc[0, "batch_id"] = 35
    with pytest.raises(PermissionError, match="interdits"):
        run_analyses(forbidden)
    duplicate = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    with pytest.raises(Mission2Error, match="Doublons"):
        run_analyses(duplicate)
    with pytest.raises(Mission2Error, match="vide"):
        run_analyses(table.iloc[0:0])


def test_sha256_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("coenergy", encoding="utf-8")
    digest = sha256_file(path)
    assert len(digest) == 64
    assert digest == sha256_file(path)
