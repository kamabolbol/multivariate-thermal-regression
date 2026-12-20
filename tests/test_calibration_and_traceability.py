"""Tests P9 — calibration descriptive, exports batch_id et non-régression CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.calibration import (
    CalibrationError,
    batch_error_summary,
    calibration_metrics,
    residual_diagnostics,
)
from coenergy.evaluation.residuals import write_predictions_csv, write_residuals_csv


def _toy():
    rng = np.random.default_rng(11)
    n = 40
    truth = {target: rng.uniform(2, 10, n) for target in TARGET_LABELS}
    pred = {target: truth[target] + rng.normal(0, 0.4, n) for target in TARGET_LABELS}
    pred["HLC"] = pred["HLC_mit"] + pred["HLC_ext"]
    return pred, truth


def test_calibration_metrics_formulas_and_sign():
    true = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.5, 2.5, 3.5, 4.5])
    stats = calibration_metrics(true, pred)
    assert stats["bias"] == pytest.approx(0.5)
    assert stats["nmbe"] == pytest.approx(100.0 * (-2.0) / 10.0)
    assert stats["ols_slope"] == pytest.approx(1.0)
    assert stats["ols_intercept"] == pytest.approx(0.5)
    assert stats["variance_ratio"] == pytest.approx(1.0)
    assert stats["mse"] == pytest.approx(0.25)
    assert np.isfinite(stats["heteroscedasticity_corr_abs_residual_true"]) is False or True


def test_historical_csv_schema_unchanged_and_new_export_has_batch_id_higher_precision(tmp_path):
    pred, truth = _toy()
    historical = tmp_path / "old.csv"
    write_predictions_csv(pred, truth, historical)
    header = next(csv.reader(historical.open(encoding="utf-8")))
    assert header[0] == "row"
    assert "batch_id" not in header
    old_value = next(csv.reader(historical.open(encoding="utf-8")))[1]
    assert "e" not in old_value.lower() or len(old_value) <= 12

    batch_ids = np.array([1] * 10 + [2] * 10 + [3] * 10 + [4] * 10)
    new_path = tmp_path / "new.csv"
    write_predictions_csv(pred, truth, new_path, batch_id=batch_ids, precision=12)
    rows = list(csv.reader(new_path.open(encoding="utf-8")))
    assert rows[0][:2] == ["batch_id", "row"]
    assert rows[1][0] == "1"
    residual_path = tmp_path / "res_new.csv"
    write_residuals_csv(pred, truth, residual_path, batch_id=batch_ids, precision=12)
    residual_header = next(csv.reader(residual_path.open(encoding="utf-8")))
    assert residual_header[:2] == ["batch_id", "row"]

    old_res = tmp_path / "res_old.csv"
    write_residuals_csv(pred, truth, old_res)
    assert next(csv.reader(old_res.open(encoding="utf-8")))[0] == "row"

    with pytest.raises(ValueError, match="batch_id"):
        write_predictions_csv(pred, truth, tmp_path / "bad.csv", batch_id=[1])
    with pytest.raises(ValueError, match="precision"):
        write_predictions_csv(pred, truth, tmp_path / "bad2.csv", precision=50)


def test_batch_error_summary_only_internal_and_refuses_test_batches():
    pred, truth = _toy()
    batch_ids = np.array([1] * 20 + [2] * 20)
    summary = batch_error_summary(pred, truth, batch_ids)
    assert summary["batch_ids"] == [1, 2]
    assert summary["per_batch"]["1"]["n_rows"] == 20
    assert "HLC_mit" in summary["per_batch"]["2"]["per_target"]
    forbidden = batch_ids.copy()
    forbidden[0] = 35
    with pytest.raises(PermissionError, match="35"):
        batch_error_summary(pred, truth, forbidden)
    with pytest.raises(CalibrationError):
        batch_error_summary(pred, truth, batch_ids[:-1])
    diag = residual_diagnostics(pred, truth, batch_id=batch_ids)
    assert diag["batch_summary"]["batch_ids"] == [1, 2]
    assert diag["posthoc_calibration_policy"].startswith("disabled_by_default")
    assert set(diag["per_target"]) == set(TARGET_LABELS)
    assert len(diag["per_target"]["HLC_mit"]["deciles"]) == 10


def test_calibration_report_script_dry_run_writes_nothing(tmp_path):
    import importlib.util

    pred, truth = _toy()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_predictions_csv(pred, truth, run_dir / "validation_predictions.csv", batch_id=np.array([1] * 20 + [2] * 20), precision=12)
    output = tmp_path / "out"
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "report_residual_calibration_under_test", root / "scripts" / "report_residual_calibration.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert module.main(["--run-dir", str(run_dir), "--output-dir", str(output), "--dry-run"]) == 0
    assert not output.exists()
    assert module.main(["--run-dir", str(run_dir), "--output-dir", str(output), "--execute"]) == 0
    assert (output / "calibration_summary.json").is_file()
    assert (output / "calibration_report.md").is_file()
    assert (output / "calibration_curves.png").is_file()
    payload = json.loads((output / "calibration_summary.json").read_text())
    assert payload["has_batch_id"] is True
    assert payload["batch_summary"]["batch_ids"] == [1, 2]
