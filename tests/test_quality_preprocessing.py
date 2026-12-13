"""Tests de l'inspecteur de preprocessing."""

from __future__ import annotations

import pytest

from coenergy.data.normalization import DEFAULT_SCALER_PATH
from coenergy.quality.inspectors.preprocessing import (
    DEFAULT_FEATURE_ROOT,
    PreprocessingInspector,
)
from coenergy.quality.types import Status


def _result(report, rule_id):
    return next(result for result in report.results if result.spec.rule_id == rule_id)


def test_missing_scaler_fails_and_skips_dependents(tmp_path) -> None:
    report = PreprocessingInspector().inspect(
        root=tmp_path,
        batch_ids=[1],
        scaler_path=tmp_path / "absent.json",
        verify_transformation=False,
    )
    assert _result(report, "PP-001").status == Status.FAIL
    assert _result(report, "PP-003").status == Status.SKIPPED
    assert _result(report, "PP-009").status == Status.SKIPPED
    assert report.decision.value == "FAIL"


def test_test_batch_is_rejected_before_any_transform(tmp_path) -> None:
    report = PreprocessingInspector().inspect(
        root=tmp_path,
        batch_ids=[35],
        scaler_path=tmp_path / "absent.json",
        verify_transformation=False,
    )
    assert _result(report, "PP-009").status == Status.FAIL


@pytest.mark.skipif(
    not DEFAULT_SCALER_PATH.is_file() or not DEFAULT_FEATURE_ROOT.is_dir(),
    reason="artefacts reels absents",
)
def test_real_scaler_and_normalized_layer_are_reproducible() -> None:
    report = PreprocessingInspector().inspect(
        root=DEFAULT_FEATURE_ROOT,
        batch_ids=[1, 2],
        sample_rows=500,
    )
    assert _result(report, "PP-001").status == Status.PASS
    assert _result(report, "PP-002").status == Status.PASS
    assert _result(report, "PP-003").status == Status.PASS
    assert _result(report, "PP-004").status == Status.PASS
    assert _result(report, "PP-007").status == Status.PASS
    assert _result(report, "PP-008").status == Status.PASS
    assert _result(report, "PP-009").status == Status.PASS
