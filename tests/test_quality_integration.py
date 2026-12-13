"""Tests d'integration CQAF sur un batch reel non verrouille (1-34)."""

from __future__ import annotations

from pathlib import Path

import pytest

from coenergy.quality import QualityEngine
from coenergy.quality.types import Status

BATCH_DIR = Path(__file__).resolve().parents[1] / "Batchs"
FEATURE_ROOT = (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "features" / "features_30_v002"
)


def _result(report, rule_id):
    return next(result for result in report.results if result.spec.rule_id == rule_id)


@pytest.mark.skipif(not (BATCH_DIR / "batch_1.pt").is_file(), reason="batch 1 absent")
def test_real_batch_one_passes_critical_data_checks() -> None:
    report = QualityEngine().data(batch_ids=[1], sample_size=2000)
    assert _result(report, "DQ-005").status == Status.PASS
    assert _result(report, "DQ-007").status == Status.PASS
    assert _result(report, "DQ-008").status == Status.PASS
    assert _result(report, "DQ-011").status == Status.PASS
    assert 1 in report.batch_scope


@pytest.mark.skipif(
    not (FEATURE_ROOT / "raw" / "part-batch_01.parquet").is_file(),
    reason="partitions materialisees absentes",
)
def test_real_dataset_one_is_consistent_across_layers() -> None:
    report = QualityEngine().dataset(
        root=FEATURE_ROOT,
        batch_ids=[1],
        layers=("raw", "normalized"),
        verify_hashes=False,
    )
    assert _result(report, "DS-001").status == Status.PASS
    assert _result(report, "DS-004").status == Status.PASS
    assert _result(report, "DS-012").status == Status.PASS


@pytest.mark.skipif(
    not (FEATURE_ROOT / "raw" / "part-batch_01.parquet").is_file(),
    reason="partitions materialisees absentes",
)
def test_real_features_pass_contract_and_finiteness() -> None:
    report = QualityEngine().features(batch_ids=[1], sample_size=1000)
    assert _result(report, "FQ-001").status == Status.PASS
    assert _result(report, "FQ-005").status == Status.PASS
    assert _result(report, "FQ-006").status == Status.PASS
