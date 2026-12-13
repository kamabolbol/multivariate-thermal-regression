"""Garanties de verrouillage du jeu de test pour tous les inspecteurs."""

from __future__ import annotations

import pytest

from coenergy.data.schema import TEST_BATCHES
from coenergy.quality.inspectors.data import DataQualityInspector
from coenergy.quality.inspectors.dataset import DatasetIntegrityInspector
from coenergy.quality.inspectors.features import FeatureQualityInspector
from coenergy.quality.inspectors.preprocessing import PreprocessingInspector
from coenergy.quality.types import Status


def test_test_batches_are_exactly_35_to_40() -> None:
    assert TEST_BATCHES == [35, 36, 37, 38, 39, 40]


def test_data_inspector_refuses_test_batch() -> None:
    report = DataQualityInspector().inspect([35], loader=lambda _: None)
    result = next(item for item in report.results if item.spec.rule_id == "DQ-011")
    assert result.status == Status.FAIL


def test_feature_inspector_refuses_test_batch(tmp_path) -> None:
    report = FeatureQualityInspector().inspect([36], root=tmp_path)
    result = next(item for item in report.results if item.spec.rule_id == "FQ-011")
    assert result.status == Status.FAIL


def test_dataset_inspector_refuses_test_batch(tmp_path) -> None:
    report = DatasetIntegrityInspector().inspect(
        tmp_path, [37], layers=("raw",), compare_layers=False
    )
    result = next(item for item in report.results if item.spec.rule_id == "DS-008")
    assert result.status == Status.FAIL


def test_preprocessing_inspector_refuses_test_batch(tmp_path) -> None:
    report = PreprocessingInspector().inspect(
        root=tmp_path,
        batch_ids=[38],
        scaler_path=tmp_path / "absent.json",
        verify_transformation=False,
    )
    result = next(item for item in report.results if item.spec.rule_id == "PP-009")
    assert result.status == Status.FAIL


@pytest.mark.parametrize("batch_id", TEST_BATCHES)
def test_no_inspector_silently_accepts_test_ids(batch_id) -> None:
    report = DatasetIntegrityInspector().inspect(
        "/nonexistent", [batch_id], layers=("raw",), compare_layers=False
    )
    assert report.decision.value == "FAIL"
