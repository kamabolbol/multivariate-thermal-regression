"""Tests de l'inspecteur de donnees brutes sur fixtures synthetiques."""

from __future__ import annotations

from dataclasses import replace

from coenergy.quality.inspectors.data import DataQualityInspector
from coenergy.quality.types import Status


def _inspect(batch, **kwargs):
    inspector = DataQualityInspector()
    return inspector.inspect(
        kwargs.pop("batch_ids", [1]),
        loader=lambda _batch_id: batch,
        expected_t=kwargs.pop("expected_t", 5),
        expected_n=kwargs.pop("expected_n", 4),
        sample_size=kwargs.pop("sample_size", None),
        **kwargs,
    )


def _result(report, rule_id):
    return next(result for result in report.results if result.spec.rule_id == rule_id)


def test_valid_synthetic_batch_has_no_critical_failure(synthetic_batch) -> None:
    report = _inspect(synthetic_batch)
    assert not [result for result in report.results if result.status == Status.FAIL]
    assert _result(report, "DQ-008").status == Status.PASS


def test_hlc_constraint_violation_fails(synthetic_batch) -> None:
    broken = replace(synthetic_batch, HLC=synthetic_batch.HLC + 1.0)
    report = _inspect(broken)
    assert _result(report, "DQ-008").status == Status.FAIL


def test_nan_value_fails(synthetic_batch) -> None:
    temperature = synthetic_batch.indoor_temperature.clone()
    temperature[0, 0] = float("nan")
    broken = replace(synthetic_batch, indoor_temperature=temperature)
    report = _inspect(broken)
    assert _result(report, "DQ-005").status == Status.FAIL


def test_negative_target_fails(synthetic_batch) -> None:
    hb = synthetic_batch.Hb.clone()
    hb[0, 0] = -1.0
    broken = replace(
        synthetic_batch,
        Hb=hb,
        HLC=hb.sum(dim=1),
    )
    report = _inspect(broken)
    assert _result(report, "DQ-007").status == Status.FAIL


def test_missing_attribute_fails(synthetic_batch) -> None:
    broken = replace(synthetic_batch)
    del broken.HLC
    report = _inspect(broken)
    assert _result(report, "DQ-002").status == Status.FAIL


def test_wrong_shape_fails(synthetic_batch) -> None:
    broken = replace(synthetic_batch, indoor_U=synthetic_batch.indoor_U[:2])
    report = _inspect(broken)
    assert _result(report, "DQ-003").status == Status.FAIL


def test_load_error_fails_dataset_rule() -> None:
    inspector = DataQualityInspector()
    calls = []

    def loader(batch_id):
        calls.append(batch_id)
        raise FileNotFoundError("absent")

    report = inspector.inspect([1], loader=loader, expected_t=5, expected_n=4)
    assert _result(report, "DQ-001").status == Status.FAIL
    assert calls == [1]


def test_test_batches_are_never_loaded(synthetic_batch) -> None:
    inspector = DataQualityInspector()
    calls = []

    def loader(batch_id):
        calls.append(batch_id)
        return synthetic_batch

    report = inspector.inspect([35], loader=loader, expected_t=5, expected_n=4)
    assert _result(report, "DQ-011").status == Status.FAIL
    assert calls == []


def test_explicit_test_access_is_flagged_as_warning(synthetic_batch) -> None:
    report = _inspect(synthetic_batch, batch_ids=[35], allow_test=True)
    assert _result(report, "DQ-011").status == Status.WARNING


def test_batch_size_mismatch_is_signalled(synthetic_batch) -> None:
    report = _inspect(synthetic_batch, expected_n=5)
    assert _result(report, "DQ-010").status == Status.WARNING


def test_constant_series_is_documented_not_failed(synthetic_batch) -> None:
    report = _inspect(synthetic_batch)
    assert _result(report, "DQ-006").status == Status.WARNING
