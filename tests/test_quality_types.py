"""Tests unitaires du vocabulaire et des garanties de decision CQAF."""

from __future__ import annotations

import json

import pytest

from coenergy.quality.types import (
    Decision,
    Domain,
    InspectionReport,
    RuleResult,
    RuleSpec,
    Severity,
    Status,
)


def _spec(rule_id: str, severity: Severity, mandatory: bool) -> RuleSpec:
    return RuleSpec(
        rule_id=rule_id,
        domain=Domain.DATA,
        name=f"Regle {rule_id}",
        description="Regle de test",
        severity=severity,
        mandatory=mandatory,
        stages=("training",),
        expected="conforme",
    )


def _report(results: list[RuleResult]) -> InspectionReport:
    return InspectionReport(
        inspection_id="cqaf-test",
        domain=Domain.DATA,
        target="fixture",
        results=results,
        project_version="test",
        batch_scope=[1],
    )


def test_status_distinguishes_skipped_from_pass() -> None:
    assert Status.PASS != Status.SKIPPED
    assert Status.WARNING.is_issue
    assert Status.FAIL.is_issue
    assert not Status.SKIPPED.is_issue


def test_severity_weights_are_ordered() -> None:
    weights = [severity.weight for severity in Severity]
    assert weights == sorted(weights, reverse=True)


def test_mandatory_fail_blocks_even_with_high_score() -> None:
    passing = [
        RuleResult(_spec(f"P-{index}", Severity.CRITICAL, True), Status.PASS, observed=index)
        for index in range(10)
    ]
    failing = RuleResult(_spec("F-1", Severity.LOW, True), Status.FAIL, message="echec")
    report = _report(passing + [failing])
    assert report.quality_score is not None and report.quality_score > 80
    assert report.decision == Decision.FAIL


def test_warning_is_not_blocking() -> None:
    report = _report(
        [
            RuleResult(_spec("P-1", Severity.CRITICAL, True), Status.PASS),
            RuleResult(_spec("W-1", Severity.MEDIUM, True), Status.WARNING),
        ]
    )
    assert report.decision == Decision.WARNING


def test_non_mandatory_fail_is_warning_decision() -> None:
    report = _report([RuleResult(_spec("F-2", Severity.HIGH, False), Status.FAIL)])
    assert report.decision == Decision.WARNING


def test_skipped_mandatory_is_not_a_pass() -> None:
    report = _report([RuleResult(_spec("S-1", Severity.HIGH, True), Status.SKIPPED)])
    assert report.decision == Decision.WARNING


def test_content_hash_is_stable_and_ignores_timestamp() -> None:
    spec = _spec("DQ-001", Severity.CRITICAL, True)
    first = _report([RuleResult(spec, Status.PASS, observed={"ok": True})])
    second = _report([RuleResult(spec, Status.PASS, observed={"ok": True})])
    assert first.content_hash == second.content_hash
    changed = _report([RuleResult(spec, Status.FAIL, observed={"ok": False})])
    assert changed.content_hash != first.content_hash


def test_report_serialisation_is_json_safe() -> None:
    result = RuleResult(
        _spec("DQ-001", Severity.CRITICAL, True),
        Status.PASS,
        observed={"numpy_like": type("Array", (), {"tolist": lambda self: [1, 2]})()},
    )
    payload = _report([result]).to_dict()
    text = json.dumps(payload)
    assert "numpy_like" in text
    assert payload["decision"] == "PASS"
    assert payload["counts"]["pass"] == 1


def test_report_dict_contains_required_fields() -> None:
    payload = _report([RuleResult(_spec("DQ-001", Severity.CRITICAL, True), Status.PASS)]).to_dict()
    for key in (
        "inspection_id",
        "created_at",
        "cqaf_version",
        "project_version",
        "domain",
        "target",
        "counts",
        "decision",
        "quality_score",
        "content_hash",
        "results",
    ):
        assert key in payload
    assert payload["results"][0]["rule_id"] == "DQ-001"
    assert payload["results"][0]["severity"] == "CRITICAL"


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(ValueError):
        RuleSpec(
            "X-1",
            Domain.DATA,
            "x",
            "x",
            Severity.LOW,
            stages=("unknown_stage",),
        )
