"""Tests du moteur d'agregation et des portes qualite."""

from __future__ import annotations

import json

import pytest

from coenergy.quality.config import QualityConfigError
from coenergy.quality.engine import QualityEngine
from coenergy.quality.registry import default_registry
from coenergy.quality.types import (
    Decision,
    Domain,
    InspectionReport,
    QualityGateError,
    RuleResult,
    Status,
)


def _data_report(statuses: dict[str, Status]) -> InspectionReport:
    registry = default_registry()
    results = []
    for spec in registry.by_domain(Domain.DATA):
        status = statuses.get(spec.rule_id, Status.PASS)
        results.append(RuleResult(spec, status, observed={"fixture": spec.rule_id}))
    return InspectionReport(
        inspection_id="cqaf-data-test",
        domain=Domain.DATA,
        target="fixture",
        results=results,
        project_version="test",
        batch_scope=[1],
    )


@pytest.fixture(scope="module")
def engine(tmp_path_factory) -> QualityEngine:
    return QualityEngine(report_root=tmp_path_factory.mktemp("cqaf-reports"))


def test_all_pass_gate(engine) -> None:
    gate = engine.assess("data_ingestion", [_data_report({})])
    assert gate.decision == Decision.PASS
    assert gate.can_proceed


def test_mandatory_critical_failure_blocks(engine) -> None:
    gate = engine.assess("data_ingestion", [_data_report({"DQ-005": Status.FAIL})])
    assert gate.decision == Decision.FAIL
    assert "DQ-005" in gate.blocking_rules
    assert not gate.can_proceed


def test_warning_never_blocks(engine) -> None:
    report = _data_report({"DQ-009": Status.WARNING})
    gate = engine.assess("data_ingestion", [report])
    assert gate.decision == Decision.WARNING
    assert "DQ-009" in gate.warning_rules
    assert gate.can_proceed


def test_non_mandatory_failure_is_warning_when_policy_allows(engine) -> None:
    gate = engine.assess("data_ingestion", [_data_report({"DQ-009": Status.FAIL})])
    assert gate.decision == Decision.WARNING
    assert "DQ-009" in gate.warning_rules
    assert gate.can_proceed


def test_skipped_mandatory_blocks_when_policy_requires(engine) -> None:
    gate = engine.assess("data_ingestion", [_data_report({"DQ-001": Status.SKIPPED})])
    assert gate.decision == Decision.FAIL
    assert "DQ-001" in gate.blocking_rules


def test_missing_rule_result_is_treated_as_skipped(engine) -> None:
    report = _data_report({})
    report.results = [result for result in report.results if result.spec.rule_id != "DQ-008"]
    gate = engine.assess("data_ingestion", [report])
    assert gate.decision == Decision.FAIL
    assert "DQ-008" in gate.blocking_rules


def test_score_never_hides_critical_failure(engine) -> None:
    report = _data_report({"DQ-005": Status.FAIL})
    assert report.quality_score is not None and report.quality_score > 50
    gate = engine.assess("data_ingestion", [report])
    assert gate.decision == Decision.FAIL


def test_gate_accepts_archived_dict_reports(engine) -> None:
    payload = json.loads(_data_report({}).to_json())
    payload = json.dumps(payload)
    gate = engine.assess("data_ingestion", [json.loads(payload)])
    assert gate.decision == Decision.PASS


def test_gate_raise_on_fail(engine) -> None:
    with pytest.raises(QualityGateError):
        engine.assess(
            "data_ingestion",
            [_data_report({"DQ-005": Status.FAIL})],
            raise_on_fail=True,
        )


def test_no_relevant_report_warns(engine) -> None:
    gate = engine.assess("evaluation", [])
    assert gate.decision == Decision.WARNING
    assert not gate.blocking_rules


def test_unknown_stage_is_rejected(engine) -> None:
    with pytest.raises(QualityConfigError):
        engine.assess("unknown", [])
