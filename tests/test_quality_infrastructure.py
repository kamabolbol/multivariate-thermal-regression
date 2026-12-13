"""Tests de l'inspecteur d'infrastructure."""

from __future__ import annotations

from coenergy.quality.inspectors.infrastructure import InfrastructureInspector
from coenergy.quality.types import Status


def test_all_infrastructure_rules_are_evaluated(tmp_path) -> None:
    report = InfrastructureInspector().inspect(root=tmp_path, measure_duration=False)
    ids = {result.spec.rule_id for result in report.results}
    assert ids == {f"IN-{index:03d}" for index in range(1, 13)}


def test_ram_and_disk_are_measured(tmp_path) -> None:
    report = InfrastructureInspector().inspect(root=tmp_path, measure_duration=False)
    by_id = {result.spec.rule_id: result for result in report.results}
    assert by_id["IN-002"].observed["free_gib"] >= 0
    assert by_id["IN-005"].observed["free_gib"] >= 0
    assert by_id["IN-002"].status in {Status.PASS, Status.FAIL}


def test_network_is_not_a_blocker(tmp_path) -> None:
    report = InfrastructureInspector().inspect(root=tmp_path, measure_duration=False)
    result = next(item for item in report.results if item.spec.rule_id == "IN-011")
    assert result.status == Status.NOT_APPLICABLE
