"""Tests de persistance et de rendu des rapports CQAF."""

from __future__ import annotations

import json

import pytest

from coenergy.quality.registry import default_registry
from coenergy.quality.reporting import (
    FileStoreConflict,
    ReportStore,
    ReportStoreError,
    render_markdown,
)
from coenergy.quality.types import Domain, InspectionReport, RuleResult, Status


def _report(inspection_id: str, status: Status = Status.PASS) -> InspectionReport:
    spec = default_registry().get("DQ-001")
    result = RuleResult(spec, status, observed={"batch": 1}, message="test")
    return InspectionReport(
        inspection_id=inspection_id,
        domain=Domain.DATA,
        target="fixture",
        results=[result],
        project_version="test",
        batch_scope=[1],
    )


def test_save_creates_json_markdown_and_history(tmp_path) -> None:
    store = ReportStore(tmp_path)
    saved = store.save(_report("cqaf-one"))
    assert saved.json_path.is_file()
    assert saved.markdown_path.is_file()
    payload = json.loads(saved.json_path.read_text(encoding="utf-8"))
    assert payload["inspection_id"] == "cqaf-one"
    assert store.history()[0]["inspection_id"] == "cqaf-one"


def test_existing_report_is_never_overwritten(tmp_path) -> None:
    store = ReportStore(tmp_path)
    store.save(_report("cqaf-one"))
    with pytest.raises(FileStoreConflict):
        store.save(_report("cqaf-one"))


def test_markdown_separates_facts_interpretation_and_actions() -> None:
    text = render_markdown(_report("cqaf-two", Status.FAIL))
    for heading in (
        "## Provenance",
        "## Decision",
        "## Observations",
        "## Constats detailles",
        "## Interpretation",
        "## Recommandations",
        "## Reproductibilite",
    ):
        assert heading in text
    assert "Empreinte de contenu" in text


def test_load_and_find_by_id(tmp_path) -> None:
    store = ReportStore(tmp_path)
    store.save(_report("cqaf-a"))
    store.save(_report("cqaf-b"))
    assert store.load("cqaf-a")["inspection_id"] == "cqaf-a"
    records = store.find_by_id(["cqaf-b", "cqaf-a"])
    assert [record["inspection_id"] for record in records] == ["cqaf-b", "cqaf-a"]
    with pytest.raises(ReportStoreError):
        store.find_by_id(["missing"])


def test_latest_filters_by_domain(tmp_path) -> None:
    store = ReportStore(tmp_path)
    store.save(_report("cqaf-a"))
    latest = store.latest(domain="data", limit=1)
    assert latest[0]["inspection_id"] == "cqaf-a"
    assert store.latest(domain="model") == []


def test_missing_report_raises_clear_error(tmp_path) -> None:
    with pytest.raises(ReportStoreError):
        ReportStore(tmp_path).load("absent")
