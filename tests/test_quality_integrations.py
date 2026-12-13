"""Tests des adaptateurs optionnels : coeur sans dependance, adaptateurs injectables."""

from __future__ import annotations

import subprocess
import sys

import pytest

from coenergy.quality.engine import QualityEngine
from coenergy.quality.integrations.airflow import quality_gate_callable
from coenergy.quality.integrations.streamlit import render_quality_center
from coenergy.quality.registry import default_registry
from coenergy.quality.types import (
    Domain,
    InspectionReport,
    QualityGateError,
    RuleResult,
    Status,
)


def _data_report(status: Status = Status.PASS) -> InspectionReport:
    registry = default_registry()
    results = [
        RuleResult(spec, status if spec.rule_id == "DQ-005" else Status.PASS)
        for spec in registry.by_domain(Domain.DATA)
    ]
    return InspectionReport(
        inspection_id="cqaf-airflow",
        domain=Domain.DATA,
        target="fixture",
        results=results,
    )


def test_core_import_does_not_import_optional_tools() -> None:
    code = (
        "import sys, coenergy.quality; "
        "print('airflow' in sys.modules, 'streamlit' in sys.modules, 'mlflow' in sys.modules)"
    )
    output = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert output == "False False False"


def test_quality_gate_callable_passes_and_returns_dict(tmp_path) -> None:
    engine = QualityEngine(report_root=tmp_path)
    gate = quality_gate_callable(engine, "data_ingestion", lambda: [_data_report()])
    payload = gate()
    assert payload["decision"] == "PASS"
    assert payload["can_proceed"] is True


def test_quality_gate_callable_raises_on_failure(tmp_path) -> None:
    engine = QualityEngine(report_root=tmp_path)
    gate = quality_gate_callable(engine, "data_ingestion", lambda: [_data_report(Status.FAIL)])
    with pytest.raises(QualityGateError):
        gate()


class _FakeStreamlit:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def title(self, value):
        self.calls.append(("title", value))

    def caption(self, value):
        self.calls.append(("caption", value))

    def info(self, value):
        self.calls.append(("info", value))

    def metric(self, label, value):
        self.calls.append(("metric", (label, value)))

    def columns(self, count):
        return [self for _ in range(count)]

    def subheader(self, value):
        self.calls.append(("subheader", value))

    def dataframe(self, value, **kwargs):
        self.calls.append(("dataframe", value))

    def selectbox(self, label, options):
        self.calls.append(("selectbox", options))
        return options[0]

    def json(self, value):
        self.calls.append(("json", value))


def test_streamlit_adapter_renders_history_without_import(tmp_path) -> None:
    engine = QualityEngine(report_root=tmp_path)
    engine.save(_data_report())
    fake = _FakeStreamlit()
    payload = render_quality_center(engine, st=fake)
    assert payload["count"] == 1
    assert any(call[0] == "title" for call in fake.calls)
    assert any(call[0] == "json" for call in fake.calls)
