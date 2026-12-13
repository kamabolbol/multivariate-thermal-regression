"""Adaptateur Airflow optionnel.

Aucune dependance n'est ajoutee au projet : ``airflow`` est importe uniquement
lors de la construction effective de la tache. Le callable sous-jacent est un
simple appel au moteur CQAF, testable sans Airflow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from coenergy.quality.engine import QualityEngine
from coenergy.quality.types import InspectionReport


def quality_gate_callable(
    engine: QualityEngine,
    stage: str,
    report_loader: Callable[[], Sequence[InspectionReport | dict[str, Any]]],
) -> Callable[[], dict[str, Any]]:
    """Construit un callable pur qui leve si la porte est bloquante."""

    def _gate() -> dict[str, Any]:
        reports = list(report_loader())
        decision = engine.assess(stage, reports, raise_on_fail=True)
        return decision.to_dict()

    _gate.__name__ = f"cqaf_gate_{stage}"
    return _gate


def airflow_quality_task(
    engine: QualityEngine,
    stage: str,
    report_loader: Callable[[], Sequence[InspectionReport | dict[str, Any]]],
    *,
    task_id: str | None = None,
):
    """Retourne une tache Airflow, ou leve si Airflow n'est pas installe."""

    try:
        from airflow.decorators import task
    except ImportError as exc:
        raise RuntimeError(
            "Airflow n'est pas installe. Utiliser quality_gate_callable ou la CLI CQAF."
        ) from exc

    callable_gate = quality_gate_callable(engine, stage, report_loader)
    callable_gate.__name__ = task_id or callable_gate.__name__
    return task(callable_gate)


__all__ = ["airflow_quality_task", "quality_gate_callable"]
