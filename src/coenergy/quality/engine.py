"""Moteur d'orchestration CQAF.

Le moteur ne depend ni de Streamlit, ni d'Airflow, ni de MLflow : il compose
des inspecteurs independants, agrege leurs rapports et applique les portes de
qualite configurees.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coenergy.quality.config import QualityConfig
from coenergy.quality.inspectors.data import DataQualityInspector
from coenergy.quality.inspectors.dataset import DatasetIntegrityInspector
from coenergy.quality.inspectors.features import FeatureQualityInspector
from coenergy.quality.inspectors.infrastructure import InfrastructureInspector
from coenergy.quality.inspectors.mlflow import MlflowQualityInspector
from coenergy.quality.inspectors.model import ModelQualityInspector
from coenergy.quality.inspectors.preprocessing import PreprocessingInspector
from coenergy.quality.registry import RuleRegistry
from coenergy.quality.reporting import ReportStore, SavedReport
from coenergy.quality.types import (
    Decision,
    Domain,
    GateDecision,
    InspectionReport,
    QualityGateError,
    Status,
)

INSPECTORS = {
    Domain.DATA: DataQualityInspector,
    Domain.FEATURE: FeatureQualityInspector,
    Domain.DATASET: DatasetIntegrityInspector,
    Domain.PREPROCESSING: PreprocessingInspector,
    Domain.MODEL: ModelQualityInspector,
    Domain.MLFLOW: MlflowQualityInspector,
    Domain.INFRASTRUCTURE: InfrastructureInspector,
}


class QualityEngine:
    """Point d'entree unique pour executer et agreger les inspections."""

    def __init__(
        self,
        config: QualityConfig | None = None,
        *,
        report_root: str | Path | None = None,
    ) -> None:
        self.config = config or QualityConfig.load()
        self.registry: RuleRegistry = self.config.registry()
        root = Path(report_root) if report_root is not None else self.config.report_root
        self.store = ReportStore(root, history_file=self.config.history_file)

    # ------------------------------------------------------------------
    def inspector(self, domain: Domain | str):
        domain = Domain(domain) if isinstance(domain, str) else domain
        try:
            factory = INSPECTORS[domain]
        except KeyError as exc:
            raise ValueError(f"Domaine inconnu : {domain}") from exc
        return factory(self.config, registry=self.registry)

    def inspect(self, domain: Domain | str, **kwargs: Any) -> InspectionReport:
        return self.inspector(domain).inspect(**kwargs)

    def data(self, **kwargs: Any) -> InspectionReport:
        return self.inspect(Domain.DATA, **kwargs)

    def features(self, **kwargs: Any) -> InspectionReport:
        return self.inspect(Domain.FEATURE, **kwargs)

    def dataset(self, **kwargs: Any) -> InspectionReport:
        return self.inspect(Domain.DATASET, **kwargs)

    def preprocessing(self, **kwargs: Any) -> InspectionReport:
        return self.inspect(Domain.PREPROCESSING, **kwargs)

    def model(self, **kwargs: Any) -> InspectionReport:
        return self.inspect(Domain.MODEL, **kwargs)

    def mlflow(self, **kwargs: Any) -> InspectionReport:
        return self.inspect(Domain.MLFLOW, **kwargs)

    def infrastructure(self, **kwargs: Any) -> InspectionReport:
        return self.inspect(Domain.INFRASTRUCTURE, **kwargs)

    # ------------------------------------------------------------------
    def save(self, report: InspectionReport) -> SavedReport:
        return self.store.save(report)

    def run(
        self,
        domain: Domain | str,
        *,
        save: bool = True,
        **kwargs: Any,
    ) -> tuple[InspectionReport, SavedReport | None]:
        report = self.inspect(domain, **kwargs)
        return report, (self.save(report) if save else None)

    def assess(
        self,
        stage: str,
        reports: Sequence[InspectionReport | dict[str, Any]],
        *,
        raise_on_fail: bool = False,
    ) -> GateDecision:
        """Agrege des rapports et applique la politique de l'etape.

        Un FAIL obligatoire bloque. Un WARNING n'est jamais bloquant, sauf
        politique explicite ``fail_on_any_fail`` pour les FAIL non obligatoires.
        Un SKIPPED obligatoire bloque si ``fail_on_skipped_mandatory``.
        """

        policy = self.config.stage_policy(stage)
        allowed = set(policy.domains)
        relevant = [report for report in reports if _domain(report) in allowed]
        if not relevant:
            decision = GateDecision(
                stage=stage,
                decision=Decision.WARNING,
                report_ids=[],
                blocking_rules=[],
                warning_rules=[],
                skipped_rules=[],
                reasons=["Aucun rapport ne couvre les domaines de cette etape."],
            )
            if raise_on_fail and decision.decision == Decision.FAIL:
                raise QualityGateError(decision)
            return decision

        blocking: list[str] = []
        warnings: list[str] = []
        skipped: list[str] = []
        reasons: list[str] = []
        report_ids = [_inspection_id(report) for report in relevant]

        covered: set[tuple[str, str]] = set()
        for report in relevant:
            domain = _domain(report)
            for result in _results(report):
                rule_id = result["rule_id"]
                covered.add((domain, rule_id))
                status = result["status"]
                mandatory = bool(result["mandatory"])
                if status == Status.FAIL.value:
                    if mandatory or policy.fail_on_any_fail:
                        blocking.append(rule_id)
                    else:
                        warnings.append(rule_id)
                elif status == Status.WARNING.value:
                    warnings.append(rule_id)
                elif status == Status.SKIPPED.value:
                    skipped.append(rule_id)
                    if mandatory and policy.fail_on_skipped_mandatory:
                        blocking.append(rule_id)
                elif status in (Status.NOT_APPLICABLE.value, Status.PASS.value):
                    continue

        # Regles obligatoires du domaine non evaluees du tout pour cette etape.
        for domain in allowed:
            for spec in self.registry.by_domain(domain):
                if stage not in spec.stages:
                    continue
                if (domain.value, spec.rule_id) in covered:
                    continue
                skipped.append(spec.rule_id)
                if spec.mandatory and policy.fail_on_skipped_mandatory:
                    blocking.append(spec.rule_id)

        blocking = _dedupe(blocking)
        warnings = _dedupe([rule for rule in warnings if rule not in blocking])
        skipped = _dedupe([rule for rule in skipped if rule not in blocking])

        if blocking:
            decision = Decision.FAIL
            reasons.append("Regles bloquantes en echec ou non evaluees : " + ", ".join(blocking))
        elif warnings:
            decision = Decision.WARNING
            reasons.append("Avertissements non bloquants : " + ", ".join(warnings))
        else:
            decision = Decision.PASS
            reasons.append("Toutes les regles obligatoires applicables sont satisfaites.")

        gate = GateDecision(
            stage=stage,
            decision=decision,
            report_ids=report_ids,
            blocking_rules=blocking,
            warning_rules=warnings,
            skipped_rules=skipped,
            reasons=reasons,
        )
        if raise_on_fail and decision == Decision.FAIL:
            raise QualityGateError(gate)
        return gate

    def latest_reports(self, *, stage_domains: Sequence[Domain] | None = None) -> list[dict]:
        records = self.store.history()
        if stage_domains:
            allowed = {domain.value for domain in stage_domains}
            records = [record for record in records if record.get("domain") in allowed]
        latest: dict[str, dict] = {}
        for record in sorted(records, key=lambda item: item.get("created_at", "")):
            latest[record.get("domain", "")] = record
        return list(latest.values())


def _domain(report: InspectionReport | dict[str, Any]) -> Domain:
    value = report.domain if isinstance(report, InspectionReport) else report.get("domain")
    return value if isinstance(value, Domain) else Domain(str(value))


def _inspection_id(report: InspectionReport | dict[str, Any]) -> str:
    return (
        report.inspection_id
        if isinstance(report, InspectionReport)
        else str(report.get("inspection_id"))
    )


def _results(report: InspectionReport | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(report, InspectionReport):
        return [
            {
                "rule_id": result.spec.rule_id,
                "status": result.status.value,
                "mandatory": result.spec.mandatory,
            }
            for result in report.results
        ]
    return [
        {
            "rule_id": str(result.get("rule_id")),
            "status": str(result.get("status")),
            "mandatory": bool(result.get("mandatory")),
        }
        for result in report.get("results", [])
    ]


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


__all__ = ["INSPECTORS", "QualityEngine"]
