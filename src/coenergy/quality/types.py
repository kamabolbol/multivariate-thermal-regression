"""Types fondamentaux du CoEnergy Quality Assurance Framework (CQAF).

Le module ne depend d'aucun inspecteur : il definit le vocabulaire commun
(severites, statuts, resultats, rapports) utilise par tout le sous-systeme.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

CQAF_VERSION = "1.0.0"


class Severity(str, Enum):
    """Gravite d'une regle, independante de son resultat."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

    @property
    def weight(self) -> float:
        return {"CRITICAL": 4.0, "HIGH": 3.0, "MEDIUM": 2.0, "LOW": 1.0}[self.value]


class Status(str, Enum):
    """Resultat d'evaluation d'une regle.

    ``SKIPPED`` et ``NOT_APPLICABLE`` ne sont jamais equivalents a ``PASS``.
    """

    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"
    NOT_APPLICABLE = "NOT_APPLICABLE"

    @property
    def is_issue(self) -> bool:
        return self in (Status.WARNING, Status.FAIL)


class Decision(str, Enum):
    """Decision de passage d'une etape de pipeline."""

    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"


class Domain(str, Enum):
    """Domaines d'inspection couverts par CQAF."""

    DATA = "data"
    FEATURE = "feature"
    DATASET = "dataset"
    PREPROCESSING = "preprocessing"
    MODEL = "model"
    MLFLOW = "mlflow"
    INFRASTRUCTURE = "infrastructure"


STAGES: tuple[str, ...] = (
    "data_ingestion",
    "feature_materialization",
    "dataset_materialization",
    "preprocessing",
    "training",
    "evaluation",
    "release",
    "monitoring",
)


@dataclass(frozen=True)
class RuleSpec:
    """Definition immuable et auditable d'une regle."""

    rule_id: str
    domain: Domain
    name: str
    description: str
    severity: Severity
    mandatory: bool = False
    stages: tuple[str, ...] = ()
    expected: str = ""
    rationale: str = ""

    def __post_init__(self) -> None:
        if not self.rule_id or not self.rule_id.strip():
            raise ValueError("rule_id vide")
        unknown = [stage for stage in self.stages if stage not in STAGES]
        if unknown:
            raise ValueError(f"{self.rule_id}: etapes inconnues {unknown}")


@dataclass(frozen=True)
class RuleResult:
    """Resultat d'une regle, avec observation, preuve et action recommandee."""

    spec: RuleSpec
    status: Status
    observed: Any = None
    message: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    affected: dict[str, Any] = field(default_factory=dict)
    action: str = ""
    duration_ms: float = 0.0
    evaluated_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    @property
    def is_blocking_candidate(self) -> bool:
        return self.status == Status.FAIL and self.spec.mandatory

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.spec.rule_id,
            "domain": self.spec.domain.value,
            "name": self.spec.name,
            "severity": self.spec.severity.value,
            "mandatory": self.spec.mandatory,
            "stages": list(self.spec.stages),
            "status": self.status.value,
            "observed": _jsonable(self.observed),
            "expected": self.spec.expected,
            "message": self.message,
            "evidence": _jsonable(self.evidence),
            "affected": _jsonable(self.affected),
            "action": self.action,
            "duration_ms": round(self.duration_ms, 3),
            "evaluated_at": self.evaluated_at,
        }


@dataclass
class InspectionReport:
    """Rapport complet, serialisable et historisable."""

    inspection_id: str
    domain: Domain
    target: str
    results: list[RuleResult]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    cqaf_version: str = CQAF_VERSION
    project_version: str = "unknown"
    dataset_version: str | None = None
    dataset_hash: str | None = None
    feature_version: str | None = None
    batch_scope: list[int] = field(default_factory=list)
    stage: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def counts(self) -> dict[str, int]:
        counts = {
            "pass": 0,
            "warning": 0,
            "fail": 0,
            "skipped": 0,
            "not_applicable": 0,
            "total": len(self.results),
        }
        mapping = {
            Status.PASS: "pass",
            Status.WARNING: "warning",
            Status.FAIL: "fail",
            Status.SKIPPED: "skipped",
            Status.NOT_APPLICABLE: "not_applicable",
        }
        for result in self.results:
            counts[mapping[result.status]] += 1
        return counts

    @property
    def findings(self) -> list[RuleResult]:
        return [result for result in self.results if result.status.is_issue]

    @property
    def quality_score(self) -> float | None:
        """Score supplementaire, jamais utilise pour masquer un FAIL."""

        evaluated = [
            result
            for result in self.results
            if result.status in (Status.PASS, Status.WARNING, Status.FAIL)
        ]
        if not evaluated:
            return None
        total_weight = 0.0
        earned = 0.0
        for result in evaluated:
            weight = result.spec.severity.weight
            total_weight += weight
            if result.status == Status.PASS:
                earned += weight
            elif result.status == Status.WARNING:
                earned += 0.5 * weight
        return round(100.0 * earned / total_weight, 2)

    @property
    def decision(self) -> Decision:
        """Decision par defaut : tout FAIL mandatory bloque, sinon warning."""

        if any(result.is_blocking_candidate for result in self.results):
            return Decision.FAIL
        if any(
            result.status == Status.FAIL
            or result.status == Status.WARNING
            or (result.status == Status.SKIPPED and result.spec.mandatory)
            for result in self.results
        ):
            return Decision.WARNING
        return Decision.PASS

    @property
    def content_hash(self) -> str:
        """Empreinte stable du contenu, independante de l'horodatage."""

        payload = {
            "cqaf_version": self.cqaf_version,
            "domain": self.domain.value,
            "target": self.target,
            "project_version": self.project_version,
            "dataset_version": self.dataset_version,
            "dataset_hash": self.dataset_hash,
            "feature_version": self.feature_version,
            "batch_scope": sorted(self.batch_scope),
            "stage": self.stage,
            "results": [
                {
                    "rule_id": result.spec.rule_id,
                    "status": result.status.value,
                    "observed": _jsonable(result.observed),
                    "evidence": _jsonable(result.evidence),
                    "affected": _jsonable(result.affected),
                    "message": result.message,
                }
                for result in self.results
            ],
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self, *, include_results: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "inspection_id": self.inspection_id,
            "created_at": self.created_at,
            "cqaf_version": self.cqaf_version,
            "project_version": self.project_version,
            "domain": self.domain.value,
            "target": self.target,
            "dataset_version": self.dataset_version,
            "dataset_hash": self.dataset_hash,
            "feature_version": self.feature_version,
            "batch_scope": sorted(self.batch_scope),
            "stage": self.stage,
            "counts": self.counts,
            "decision": self.decision.value,
            "quality_score": self.quality_score,
            "content_hash": self.content_hash,
            "metadata": _jsonable(self.metadata),
        }
        if include_results:
            data["results"] = [result.to_dict() for result in self.results]
        return data

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"


@dataclass(frozen=True)
class StagePolicy:
    stage: str
    domains: tuple[Domain, ...] = ()
    fail_on_skipped_mandatory: bool = True
    fail_on_any_fail: bool = False
    allow_warnings: bool = True


@dataclass
class GateDecision:
    stage: str
    decision: Decision
    report_ids: list[str]
    blocking_rules: list[str]
    warning_rules: list[str]
    skipped_rules: list[str]
    reasons: list[str] = field(default_factory=list)

    @property
    def can_proceed(self) -> bool:
        return self.decision != Decision.FAIL and (self.decision != Decision.WARNING or True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "decision": self.decision.value,
            "can_proceed": self.can_proceed,
            "report_ids": list(self.report_ids),
            "blocking_rules": list(self.blocking_rules),
            "warning_rules": list(self.warning_rules),
            "skipped_rules": list(self.skipped_rules),
            "reasons": list(self.reasons),
        }


class QualityGateError(RuntimeError):
    """Leve lorsqu'une porte qualite bloquante est franchie."""

    def __init__(self, decision: GateDecision):
        self.decision = decision
        rules = ", ".join(decision.blocking_rules) or "aucune regle identifiee"
        super().__init__(f"Quality gate {decision.stage} = FAIL ({rules})")


def _jsonable(value: Any) -> Any:
    """Convertit recursivement les types numpy/path/datetime en JSON."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    # numpy sans import explicite : duck typing sur les types scalaires/tableaux.
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return str(value)


__all__ = [
    "CQAF_VERSION",
    "STAGES",
    "Decision",
    "Domain",
    "GateDecision",
    "InspectionReport",
    "QualityGateError",
    "RuleResult",
    "RuleSpec",
    "Severity",
    "StagePolicy",
    "Status",
]
