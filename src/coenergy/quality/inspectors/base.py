"""Socle commun des inspecteurs CQAF."""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from coenergy.config import ProjectConfig, load_project_config
from coenergy.quality.config import QualityConfig
from coenergy.quality.registry import RuleRegistry
from coenergy.quality.types import (
    CQAF_VERSION,
    Domain,
    InspectionReport,
    RuleResult,
    Status,
)


class QualityInspector(ABC):
    """Inspecteur independant, responsable d'un seul domaine."""

    domain: Domain

    def __init__(
        self,
        config: QualityConfig | None = None,
        *,
        registry: RuleRegistry | None = None,
        project_config: ProjectConfig | None = None,
        project_version: str | None = None,
    ) -> None:
        self.config = config or QualityConfig.load()
        self.registry = registry or self.config.registry()
        self.project_config = project_config or load_project_config()
        self.project_version = project_version or _git_commit()

    def emit(
        self,
        rule_id: str,
        status: Status,
        *,
        observed: Any = None,
        message: str = "",
        evidence: dict[str, Any] | None = None,
        affected: dict[str, Any] | None = None,
        action: str = "",
        duration_ms: float = 0.0,
    ) -> RuleResult:
        spec = self.registry.get(rule_id)
        if spec.domain != self.domain:
            raise ValueError(
                f"{rule_id} appartient au domaine {spec.domain.value}, pas a {self.domain.value}"
            )
        return RuleResult(
            spec=spec,
            status=status,
            observed=observed,
            message=message,
            evidence=evidence or {},
            affected=affected or {},
            action=action,
            duration_ms=duration_ms,
        )

    def pass_(
        self,
        rule_id: str,
        *,
        observed: Any = None,
        message: str = "",
        **kwargs: Any,
    ) -> RuleResult:
        return self.emit(
            rule_id, Status.PASS, observed=observed, message=message or "Conforme.", **kwargs
        )

    def warn(
        self,
        rule_id: str,
        *,
        observed: Any = None,
        message: str = "",
        **kwargs: Any,
    ) -> RuleResult:
        return self.emit(
            rule_id,
            Status.WARNING,
            observed=observed,
            message=message or "Anomalie non bloquante.",
            **kwargs,
        )

    def fail(
        self,
        rule_id: str,
        *,
        observed: Any = None,
        message: str = "",
        **kwargs: Any,
    ) -> RuleResult:
        return self.emit(
            rule_id,
            Status.FAIL,
            observed=observed,
            message=message or "Condition obligatoire non respectee.",
            **kwargs,
        )

    def skip(
        self,
        rule_id: str,
        *,
        observed: Any = None,
        message: str = "",
        **kwargs: Any,
    ) -> RuleResult:
        return self.emit(
            rule_id,
            Status.SKIPPED,
            observed=observed,
            message=message or "Verification non executee.",
            **kwargs,
        )

    def not_applicable(
        self,
        rule_id: str,
        *,
        observed: Any = None,
        message: str = "",
        **kwargs: Any,
    ) -> RuleResult:
        return self.emit(
            rule_id,
            Status.NOT_APPLICABLE,
            observed=observed,
            message=message or "Non applicable dans ce contexte.",
            **kwargs,
        )

    def make_report(
        self,
        results: list[RuleResult],
        *,
        target: str,
        dataset_version: str | None = None,
        dataset_hash: str | None = None,
        feature_version: str | None = None,
        batch_scope: list[int] | None = None,
        stage: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> InspectionReport:
        return InspectionReport(
            inspection_id=new_inspection_id(self.domain),
            domain=self.domain,
            target=target,
            results=results,
            cqaf_version=CQAF_VERSION,
            project_version=self.project_version,
            dataset_version=dataset_version,
            dataset_hash=dataset_hash,
            feature_version=feature_version
            or getattr(self.project_config.features, "feature_version", None),
            batch_scope=batch_scope or [],
            stage=stage,
            metadata=metadata or {},
        )

    @abstractmethod
    def inspect(self, **kwargs: Any) -> InspectionReport:
        """Execute l'inspection et retourne un rapport."""


class Timer:
    """Chronometre simple, reutilisable dans les inspecteurs."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0

    def reset(self) -> None:
        self._start = time.perf_counter()


def new_inspection_id(domain: Domain) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"cqaf-{domain.value}-{stamp}-{uuid.uuid4().hex[:8]}"


def _git_commit() -> str:
    import subprocess

    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unversioned"


__all__ = ["QualityInspector", "Timer", "new_inspection_id"]
