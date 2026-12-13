"""CoEnergy Quality Assurance Framework (CQAF).

Sous-systeme independant, en lecture seule par defaut. Le coeur n'importe ni
Streamlit, ni Airflow, ni MLflow. Les integrations externes sont optionnelles
et chargees paresseusement par leurs modules dedies.
"""

from coenergy.quality.config import QualityConfig, QualityConfigError
from coenergy.quality.engine import QualityEngine
from coenergy.quality.reporting import ReportStore, ReportStoreError, render_markdown
from coenergy.quality.types import (
    CQAF_VERSION,
    Decision,
    Domain,
    GateDecision,
    InspectionReport,
    QualityGateError,
    RuleResult,
    RuleSpec,
    Severity,
    Status,
)

__all__ = [
    "CQAF_VERSION",
    "Decision",
    "Domain",
    "GateDecision",
    "InspectionReport",
    "QualityConfig",
    "QualityConfigError",
    "QualityEngine",
    "QualityGateError",
    "ReportStore",
    "ReportStoreError",
    "RuleResult",
    "RuleSpec",
    "Severity",
    "Status",
    "render_markdown",
]
