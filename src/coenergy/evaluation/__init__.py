"""Couche d'évaluation physique (métriques, résidus, comparaison)."""

from __future__ import annotations

from coenergy.evaluation.comparison import compare_models, metrics_from_canonical
from coenergy.evaluation.evaluator import EvaluationError, EvaluationResult, evaluate_predictions
from coenergy.evaluation.metrics import (
    METRIC_NAMES,
    TARGETS,
    count_invalid,
    evaluate_all,
)
from coenergy.evaluation.predictions import canonical_predictions, read_frame
from coenergy.evaluation.residuals import (
    check_hlc_consistency,
    residual_statistics,
    residuals,
)

__all__ = [
    "METRIC_NAMES",
    "TARGETS",
    "EvaluationError",
    "EvaluationResult",
    "canonical_predictions",
    "check_hlc_consistency",
    "compare_models",
    "count_invalid",
    "evaluate_all",
    "evaluate_predictions",
    "metrics_from_canonical",
    "read_frame",
    "residual_statistics",
    "residuals",
]
