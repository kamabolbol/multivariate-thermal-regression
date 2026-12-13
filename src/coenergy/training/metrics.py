"""Compatibilité : les métriques physiques vivent désormais dans
:mod:`coenergy.evaluation.metrics`.

Ce module ne contient plus d'implémentation. Il réexporte la source unique
afin de ne pas casser les imports historiques (``coenergy.training.metrics``).
"""

from __future__ import annotations

from coenergy.evaluation.metrics import (
    METRIC_NAMES,
    TARGETS,
    ZERO_TOLERANCE,
    bias,
    count_invalid,
    cv_rmse,
    evaluate_all,
    mae,
    max_abs_error,
    nmbe,
    p90_abs_error,
    p95_abs_error,
    p99_abs_error,
    r2,
    residual_std,
    rmse,
)

__all__ = [
    "METRIC_NAMES",
    "TARGETS",
    "ZERO_TOLERANCE",
    "bias",
    "count_invalid",
    "cv_rmse",
    "evaluate_all",
    "mae",
    "max_abs_error",
    "nmbe",
    "p90_abs_error",
    "p95_abs_error",
    "p99_abs_error",
    "r2",
    "residual_std",
    "rmse",
]
