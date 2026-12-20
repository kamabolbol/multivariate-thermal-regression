"""P7 — Optimisation Optuna encadrée sur split interne 1–28.

Imports Optuna volontairement paresseux : l'import du package reste possible
sans l'extra ``optuna``. Toute exécution réelle exige son installation
explicite (``pip install optuna==4.2.0`` ou extra épinglé).
"""

from __future__ import annotations

from coenergy.tuning.folds import (
    TuningFoldError,
    aggregate_fold_objectives,
    build_tuning_folds,
    validate_folds,
)
from coenergy.tuning.spaces import (
    MODEL_SPACES,
    TuningDependencyError,
    TuningError,
    require_optuna,
    suggest_parameters,
    validate_search_space,
)

__all__ = [
    "MODEL_SPACES",
    "TuningDependencyError",
    "TuningError",
    "TuningFoldError",
    "aggregate_fold_objectives",
    "build_tuning_folds",
    "require_optuna",
    "suggest_parameters",
    "validate_folds",
    "validate_search_space",
]
