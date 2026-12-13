"""Évaluation physique indépendante de l'entraînement et de CQAF.

Le module consomme les prédictions déjà dénormalisées (unités physiques),
calcule les 66 métriques via :mod:`coenergy.evaluation.metrics`, puis vérifie
les invariants scientifiques : valeurs finies, positivité et reconstruction
de HLC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.metrics import METRIC_NAMES, count_invalid, evaluate_all
from coenergy.evaluation.residuals import check_hlc_consistency, residual_statistics


class EvaluationError(ValueError):
    """Prédictions ou cibles non conformes au contrat d'évaluation."""


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    per_target: dict[str, dict[str, float | None]]
    residuals: dict[str, dict[str, float]]
    hlc_consistency: dict[str, Any]
    n_rows: int
    nan_metrics: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.hlc_consistency["ok"]) and not self.nan_metrics


def _validate_arrays(truths: dict[str, np.ndarray], predictions: dict[str, np.ndarray]) -> int:
    if set(truths) != set(TARGET_LABELS) or set(predictions) != set(TARGET_LABELS):
        raise EvaluationError(f"Les cibles doivent être exactement {list(TARGET_LABELS)}.")
    sizes = {np.asarray(values).reshape(-1).size for values in truths.values()}
    if len(sizes) != 1:
        raise EvaluationError("Les cibles n'ont pas toutes la même longueur.")
    n_rows = sizes.pop()
    invalid = count_invalid(
        *(truths[name] for name in TARGET_LABELS),
        *(predictions[name] for name in TARGET_LABELS),
    )
    if invalid:
        raise EvaluationError(f"{invalid} valeurs non finies dans l'évaluation.")
    for name in TARGET_LABELS:
        if bool((np.asarray(predictions[name], dtype=np.float64) < 0).any()):
            raise EvaluationError(f"Prédictions négatives pour {name} (positivité requise).")
    return n_rows


def _json_number(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def evaluate_predictions(
    truths: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
) -> EvaluationResult:
    """Calcule et valide l'évaluation physique complète."""

    n_rows = _validate_arrays(truths, predictions)
    metrics = evaluate_all(truths, predictions)
    expected = len(METRIC_NAMES) * len(TARGET_LABELS)
    if len(metrics) != expected:
        raise EvaluationError(f"{expected} métriques attendues, {len(metrics)} produites.")
    per_target = {
        target: {metric: _json_number(metrics[f"{metric}_{target}"]) for metric in METRIC_NAMES}
        for target in TARGET_LABELS
    }
    nan_metrics = [name for name, value in metrics.items() if not math.isfinite(value)]
    return EvaluationResult(
        metrics=metrics,
        per_target=per_target,
        residuals=residual_statistics(predictions, truths),
        hlc_consistency=check_hlc_consistency(predictions),
        n_rows=n_rows,
        nan_metrics=nan_metrics,
    )


__all__ = ["EvaluationError", "EvaluationResult", "evaluate_predictions"]
