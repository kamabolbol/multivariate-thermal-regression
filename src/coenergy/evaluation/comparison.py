"""Comparaison homogène de plusieurs modèles sur les prédictions physiques.

La comparaison est une responsabilité d'évaluation, pas de gouvernance : CQAF
consomme ce module mais ne le réimplémente pas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coenergy.data.schema import CONSTRAINT_TOLERANCE, TARGET_LABELS
from coenergy.evaluation.metrics import evaluate_all
from coenergy.evaluation.predictions import canonical_predictions, pivot_predictions

PHYSICAL_TARGETS = ("HLC", "HLC_mit", "HLC_ext")


def _observed(metrics: dict[str, float]) -> dict[str, float | None]:
    return {name: float(value) if np.isfinite(value) else None for name, value in metrics.items()}


def metrics_from_canonical(canonical: pd.DataFrame) -> dict[str, float]:
    """Calcule les 66 métriques depuis une table canonique."""

    y_true: dict[str, np.ndarray] = {}
    y_pred: dict[str, np.ndarray] = {}
    for target in TARGET_LABELS:
        subset = canonical[canonical["target"] == target]
        if subset.empty:
            y_true[target] = np.empty(0, dtype=float)
            y_pred[target] = np.empty(0, dtype=float)
        else:
            y_true[target] = subset["y_true"].to_numpy(dtype=float)
            y_pred[target] = subset["y_pred"].to_numpy(dtype=float)
    return evaluate_all(y_true, y_pred)


def compare_models(models: dict[str, pd.DataFrame | str | Path]) -> dict[str, Any]:
    """Comparaison multi-critères : cibles, physique et taille d'échantillon."""

    if len(models) < 2:
        raise ValueError("Au moins deux modèles sont nécessaires.")
    summaries: dict[str, Any] = {}
    for name, predictions in models.items():
        canonical = canonical_predictions(predictions)
        metrics = metrics_from_canonical(canonical)
        pivot = pivot_predictions(canonical, "y_pred")
        physical: dict[str, float] = {}
        if set(PHYSICAL_TARGETS) <= set(pivot.columns):
            error = (pivot["HLC"] - pivot["HLC_mit"] - pivot["HLC_ext"]).abs()
            physical = {
                "violation_rate": float((error >= CONSTRAINT_TOLERANCE).mean()),
                "max_abs_error": float(error.max()),
            }
        summaries[name] = {
            "n_rows": len(canonical),
            "metrics": _observed(metrics),
            "physical": physical,
        }
    names = list(summaries)
    deltas: dict[str, Any] = {}
    for target in TARGET_LABELS:
        values = {
            name: float(summaries[name]["metrics"][f"mae_{target}"])
            for name in names
            if summaries[name]["metrics"][f"mae_{target}"] is not None
        }
        if len(values) >= 2:
            best = min(values, key=values.get)
            deltas[target] = {"best_mae": best, "mae": values}
    return {
        "models": summaries,
        "best_mae_by_target": deltas,
        "note": "Comparer aussi systématiquement la physique et le coût computationnel.",
    }


__all__ = ["PHYSICAL_TARGETS", "compare_models", "metrics_from_canonical"]
