"""Analyse et export des résidus en unités physiques."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from coenergy.data.schema import CONSTRAINT_TOLERANCE, TARGET_LABELS


def residuals(
    predictions: dict[str, np.ndarray],
    truths: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Résidus signés ``prédiction - vérité`` par cible."""

    missing = set(TARGET_LABELS) - set(predictions) | set(TARGET_LABELS) - set(truths)
    if missing:
        raise ValueError(f"Cibles manquantes : {sorted(missing)}.")
    return {
        target: np.asarray(predictions[target], dtype=np.float64)
        - np.asarray(truths[target], dtype=np.float64)
        for target in TARGET_LABELS
    }


def residual_statistics(
    predictions: dict[str, np.ndarray],
    truths: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Moyenne, écart-type, min et max des résidus par cible."""

    values = residuals(predictions, truths)
    return {
        target: {
            "mean": float(np.mean(array)),
            "std": float(np.std(array)),
            "min": float(np.min(array)),
            "max": float(np.max(array)),
        }
        for target, array in values.items()
    }


def check_hlc_consistency(
    predictions: dict[str, np.ndarray], tolerance: float = CONSTRAINT_TOLERANCE
) -> dict[str, Any]:
    """Vérifie ``HLC = HLC_mit + HLC_ext`` sur les prédictions.

    La tolérance absolue par défaut est celle du contrat de données (1e-3),
    cohérente avec la validation des batchs. En float32, la somme de deux
    composantes de grandeur ~1e3 peut différer de quelques 1e-5 : c'est un
    arrondi de représentation, pas une violation de la construction.
    """

    error = np.abs(
        np.asarray(predictions["HLC"], dtype=np.float64)
        - np.asarray(predictions["HLC_mit"], dtype=np.float64)
        - np.asarray(predictions["HLC_ext"], dtype=np.float64)
    )
    return {
        "max_abs_error": float(error.max()) if error.size else 0.0,
        "violation_rate": float((error >= tolerance).mean()) if error.size else 0.0,
        "tolerance": float(tolerance),
        "ok": bool(error.size == 0 or error.max() < tolerance),
    }


def write_predictions_csv(
    predictions: dict[str, np.ndarray],
    truths: dict[str, np.ndarray],
    path: str | Path,
) -> Path:
    destination = Path(path)
    n_rows = int(next(iter(truths.values())).size)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = ["row"]
        for target in TARGET_LABELS:
            header.extend([f"true_{target}", f"pred_{target}"])
        writer.writerow(header)
        for index in range(n_rows):
            row: list[Any] = [index]
            for target in TARGET_LABELS:
                row.extend(
                    [
                        f"{float(truths[target][index]):.6g}",
                        f"{float(predictions[target][index]):.6g}",
                    ]
                )
            writer.writerow(row)
    return destination


def write_residuals_csv(
    predictions: dict[str, np.ndarray],
    truths: dict[str, np.ndarray],
    path: str | Path,
) -> Path:
    destination = Path(path)
    values = residuals(predictions, truths)
    n_rows = int(next(iter(truths.values())).size)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", *[f"residual_{target}" for target in TARGET_LABELS]])
        for index in range(n_rows):
            writer.writerow(
                [index, *[f"{float(values[target][index]):.6g}" for target in TARGET_LABELS]]
            )
    return destination


__all__ = [
    "check_hlc_consistency",
    "residual_statistics",
    "residuals",
    "write_predictions_csv",
    "write_residuals_csv",
]
