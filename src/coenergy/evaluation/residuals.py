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


def _normalize_batch_ids(batch_id: Any, n_rows: int) -> list[int] | None:
    if batch_id is None:
        return None
    values = np.asarray(batch_id).reshape(-1)
    if values.size != n_rows:
        raise ValueError(
            f"batch_id doit contenir {n_rows} valeurs, reçu {values.size}."
        )
    normalized: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError("batch_id doit contenir des entiers.")
        integer = int(value)
        if integer != value:
            raise ValueError("batch_id doit contenir des entiers.")
        normalized.append(integer)
    return normalized


def write_predictions_csv(
    predictions: dict[str, np.ndarray],
    truths: dict[str, np.ndarray],
    path: str | Path,
    *,
    batch_id: Any = None,
    precision: int = 6,
) -> Path:
    """Écrit les prédictions ; schéma historique inchangé si ``batch_id=None``.

    Les nouveaux exports P9 fournissent ``batch_id`` (colonne dédiée) et une
    précision supérieure ; les CSV historiques restent strictement au format
    ``row`` + ``.6g``.
    """

    if isinstance(precision, bool) or not isinstance(precision, int) or not 1 <= precision <= 17:
        raise ValueError("precision doit être un entier entre 1 et 17.")
    destination = Path(path)
    n_rows = int(next(iter(truths.values())).size)
    batch_ids = _normalize_batch_ids(batch_id, n_rows)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = (["batch_id", "row"] if batch_ids is not None else ["row"])
        for target in TARGET_LABELS:
            header.extend([f"true_{target}", f"pred_{target}"])
        writer.writerow(header)
        for index in range(n_rows):
            row: list[Any] = [batch_ids[index], index] if batch_ids is not None else [index]
            for target in TARGET_LABELS:
                row.extend(
                    [
                        f"{float(truths[target][index]):.{precision}g}",
                        f"{float(predictions[target][index]):.{precision}g}",
                    ]
                )
            writer.writerow(row)
    return destination


def write_residuals_csv(
    predictions: dict[str, np.ndarray],
    truths: dict[str, np.ndarray],
    path: str | Path,
    *,
    batch_id: Any = None,
    precision: int = 6,
) -> Path:
    if isinstance(precision, bool) or not isinstance(precision, int) or not 1 <= precision <= 17:
        raise ValueError("precision doit être un entier entre 1 et 17.")
    destination = Path(path)
    values = residuals(predictions, truths)
    n_rows = int(next(iter(truths.values())).size)
    batch_ids = _normalize_batch_ids(batch_id, n_rows)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        prefix = ["batch_id", "row"] if batch_ids is not None else ["row"]
        writer.writerow([*prefix, *[f"residual_{target}" for target in TARGET_LABELS]])
        for index in range(n_rows):
            prefix_values = [batch_ids[index], index] if batch_ids is not None else [index]
            writer.writerow(
                [
                    *prefix_values,
                    *[f"{float(values[target][index]):.{precision}g}" for target in TARGET_LABELS],
                ]
            )
    return destination


__all__ = [
    "check_hlc_consistency",
    "residual_statistics",
    "residuals",
    "write_predictions_csv",
    "write_residuals_csv",
]
