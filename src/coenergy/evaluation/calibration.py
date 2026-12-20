"""Calibration descriptive, résidus et traçabilité par batch (P9).

Convention unique : ``r = pred - true`` ; ``bias = mean(r)`` ;
``NMBE = 100 * sum(true - pred) / sum(true)``. Les métriques sont descriptives
et ne constituent pas une calibration post-hoc. Aucun calibrateur n'est ajusté
par défaut : un protocole séparé serait requis pour toute calibration ajustée
hors du jeu rapporté.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.diagnostics import (
    calibration_stats,
    decile_error_table,
    summarize_target_diagnostics,
    tail_error_share,
)

POSTHOC_CALIBRATION_POLICY = (
    "disabled_by_default : aucun calibrateur post-hoc n'est ajusté sur le jeu "
    "rapporté ; protocole séparé requis avant toute activation."
)


class CalibrationError(ValueError):
    """Entrées de calibration ou traçabilité invalides."""


def _target_arrays(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape:
        raise CalibrationError(f"Dimensions incompatibles : true={true.shape}, pred={pred.shape}.")
    return true, pred


def calibration_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Métriques de calibration/dissociation pour une cible."""

    true, pred = _target_arrays(y_true, y_pred)
    stats = calibration_stats(true, pred)
    residual = pred - true
    if true.size == 0:
        stats["mse"] = float("nan")
        stats["heteroscedasticity_corr_abs_residual_true"] = float("nan")
    else:
        stats["mse"] = float(np.mean(residual**2))
        if true.size > 1 and np.isfinite(residual).all() and np.isfinite(true).all():
            abs_r = np.abs(residual)
            denom = float(np.sqrt(np.sum((abs_r - abs_r.mean()) ** 2) * np.sum((true - true.mean()) ** 2)))
            stats["heteroscedasticity_corr_abs_residual_true"] = (
                float(np.sum((abs_r - abs_r.mean()) * (true - true.mean())) / denom)
                if denom > 0
                else float("nan")
            )
        else:
            stats["heteroscedasticity_corr_abs_residual_true"] = float("nan")
    return stats


def batch_error_summary(
    predictions: Mapping[str, np.ndarray],
    truths: Mapping[str, np.ndarray],
    batch_id: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Résumé d'erreur par batch pour les nouveaux exports tracés."""

    missing = set(TARGET_LABELS) - set(predictions) | set(TARGET_LABELS) - set(truths)
    if missing:
        raise CalibrationError(f"Cibles manquantes : {sorted(missing)}")
    ids = np.asarray(batch_id).reshape(-1)
    if ids.size == 0:
        raise CalibrationError("batch_id vide.")
    n_rows = int(np.asarray(truths["HLC"], dtype=np.float64).reshape(-1).size)
    if ids.size != n_rows:
        raise CalibrationError(f"batch_id de taille {ids.size}, attendu {n_rows}.")
    if not np.issubdtype(ids.dtype, np.integer):
        raise CalibrationError("batch_id doit contenir des entiers.")
    unique_ids = sorted(int(value) for value in np.unique(ids))
    forbidden = [value for value in unique_ids if value in range(35, 41)]
    if forbidden:
        raise PermissionError(f"Batches de test interdits dans le résumé : {forbidden}.")
    if any(value not in range(1, 29) for value in unique_ids):
        raise CalibrationError(
            "Les nouveaux exports par batch doivent provenir du split interne 1–28 ; "
            f"reçu {unique_ids}."
        )
    per_batch: dict[str, Any] = {}
    for identifier in unique_ids:
        mask = ids == identifier
        per_target: dict[str, dict[str, float]] = {}
        for target in TARGET_LABELS:
            yt = np.asarray(truths[target], dtype=np.float64).reshape(-1)[mask]
            yp = np.asarray(predictions[target], dtype=np.float64).reshape(-1)[mask]
            stats = calibration_metrics(yt, yp)
            per_target[target] = {
                key: stats[key]
                for key in ("n", "mae", "rmse", "r2", "bias", "nmbe", "ols_slope", "ols_intercept")
            }
        per_batch[str(identifier)] = {
            "n_rows": int(mask.sum()),
            "per_target": per_target,
        }
    return {
        "sign_convention": "r = pred - true ; bias = mean(r) ; NMBE = 100*sum(true-pred)/sum(true)",
        "batch_ids": unique_ids,
        "per_batch": per_batch,
    }


def residual_diagnostics(
    predictions: Mapping[str, np.ndarray],
    truths: Mapping[str, np.ndarray],
    *,
    batch_id: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Diagnostics complets des six cibles, déciles, queues et batchs."""

    missing = set(TARGET_LABELS) - set(predictions) | set(TARGET_LABELS) - set(truths)
    if missing:
        raise CalibrationError(f"Cibles manquantes : {sorted(missing)}")
    base = summarize_target_diagnostics(predictions, truths)
    per_target = {}
    for target in TARGET_LABELS:
        stats = calibration_metrics(truths[target], predictions[target])
        stats["deciles"] = decile_error_table(truths[target], predictions[target], n_deciles=10)
        stats["tails"] = tail_error_share(truths[target], predictions[target], tails=(0.01, 0.05))
        per_target[target] = stats
    result: dict[str, Any] = {
        "sign_convention": base["sign_convention"],
        "posthoc_calibration_policy": POSTHOC_CALIBRATION_POLICY,
        "per_target": per_target,
        "deciles": base["deciles"],
        "tails": base["tails"],
        "hlc_accounting": base["hlc_accounting"],
        "batch_summary": None,
    }
    if batch_id is not None:
        result["batch_summary"] = batch_error_summary(predictions, truths, batch_id)
    return result


__all__ = [
    "POSTHOC_CALIBRATION_POLICY",
    "CalibrationError",
    "batch_error_summary",
    "calibration_metrics",
    "residual_diagnostics",
]
