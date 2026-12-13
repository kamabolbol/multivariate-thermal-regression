"""Métriques d'évaluation physique — 11 métriques × 6 cibles (66 valeurs).

Toutes les métriques sont calculées sur des valeurs **physiques**
(dénormalisées). Les cas indéfinis retournent ``float("nan")`` sans lever
d'exception ; l'appelant doit inspecter les NaN plutôt que les masquer.

Ce module est l'unique source de vérité : le sous-système qualité (CQAF)
consomme ``evaluate_all`` et ne réimplémente aucune métrique.

Conventions
-----------
- ``R²`` : NaN si la variance réelle est nulle ou quasi nulle
  (``ss_tot <= ZERO_TOLERANCE``).
- ``CV(RMSE)`` : NaN si la moyenne réelle est quasi nulle
  (``|mean(y)| <= ZERO_TOLERANCE``).
- ``NMBE`` : ``100 * sum(y - y_pred) / sum(y)`` ; NaN si ``sum(y)`` est quasi
  nul. Positif = sous-estimation moyenne, négatif = surestimation moyenne.
  Cette convention est celle du projet ; elle n'inclut pas de correction par
  degrés de liberté.
- ``bias`` : ``mean(y_pred - y_true)`` (signe opposé à NMBE).
- ``residual_std`` : écart-type des résidus signés, ``ddof=0``.
- ``p90``/``p95``/``p99_abs_error`` : quantiles de ``|y - y_pred|``.
- Toute métrique sur un tableau vide renvoie NaN.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from coenergy.data.schema import TARGET_LABELS

TARGETS: tuple[str, ...] = tuple(TARGET_LABELS)
METRIC_NAMES: tuple[str, ...] = (
    "mae",
    "rmse",
    "r2",
    "cv_rmse",
    "nmbe",
    "bias",
    "residual_std",
    "p90_abs_error",
    "p95_abs_error",
    "p99_abs_error",
    "max_abs_error",
)
ZERO_TOLERANCE = 1e-12


def _as_arrays(
    y_true: np.ndarray | list[float] | tuple[float, ...],
    y_pred: np.ndarray | list[float] | tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError(f"Dimensions incompatibles : y_true={true.shape}, y_pred={pred.shape}")
    return true, pred


def mae(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.mean(np.abs(true - pred)))


def rmse(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def r2(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    if not np.isfinite(ss_tot) or ss_tot <= ZERO_TOLERANCE:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def cv_rmse(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    mean = float(np.mean(true))
    if not np.isfinite(mean) or abs(mean) <= ZERO_TOLERANCE:
        return float("nan")
    return float(100.0 * rmse(true, pred) / abs(mean))


def nmbe(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    denominator = float(np.sum(true))
    if not np.isfinite(denominator) or abs(denominator) <= ZERO_TOLERANCE:
        return float("nan")
    return float(100.0 * np.sum(true - pred) / denominator)


def bias(y_true, y_pred) -> float:
    """Biais moyen signé : ``mean(y_pred - y_true)``."""

    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.mean(pred - true))


def residual_std(y_true, y_pred) -> float:
    """Écart-type (``ddof=0``) des résidus signés ``y_pred - y_true``."""

    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.std(pred - true))


def p90_abs_error(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.percentile(np.abs(true - pred), 90))


def p95_abs_error(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.percentile(np.abs(true - pred), 95))


def p99_abs_error(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.percentile(np.abs(true - pred), 99))


def max_abs_error(y_true, y_pred) -> float:
    true, pred = _as_arrays(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.max(np.abs(true - pred)))


_METRIC_FUNCTIONS = {
    "mae": mae,
    "rmse": rmse,
    "r2": r2,
    "cv_rmse": cv_rmse,
    "nmbe": nmbe,
    "bias": bias,
    "residual_std": residual_std,
    "p90_abs_error": p90_abs_error,
    "p95_abs_error": p95_abs_error,
    "p99_abs_error": p99_abs_error,
    "max_abs_error": max_abs_error,
}


def count_invalid(*arrays: np.ndarray) -> int:
    """Retourne le nombre de valeurs non finies dans les tableaux fournis."""

    total = 0
    for array in arrays:
        values = np.asarray(array, dtype=np.float64)
        total += int(np.size(values) - np.isfinite(values).sum())
    return total


def evaluate_all(
    y_true_dict: Mapping[str, np.ndarray | list[float] | tuple[float, ...]],
    y_pred_dict: Mapping[str, np.ndarray | list[float] | tuple[float, ...]],
) -> dict[str, float]:
    """Calcule les 66 métriques (11 × 6) sur les valeurs physiques."""

    missing_true = [target for target in TARGETS if target not in y_true_dict]
    missing_pred = [target for target in TARGETS if target not in y_pred_dict]
    if missing_true or missing_pred:
        raise KeyError(f"Cibles manquantes : true={missing_true}, pred={missing_pred}")

    results: dict[str, float] = {}
    for target in TARGETS:
        for metric_name in METRIC_NAMES:
            function = _METRIC_FUNCTIONS[metric_name]
            results[f"{metric_name}_{target}"] = function(y_true_dict[target], y_pred_dict[target])
    return results


__all__ = [
    "METRIC_NAMES",
    "TARGETS",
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
