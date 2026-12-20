"""Diagnostics scientifiques des prédictions physiques (P1/P6/P9).

Convention unique du projet : ``r = pred - true``, ``bias = mean(r)`` et
``NMBE = 100 * sum(true - pred) / sum(true)``. Toutes les statistiques sont
descriptives : elles ne démontrent ni causalité ni identifiabilité physique.
Les cas indéfinis (tableau vide, variance nulle) renvoient ``nan`` plutôt que
d'une valeur inventée.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.metrics import (
    bias,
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


def _arrays(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError(f"Dimensions incompatibles : true={true.shape}, pred={pred.shape}")
    return true, pred


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or right.size != left.size:
        return float("nan")
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return float("nan")
    left_centered = left - np.mean(left)
    right_centered = right - np.mean(right)
    denominator = float(np.sqrt(np.sum(left_centered**2) * np.sum(right_centered**2)))
    if denominator <= 0.0:
        return float("nan")
    return float(np.sum(left_centered * right_centered) / denominator)


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    index = 0
    while index < values.size:
        end = index + 1
        while end < values.size and sorted_values[end] == sorted_values[index]:
            end += 1
        average_rank = 0.5 * (index + end - 1) + 1.0
        ranks[order[index:end]] = average_rank
        index = end
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2:
        return float("nan")
    return _pearson(_rank(left), _rank(right))


def calibration_stats(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Statistiques de calibration et de dispersion sur une cible."""

    true, pred = _arrays(y_true, y_pred)
    n = int(true.size)
    if n == 0:
        return {
            **{
                key: float("nan")
                for key in (
                    "mean_true",
                "mean_pred",
                "std_true",
                "std_pred",
                "variance_ratio",
                "mae",
                "rmse",
                "r2",
                "bias",
                "nmbe",
                "residual_std",
                "median_residual",
                "ols_slope",
                "ols_intercept",
                "pearson_r",
                "spearman_rho",
                "corr_residual_true",
                "p90_abs_error",
                "p95_abs_error",
                "p99_abs_error",
                    "max_abs_error",
                )
            },
            "n": 0.0,
        }
    residual = pred - true
    var_true = float(np.var(true))
    var_pred = float(np.var(pred))
    if n >= 2 and var_true > 0.0 and np.isfinite(true).all() and np.isfinite(pred).all():
        slope, intercept = np.polyfit(true, pred, 1)
        slope = float(slope)
        intercept = float(intercept)
    else:
        slope = float("nan")
        intercept = float("nan")
    return {
        "n": float(n),
        "mean_true": float(np.mean(true)),
        "mean_pred": float(np.mean(pred)),
        "std_true": float(np.std(true)),
        "std_pred": float(np.std(pred)),
        "variance_ratio": float(var_pred / var_true) if var_true > 0 else float("nan"),
        "mae": mae(true, pred),
        "rmse": rmse(true, pred),
        "r2": r2(true, pred),
        "bias": bias(true, pred),
        "nmbe": nmbe(true, pred),
        "residual_std": residual_std(true, pred),
        "median_residual": float(np.median(residual)),
        "ols_slope": slope,
        "ols_intercept": intercept,
        "pearson_r": _pearson(pred, true),
        "spearman_rho": _spearman(pred, true),
        "corr_residual_true": _pearson(residual, true),
        "p90_abs_error": p90_abs_error(true, pred),
        "p95_abs_error": p95_abs_error(true, pred),
        "p99_abs_error": p99_abs_error(true, pred),
        "max_abs_error": max_abs_error(true, pred),
    }


def decile_error_table(
    y_true: Any, y_pred: Any, *, n_deciles: int = 10
) -> list[dict[str, float]]:
    """Table d'erreur par décile (ou quantile) de la vérité, triée croissante."""

    true, pred = _arrays(y_true, y_pred)
    if not isinstance(n_deciles, int) or isinstance(n_deciles, bool) or n_deciles <= 0:
        raise ValueError("n_deciles doit être un entier > 0.")
    if true.size == 0:
        return []
    order = np.argsort(true, kind="mergesort")
    groups = np.array_split(order, min(n_deciles, true.size))
    rows: list[dict[str, float]] = []
    for index, indices in enumerate(groups, start=1):
        yt = true[indices]
        yp = pred[indices]
        residual = yp - yt
        rows.append(
            {
                "decile": int(index),
                "n": int(indices.size),
                "min_true": float(np.min(yt)),
                "max_true": float(np.max(yt)),
                "mean_true": float(np.mean(yt)),
                "mae": mae(yt, yp),
                "bias": bias(yt, yp),
                "overprediction_rate": float(np.mean(residual > 0.0)),
                "underprediction_rate": float(np.mean(residual < 0.0)),
            }
        )
    return rows


def tail_error_share(
    y_true: Any,
    y_pred: Any,
    *,
    tails: Sequence[float] = (0.01, 0.05),
) -> dict[str, dict[str, float]]:
    """Part de l'erreur absolue/quadratique concentrée dans les pires queues."""

    true, pred = _arrays(y_true, y_pred)
    if true.size == 0:
        return {
            str(tail): {
                "n": float("nan"),
                "absolute_error_share": float("nan"),
                "squared_error_share": float("nan"),
            }
            for tail in tails
        }
    abs_error = np.abs(pred - true)
    squared_error = abs_error**2
    total_abs = float(np.sum(abs_error))
    total_sq = float(np.sum(squared_error))
    descending = np.sort(abs_error)[::-1]
    output: dict[str, dict[str, float]] = {}
    for tail in tails:
        fraction = float(tail)
        if not 0.0 < fraction <= 1.0:
            raise ValueError("Chaque queue doit appartenir à ]0, 1].")
        count = max(1, int(np.ceil(true.size * fraction)))
        output[str(fraction)] = {
            "n": float(count),
            "absolute_error_share": (
                float(np.sum(descending[:count]) / total_abs) if total_abs > 0 else 0.0
            ),
            "squared_error_share": (
                float(np.sum(np.sort(squared_error)[::-1][:count]) / total_sq)
                if total_sq > 0
                else 0.0
            ),
        }
    return output


def hlc_mit_accounting(
    predictions: Mapping[str, np.ndarray],
    truths: Mapping[str, np.ndarray],
) -> dict[str, float]:
    """Décomposition descriptive de la variance résiduelle de ``HLC``."""

    missing = set(TARGET_LABELS) - set(predictions) | set(TARGET_LABELS) - set(truths)
    if missing:
        raise ValueError(f"Cibles manquantes : {sorted(missing)}")
    pred = {name: np.asarray(predictions[name], dtype=np.float64).reshape(-1) for name in TARGET_LABELS}
    true = {name: np.asarray(truths[name], dtype=np.float64).reshape(-1) for name in TARGET_LABELS}
    sizes = {arr.size for arr in pred.values()} | {arr.size for arr in true.values()}
    if len(sizes) != 1:
        raise ValueError("Toutes les cibles doivent avoir la même longueur.")
    if not sizes or next(iter(sizes)) == 0:
        return {
            key: float("nan")
            for key in (
                "identity_max_abs",
                "var_residual_HLC",
                "var_residual_HLC_mit",
                "var_residual_HLC_ext",
                "share_var_HLC_mit",
                "share_var_HLC_ext",
                "share_var_2cov",
                "corr_residuals_mit_ext",
                "corr_residual_HLC_mit_true",
            )
        }
    r_hlc = pred["HLC"] - true["HLC"]
    r_mit = pred["HLC_mit"] - true["HLC_mit"]
    r_ext = pred["HLC_ext"] - true["HLC_ext"]
    var_hlc = float(np.var(r_hlc))
    var_mit = float(np.var(r_mit))
    var_ext = float(np.var(r_ext))
    cov = float(np.cov(r_mit, r_ext, ddof=0)[0, 1]) if r_mit.size > 1 else float("nan")
    share_mit = var_mit / var_hlc if var_hlc > 0 else float("nan")
    share_ext = var_ext / var_hlc if var_hlc > 0 else float("nan")
    share_cov = 2.0 * cov / var_hlc if var_hlc > 0 else float("nan")
    return {
        "identity_max_abs": float(
            np.max(np.abs(pred["HLC"] - pred["HLC_mit"] - pred["HLC_ext"]))
        ),
        "var_residual_HLC": var_hlc,
        "var_residual_HLC_mit": var_mit,
        "var_residual_HLC_ext": var_ext,
        "share_var_HLC_mit": share_mit,
        "share_var_HLC_ext": share_ext,
        "share_var_2cov": share_cov,
        "corr_residuals_mit_ext": _pearson(r_mit, r_ext),
        "corr_residual_HLC_mit_true": _pearson(r_mit, true["HLC_mit"]),
    }


def input_target_correlations(
    series: Any,
    truths: Mapping[str, np.ndarray],
    *,
    channel_labels: Sequence[str] = ("T_int", "U"),
) -> dict[str, dict[str, float]]:
    """Corrélations descriptives entrées (moyenne/écart-type par canal) — cibles."""

    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("series attendu de forme (N, 2, T).")
    if values.shape[1] != len(channel_labels):
        raise ValueError("Nombre de canaux incohérent avec channel_labels.")
    output: dict[str, dict[str, float]] = {}
    for channel_index, channel in enumerate(channel_labels):
        channel_values = values[:, channel_index, :]
        features = {
            f"{channel}_mean": np.mean(channel_values, axis=1),
            f"{channel}_std": np.std(channel_values, axis=1),
        }
        for target in TARGET_LABELS:
            true = np.asarray(truths[target], dtype=np.float64).reshape(-1)
            for feature_name, feature in features.items():
                output.setdefault(target, {})[feature_name] = _pearson(feature, true)
    return output


def regime_diagnostics(
    regimes: Sequence[Any],
    y_true: Any,
    y_pred: Any,
) -> dict[str, dict[str, float]]:
    """MAE/biais par régime discret (étiquettes fournies par l'appelant)."""

    true, pred = _arrays(y_true, y_pred)
    labels = np.asarray(list(regimes), dtype=object).reshape(-1)
    if labels.size != true.size:
        raise ValueError("regimes et cibles doivent avoir la même longueur.")
    output: dict[str, dict[str, float]] = {}
    for label in sorted({str(value) for value in labels}):
        mask = labels.astype(str) == label
        output[label] = {
            "n": float(np.sum(mask)),
            "mae": mae(true[mask], pred[mask]),
            "bias": bias(true[mask], pred[mask]),
            "r2": r2(true[mask], pred[mask]),
        }
    return output


def summarize_target_diagnostics(
    predictions: Mapping[str, np.ndarray],
    truths: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Résumé par cible : calibration, déciles, queues et décomposition HLC."""

    missing = set(TARGET_LABELS) - set(predictions) | set(TARGET_LABELS) - set(truths)
    if missing:
        raise ValueError(f"Cibles manquantes : {sorted(missing)}")
    per_target = {
        target: calibration_stats(truths[target], predictions[target])
        for target in TARGET_LABELS
    }
    deciles = {
        target: decile_error_table(truths[target], predictions[target], n_deciles=10)
        for target in TARGET_LABELS
    }
    tails = {
        target: tail_error_share(truths[target], predictions[target], tails=(0.01, 0.05))
        for target in TARGET_LABELS
    }
    return {
        "per_target": per_target,
        "deciles": deciles,
        "tails": tails,
        "hlc_accounting": hlc_mit_accounting(predictions, truths),
        "sign_convention": "r = pred - true",
    }


__all__ = [
    "calibration_stats",
    "decile_error_table",
    "hlc_mit_accounting",
    "input_target_correlations",
    "regime_diagnostics",
    "summarize_target_diagnostics",
    "tail_error_share",
]
