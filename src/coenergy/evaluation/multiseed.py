"""Agrégation multi-seeds et intervalles bootstrap appariés (P10).

Les ensembles de seeds sont petits (3–5) : les intervalles rapportés sont
descriptions de dispersion et ne constituent pas une preuve statistique
définitive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


class MultiSeedError(ValueError):
    """Métriques multi-seeds invalides ou non appariables."""


def summarize_values(values: Sequence[float] | np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {
            "n": float(array.size),
            "n_finite": 0.0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "median": float("nan"),
        }
    return {
        "n": float(array.size),
        "n_finite": float(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=0)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "median": float(np.median(finite)),
    }


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if not 0.0 < float(confidence) < 1.0:
        raise MultiSeedError("confidence doit appartenir à ]0, 1[.")
    if not isinstance(n_resamples, int) or isinstance(n_resamples, bool) or n_resamples <= 0:
        raise MultiSeedError("n_resamples doit être un entier > 0.")
    if array.size == 0:
        return {"low": float("nan"), "high": float("nan"), "mean": float("nan"), "n": 0.0}
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, array.size, size=(n_resamples, array.size))
    means = array[indices].mean(axis=1)
    alpha = 1.0 - float(confidence)
    return {
        "low": float(np.quantile(means, alpha / 2.0)),
        "high": float(np.quantile(means, 1.0 - alpha / 2.0)),
        "mean": float(np.mean(array)),
        "n": float(array.size),
    }


def aggregate_seed_metrics(
    metrics_by_seed: Mapping[Any, Mapping[str, float]],
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    if not metrics_by_seed:
        raise MultiSeedError("Aucune métrique de seed fournie.")
    seeds = list(metrics_by_seed)
    all_keys: set[str] = set()
    for seed_key, metrics in metrics_by_seed.items():
        if not isinstance(metrics, Mapping) or not metrics:
            raise MultiSeedError(f"Métriques invalides pour le seed {seed_key!r}.")
        all_keys.update(str(key) for key in metrics)
    per_metric: dict[str, Any] = {}
    for metric in sorted(all_keys):
        values: list[float] = []
        per_seed: dict[str, float | None] = {}
        for seed_key in seeds:
            raw = metrics_by_seed[seed_key].get(metric, float("nan"))
            value = float(raw) if raw is not None else float("nan")
            values.append(value)
            per_seed[str(seed_key)] = value if np.isfinite(value) else None
        summary = summarize_values(values)
        summary["ci95_low"] = bootstrap_ci(
            values, confidence=confidence, n_resamples=n_resamples, seed=seed
        )["low"]
        summary["ci95_high"] = bootstrap_ci(
            values, confidence=confidence, n_resamples=n_resamples, seed=seed
        )["high"]
        summary["per_seed"] = per_seed
        per_metric[metric] = summary
    return {
        "n_seeds": len(seeds),
        "seeds": [str(seed_key) for seed_key in seeds],
        "per_metric": per_metric,
        "note": (
            "Dispersion inter-seeds descriptive ; un petit nombre de seeds ne constitue "
            "pas une preuve statistique définitive."
        ),
    }


def paired_bootstrap_difference(
    left: Mapping[Any, float],
    right: Mapping[Any, float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    left_map = {str(key): float(value) for key, value in left.items()}
    right_map = {str(key): float(value) for key, value in right.items()}
    if set(left_map) != set(right_map):
        raise MultiSeedError(f"Seeds non appariés : {sorted(left_map)} vs {sorted(right_map)}.")
    keys = sorted(left_map)
    if not keys:
        raise MultiSeedError("Aucune paire à comparer.")
    differences = np.asarray(
        [left_map[key] - right_map[key] for key in keys], dtype=np.float64
    )
    if not np.isfinite(differences).all():
        raise MultiSeedError("Différences non finies.")
    ci = bootstrap_ci(differences, confidence=confidence, n_resamples=n_resamples, seed=seed)
    return {
        "differences": {key: float(value) for key, value in zip(keys, differences)},
        "mean_difference": float(np.mean(differences)),
        "ci_low": ci["low"],
        "ci_high": ci["high"],
        "n": len(keys),
        "note": "Différence left - right ; intervalle bootstrap descriptif sur seeds appariés.",
    }


__all__ = [
    "MultiSeedError",
    "aggregate_seed_metrics",
    "bootstrap_ci",
    "paired_bootstrap_difference",
    "summarize_values",
]
