"""Deep Ensembles et intervalles empiriques (P11).

Distinction explicite :
- dispersion entre membres (variance d'ensemble) : proxy de variabilité
  épistémique liée aux initialisations/données d'entraînement ;
- bruit aléatoire : non identifié sans modèle de résidus séparé ;
- intervalle empirique : quantiles des prédictions membres, non calibrés ;
- dispersion inter-seeds, variance d'ensemble et intervalle empirique ne sont
  pas équivalents à une incertitude calibrée.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.metrics import mae, rmse


class DeepEnsembleError(ValueError):
    """Membres d'ensemble incohérents ou configuration invalide."""


def _member_matrix(
    members: Sequence[Mapping[str, np.ndarray]], target: str
) -> np.ndarray:
    if not isinstance(members, (list, tuple)) or len(members) < 2:
        raise DeepEnsembleError("Un ensemble requiert au moins deux membres.")
    arrays = []
    size: int | None = None
    for index, member in enumerate(members):
        if not isinstance(member, Mapping) or target not in member:
            raise DeepEnsembleError(f"Membre #{index} sans prédiction pour {target}.")
        values = np.asarray(member[target], dtype=np.float64).reshape(-1)
        if values.size == 0:
            raise DeepEnsembleError(f"Membre #{index} vide pour {target}.")
        if not np.isfinite(values).all():
            raise DeepEnsembleError(f"Membre #{index} non fini pour {target}.")
        if size is None:
            size = int(values.size)
        elif values.size != size:
            raise DeepEnsembleError(f"Tailles incohérentes pour {target}.")
        arrays.append(values)
    return np.stack(arrays, axis=0)


def aggregate_ensemble(
    members: Sequence[Mapping[str, np.ndarray]],
    *,
    quantile_levels: Sequence[float] = (0.1, 0.5, 0.9),
) -> dict[str, Any]:
    """Agrège les prédictions membres par cible (moyenne, variance, quantiles)."""

    levels = [float(level) for level in quantile_levels]
    if not levels or any(not 0.0 < level < 1.0 for level in levels):
        raise DeepEnsembleError("quantile_levels doivent appartenir à ]0, 1[.")
    if not members:
        raise DeepEnsembleError("Liste de membres vide.")
    result: dict[str, Any] = {
        "n_members": len(members),
        "per_target": {},
        "nomenclature": {
            "ensemble_mean": "moyenne des prédictions membres",
            "ensemble_variance": "variance inter-membres (ddof=0), proxy épistémique non calibré",
            "aleatory": "non estimé sans modèle de résidus séparé",
            "interval": "quantiles empiriques des membres, non calibrés",
        },
    }
    for target in TARGET_LABELS:
        matrix = _member_matrix(members, target)
        if bool((matrix < 0).any()):
            raise DeepEnsembleError(f"Prédiction négative détectée pour {target}.")
        mean = matrix.mean(axis=0)
        variance = matrix.var(axis=0, ddof=0)
        quantiles = {
            str(level): np.quantile(matrix, level, axis=0) for level in levels
        }
        result["per_target"][target] = {
            "mean": mean,
            "median": np.quantile(matrix, 0.5, axis=0),
            "variance": variance,
            "std": np.sqrt(variance),
            "quantiles": quantiles,
            "min": matrix.min(axis=0),
            "max": matrix.max(axis=0),
        }
    # Reconstruction cohérente de HLC moyenne.
    hlc_mean = result["per_target"]["HLC"]["mean"]
    component_mean = (
        result["per_target"]["HLC_mit"]["mean"] + result["per_target"]["HLC_ext"]["mean"]
    )
    consistency = float(np.max(np.abs(hlc_mean - component_mean)))
    result["hlc_mean_consistency_max_abs"] = consistency
    if consistency > 1e-3:
        raise DeepEnsembleError(
            f"Incohérence HLC de l'ensemble : écart max {consistency} > 1e-3."
        )
    return result


def ensemble_interval_coverage(
    predictions: Mapping[str, np.ndarray],
    truths: Mapping[str, np.ndarray],
    *,
    lower: float = 0.05,
    upper: float = 0.95,
) -> dict[str, Any]:
    """Couverture/largeur empiriques d'intervalles par cible (descriptif)."""

    if not 0.0 < lower < upper < 1.0:
        raise DeepEnsembleError("Bornes d'intervalle invalides.")
    if not isinstance(predictions, Mapping) or not isinstance(truths, Mapping):
        raise DeepEnsembleError("predictions et truths doivent être des mappings.")
    missing = set(TARGET_LABELS) - set(predictions) | set(TARGET_LABELS) - set(truths)
    if missing:
        raise DeepEnsembleError(f"Cibles manquantes : {sorted(missing)}")
    intervals: dict[str, Any] = {}
    for target in TARGET_LABELS:
        ytrue = np.asarray(truths[target], dtype=np.float64).reshape(-1)
        low = np.asarray(predictions[target]["lower"], dtype=np.float64).reshape(-1)
        high = np.asarray(predictions[target]["upper"], dtype=np.float64).reshape(-1)
        if not (ytrue.size == low.size == high.size) or ytrue.size == 0:
            raise DeepEnsembleError(f"Tailles d'intervalle invalides pour {target}.")
        if not (np.isfinite(ytrue).all() and np.isfinite(low).all() and np.isfinite(high).all()):
            raise DeepEnsembleError(f"Valeurs non finies pour {target}.")
        if bool((low > high).any()):
            raise DeepEnsembleError(f"Intervalle inférieur > supérieur pour {target}.")
        covered = (ytrue >= low) & (ytrue <= high)
        width = high - low
        intervals[target] = {
            "n": int(ytrue.size),
            "nominal_coverage": float(upper - lower),
            "empirical_coverage": float(covered.mean()),
            "mean_width": float(width.mean()),
            "median_width": float(np.median(width)),
        }
    return {
        "interval": [float(lower), float(upper)],
        "per_target": intervals,
        "note": "Couverture empirique descriptive, pas une garantie probabiliste calibrée.",
    }


def summarize_ensemble(
    members: Sequence[Mapping[str, np.ndarray]],
    truths: Mapping[str, np.ndarray],
    *,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
) -> dict[str, Any]:
    """Agrège l'ensemble et évalue moyenne, dispersion, couverture et largeur."""

    aggregate = aggregate_ensemble(
        members, quantile_levels=(lower_quantile, 0.5, upper_quantile)
    )
    missing = set(TARGET_LABELS) - set(truths)
    if missing:
        raise DeepEnsembleError(f"Cibles manquantes dans truths : {sorted(missing)}.")
    intervals = {
        target: {
            "lower": aggregate["per_target"][target]["quantiles"][str(lower_quantile)],
            "upper": aggregate["per_target"][target]["quantiles"][str(upper_quantile)],
        }
        for target in TARGET_LABELS
    }
    coverage = ensemble_interval_coverage(
        intervals, truths, lower=lower_quantile, upper=upper_quantile
    )
    per_target: dict[str, Any] = {}
    for target in TARGET_LABELS:
        mean = aggregate["per_target"][target]["mean"]
        ytrue = np.asarray(truths[target], dtype=np.float64).reshape(-1)
        if ytrue.size != mean.size or not np.isfinite(ytrue).all():
            raise DeepEnsembleError(f"Vérités invalides pour {target}.")
        per_target[target] = {
            "mae_mean": mae(ytrue, mean),
            "rmse_mean": rmse(ytrue, mean),
            "mean_ensemble_std": float(np.mean(aggregate["per_target"][target]["std"])),
            "coverage": coverage["per_target"][target],
        }
    return {
        "n_members": len(members),
        "per_target": per_target,
        "aggregate_metadata": aggregate["nomenclature"],
        "hlc_mean_consistency_max_abs": aggregate["hlc_mean_consistency_max_abs"],
        "note": "Ensemble évalué sur validation interne ; aucune inférence test 35–40.",
    }


__all__ = [
    "DeepEnsembleError",
    "aggregate_ensemble",
    "ensemble_interval_coverage",
    "summarize_ensemble",
]
