"""Extraction vectorisée des 30 features (`features_30_v002`).

Toutes les opérations sont des tenseurs PyTorch appliqués à des blocs
``(n, T)``. Aucune boucle Python par simulation.

Conventions
-----------
- ``dt = 120 s`` (``schema.DT_SECONDS``) -> 30 pas par heure.
- Les dérivées sont exprimées **par heure** (``x 30``) pour rester
  interprétables physiquement.
- Série constante : ``std``, ``iqr``, ``slope``, ``diff_std``, ``corr`` = 0.
- Corrélation indéfinie (variance nulle) : 0,0 explicitement, jamais un bruit
  de virgule flottante.
"""

from __future__ import annotations

import torch

from coenergy.data.schema import DT_SECONDS
from coenergy.features.schema import FEATURE_NAMES

FEATURE_DTYPE = torch.float32
STD_EPS = 1e-8
CONST_RTOL = 1e-6
CORR_EPS = 1e-9
ENERGY_EPS = 1e-8

STEPS_PER_HOUR = 3600.0 / DT_SECONDS


class FeatureExtractionError(ValueError):
    """Entrée non exploitable (non finie, dimensions incohérentes)."""


def _check_inputs(T_int: torch.Tensor, U: torch.Tensor) -> None:
    if T_int.ndim != 2 or U.ndim != 2:
        raise FeatureExtractionError(
            f"Attendu des tenseurs (n, T) ; reçu {tuple(T_int.shape)} et {tuple(U.shape)}"
        )
    if T_int.shape != U.shape:
        raise FeatureExtractionError(
            f"T_int {tuple(T_int.shape)} et U {tuple(U.shape)} doivent avoir la même forme"
        )
    if T_int.shape[1] < 2:
        raise FeatureExtractionError("Au moins 2 pas de temps sont nécessaires.")
    if not torch.isfinite(T_int).all() or not torch.isfinite(U).all():
        raise FeatureExtractionError("Valeurs non finies (NaN/Inf) dans l'entrée.")


def _is_constant(x: torch.Tensor) -> torch.Tensor:
    span = x.amax(dim=1) - x.amin(dim=1)
    scale = torch.maximum(x.mean(dim=1).abs(), torch.ones_like(span))
    return span <= CONST_RTOL * scale


def _safe_std(x: torch.Tensor, constant: torch.Tensor) -> torch.Tensor:
    std = x.std(dim=1, unbiased=False)
    return torch.where(constant, torch.zeros_like(std), std)


def _quantiles(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.quantile(x, torch.tensor([0.25, 0.5, 0.75], dtype=x.dtype, device=x.device), dim=1)
    return q[0], q[1], q[2]


def _slope(x: torch.Tensor, constant: torch.Tensor) -> torch.Tensor:
    length = x.shape[1]
    t = torch.arange(length, dtype=x.dtype, device=x.device)
    t = t - t.mean()
    denominator = (t * t).sum()
    centered = x - x.mean(dim=1, keepdim=True)
    slope = (centered * t).sum(dim=1) / denominator
    slope = slope * STEPS_PER_HOUR
    return torch.where(constant, torch.zeros_like(slope), slope)


def _peak_position(x: torch.Tensor, constant: torch.Tensor) -> torch.Tensor:
    position = x.argmax(dim=1).to(x.dtype) * (DT_SECONDS / 3600.0)
    return torch.where(constant, torch.zeros_like(position), position)


def _diff_std(x: torch.Tensor, constant: torch.Tensor) -> torch.Tensor:
    diff = x[:, 1:] - x[:, :-1]
    std = diff.std(dim=1, unbiased=False) * STEPS_PER_HOUR
    return torch.where(constant, torch.zeros_like(std), std)


def _on_runs(on: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Retourne (nombre de démarrages, durée moyenne des séquences ON)."""

    batch = on.shape[0]
    zeros = torch.zeros(batch, 1, dtype=on.dtype, device=on.device)
    padded = torch.cat([zeros, on, zeros], dim=1)
    delta = torch.diff(padded, dim=1)

    starts = (delta == 1).nonzero(as_tuple=False)
    ends = (delta == -1).nonzero(as_tuple=False)
    if starts.numel() == 0:
        empty = torch.zeros(batch, dtype=on.dtype, device=on.device)
        return empty, empty

    # Chaque séquence ON produit un démarrage puis une fin : les deux listes
    # sont alignées ligne par ligne, dans l'ordre temporel.
    lengths = (ends[:, 1] - starts[:, 1]).to(on.dtype)
    sums = torch.zeros(batch, dtype=on.dtype, device=on.device).index_add_(0, starts[:, 0], lengths)
    counts = torch.zeros(batch, dtype=on.dtype, device=on.device).index_add_(
        0, starts[:, 0], torch.ones_like(lengths)
    )
    return counts, sums / counts.clamp_min(1)


def _longest_run(on: torch.Tensor) -> torch.Tensor:
    """Longueur de la plus longue séquence de 1 par ligne (0 si aucune)."""

    cumulative = torch.cumsum(on, dim=1)
    reset = torch.cummax(cumulative * (1.0 - on), dim=1).values
    return (cumulative - reset).amax(dim=1)


def _pearson(t: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    tc = t - t.mean(dim=1, keepdim=True)
    uc = u - u.mean(dim=1, keepdim=True)
    numerator = (tc * uc).sum(dim=1)
    denominator = tc.norm(dim=1) * uc.norm(dim=1)
    corr = numerator / denominator.clamp_min(CORR_EPS)
    return torch.where(denominator > CORR_EPS, corr, torch.zeros_like(corr))


def extract_features(
    T_int: torch.Tensor,
    U: torch.Tensor,
    *,
    dt_seconds: float = float(DT_SECONDS),
) -> dict[str, torch.Tensor]:
    """Calcule les 30 features pour un bloc de simulations.

    Args:
        T_int: tenseur ``(n, T)``, température intérieure en °C.
        U: tenseur ``(n, T)``, puissance de chauffage en W.
        dt_seconds: pas de temps ; sert aux conversions horaires et à l'énergie.

    Returns:
        dict ``{nom_feature: tenseur (n,)}`` dans l'ordre de ``FEATURE_NAMES``.
    """

    if dt_seconds != float(DT_SECONDS):
        raise FeatureExtractionError(
            f"dt_seconds={dt_seconds} incompatible avec schema.DT_SECONDS={DT_SECONDS}"
        )

    _check_inputs(T_int, U)
    T_int = T_int.to(FEATURE_DTYPE)
    U = U.to(FEATURE_DTYPE)

    const_t = _is_constant(T_int)
    const_u = _is_constant(U)

    features: dict[str, torch.Tensor] = {}

    for channel, x, constant in (("T_int", T_int, const_t), ("U", U, const_u)):
        q25, median, q75 = _quantiles(x)
        std = _safe_std(x, constant)
        features[f"{channel}__mean"] = x.mean(dim=1)
        features[f"{channel}__std"] = std
        features[f"{channel}__min"] = x.amin(dim=1)
        features[f"{channel}__max"] = x.amax(dim=1)
        features[f"{channel}__median"] = median
        features[f"{channel}__q25"] = q25
        features[f"{channel}__q75"] = q75
        features[f"{channel}__iqr"] = torch.where(constant, torch.zeros_like(q75), q75 - q25)

        features[f"{channel}__final"] = x[:, -1]
        features[f"{channel}__slope_per_hour"] = _slope(x, constant)
        features[f"{channel}__diff_std_per_hour"] = _diff_std(x, constant)
        features[f"{channel}__peak_position_hour"] = _peak_position(x, constant)

    on = (U > 0).to(FEATURE_DTYPE)
    n_starts, mean_on_duration = _on_runs(on)
    max_off = _longest_run(1.0 - on) * (dt_seconds / 3600.0)
    energy_kwh = U.sum(dim=1) * dt_seconds / 3.6e6

    features["U__activation_rate"] = on.mean(dim=1)
    features["U__n_starts"] = n_starts
    features["U__mean_on_duration"] = mean_on_duration
    features["U__max_off_duration_hour"] = max_off

    corr = _pearson(T_int, U)
    corr = torch.where(const_t | const_u, torch.zeros_like(corr), corr)
    amplitude = T_int.amax(dim=1) - T_int.amin(dim=1)
    amp_per_kwh = torch.where(
        energy_kwh > ENERGY_EPS,
        amplitude / energy_kwh.clamp_min(ENERGY_EPS),
        torch.zeros_like(energy_kwh),
    )

    features["phys__corr_TU"] = corr
    features["phys__temp_amp_per_kwh"] = amp_per_kwh

    missing = [name for name in FEATURE_NAMES if name not in features]
    extra = [name for name in features if name not in FEATURE_NAMES]
    if missing or extra:
        raise FeatureExtractionError(
            f"Contrat de features violé — manquantes : {missing}, surnuméraires : {extra}"
        )

    return {name: features[name].detach().to(FEATURE_DTYPE) for name in FEATURE_NAMES}


__all__ = [
    "FeatureExtractionError",
    "extract_features",
]
