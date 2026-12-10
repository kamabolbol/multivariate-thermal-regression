"""Validation automatique d'un batch de simulations.

Les contrôles sont volontairement explicites : chaque problème est accumulé
puis levé dans une seule exception ``BatchValidationError`` avec un message
exploitable. Cela évite de découvrir les erreurs une par une.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from coenergy.data.schema import (
    ACTIVE_SOLICITATION,
    CONSTRAINT_TOLERANCE,
    HB_LABELS,
    N_PER_BATCH,
    T,
)

_REQUIRED_ATTRIBUTES = (
    "HLC",
    "Hb",
    "CDT",
    "indoor_temperature",
    "indoor_U",
    "solicitation",
    "solicitation_field_names",
    "Hb_labels",
)


class BatchValidationError(ValueError):
    """Erreur de validation d'un batch."""

    def __init__(self, batch_name: str, issues: Sequence[str]) -> None:
        self.batch_name = batch_name
        self.issues = list(issues)
        details = "\n".join(f"  - {issue}" for issue in self.issues)
        super().__init__(f"Batch invalide '{batch_name}' :\n{details}")


@dataclass(frozen=True)
class BatchValidationReport:
    """Résumé des contrôles réussis sur un batch."""

    name: str
    n_simulations: int
    n_timesteps: int
    constraint_max_abs_error: float
    nan_count: int
    inf_count: int
    hlc_min: float
    hlc_max: float
    hb_min: float
    cdt_min: float
    u_min: float
    u_max: float
    t_int_min: float
    t_int_max: float
    solicitation_fields: list[str]


def _as_tensor(batch: Any, attribute: str, batch_name: str) -> torch.Tensor:
    if not hasattr(batch, attribute):
        raise BatchValidationError(
            batch_name,
            [f"attribut manquant : {attribute}"],
        )
    value = getattr(batch, attribute)
    if not isinstance(value, torch.Tensor):
        raise BatchValidationError(
            batch_name,
            [f"{attribute} doit être un torch.Tensor, reçu {type(value)!r}"],
        )
    return value


def collect_validation_issues(
    batch: Any,
    name: str = "batch",
    *,
    expected_n: int = N_PER_BATCH,
    expected_t: int = T,
    tolerance: float = CONSTRAINT_TOLERANCE,
) -> list[str]:
    """Retourne la liste des problèmes détectés, sans lever d'exception."""

    issues: list[str] = []

    missing = [attribute for attribute in _REQUIRED_ATTRIBUTES if not hasattr(batch, attribute)]
    if missing:
        return [f"attributs manquants : {', '.join(missing)}"]

    HLC = _as_tensor(batch, "HLC", name)
    Hb = _as_tensor(batch, "Hb", name)
    CDT = _as_tensor(batch, "CDT", name)
    T_int = _as_tensor(batch, "indoor_temperature", name)
    U = _as_tensor(batch, "indoor_U", name)
    solicitation = _as_tensor(batch, "solicitation", name)

    # ------------------------------------------------------------------
    # Dimensions
    # ------------------------------------------------------------------
    expected_shapes = {
        "HLC": (expected_n,),
        "Hb": (expected_n, 2),
        "CDT": (expected_n, 3),
        "indoor_temperature": (expected_n, expected_t),
        "indoor_U": (expected_n, expected_t),
    }
    for attribute, expected_shape in expected_shapes.items():
        tensor = getattr(batch, attribute)
        if tuple(tensor.shape) != expected_shape:
            issues.append(f"{attribute} : shape {tuple(tensor.shape)}, attendu {expected_shape}")

    if HLC.ndim != 1:
        # Les contrôles suivants supposent un vecteur ; on s'arrête proprement.
        return issues

    n_simulations = HLC.shape[0]
    if solicitation.ndim != 2 or solicitation.shape[0] != n_simulations:
        issues.append(
            f"solicitation : shape {tuple(solicitation.shape)}, attendu ({n_simulations}, n_champs)"
        )

    # ------------------------------------------------------------------
    # Types
    # ------------------------------------------------------------------
    for attribute in (
        "HLC",
        "Hb",
        "CDT",
        "indoor_temperature",
        "indoor_U",
        "solicitation",
    ):
        tensor = getattr(batch, attribute)
        if not torch.is_floating_point(tensor):
            issues.append(f"{attribute} : dtype {tensor.dtype}, attendu un type flottant")

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------
    if list(batch.Hb_labels) != HB_LABELS:
        issues.append(
            f"Hb_labels = {list(batch.Hb_labels)!r}, attendu {HB_LABELS!r} "
            "(HLC_mit doit être en premier)"
        )

    field_names = list(batch.solicitation_field_names)
    if len(field_names) != solicitation.shape[1]:
        issues.append(
            "solicitation_field_names : "
            f"{len(field_names)} noms pour {solicitation.shape[1]} colonnes"
        )
    missing_active = [field for field in ACTIVE_SOLICITATION if field not in field_names]
    if missing_active:
        issues.append(f"paramètres de sollicitation actifs absents : {missing_active}")

    # ------------------------------------------------------------------
    # NaN / Inf
    # ------------------------------------------------------------------
    for attribute in (
        "HLC",
        "Hb",
        "CDT",
        "indoor_temperature",
        "indoor_U",
        "solicitation",
    ):
        tensor = getattr(batch, attribute)
        if not torch.isfinite(tensor).all():
            issues.append(
                f"{attribute} : {int(torch.isnan(tensor).sum())} NaN, "
                f"{int(torch.isinf(tensor).sum())} Inf"
            )

    # ------------------------------------------------------------------
    # Positivité et plages physiques
    # ------------------------------------------------------------------
    positivity = {
        "HLC": HLC,
        "Hb": Hb,
        "CDT": CDT,
        "indoor_U": U,
    }
    for attribute, tensor in positivity.items():
        if (tensor < 0).any():
            issues.append(f"{attribute} : {int((tensor < 0).sum())} valeurs négatives")

    if HLC.numel() > 0 and (HLC <= 0).any():
        issues.append("HLC : valeurs nulles ou négatives détectées")
    if Hb.numel() > 0 and (Hb <= 0).any():
        issues.append("Hb : valeurs nulles ou négatives détectées")
    if CDT.numel() > 0 and (CDT <= 0).any():
        issues.append("CDT : valeurs nulles ou négatives détectées")

    if T_int.numel() > 0 and ((T_int < -100.0) | (T_int > 100.0)).any():
        issues.append("indoor_temperature : valeurs hors plage [-100, 100] °C")
    if U.numel() > 0 and (U > 1.0e6).any():
        issues.append("indoor_U : valeurs > 1e6 W")

    # ------------------------------------------------------------------
    # Contrainte physique HLC = HLC_mit + HLC_ext
    # ------------------------------------------------------------------
    if Hb.shape == (n_simulations, 2):
        constraint_error = (HLC - Hb.sum(dim=1)).abs()
        max_error = float(constraint_error.max().item()) if constraint_error.numel() else 0.0
        if max_error >= tolerance:
            issues.append(
                "contrainte HLC = HLC_mit + HLC_ext violée : "
                f"écart max {max_error:.6e} >= {tolerance:.1e}"
            )

    return issues


def validate_batch_report(
    batch: Any,
    name: str = "batch",
    *,
    expected_n: int = N_PER_BATCH,
    expected_t: int = T,
    tolerance: float = CONSTRAINT_TOLERANCE,
) -> BatchValidationReport:
    """Valide un batch et retourne un rapport, ou lève ``BatchValidationError``."""

    issues = collect_validation_issues(
        batch,
        name,
        expected_n=expected_n,
        expected_t=expected_t,
        tolerance=tolerance,
    )
    if issues:
        raise BatchValidationError(name, issues)

    HLC = batch.HLC
    Hb = batch.Hb
    CDT = batch.CDT
    U = batch.indoor_U
    T_int = batch.indoor_temperature

    constraint_error = (HLC - Hb.sum(dim=1)).abs()
    nan_count = sum(
        int(torch.isnan(getattr(batch, attribute)).sum())
        for attribute in (
            "HLC",
            "Hb",
            "CDT",
            "indoor_temperature",
            "indoor_U",
            "solicitation",
        )
    )
    inf_count = sum(
        int(torch.isinf(getattr(batch, attribute)).sum())
        for attribute in (
            "HLC",
            "Hb",
            "CDT",
            "indoor_temperature",
            "indoor_U",
            "solicitation",
        )
    )

    return BatchValidationReport(
        name=name,
        n_simulations=int(HLC.shape[0]),
        n_timesteps=int(T_int.shape[1]),
        constraint_max_abs_error=float(constraint_error.max().item()),
        nan_count=nan_count,
        inf_count=inf_count,
        hlc_min=float(HLC.min().item()),
        hlc_max=float(HLC.max().item()),
        hb_min=float(Hb.min().item()),
        cdt_min=float(CDT.min().item()),
        u_min=float(U.min().item()),
        u_max=float(U.max().item()),
        t_int_min=float(T_int.min().item()),
        t_int_max=float(T_int.max().item()),
        solicitation_fields=list(batch.solicitation_field_names),
    )


def validate_batch(
    batch: Any,
    name: str = "batch",
    *,
    expected_n: int = N_PER_BATCH,
    expected_t: int = T,
    tolerance: float = CONSTRAINT_TOLERANCE,
) -> bool:
    """Valide un batch et retourne ``True``, ou lève ``BatchValidationError``.

    Cette fonction est l'interface simple utilisée par les tests et les scripts.
    Utiliser :func:`validate_batch_report` lorsque le rapport détaillé est
    nécessaire (manifestes, audit).
    """

    validate_batch_report(
        batch,
        name,
        expected_n=expected_n,
        expected_t=expected_t,
        tolerance=tolerance,
    )
    return True


__all__ = [
    "BatchValidationError",
    "BatchValidationReport",
    "collect_validation_issues",
    "validate_batch",
    "validate_batch_report",
]
