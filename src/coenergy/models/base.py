"""Contrat commun des modèles thermiques.

Tous les modèles (M0–M4) doivent exposer :

- ``forward(features) -> {"HLC": ..., "Hb": ..., "CDT": ...}`` ;
- ``architecture_config() -> dict`` ;
- des sorties **positives** en unités physiques ;
- ``HLC == Hb[:, 0] + Hb[:, 1]`` exactement (à la tolérance numérique près).

Ce module ne contient aucune logique d'entraînement : il fournit uniquement
les types et la validation du contrat.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

from coenergy.data.schema import CONSTRAINT_TOLERANCE

OUTPUT_KEYS: tuple[str, ...] = ("HLC", "Hb", "CDT")
#: Tolérance alignée sur le contrat de données. En float32, ``HLC`` peut
#: dépasser 1000 : l'arrondi d'une somme de deux composantes atteint ~1e-5.
#: La construction reste exacte ; seule la comparaison numérique est tolérante.
RECONSTRUCTION_TOLERANCE = CONSTRAINT_TOLERANCE


class ModelContractError(ValueError):
    """Sortie de modèle non conforme au contrat physique."""


@runtime_checkable
class ThermalModelProtocol(Protocol):
    """Interface minimale partagée par tous les modèles."""

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]: ...

    def architecture_config(self) -> dict[str, Any]: ...


def validate_model_output(
    outputs: dict[str, torch.Tensor],
    *,
    batch_size: int,
    reconstruction_tolerance: float = RECONSTRUCTION_TOLERANCE,
) -> None:
    """Valide clés, formes, positivité et reconstruction de HLC.

    Lève :class:`ModelContractError` avec un message explicite. Aucune
    transformation n'est appliquée : la validation ne masque jamais une
    violation physique.
    """

    if not isinstance(outputs, dict):
        raise ModelContractError(f"Sortie attendue dict, reçu {type(outputs).__name__}.")
    missing = [key for key in OUTPUT_KEYS if key not in outputs]
    if missing:
        raise ModelContractError(f"Clés de sortie manquantes : {missing}.")

    hlc, hb, cdt = outputs["HLC"], outputs["Hb"], outputs["CDT"]
    if hlc.ndim != 2 or hlc.shape != (batch_size, 1):
        raise ModelContractError(f"HLC doit avoir la forme ({batch_size}, 1), reçu {hlc.shape}.")
    if hb.ndim != 2 or hb.shape != (batch_size, 2):
        raise ModelContractError(f"Hb doit avoir la forme ({batch_size}, 2), reçu {hb.shape}.")
    if cdt.ndim != 2 or cdt.shape != (batch_size, 3):
        raise ModelContractError(f"CDT doit avoir la forme ({batch_size}, 3), reçu {cdt.shape}.")

    for name, tensor in (("HLC", hlc), ("Hb", hb), ("CDT", cdt)):
        if not torch.isfinite(tensor).all():
            raise ModelContractError(f"{name} contient des valeurs non finies.")
        if bool((tensor < 0).any()):
            raise ModelContractError(f"{name} contient des valeurs négatives (positivité requise).")

    reconstructed = hb.sum(dim=1, keepdim=True)
    if not torch.allclose(hlc, reconstructed, atol=reconstruction_tolerance, rtol=0.0):
        maximum = float((hlc - reconstructed).abs().max().item())
        raise ModelContractError(
            "Reconstruction HLC invalide : max|HLC - (HLC_mit + HLC_ext)| = "
            f"{maximum:.3e} > {reconstruction_tolerance:.1e}."
        )


__all__ = [
    "OUTPUT_KEYS",
    "RECONSTRUCTION_TOLERANCE",
    "ModelContractError",
    "ThermalModelProtocol",
    "validate_model_output",
]
