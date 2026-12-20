"""Portail P12 — aucune contrainte physique additionnelle n'est approuvée.

Décision documentée : seules les contraintes existantes du contrat modèle
(positivité des sorties et ``HLC = HLC_mit + HLC_ext``) sont actives. Aucune
pénalité arbitraire n'est implémentée ; toute future relation physique devra
faire l'objet d'une proposition scientifique écrite et d'une décision humaine
explicite avant ajout.
"""

from __future__ import annotations

APPROVED_EXTRA_CONSTRAINTS: tuple[str, ...] = ()
EXISTING_CONTRACT_CONSTRAINTS: tuple[str, ...] = (
    "outputs_positive",
    "HLC = HLC_mit + HLC_ext",
)


class PhysicsRegularizerError(ValueError):
    """Regulariseur non approuvé ou tentative d'activation silencieuse."""


def available_physics_regularizers() -> tuple[str, ...]:
    return APPROVED_EXTRA_CONSTRAINTS


def get_physics_regularizer(name: str):
    if not APPROVED_EXTRA_CONSTRAINTS:
        raise PhysicsRegularizerError(
            "Aucune contrainte physique supplémentaire n'est approuvée (P12). "
            f"Demande refusée : {name!r}."
        )
    raise PhysicsRegularizerError(f"Regulariseur inconnu : {name!r}.")


__all__ = [
    "APPROVED_EXTRA_CONSTRAINTS",
    "EXISTING_CONTRACT_CONSTRAINTS",
    "PhysicsRegularizerError",
    "available_physics_regularizers",
    "get_physics_regularizer",
]
