"""Modèles thermiques et factory de résolution.

Point d'entrée public :

- :func:`build_model` : instancie un modèle depuis le registre TOML ;
- :func:`model_metadata` : métadonnées sans instanciation ;
- :class:`ThermalModel` : implémentation M1 de référence.
"""

from __future__ import annotations

from coenergy.models.base import (
    ModelContractError,
    ThermalModelProtocol,
    validate_model_output,
)
from coenergy.models.factory import (
    ModelNotImplementedError,
    build_model,
    model_metadata,
    resolve_model_class,
)
from coenergy.models.mlp import MLPEncoder, ThermalModel

__all__ = [
    "MLPEncoder",
    "ModelContractError",
    "ModelNotImplementedError",
    "ThermalModel",
    "ThermalModelProtocol",
    "build_model",
    "model_metadata",
    "resolve_model_class",
    "validate_model_output",
]
