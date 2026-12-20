"""Factory de modèles : résolution sécurisée depuis le registre TOML.

Aucun chargement dynamique arbitraire : le module doit appartenir au package
``coenergy.models`` et la classe doit être constructible avec les paramètres
fournis. Les modèles déclarés mais non implémentés lèvent
:class:`ModelNotImplementedError`.
"""

from __future__ import annotations

import importlib
from typing import Any

import torch
from torch import nn

from coenergy.models.base import (
    ModelContractError,
    ThermalModelProtocol,
    validate_model_output,
)
from coenergy.models.registry import ModelRecord, get_model_record

ALLOWED_MODULE_PREFIX = "coenergy.models."


class ModelNotImplementedError(NotImplementedError):
    """Modèle déclaré dans le registre mais sans implémentation."""


def resolve_model_class(model_key: str) -> type[nn.Module]:
    """Résout la classe d'un modèle et vérifie son origine."""

    record = get_model_record(model_key)
    return _resolve_class(record)


def _resolve_class(record: ModelRecord) -> type[nn.Module]:
    if not record.implemented:
        raise ModelNotImplementedError(
            f"Le modèle '{record.model_id}' ({record.name}) est déclaré mais non implémenté. "
            "Ajoutez 'module' et 'class' dans configs/model_registry.toml."
        )
    module_name = str(record.module)
    if not module_name.startswith(ALLOWED_MODULE_PREFIX):
        raise ModelNotImplementedError(
            f"Module non autorisé pour '{record.key}' : {module_name!r}. "
            f"Le préfixe requis est {ALLOWED_MODULE_PREFIX!r}."
        )
    module = importlib.import_module(module_name)
    try:
        candidate = getattr(module, str(record.class_name))
    except AttributeError as exc:
        raise ModelNotImplementedError(
            f"Classe '{record.class_name}' introuvable dans '{module_name}'."
        ) from exc
    if not isinstance(candidate, type) or not issubclass(candidate, nn.Module):
        raise ModelNotImplementedError(
            f"'{module_name}.{record.class_name}' n'est pas une sous-classe de nn.Module."
        )
    return candidate


def build_model(
    model_key: str,
    *,
    device: torch.device | str | None = None,
    validate: bool = True,
    contract_input_dim: int | None = None,
    contract_input_shape: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> nn.Module:
    """Instancie un modèle, le place sur ``device`` et valide son contrat.

    ``kwargs`` sont transmis au constructeur. Pour la validation de contrat,
    ``contract_input_shape`` (hors dimension batch) est prioritaire, sinon
    ``contract_input_dim`` / ``kwargs["input_dim"]`` pour les modèles tabulaires,
    sinon la forme est déduite de ``architecture_config()`` pour les modèles
    séries exposant ``input_layout``.
    """

    record = get_model_record(model_key)
    model_class = _resolve_class(record)
    model = model_class(**kwargs)
    if device is not None:
        model = model.to(torch.device(device))

    if validate:
        input_shape = contract_input_shape
        if input_shape is None:
            if contract_input_dim is not None:
                input_shape = (int(contract_input_dim),)
            elif kwargs.get("input_dim") is not None:
                input_shape = (int(kwargs["input_dim"]),)
            else:
                input_shape = _infer_series_input_shape(model)
        _check_contract(model, record, input_dim=input_shape)
    return model


def _infer_series_input_shape(model: nn.Module) -> tuple[int, ...] | None:
    config_fn = getattr(model, "architecture_config", None)
    if not callable(config_fn):
        return None
    try:
        architecture = config_fn()
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(architecture, dict):
        return None
    layout = architecture.get("input_layout")
    channels = architecture.get("input_channels")
    length = architecture.get("sequence_length")
    if layout not in {"NCT", "NTC"} or channels is None or length is None:
        return None
    if layout == "NTC":
        return (int(length), int(channels))
    return (int(channels), int(length))


def _check_contract(
    model: nn.Module,
    record: ModelRecord,
    *,
    input_dim: tuple[int, ...] | None,
) -> None:
    if not isinstance(model, ThermalModelProtocol):
        raise ModelContractError(
            f"'{record.key}' n'expose pas forward()/architecture_config() conformément au contrat."
        )
    if input_dim is None:
        return
    was_training = model.training
    model.eval()
    try:
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        with torch.no_grad():
            outputs = model(torch.zeros(2, *input_dim, device=device))
    finally:
        model.train(was_training)
    validate_model_output(outputs, batch_size=2)


def model_metadata(model_key: str) -> dict[str, Any]:
    """Métadonnées sérialisables d'un modèle (sans instanciation)."""

    record = get_model_record(model_key)
    return {
        "key": record.key,
        "model_id": record.model_id,
        "name": record.name,
        "family": record.family,
        "version": record.version,
        "architecture": record.architecture,
        "description": record.description,
        "implemented": record.implemented,
    }


__all__ = [
    "ALLOWED_MODULE_PREFIX",
    "ModelNotImplementedError",
    "build_model",
    "model_metadata",
    "resolve_model_class",
]
