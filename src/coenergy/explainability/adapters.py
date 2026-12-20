"""Adaptation explicite des layouts et chargement des checkpoints (P2)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import torch
from torch import nn

from coenergy.data.schema import N_INPUT_CHANNELS, OUTPUT_SLICES, TARGET_LABELS, T
from coenergy.explainability.contracts import (
    ExplanationContext,
    ExplanationContractError,
    ExplanationRequest,
    file_sha256,
)
from coenergy.models.factory import build_model, resolve_model_class
from coenergy.training.checkpoint import load_checkpoint


def model_input_layout(model_key: str) -> str:
    """Layout public d'entrée du modèle : ``NCT`` ou ``NTC``."""

    if model_key in {"gru", "lstm"}:
        return "NTC"
    return "NCT"


def prepare_model_input(series: Any, layout: str) -> torch.Tensor:
    """Convertit une série canonique ``(B, 2, 240)`` vers le layout du modèle.

    - ``NCT`` : ``(B, 2, 240)`` (CNN1D, CNN1D-GRU, MLP non concerné) ;
    - ``NTC`` : ``(B, 240, 2)`` par transposition explicite ``(0, 2, 1)`` (GRU).

    Toute autre forme ou layout est refusé sans conversion silencieuse.
    """

    if not isinstance(layout, str):
        raise ExplanationContractError("layout doit être une chaîne ('NCT' ou 'NTC').")
    normalized_layout = layout.upper()
    if normalized_layout not in {"NCT", "NTC"}:
        raise ExplanationContractError(f"Layout inconnu : {layout!r}.")
    tensor = series if isinstance(series, torch.Tensor) else torch.as_tensor(series)
    if tensor.ndim != 3:
        raise ExplanationContractError(
            f"Entrée attendue de dimension 3 (B,2,240), reçu {tuple(tensor.shape)}."
        )
    if tensor.shape[1] != N_INPUT_CHANNELS or tensor.shape[2] != T:
        raise ExplanationContractError(
            f"Forme canonique attendue (B, {N_INPUT_CHANNELS}, {T}), reçu {tuple(tensor.shape)}."
        )
    if not torch.is_floating_point(tensor):
        tensor = tensor.to(torch.float32)
    if normalized_layout == "NCT":
        return tensor
    return tensor.transpose(1, 2).contiguous()


def canonicalize_attribution(attribution: Any, layout: str) -> torch.Tensor:
    """Ramène une attribution au layout canonique ``(..., 2, 240)``."""

    tensor = attribution if isinstance(attribution, torch.Tensor) else torch.as_tensor(attribution)
    if tensor.ndim < 3:
        raise ExplanationContractError("Attribution attendue avec au moins 3 dimensions.")
    if layout.upper() == "NTC":
        return tensor.transpose(-1, -2)
    if layout.upper() != "NCT":
        raise ExplanationContractError(f"Layout inconnu : {layout!r}.")
    return tensor


def target_tensor(outputs: dict[str, torch.Tensor], target: str) -> torch.Tensor:
    if target not in TARGET_LABELS:
        raise ExplanationContractError(f"Cible inconnue : {target!r}.")
    source, column = OUTPUT_SLICES[target]
    values = outputs[source]
    if column is None:
        return values.reshape(values.shape[0])
    return values[:, column]


def target_tensor_column(outputs: dict[str, torch.Tensor], target: str) -> torch.Tensor:
    """Retourne la cible explicite sous forme ``(B, 1)`` pour les explainers."""

    if target not in TARGET_LABELS:
        raise ExplanationContractError(f"Cible inconnue : {target!r}.")
    source, column = OUTPUT_SLICES[target]
    values = outputs[source]
    if values.ndim != 2:
        raise ExplanationContractError(
            f"Sortie {source!r} attendue en 2D (B, sorties), reçue {tuple(values.shape)}."
        )
    if column is None:
        return values.reshape(values.shape[0], 1)
    return values[:, column : column + 1]


def _signature_kwargs(model_class: type[nn.Module], candidate: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(model_class.__init__).parameters
    flattened = dict(candidate)
    encoder = candidate.get("encoder")
    if isinstance(encoder, dict):
        for key in ("conv_channels", "kernels", "paddings", "pool_sizes", "activation"):
            if key in encoder and key not in flattened:
                flattened[key] = encoder[key]
    accepted = {
        key: value
        for key, value in flattened.items()
        if key in parameters and key not in {"self", "encoder"}
    }
    # Les listes JSON sont converties en tuples pour nos constructeurs.
    for key, value in list(accepted.items()):
        if key in {"conv_channels", "kernels", "paddings", "pool_sizes", "hidden_dims"} and isinstance(
            value, list
        ):
            accepted[key] = tuple(value)
    return accepted


def build_model_from_architecture(
    model_key: str,
    architecture: dict[str, Any],
    *,
    deterministic_means: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    model_class = resolve_model_class(model_key)
    kwargs = _signature_kwargs(model_class, architecture)
    if deterministic_means:
        for key in ("hb_means", "cdt_means"):
            if key in deterministic_means and key in inspect.signature(model_class.__init__).parameters:
                kwargs[key] = deterministic_means[key]
    # Ne pas passer output_dim aux modèles qui ne l'acceptent pas : filtré ci-dessus.
    contract_dim = kwargs.get("input_dim")
    return build_model(
        model_key,
        device=device,
        contract_input_dim=contract_dim,
        **kwargs,
    )


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    model_key: str,
    layout: str | None = None,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any], str]:
    """Recharge un modèle depuis un checkpoint et vérifie son contrat."""

    source = Path(checkpoint_path)
    if not source.is_file():
        raise ExplanationContractError(f"Checkpoint introuvable : {source}")
    payload = load_checkpoint(source, map_location="cpu")
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ExplanationContractError("Checkpoint sans model_state_dict.")
    architecture = payload.get("model_config") or payload.get("architecture_config") or {}
    if not isinstance(architecture, dict) or not architecture:
        raise ExplanationContractError("Checkpoint sans architecture_config/model_config.")
    normalization = payload.get("normalization") or {}
    means: dict[str, Any] = {}
    targets = normalization.get("targets", {}) if isinstance(normalization, dict) else {}
    if isinstance(targets, dict):
        try:
            means["hb_means"] = (
                float(targets["HLC_mit"]["mean"]),
                float(targets["HLC_ext"]["mean"]),
            )
            means["cdt_means"] = (
                float(targets["tau_b"]["mean"]),
                float(targets["tau_n"]["mean"]),
                float(targets["tau_inf"]["mean"]),
            )
        except (KeyError, TypeError, ValueError):
            means = {}
    model = build_model_from_architecture(
        model_key, architecture, deterministic_means=means or None, device=device
    )
    try:
        model.load_state_dict(payload["model_state_dict"])
    except Exception as exc:
        raise ExplanationContractError(f"State dict incompatible avec {model_key} : {exc}") from exc
    expected_layout = layout or model_input_layout(model_key)
    if expected_layout not in {"NCT", "NTC"}:
        raise ExplanationContractError(f"Layout invalide : {expected_layout}.")
    model.eval()
    return model, architecture, expected_layout


def build_context(
    request: ExplanationRequest,
    *,
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    config: dict[str, Any] | None = None,
    normalization: dict[str, Any] | None = None,
    layout: str | None = None,
) -> ExplanationContext:
    request.validate()
    checkpoint = Path(checkpoint_path)
    model, architecture, effective_layout = load_model_from_checkpoint(
        checkpoint, model_key=request.model_key, layout=layout, device=device
    )
    payload = load_checkpoint(checkpoint, map_location="cpu")
    normalization_payload = normalization or payload.get("normalization") or {}
    return ExplanationContext(
        request=request,
        model=model,
        architecture=architecture,
        layout=effective_layout,
        checkpoint_path=checkpoint,
        checkpoint_sha256=file_sha256(checkpoint),
        config=config or {},
        normalization=normalization_payload,
    )


def target_output_has_grad(output: torch.Tensor) -> None:
    if not output.requires_grad:
        raise ExplanationContractError("La sortie cible n'exige pas de gradient.")


@torch.enable_grad()
def compute_input_gradients(
    model: nn.Module,
    series: torch.Tensor,
    target: str,
    *,
    layout: str,
    device: str | torch.device = "cpu",
    create_graph: bool = False,
) -> torch.Tensor:
    """Attribution de base : gradient de la cible par rapport à l'entrée.

    Retourne un tenseur canonique ``(B, 2, 240)`` en float32, sans dépendance
    optionnelle. C'est une sensibilité locale du modèle, pas une causalité.
    """

    model = model.to(device)
    model.eval()
    canonical = series.detach().to(device=device)
    if canonical.ndim != 3:
        raise ExplanationContractError("series doit être (B,2,240).")
    prepared = prepare_model_input(canonical, layout).clone().detach().requires_grad_(True)
    outputs = model(prepared)
    scalar = target_tensor(outputs, target)
    gradient = torch.autograd.grad(
        scalar.sum(),
        prepared,
        retain_graph=create_graph,
        create_graph=create_graph,
        allow_unused=False,
    )[0]
    if not torch.isfinite(gradient).all():
        raise ExplanationContractError(f"Gradient non fini pour la cible {target}.")
    return canonicalize_attribution(gradient.detach().cpu(), layout).to(torch.float32)


def validate_attribution_tensor(
    attribution: torch.Tensor,
    *,
    original_shape: tuple[int, ...],
    target: str,
) -> None:
    if tuple(attribution.shape) != tuple(original_shape):
        raise ExplanationContractError(
            f"Forme d'attribution {tuple(attribution.shape)} ≠ entrée {original_shape} "
            f"pour {target}."
        )
    if not torch.isfinite(attribution).all():
        raise ExplanationContractError(f"Attribution non finie pour {target}.")


__all__ = [
    "build_context",
    "build_model_from_architecture",
    "canonicalize_attribution",
    "compute_input_gradients",
    "load_model_from_checkpoint",
    "model_input_layout",
    "prepare_model_input",
    "target_output_has_grad",
    "target_tensor",
    "target_tensor_column",
    "validate_attribution_tensor",
]
