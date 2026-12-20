"""Adaptateur Captum paresseux (P2/P5/P8).

Méthodes supportées : ``integrated_gradients``, ``occlusion``,
``feature_ablation`` et ``permutation`` (``captum.attr.FeaturePermutation``).
``Saliency`` et ``DeepLift`` ne sont volontairement pas ajoutés ``Saliency``
n'apporte pas de contrat supplémentaire et ``DeepLift`` exige des règles de
référence supplémentaires non validées ici. L'import de Captum reste paresseux
et toutes les attributions retournées sont canoniques ``(B, 2, 240)``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from coenergy.data.schema import TARGET_LABELS
from coenergy.explainability.adapters import (
    canonicalize_attribution,
    prepare_model_input,
    target_tensor,
    validate_attribution_tensor,
)
from coenergy.explainability.contracts import (
    CAPTUM_METHODS,
    ExplanationContractError,
    OptionalDependencyError,
)


class _TargetWrapper(nn.Module):
    """Sélectionne une cible explicite avant l'appel Captum."""

    def __init__(self, model: nn.Module, target: str) -> None:
        super().__init__()
        self.model = model
        self.target = target

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.model(inputs)
        return target_tensor(outputs, self.target)


def _require_captum():
    try:
        import captum.attr as captum_attr  # type: ignore[import-not-found]
    except Exception as exc:
        raise OptionalDependencyError(
            "Extra optionnel 'explain-captum' requis (captum non installé)."
        ) from exc
    return captum_attr


def _baseline_tensor(series: torch.Tensor, baseline: str) -> torch.Tensor:
    if baseline in {"zeros", "zero"}:
        return torch.zeros_like(series)
    if baseline in {"mean", "sequence_mean"}:
        return series.mean(dim=0, keepdim=True).expand_as(series).clone()
    raise ExplanationContractError(f"Baseline inconnue : {baseline!r} (zeros, sequence_mean).")


def _positive_int(options: Mapping[str, Any], key: str, default: int) -> int:
    value = options.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ExplanationContractError(f"Paramètre Captum {key!r} : entier > 0 attendu.")
    return int(value)


def _non_negative_int(options: Mapping[str, Any], key: str, default: int) -> int:
    value = options.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ExplanationContractError(f"Paramètre Captum {key!r} : entier >= 0 attendu.")
    return int(value)


@contextmanager
def _seeded_torch_rng(seed: int) -> Iterator[None]:
    """Rend Captum déterministe sans modifier l'état RNG global de l'appelant."""

    state = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.set_rng_state(state)


def _occlusion_windows(
    prepared: torch.Tensor, layout: str, options: Mapping[str, Any]
) -> tuple[tuple[int, int], tuple[int, int]]:
    window_size = _positive_int(options, "window_size", 10)
    stride = _positive_int(options, "stride", window_size)
    channels, time_steps = (
        (int(prepared.shape[1]), int(prepared.shape[2]))
        if layout.upper() == "NCT"
        else (int(prepared.shape[2]), int(prepared.shape[1]))
    )
    if window_size > time_steps or stride > time_steps:
        raise ExplanationContractError(
            "Paramètres d'occlusion supérieurs à la longueur temporelle "
            f"({window_size}, {stride} > {time_steps})."
        )
    if layout.upper() == "NCT":
        return (channels, window_size), (channels, stride)
    return (window_size, channels), (stride, channels)


def explain_captum(
    model: nn.Module,
    series: Any,
    *,
    target: str,
    method: str,
    layout: str,
    baseline: str = "zeros",
    params: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
    internal_batch_size: int | None = None,
) -> torch.Tensor:
    """Calcule une attribution canonique ``(B,2,240)`` avec Captum (import paresseux)."""

    if target not in TARGET_LABELS:
        raise ExplanationContractError(f"Cible inconnue : {target!r}.")
    if method not in CAPTUM_METHODS:
        raise ExplanationContractError(
            f"Méthode Captum non supportée : {method!r}. Supportées : {CAPTUM_METHODS}."
        )
    captum_attr = _require_captum()
    options = dict(params or {})
    model = model.to(device)
    model.eval()
    canonical = (
        series.detach().to(device=device, dtype=torch.float32)
        if isinstance(series, torch.Tensor)
        else torch.as_tensor(series, dtype=torch.float32, device=device)
    )
    if canonical.ndim != 3 or canonical.shape[0] < 1:
        raise ExplanationContractError("series doit être (B>=1,2,240).")
    prepared = prepare_model_input(canonical, layout).clone().detach().requires_grad_(True)
    wrapper = _TargetWrapper(model, target).to(device)
    wrapper.eval()
    baseline_tensor = _baseline_tensor(prepared, baseline)

    if internal_batch_size is not None and (
        not isinstance(internal_batch_size, int)
        or isinstance(internal_batch_size, bool)
        or internal_batch_size <= 0
    ):
        raise ExplanationContractError("internal_batch_size doit être un entier > 0.")

    if method == "integrated_gradients":
        algorithm = captum_attr.IntegratedGradients(wrapper)
        n_steps = _positive_int(options, "n_steps", 50)
        kwargs: dict[str, Any] = {
            "baselines": baseline_tensor,
            "target": None,
            "n_steps": n_steps,
        }
        if internal_batch_size is not None:
            kwargs["internal_batch_size"] = int(internal_batch_size)
        attribution = algorithm.attribute(prepared, **kwargs)
    elif method == "occlusion":
        algorithm = captum_attr.Occlusion(wrapper)
        window_shapes, strides = _occlusion_windows(prepared, layout, options)
        attribution = algorithm.attribute(
            prepared,
            sliding_window_shapes=window_shapes,
            strides=strides,
            baselines=baseline_tensor,
        )
    elif method == "feature_ablation":
        algorithm = captum_attr.FeatureAblation(wrapper)
        attribution = algorithm.attribute(prepared, baselines=baseline_tensor)
    else:  # permutation
        if int(prepared.shape[0]) < 2:
            raise ExplanationContractError(
                "FeaturePermutation exige un batch > 1 (permutation intra-batch)."
            )
        algorithm_cls = getattr(captum_attr, "FeaturePermutation", None)
        if algorithm_cls is None:
            raise ExplanationContractError(
                "captum.attr.FeaturePermutation indisponible dans cette version de Captum."
            )
        algorithm = algorithm_cls(wrapper)
        n_samples = _positive_int(
            options,
            "n_samples",
            _positive_int(options, "n_permutations", 1),
        )
        seed = _non_negative_int(options, "seed", 0)
        results: list[torch.Tensor] = []
        with _seeded_torch_rng(seed):
            for repeat in range(n_samples):
                torch.manual_seed(seed + repeat)
                results.append(
                    algorithm.attribute(
                        prepared,
                        target=None,
                        perturbations_per_eval=1,
                    )
                )
        attribution = results[0] if len(results) == 1 else torch.stack(results).mean(dim=0)

    if not isinstance(attribution, torch.Tensor):
        raise ExplanationContractError("Captum n'a pas retourné de tenseur d'attribution.")
    canonical_attr = canonicalize_attribution(attribution.detach().cpu(), layout).to(torch.float32)
    validate_attribution_tensor(
        canonical_attr, original_shape=tuple(canonical.shape), target=target
    )
    return canonical_attr


__all__ = ["explain_captum"]
