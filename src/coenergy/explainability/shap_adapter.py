"""Adaptateur SHAP paresseux (P2/P5/P8).

SHAP n'est jamais requis par le cœur. Quatre méthodes sont supportées :
``shap_deep``, ``shap_gradient``, ``shap_permutation`` et ``shap_kernel``.
Les autres méthodes SHAP (par exemple ``shap_tree``, ``shap_linear`` ou
``shap_sampling``) ne sont pas implémentées et sont refusées explicitement :
aucun résultat synthétique n'est fabriqué à leur place. Chaque explainer
s'appuie sur un enveloppe PyTorch ciblant explicitement une cible parmi
``HLC``, ``HLC_ext``, ``HLC_mit``, ``tau_b``, ``tau_n`` et ``tau_inf``. La
cible physique ``HLC`` est reconstruite par le modèle comme
``HLC_mit + HLC_ext`` (``Hb[:, 0] + Hb[:, 1]``) : son attribution est donc
dérivée et non indépendante, conformément à ``TARGET_DERIVATION_NOTES``.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from torch import nn

from coenergy.data.schema import N_INPUT_CHANNELS, TARGET_LABELS, T
from coenergy.explainability.adapters import (
    canonicalize_attribution,
    prepare_model_input,
    target_tensor_column,
)
from coenergy.explainability.contracts import (
    SHAP_METHODS,
    ExplanationContractError,
    OptionalDependencyError,
)

_FLAT_FEATURES = N_INPUT_CHANNELS * T


def _require_shap():
    try:
        import shap  # type: ignore[import-not-found]
    except Exception as exc:
        raise OptionalDependencyError(
            "Extra optionnel 'explain-shap' requis (shap non installé)."
        ) from exc
    return shap


class _TargetTensorWrapper(nn.Module):
    """Enveloppe SHAP sélectionnant une cible explicite en sortie ``(B, 1)``.

    En mode ``flat_input=True``, l'entrée est aplatie ``(B, 480)`` puis
    reconstruite en série canonique ``(B, 2, 240)`` et convertie vers le layout
    du modèle avant l'appel. En mode préparé, l'entrée est déjà dans le layout
    du modèle. La cible ``HLC`` reste la somme physique ``HLC_mit + HLC_ext``.
    """

    def __init__(
        self,
        model: nn.Module,
        target: str,
        layout: str,
        *,
        flat_input: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.target = target
        self.layout = layout.upper()
        self.flat_input = flat_input

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor):
            raise ExplanationContractError("Entrée SHAP attendue sous forme de tenseur.")
        if self.flat_input:
            if inputs.ndim != 2 or inputs.shape[1] != _FLAT_FEATURES:
                raise ExplanationContractError(
                    f"Entrée SHAP aplatie attendue (B,{_FLAT_FEATURES}), "
                    f"reçue {tuple(inputs.shape)}."
                )
            canonical = inputs.to(dtype=torch.float32).reshape(
                inputs.shape[0], N_INPUT_CHANNELS, T
            )
            prepared = prepare_model_input(canonical, self.layout)
        else:
            expected = (
                (N_INPUT_CHANNELS, T)
                if self.layout == "NCT"
                else (T, N_INPUT_CHANNELS)
            )
            if inputs.ndim != 3 or tuple(inputs.shape[1:]) != expected:
                raise ExplanationContractError(
                    f"Entrée SHAP préparée attendue (B,{expected}), reçue {tuple(inputs.shape)}."
                )
            prepared = inputs.to(dtype=torch.float32)
        outputs = self.model(prepared)
        return target_tensor_column(outputs, self.target)


def _canonical_tensor(value: Any, *, name: str) -> torch.Tensor:
    array = (
        value.detach().cpu().numpy()
        if isinstance(value, torch.Tensor)
        else np.asarray(value, dtype=np.float32)
    )
    array = np.asarray(array, dtype=np.float32)
    if (
        array.ndim != 3
        or array.shape[1:] != (N_INPUT_CHANNELS, T)
        or array.shape[0] < 1
    ):
        raise ExplanationContractError(
            f"{name} doit être canonique (B,{N_INPUT_CHANNELS},{T}), "
            f"reçu {tuple(array.shape)}."
        )
    if not np.isfinite(array).all():
        raise ExplanationContractError(f"{name} contient des valeurs non finies.")
    return torch.as_tensor(array, dtype=torch.float32)


def _validated_int(options: dict[str, Any], key: str, default: Any, *, minimum: int) -> int:
    value = options.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ExplanationContractError(f"Paramètre SHAP {key!r} invalide : {value!r}.")
    return int(value)


@contextmanager
def _seeded_numpy_rng(seed: int) -> Iterator[None]:
    """Isole le RNG NumPy/Python utilisé par SHAP pour rester reproductible."""

    np_state = np.random.get_state()
    py_state = random.getstate()
    np.random.seed(seed)
    random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def _unwrap_shap_values(values: Any, *, method: str) -> np.ndarray:
    if isinstance(values, (list, tuple)):
        if len(values) != 1:
            raise ExplanationContractError(
                f"SHAP {method} a retourné {len(values)} sorties au lieu d'une cible unique."
            )
        values = values[0]
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 4 and array.shape[-1] == 1 or array.ndim == 3 and array.shape[-1] == 1 and array.shape[1] != N_INPUT_CHANNELS:
        array = array[..., 0]
    return array


def explain_shap(
    model: nn.Module,
    series: Any,
    *,
    target: str,
    method: str,
    layout: str,
    background: Any | None = None,
    params: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Calcule une attribution SHAP canonique ``(B,2,240)`` (import paresseux)."""

    if target not in TARGET_LABELS:
        raise ExplanationContractError(f"Cible inconnue : {target!r}.")
    if method not in SHAP_METHODS:
        raise ExplanationContractError(
            f"Méthode SHAP non supportée : {method!r}. Supportées : {SHAP_METHODS}."
        )
    shap = _require_shap()
    options = dict(params or {})
    model = model.to(device)
    model.eval()
    canonical_t = _canonical_tensor(series, name="series")
    prepared = prepare_model_input(canonical_t, layout)

    if method in {"shap_deep", "shap_gradient"}:
        if background is None:
            if method == "shap_deep":
                raise ExplanationContractError("background requis pour shap_deep.")
            background_t = torch.zeros_like(canonical_t)
        else:
            background_t = _canonical_tensor(background, name="background")
        background_prepared = prepare_model_input(background_t, layout).to(device)
        wrapper = _TargetTensorWrapper(model, target, layout).to(device)
        wrapper.eval()
        try:
            if method == "shap_deep":
                explainer = shap.DeepExplainer(wrapper, background_prepared)
                values = explainer.shap_values(prepared.to(device))
            else:
                nsamples = _validated_int(options, "nsamples", 200, minimum=1)
                seed = _validated_int(options, "seed", 0, minimum=0)
                explainer = shap.GradientExplainer(wrapper, background_prepared)
                values = explainer.shap_values(
                    prepared.to(device), nsamples=nsamples, rseed=seed
                )
        except ExplanationContractError:
            raise
        except Exception as exc:
            raise ExplanationContractError(
                f"Échec SHAP {method} pour la cible {target} : {exc}"
            ) from exc
        array = _unwrap_shap_values(values, method=method)
        if array.ndim != 3:
            raise ExplanationContractError(
                f"Forme SHAP {method} inattendue : {tuple(array.shape)}."
            )
        canonical = canonicalize_attribution(
            torch.as_tensor(array, dtype=torch.float32), layout
        )
    else:
        if background is None:
            background_t = torch.zeros(
                (1, N_INPUT_CHANNELS, T), dtype=torch.float32
            )
        else:
            background_t = _canonical_tensor(background, name="background")
        flat_series = canonical_t.reshape(canonical_t.shape[0], _FLAT_FEATURES).numpy()
        flat_background = background_t.reshape(background_t.shape[0], _FLAT_FEATURES).numpy()
        wrapper_flat = _TargetTensorWrapper(
            model, target, layout, flat_input=True
        ).to(device)
        wrapper_flat.eval()

        def predict(values: np.ndarray) -> np.ndarray:
            array = np.asarray(values, dtype=np.float32)
            if array.ndim == 1:
                array = array[None, :]
            if array.ndim != 2 or array.shape[1] != _FLAT_FEATURES:
                raise ExplanationContractError(
                    f"Entrée SHAP aplatie attendue (N,{_FLAT_FEATURES}), "
                    f"reçue {tuple(array.shape)}."
                )
            tensor = torch.as_tensor(array, dtype=torch.float32, device=device)
            with torch.no_grad():
                output = wrapper_flat(tensor)
            result = output.detach().cpu().numpy()
            if not np.isfinite(result).all():
                raise ExplanationContractError("Sortie du wrapper SHAP non finie.")
            return result

        seed = _validated_int(options, "seed", 0, minimum=0)
        if method == "shap_permutation":
            max_samples = _validated_int(options, "max_samples", 50, minimum=1)
            minimum_evals = 2 * _FLAT_FEATURES + 1
            max_evals = _validated_int(
                options, "max_evals", minimum_evals, minimum=minimum_evals
            )
            with _seeded_numpy_rng(seed):
                masker = shap.maskers.Independent(
                    flat_background, max_samples=max_samples
                )
                explainer = shap.Explainer(
                    predict,
                    masker,
                    algorithm="permutation",
                    seed=seed,
                )
                result = explainer(flat_series, max_evals=max_evals)
            array = _unwrap_shap_values(result.values, method=method)
        else:
            if background_t.shape[0] > 10:
                raise ExplanationContractError("shap_kernel limité à <= 10 fonds.")
            nsamples = _validated_int(options, "nsamples", 50, minimum=1)
            with _seeded_numpy_rng(seed):
                explainer = shap.KernelExplainer(predict, flat_background)
                values = explainer.shap_values(
                    flat_series, nsamples=nsamples, silent=True
                )
            array = _unwrap_shap_values(values, method=method)
        if array.ndim == 1 and canonical_t.shape[0] == 1:
            array = array.reshape(1, _FLAT_FEATURES)
        if (
            array.ndim != 2
            or array.shape[0] != canonical_t.shape[0]
            or array.shape[1] != _FLAT_FEATURES
        ):
            raise ExplanationContractError(
                f"Forme SHAP {method} inattendue : {tuple(array.shape)}."
            )
        canonical = torch.as_tensor(
            array.reshape(canonical_t.shape), dtype=torch.float32
        )

    if not isinstance(canonical, torch.Tensor):
        canonical = torch.as_tensor(canonical, dtype=torch.float32)
    if tuple(canonical.shape) != tuple(canonical_t.shape):
        raise ExplanationContractError(
            f"Forme SHAP {tuple(canonical.shape)} ≠ entrée {tuple(canonical_t.shape)}."
        )
    if not torch.isfinite(canonical).all():
        raise ExplanationContractError("Attribution SHAP non finie.")
    return canonical.to(torch.float32)


__all__ = ["explain_shap"]
