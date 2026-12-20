"""Smokes synthétiques P3/P4 : Captum et SHAP sur modèles linéaires minuscules."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from coenergy.data.schema import TARGET_LABELS
from coenergy.explainability.adapters import (
    compute_input_gradients,
    target_tensor_column,
)
from coenergy.explainability.captum_adapter import explain_captum
from coenergy.explainability.contracts import (
    CAPTUM_METHODS,
    SHAP_METHODS,
    ExplanationContractError,
)
from coenergy.explainability.shap_adapter import _TargetTensorWrapper, explain_shap


class _LinearContractModel(nn.Module):
    """Modèle synthétique minuscule sans activation, compatible NCT et NTC."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.linear = nn.Linear(2 * 240, 6)
        with torch.no_grad():
            self.linear.weight.copy_(
                torch.randn(self.linear.weight.shape, generator=generator) * 0.05
            )
            self.linear.bias.copy_(
                torch.randn(self.linear.bias.shape, generator=generator) * 0.05
            )

    def forward(self, series: torch.Tensor) -> dict[str, torch.Tensor]:
        if series.ndim != 3:
            raise ValueError(f"Entrée 3D attendue, reçue {tuple(series.shape)}.")
        if tuple(series.shape[1:]) == (2, 240):
            flat = series.reshape(series.shape[0], -1)
        elif tuple(series.shape[1:]) == (240, 2):
            flat = series.transpose(1, 2).reshape(series.shape[0], -1)
        else:
            raise ValueError(f"Forme d'entrée inattendue : {tuple(series.shape)}.")
        outputs = self.linear(flat)
        hb = outputs[:, 0:2]
        cdt = outputs[:, 2:5]
        return {"Hb": hb, "CDT": cdt, "HLC": hb.sum(dim=1, keepdim=True)}


def _inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    series = torch.randn(2, 2, 240, generator=generator)
    background = torch.randn(3, 2, 240, generator=generator)
    return series, background


def test_supported_method_sets_are_explicit():
    assert CAPTUM_METHODS == (
        "integrated_gradients",
        "occlusion",
        "feature_ablation",
        "permutation",
    )
    assert SHAP_METHODS == (
        "shap_deep",
        "shap_gradient",
        "shap_permutation",
        "shap_kernel",
    )
    assert "saliency" not in CAPTUM_METHODS
    assert "deeplift" not in CAPTUM_METHODS
    assert "shap_tree" not in SHAP_METHODS


def test_captum_smoke_all_methods_targets_and_layouts():
    model = _LinearContractModel().eval()
    series, _ = _inputs(1)
    params = {
        "n_steps": 3,
        "window_size": 20,
        "stride": 20,
        "n_samples": 2,
        "seed": 7,
    }
    for layout in ("NCT", "NTC"):
        for method in CAPTUM_METHODS:
            for target in TARGET_LABELS:
                attribution = explain_captum(
                    model,
                    series,
                    target=target,
                    method=method,
                    layout=layout,
                    baseline="zeros",
                    params=params,
                )
                assert attribution.shape == (2, 2, 240)
                assert attribution.dtype == torch.float32
                assert attribution.device.type == "cpu"
                assert torch.isfinite(attribution).all()
                assert float(attribution.abs().sum()) > 0.0
                repeat = explain_captum(
                    model,
                    series,
                    target=target,
                    method=method,
                    layout=layout,
                    baseline="zeros",
                    params=params,
                )
                assert torch.allclose(attribution, repeat, atol=1e-5, rtol=1e-5)


def test_input_gradients_smoke_all_targets_and_layouts():
    model = _LinearContractModel().eval()
    series, _ = _inputs(2)
    for layout in ("NCT", "NTC"):
        for target in TARGET_LABELS:
            first = compute_input_gradients(
                model, series, target, layout=layout, device="cpu"
            )
            second = compute_input_gradients(
                model, series, target, layout=layout, device="cpu"
            )
            assert first.shape == (2, 2, 240)
            assert first.dtype == torch.float32
            assert torch.isfinite(first).all()
            assert float(first.abs().sum()) > 0.0
            assert torch.allclose(first, second)


def test_captum_permutation_preserves_rng_and_requires_batch():
    model = _LinearContractModel().eval()
    series, _ = _inputs(3)
    rng_before = torch.get_rng_state().clone()
    first = explain_captum(
        model,
        series,
        target="HLC_mit",
        method="permutation",
        layout="NCT",
        params={"n_samples": 2, "seed": 11},
    )
    assert torch.equal(rng_before, torch.get_rng_state())
    second = explain_captum(
        model,
        series,
        target="HLC_mit",
        method="permutation",
        layout="NCT",
        params={"n_samples": 2, "seed": 11},
    )
    assert torch.allclose(first, second)
    with pytest.raises(ExplanationContractError, match="batch > 1"):
        explain_captum(
            model,
            series[:1],
            target="HLC_mit",
            method="permutation",
            layout="NCT",
            params={"seed": 11},
        )


def test_captum_baseline_sequence_mean_and_errors():
    model = _LinearContractModel().eval()
    series, _ = _inputs(4)
    attribution = explain_captum(
        model,
        series,
        target="tau_inf",
        method="integrated_gradients",
        layout="NTC",
        baseline="sequence_mean",
        params={"n_steps": 2},
    )
    assert attribution.shape == (2, 2, 240)
    assert torch.isfinite(attribution).all()

    with pytest.raises(ExplanationContractError, match="non supportée"):
        explain_captum(
            model, series, target="HLC", method="saliency", layout="NCT"
        )
    with pytest.raises(ExplanationContractError, match="non supportée"):
        explain_captum(
            model, series, target="HLC", method="deeplift", layout="NCT"
        )
    with pytest.raises(ExplanationContractError, match="Cible inconnue"):
        explain_captum(
            model,
            series,
            target="inconnue",
            method="integrated_gradients",
            layout="NCT",
        )
    with pytest.raises(ExplanationContractError, match="Baseline inconnue"):
        explain_captum(
            model,
            series,
            target="HLC",
            method="integrated_gradients",
            layout="NCT",
            baseline="médiane",
        )
    with pytest.raises(ExplanationContractError, match="occlusion"):
        explain_captum(
            model,
            series,
            target="HLC",
            method="occlusion",
            layout="NCT",
            params={"window_size": 241, "stride": 10},
        )
    with pytest.raises(ExplanationContractError, match="internal_batch_size"):
        explain_captum(
            model,
            series,
            target="HLC",
            method="integrated_gradients",
            layout="NCT",
            internal_batch_size=0,
        )
    with pytest.raises(ExplanationContractError):
        explain_captum(
            model,
            series.transpose(1, 2),
            target="HLC",
            method="integrated_gradients",
            layout="NCT",
        )


def test_shap_target_wrapper_selects_physically_consistent_targets():
    model = _LinearContractModel().eval()
    series, _ = _inputs(5)
    with torch.no_grad():
        outputs = model(series)
    hlc_mit = target_tensor_column(outputs, "HLC_mit")
    hlc_ext = target_tensor_column(outputs, "HLC_ext")
    hlc = target_tensor_column(outputs, "HLC")
    assert hlc_mit.shape == (2, 1)
    assert hlc.shape == (2, 1)
    assert torch.allclose(hlc, hlc_mit + hlc_ext)

    wrapper = _TargetTensorWrapper(model, "HLC_mit", "NCT")
    grad_input = torch.randn(2, 2, 240, requires_grad=True)
    target = wrapper(grad_input)
    assert target.shape == (2, 1)
    assert target.requires_grad
    target.sum().backward()
    assert grad_input.grad is not None
    assert torch.isfinite(grad_input.grad).all()
    assert float(grad_input.grad.abs().sum()) > 0.0


def test_shap_deep_and_gradient_smoke_all_targets_both_layouts():
    model = _LinearContractModel().eval()
    series, background = _inputs(6)
    for layout in ("NCT", "NTC"):
        for method in ("shap_deep", "shap_gradient"):
            for target in TARGET_LABELS:
                first = explain_shap(
                    model,
                    series,
                    target=target,
                    method=method,
                    layout=layout,
                    background=background,
                    params={"nsamples": 8, "seed": 42},
                )
                assert first.shape == (2, 2, 240)
                assert first.dtype == torch.float32
                assert first.device.type == "cpu"
                assert torch.isfinite(first).all()
                second = explain_shap(
                    model,
                    series,
                    target=target,
                    method=method,
                    layout=layout,
                    background=background,
                    params={"nsamples": 8, "seed": 42},
                )
                assert torch.allclose(first, second, atol=1e-5, rtol=1e-5)


@pytest.mark.filterwarnings("ignore")
def test_shap_permutation_and_kernel_smoke_tiny_backgrounds():
    model = _LinearContractModel().eval()
    series, background = _inputs(7)
    for layout in ("NCT", "NTC"):
        for background_size in (1, 2):
            tiny_background = background[:background_size]
            for target in TARGET_LABELS:
                permutation = explain_shap(
                    model,
                    series,
                    target=target,
                    method="shap_permutation",
                    layout=layout,
                    background=tiny_background,
                    params={
                        "seed": 42,
                        "max_samples": background_size,
                        "max_evals": 961,
                    },
                )
                assert permutation.shape == (2, 2, 240)
                assert torch.isfinite(permutation).all()
                repeat = explain_shap(
                    model,
                    series,
                    target=target,
                    method="shap_permutation",
                    layout=layout,
                    background=tiny_background,
                    params={
                        "seed": 42,
                        "max_samples": background_size,
                        "max_evals": 961,
                    },
                )
                assert torch.allclose(permutation, repeat, atol=1e-5, rtol=1e-5)

                kernel = explain_shap(
                    model,
                    series,
                    target=target,
                    method="shap_kernel",
                    layout=layout,
                    background=tiny_background,
                    params={"seed": 42, "nsamples": 8},
                )
                assert kernel.shape == (2, 2, 240)
                assert kernel.dtype == torch.float32
                assert torch.isfinite(kernel).all()
                repeat_kernel = explain_shap(
                    model,
                    series,
                    target=target,
                    method="shap_kernel",
                    layout=layout,
                    background=tiny_background,
                    params={"seed": 42, "nsamples": 8},
                )
                assert torch.allclose(kernel, repeat_kernel, atol=1e-5, rtol=1e-5)


def test_shap_numpy_inputs_and_default_gradient_background():
    model = _LinearContractModel().eval()
    series_t, background_t = _inputs(8)
    series_np = series_t.numpy().astype(np.float32)
    background_np = background_t.numpy().astype(np.float32)
    attribution = explain_shap(
        model,
        series_np,
        target="tau_n",
        method="shap_gradient",
        layout="NTC",
        background=background_np,
        params={"nsamples": 6, "seed": 3},
    )
    assert attribution.shape == (2, 2, 240)
    assert np.isfinite(attribution.numpy()).all()
    default_background = explain_shap(
        model,
        series_np,
        target="tau_n",
        method="shap_gradient",
        layout="NTC",
        params={"nsamples": 6, "seed": 3},
    )
    assert default_background.shape == (2, 2, 240)
    assert torch.isfinite(default_background).all()


def test_shap_errors_and_unsupported_methods_are_explicit():
    model = _LinearContractModel().eval()
    series, background = _inputs(9)
    for method in ("shap_tree", "shap_linear", "shap_sampling", "shap_deeplift"):
        with pytest.raises(ExplanationContractError, match="non supportée"):
            explain_shap(
                model,
                series,
                target="HLC",
                method=method,
                layout="NCT",
                background=background,
            )
    with pytest.raises(ExplanationContractError, match="Cible inconnue"):
        explain_shap(
            model,
            series,
            target="inconnue",
            method="shap_gradient",
            layout="NCT",
            background=background,
        )
    with pytest.raises(ExplanationContractError, match="background requis"):
        explain_shap(
            model, series, target="HLC", method="shap_deep", layout="NCT"
        )
    with pytest.raises(ExplanationContractError, match="Layout inconnu"):
        explain_shap(
            model,
            series,
            target="HLC",
            method="shap_gradient",
            layout="BAD",
            background=background,
        )
    with pytest.raises(ExplanationContractError, match="canonique"):
        explain_shap(
            model,
            series,
            target="HLC",
            method="shap_gradient",
            layout="NCT",
            background=torch.randn(3, 2, 10),
        )
    with pytest.raises(ExplanationContractError, match="max_evals"):
        explain_shap(
            model,
            series,
            target="HLC",
            method="shap_permutation",
            layout="NCT",
            background=background,
            params={"seed": 0, "max_evals": 960},
        )
    with pytest.raises(ExplanationContractError, match="10 fonds"):
        explain_shap(
            model,
            series,
            target="HLC",
            method="shap_kernel",
            layout="NCT",
            background=torch.randn(11, 2, 240),
            params={"seed": 0, "nsamples": 4},
        )
    with pytest.raises(ExplanationContractError, match="nsamples"):
        explain_shap(
            model,
            series,
            target="HLC",
            method="shap_kernel",
            layout="NCT",
            background=background,
            params={"seed": 0, "nsamples": 0},
        )
    with pytest.raises(ExplanationContractError, match="seed"):
        explain_shap(
            model,
            series,
            target="HLC",
            method="shap_gradient",
            layout="NCT",
            background=background,
            params={"seed": -1},
        )
    with pytest.raises(ExplanationContractError, match="non finies"):
        explain_shap(
            model,
            torch.full((2, 2, 240), float("nan")),
            target="HLC",
            method="shap_gradient",
            layout="NCT",
            background=background,
        )
