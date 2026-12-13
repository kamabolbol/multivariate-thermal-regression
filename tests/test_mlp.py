"""Tests du modèle M1 — architecture, contraintes physiques, gradient."""

from __future__ import annotations

import math

import pytest
import torch

from coenergy.models.mlp import (
    SOFTPLUS_FLOOR,
    MLPEncoder,
    ThermalModel,
    inverse_softplus,
)


def test_inverse_softplus_roundtrip():
    for value in (0.001, 0.5, 1.0, 10.0, 218.0):
        raw = inverse_softplus(value)
        assert torch.nn.functional.softplus(torch.tensor(raw)).item() == pytest.approx(
            value, rel=1e-5
        )


def test_inverse_softplus_rejects_non_positive():
    with pytest.raises(ValueError, match="strictement positive"):
        inverse_softplus(0.0)


def test_encoder_shapes():
    encoder = MLPEncoder(input_dim=30, hidden_dims=(64, 32))
    output = encoder(torch.randn(7, 30))
    assert output.shape == (7, 32)
    assert encoder.input_dim == 30
    assert encoder.output_dim == 32


def test_forward_shapes_and_positivity():
    torch.manual_seed(0)
    model = ThermalModel(
        input_dim=30,
        hidden_dims=(64, 32),
        hb_means=(4.0, 6.0),
        cdt_means=(20.0, 8.0, 12.0),
    )
    outputs = model(torch.randn(11, 30))

    assert outputs["Hb"].shape == (11, 2)
    assert outputs["CDT"].shape == (11, 3)
    assert outputs["HLC"].shape == (11, 1)
    assert (outputs["Hb"] > 0).all()
    assert (outputs["CDT"] > 0).all()
    assert (outputs["HLC"] >= 2 * SOFTPLUS_FLOOR).all()
    assert torch.allclose(outputs["HLC"].squeeze(1), outputs["Hb"].sum(dim=1))


def test_head_bias_initialization_targets_means():
    model = ThermalModel(hb_means=(4.0, 6.0), cdt_means=(20.0, 8.0, 12.0))
    with torch.no_grad():
        hb = torch.nn.functional.softplus(model.hb_head.bias)
        cdt = torch.nn.functional.softplus(model.cdt_head.bias)
    assert torch.allclose(hb, torch.tensor([4.0, 6.0]), rtol=1e-5)
    assert torch.allclose(cdt, torch.tensor([20.0, 8.0, 12.0]), rtol=1e-5)


def test_forward_rejects_wrong_input_dimension():
    model = ThermalModel()
    with pytest.raises(ValueError, match="Entrée attendue"):
        model(torch.randn(4, 29))
    with pytest.raises(ValueError, match="Entrée attendue"):
        model(torch.randn(4, 30, 1))


def test_gradients_flow_to_all_parameters():
    model = ThermalModel()
    outputs = model(torch.randn(8, 30))
    loss = outputs["HLC"].sum() + outputs["Hb"].sum() + outputs["CDT"].sum()
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_architecture_config():
    model = ThermalModel(input_dim=30, hidden_dims=(64, 32))
    config = model.architecture_config()
    assert config["input_dim"] == 30
    assert config["hidden_dims"] == [64, 32]
    assert config["hb_dim"] == 2
    assert config["cdt_dim"] == 3
    assert config["hlc_reconstruction"] == "HLC = HLC_mit + HLC_ext"


def test_invalid_head_means():
    with pytest.raises(ValueError, match="moyennes"):
        ThermalModel(hb_means=(1.0,))


def test_math_is_finite_for_large_biases():
    model = ThermalModel(hb_means=(1e4, 1e4), cdt_means=(1e4, 1e4, 1e4))
    outputs = model(torch.zeros(2, 30))
    for value in outputs.values():
        assert torch.isfinite(value).all()
    assert not math.isnan(float(outputs["HLC"].sum()))
