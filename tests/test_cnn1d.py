"""Tests M2 — CNN1DEncoder, ThermalCNN1D, registre et configuration M2."""

from __future__ import annotations

import json

import pytest
import torch
import yaml
from torch.nn import functional as F

from coenergy.config import M2_DEFAULT_CONFIG_PATH, ConfigError, load_m2_config
from coenergy.models import build_model, model_metadata, resolve_model_class
from coenergy.models.base import validate_model_output
from coenergy.models.cnn1d import (
    SOFTPLUS_FLOOR,
    CNN1DEncoder,
    ThermalCNN1D,
)

EXPECTED_DEFAULT_PARAMETERS = 36_581


def test_encoder_default_shapes_and_intermediate_dimensions():
    encoder = CNN1DEncoder()
    hidden = torch.randn(5, 2, 240)
    expected = [(5, 32, 120), (5, 64, 60), (5, 128, 1)]
    for block, shape in zip(encoder.blocks, expected, strict=True):
        hidden = block(hidden)
        assert tuple(hidden.shape) == shape
    representation = encoder(torch.randn(5, 2, 240))
    assert representation.shape == (5, 128)
    assert encoder.output_dim == 128
    assert encoder.input_channels == 2
    assert encoder.sequence_length == 240


def test_encoder_rejects_invalid_inputs_and_parameters():
    encoder = CNN1DEncoder()
    with pytest.raises(ValueError, match="3 dimensions"):
        encoder(torch.randn(5, 240))
    with pytest.raises(ValueError, match="Nombre de canaux"):
        encoder(torch.randn(5, 3, 240))
    with pytest.raises(ValueError, match="Longueur de séquence"):
        encoder(torch.randn(5, 2, 239))
    with pytest.raises(ValueError, match="même longueur"):
        CNN1DEncoder(conv_channels=(8, 16), kernels=(7,), paddings=(3, 2), pool_sizes=(2, None))
    with pytest.raises(ValueError, match="impairs"):
        CNN1DEncoder(
            conv_channels=(8,),
            kernels=(4,),
            paddings=(2,),
            pool_sizes=(None,),
        )


def test_model_forward_shapes_positivity_and_physics():
    torch.manual_seed(0)
    model = ThermalCNN1D(
        hb_means=(4.0, 6.0),
        cdt_means=(20.0, 8.0, 12.0),
    )
    outputs = model(torch.randn(11, 2, 240))

    assert set(outputs) == {"HLC", "Hb", "CDT"}
    assert outputs["Hb"].shape == (11, 2)
    assert outputs["CDT"].shape == (11, 3)
    assert outputs["HLC"].shape == (11, 1)
    for value in outputs.values():
        assert torch.isfinite(value).all()
        assert (value > 0).all()
    assert (outputs["Hb"] >= SOFTPLUS_FLOOR).all()
    assert (outputs["CDT"] >= SOFTPLUS_FLOOR).all()
    assert torch.allclose(outputs["HLC"].squeeze(1), outputs["Hb"].sum(dim=1))
    validate_model_output(outputs, batch_size=11)


def test_all_six_physical_targets_are_produced():
    model = ThermalCNN1D()
    outputs = model(torch.randn(3, 2, 240))
    physical = {
        "HLC": outputs["HLC"][:, 0],
        "HLC_mit": outputs["Hb"][:, 0],
        "HLC_ext": outputs["Hb"][:, 1],
        "tau_b": outputs["CDT"][:, 0],
        "tau_n": outputs["CDT"][:, 1],
        "tau_inf": outputs["CDT"][:, 2],
    }
    assert len(physical) == 6
    for name, values in physical.items():
        assert values.shape == (3,), name
        assert (values > 0).all(), name


def test_default_parameter_count():
    model = ThermalCNN1D()
    total = sum(parameter.numel() for parameter in model.parameters())
    assert total == EXPECTED_DEFAULT_PARAMETERS


def test_head_bias_initialization_targets_means():
    model = ThermalCNN1D(
        hb_means=(4.0, 6.0),
        cdt_means=(20.0, 8.0, 12.0),
    )
    with torch.no_grad():
        hb = F.softplus(model.hb_head.bias)
        cdt = F.softplus(model.cdt_head.bias)
    assert torch.allclose(hb, torch.tensor([4.0, 6.0]), rtol=1e-5)
    assert torch.allclose(cdt, torch.tensor([20.0, 8.0, 12.0]), rtol=1e-5)


def test_backward_gradients_finite_for_all_parameters():
    model = ThermalCNN1D()
    outputs = model(torch.randn(4, 2, 240))
    loss = outputs["HLC"].sum() + outputs["Hb"].sum() + outputs["CDT"].sum()
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_cpu_forward_and_cuda_if_available():
    model = ThermalCNN1D()
    cpu_output = model(torch.randn(2, 2, 240))
    assert all(torch.isfinite(value).all() for value in cpu_output.values())
    if torch.cuda.is_available():
        cuda_model = model.to("cuda")
        cuda_output = cuda_model(torch.randn(2, 2, 240, device="cuda"))
        assert all(torch.isfinite(value).all() for value in cuda_output.values())


def test_forward_rejects_wrong_input_dimensions():
    model = ThermalCNN1D()
    with pytest.raises(ValueError, match="Nombre de canaux"):
        model(torch.randn(4, 1, 240))
    with pytest.raises(ValueError, match="Longueur de séquence"):
        model(torch.randn(4, 2, 239))
    with pytest.raises(ValueError, match="3 dimensions"):
        model(torch.randn(4, 480))


def test_architecture_config_is_serializable_and_rebuildable():
    model = ThermalCNN1D(conv_channels=(16, 32, 64), kernels=(5, 5, 3), paddings=(2, 2, 1))
    config = model.architecture_config()
    assert json.loads(json.dumps(config)) == config
    assert config["input_channels"] == 2
    assert config["sequence_length"] == 240
    assert config["conv_channels"] == [16, 32, 64]
    assert config["output_dim"] == 6
    assert config["hb_dim"] == 2
    assert config["cdt_dim"] == 3
    assert config["hlc_reconstruction"] == "HLC = HLC_mit + HLC_ext"
    assert config["activations"]["hb"] == "softplus"
    assert config["output_dim"] == 6

    rebuilt = ThermalCNN1D(
        input_channels=config["input_channels"],
        sequence_length=config["sequence_length"],
        conv_channels=config["conv_channels"],
        kernels=config["kernels"],
        paddings=config["paddings"],
        pool_sizes=config["pool_sizes"],
        activation=config["activation"],
        dropout=config["dropout"],
        hb_dim=config["hb_dim"],
        cdt_dim=config["cdt_dim"],
    )
    rebuilt.load_state_dict(model.state_dict())
    with torch.no_grad():
        left = model(torch.randn(2, 2, 240))
        right = rebuilt(torch.randn(2, 2, 240))
    assert left["HLC"].shape == right["HLC"].shape


def test_registry_resolves_and_builds_cnn1d():
    assert resolve_model_class("cnn1d") is ThermalCNN1D
    metadata = model_metadata("cnn1d")
    assert metadata["model_id"] == "M2"
    assert metadata["name"] == "M2_CNN1D"
    assert metadata["implemented"] is True

    record_kwargs = load_m2_config().model.model_kwargs()
    model = build_model("cnn1d", **record_kwargs)
    assert isinstance(model, ThermalCNN1D)
    validate_model_output(model(torch.zeros(3, 2, 240)), batch_size=3)


def test_m2_config_default_validates_contract():
    config = load_m2_config()
    assert config.model.key == "cnn1d"
    assert config.model.input_channels == 2
    assert config.model.sequence_length == 240
    assert config.model.conv_channels == (32, 64, 128)
    assert config.model.kernels == (7, 5, 3)
    assert config.model.paddings == (3, 2, 1)
    assert config.model.pool_sizes == (2, 2, None)
    assert config.model.output_dim == 6
    assert config.training.batch_size == 128
    assert config.training.optimizer == "AdamW"
    assert config.training.loss_name == "smooth_l1"
    assert config.training.loss_weights == {"HLC": 1.0, "Hb": 1.0, "CDT": 2.0}
    assert config.data.train_batch_ids == list(range(1, 29))
    assert config.data.val_batch_ids == list(range(29, 35))
    assert config.data.test_batch_ids == list(range(35, 41))
    assert config.normalization.fit_on == "train_only"
    assert config.mlflow_experiment_name == "CoEnergy-M2-CNN1D"
    assert M2_DEFAULT_CONFIG_PATH.is_file()


def test_m2_config_rejects_incompatible_sequence_length_or_splits(tmp_path):
    raw = yaml.safe_load(M2_DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["model"]["sequence_length"] = 100
    invalid = tmp_path / "bad_model.yaml"
    invalid.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="sequence_length"):
        load_m2_config(invalid)

    raw = yaml.safe_load(M2_DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["data"]["train_batch_ids"] = [1, 2]
    invalid_data = tmp_path / "bad_split.yaml"
    invalid_data.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="splits"):
        load_m2_config(invalid_data)

    raw = yaml.safe_load(M2_DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["normalization"]["fit_on"] = "validation"
    invalid_norm = tmp_path / "bad_norm.yaml"
    invalid_norm.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="train_only"):
        load_m2_config(invalid_norm)
