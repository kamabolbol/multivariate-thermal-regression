"""Tests P4 — modèle hybride M4 CNN1D-GRU (layout NCT (B,2,240))."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from coenergy.explainability.adapters import load_model_from_checkpoint
from coenergy.models import build_model, model_metadata
from coenergy.models.base import validate_model_output
from coenergy.models.cnn_gru import TemporalCNNEncoder, ThermalCNNGru
from coenergy.models.registry import get_model_record
from coenergy.training.checkpoint import load_checkpoint, save_checkpoint
from coenergy.training.seeding import seed_everything


def _model(**kwargs) -> ThermalCNNGru:
    defaults = {
        "hb_means": (4.0, 2.0),
        "cdt_means": (2.0, 3.0, 4.0),
    }
    defaults.update(kwargs)
    return ThermalCNNGru(**defaults)


def test_registry_and_factory_contract_for_cnn_gru():
    record = get_model_record("cnn_gru")
    assert record.implemented is True
    assert record.model_id == "M4"
    assert record.module == "coenergy.models.cnn_gru"
    assert record.class_name == "ThermalCNNGru"
    metadata = model_metadata("cnn_gru")
    assert metadata["name"] == "M4_CNNGru"
    assert metadata["implemented"] is True
    model = build_model("cnn_gru", validate=True)
    assert isinstance(model, ThermalCNNGru)
    config = model.architecture_config()
    assert config["input_layout"] == "NCT"
    assert config["encoder"]["global_pooling_before_gru"] is False


def test_encoder_preserves_time_axis_without_global_pooling():
    encoder = TemporalCNNEncoder(
        input_channels=2,
        sequence_length=240,
        conv_channels=(8, 16),
        kernels=(5, 3),
        paddings=(2, 1),
        pool_sizes=(2, 4),
    )
    series = torch.randn(3, 2, 240)
    features = encoder(series)
    assert features.shape == (3, 16, 30)
    config = encoder.architecture_config()
    assert config["pool_sizes"] == [2, 4]
    assert config["output_length"] == 30
    assert config["global_pooling_before_gru"] is False
    for module in encoder.modules():
        assert not isinstance(module, (nn.AdaptiveAvgPool1d, nn.AdaptiveMaxPool1d))

    # Le dernier bloc par défaut conserve la longueur complète (pool=1).
    default_encoder = TemporalCNNEncoder()
    features_default = default_encoder(torch.randn(2, 2, 240))
    assert features_default.shape == (2, 32, 240)


def test_cnn_gru_output_contract_architecture_and_parameter_count():
    torch.manual_seed(0)
    model = _model()
    series = torch.randn(4, 2, 240)
    outputs = model(series)
    validate_model_output(outputs, batch_size=4)
    assert torch.allclose(outputs["HLC"], outputs["Hb"].sum(dim=1, keepdim=True))
    config = model.architecture_config()
    assert config["input_layout"] == "NCT"
    assert config["encoder"]["conv_channels"] == [32]
    assert config["encoder"]["kernels"] == [5]
    assert config["encoder"]["paddings"] == [2]
    assert config["encoder"]["pool_sizes"] == [1]
    assert config["encoder"]["output_channels"] == 32
    assert config["encoder"]["output_length"] == 240
    assert config["encoder"]["global_pooling_before_gru"] is False
    assert config["temporal_transposition"] == "(B,F,T)->(B,T,F)"
    assert config["hidden_size"] == 64
    assert config["num_layers"] == 1
    assert config["dropout_placement"] == "after_gru_before_heads"
    assert config["gru_dropout"] == 0.0
    conv = model.encoder.blocks[0][0]
    assert isinstance(conv, nn.Conv1d)
    assert tuple(conv.weight.shape) == (32, 2, 5)
    n_parameters = sum(parameter.numel() for parameter in model.parameters())
    assert n_parameters == 19557


def test_cnn_gru_rejects_wrong_layout_and_dimensions():
    model = _model()
    with pytest.raises(ValueError, match="B,2,240|B, 2, 240"):
        model(torch.zeros(2, 240, 2))
    with pytest.raises(ValueError, match="B,2,240|B, 2, 240"):
        model(torch.zeros(2, 3, 240))
    with pytest.raises(ValueError, match="B,2,240|3 dimensions"):
        model(torch.zeros(2, 240))
    with pytest.raises(ValueError, match="Longueur temporelle"):
        TemporalCNNEncoder(
            conv_channels=(4, 8, 16, 32),
            kernels=(3, 3, 3, 3),
            paddings=(1, 1, 1, 1),
            pool_sizes=(2, 2, 4, 20),
        )
    with pytest.raises(ValueError, match="même longueur"):
        TemporalCNNEncoder(conv_channels=(4, 8), kernels=(3,), paddings=(1, 1), pool_sizes=(1, 1))
    with pytest.raises(ValueError, match="kernels|noyau"):
        TemporalCNNEncoder(conv_channels=(4,), kernels=(4,), paddings=(2,), pool_sizes=(1,))


def test_cnn_gru_gradients_and_dropout():
    torch.manual_seed(2)
    model = _model(dropout=0.3)
    for column in range(3):
        series = torch.randn(3, 2, 240, requires_grad=True)
        outputs = model(series)
        scalar = outputs["CDT"][:, column].sum()
        gradient = torch.autograd.grad(scalar, series, allow_unused=False)[0]
        assert torch.isfinite(gradient).all()
        assert gradient.shape == series.shape
        assert float(gradient.abs().sum()) > 0.0
    assert isinstance(model.dropout_layer, nn.Dropout)
    assert model.gru.dropout == 0.0
    series = torch.randn(8, 2, 240)
    model.train()
    assert not torch.equal(model(series)["Hb"], model(series)["Hb"])
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(series)["Hb"], model(series)["Hb"])


def test_cnn_gru_determinism_and_checkpoint_roundtrip(tmp_path: Path):
    seed_everything(9, device="cpu")
    first = _model()
    seed_everything(9, device="cpu")
    second = _model()
    series = torch.randn(2, 2, 240)
    with torch.no_grad():
        for key in ("HLC", "Hb", "CDT"):
            assert torch.equal(first(series)[key], second(series)[key])

    checkpoint = tmp_path / "best_model.pt"
    save_checkpoint(
        checkpoint,
        model=first,
        optimizer=torch.optim.AdamW(first.parameters(), lr=1e-3),
        scheduler=None,
        epoch=1,
        config={"model": {"key": "cnn_gru"}},
        normalization={"targets": {}},
        feature_normalization={},
        seed=42,
        git_commit="abc123",
        best_val_loss=0.5,
    )
    payload = load_checkpoint(checkpoint)
    restored = _model()
    restored.load_state_dict(payload["model_state_dict"])
    loaded, architecture, layout = load_model_from_checkpoint(
        checkpoint,
        model_key="cnn_gru",
    )
    assert layout == "NCT"
    assert architecture["input_layout"] == "NCT"
    with torch.no_grad():
        expected = first.eval()(series)
        actual = loaded.eval()(series)
    for key in ("HLC", "Hb", "CDT"):
        assert torch.allclose(expected[key], actual[key], atol=1e-6)
