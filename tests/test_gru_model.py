"""Tests P3 — modèle M3 GRU sur séries brutes (layout NTC (B,240,2))."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from coenergy.explainability.adapters import load_model_from_checkpoint, prepare_model_input
from coenergy.models import build_model, model_metadata
from coenergy.models.base import validate_model_output
from coenergy.models.gru import ThermalGRU
from coenergy.models.registry import get_model_record
from coenergy.training.checkpoint import load_checkpoint, save_checkpoint
from coenergy.training.seeding import seed_everything


def _model(**kwargs) -> ThermalGRU:
    defaults = {
        "hb_means": (4.0, 2.0),
        "cdt_means": (2.0, 3.0, 4.0),
    }
    defaults.update(kwargs)
    return ThermalGRU(**defaults)


def test_registry_and_factory_contract_for_gru():
    record = get_model_record("gru")
    assert record.implemented is True
    assert record.model_id == "M3"
    assert record.module == "coenergy.models.gru"
    assert record.class_name == "ThermalGRU"
    metadata = model_metadata("gru")
    assert metadata["name"] == "M3_GRU"
    assert metadata["implemented"] is True
    model = build_model("gru", validate=True)
    assert isinstance(model, ThermalGRU)
    assert model.architecture_config()["input_layout"] == "NTC"


def test_gru_output_shapes_positivity_hlc_and_architecture():
    torch.manual_seed(0)
    model = _model()
    series = torch.randn(5, 240, 2)
    outputs = model(series)
    validate_model_output(outputs, batch_size=5)
    assert outputs["HLC"].shape == (5, 1)
    assert outputs["Hb"].shape == (5, 2)
    assert outputs["CDT"].shape == (5, 3)
    assert torch.allclose(outputs["HLC"], outputs["Hb"].sum(dim=1, keepdim=True))
    assert bool((outputs["CDT"] > 0).all())
    config = model.architecture_config()
    assert config["input_layout"] == "NTC"
    assert config["input_channels"] == 2
    assert config["sequence_length"] == 240
    assert config["hidden_size"] == 64
    assert config["num_layers"] == 1
    assert config["dropout_placement"] == "after_gru_before_heads"
    assert config["gru_dropout"] == 0.0
    assert config["hlc_reconstruction"] == "HLC = HLC_mit + HLC_ext"


def test_gru_rejects_wrong_layout_and_dimensions():
    model = _model()
    with pytest.raises(ValueError, match="Entrée GRU attendue"):
        model(torch.zeros(2, 2, 240))
    with pytest.raises(ValueError, match="Entrée GRU attendue"):
        model(torch.zeros(2, 240, 3))
    with pytest.raises(ValueError, match="Entrée GRU attendue|3 dimensions"):
        model(torch.zeros(240, 2))
    with pytest.raises(ValueError, match="input_channels"):
        _model(input_channels=3)
    with pytest.raises(ValueError, match="sequence_length"):
        _model(sequence_length=239)
    with pytest.raises(ValueError, match="dropout"):
        _model(dropout=1.0)


def test_prepare_model_input_matches_explicit_transpose_for_gru():
    torch.manual_seed(1)
    model = _model().eval()
    canonical = torch.randn(3, 2, 240)
    explicit = canonical.transpose(1, 2).contiguous()
    prepared = prepare_model_input(canonical, "NTC")
    assert prepared.shape == (3, 240, 2)
    assert torch.equal(prepared, explicit)
    with torch.no_grad():
        first = model(prepared)
        second = model(explicit)
    for key in ("HLC", "Hb", "CDT"):
        assert torch.equal(first[key], second[key])


def test_gru_gradients_are_finite_for_all_targets():
    torch.manual_seed(2)
    model = _model()
    for target, source in (("HLC_mit", "Hb"), ("HLC_ext", "Hb"), ("tau_b", "CDT")):
        series = torch.randn(2, 240, 2, requires_grad=True)
        outputs = model(series)
        if source == "Hb":
            column = 0 if target == "HLC_mit" else 1
            scalar = outputs["Hb"][:, column].sum()
        else:
            scalar = outputs["CDT"][:, 0].sum()
        gradient = torch.autograd.grad(scalar, series, allow_unused=False)[0]
        assert torch.isfinite(gradient).all()
        assert gradient.shape == series.shape
        assert float(gradient.abs().sum()) > 0.0


def test_gru_dropout_is_applied_explicitly_after_gru():
    torch.manual_seed(3)
    model = _model(dropout=0.5)
    assert isinstance(model.dropout_layer, nn.Dropout)
    assert model.gru.dropout == 0.0
    assert model.architecture_config()["dropout"] == 0.5
    series = torch.randn(8, 240, 2)
    model.train()
    first = model(series)["Hb"]
    second = model(series)["Hb"]
    assert not torch.equal(first, second)
    model.eval()
    with torch.no_grad():
        eval_first = model(series)["Hb"]
        eval_second = model(series)["Hb"]
    assert torch.equal(eval_first, eval_second)
    model_no_dropout = _model(dropout=0.0)
    assert isinstance(model_no_dropout.dropout_layer, nn.Identity)
    assert model_no_dropout.architecture_config()["dropout_placement"] == "after_gru_before_heads"


def test_gru_determinism_and_checkpoint_roundtrip(tmp_path: Path):
    seed_everything(7, device="cpu")
    first = _model()
    seed_everything(7, device="cpu")
    second = _model()
    series = torch.randn(3, 240, 2)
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
        config={"model": {"key": "gru"}},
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
        model_key="gru",
    )
    assert layout == "NTC"
    assert architecture["input_layout"] == "NTC"
    with torch.no_grad():
        expected = first.eval()(series)
        actual = loaded.eval()(series)
    for key in ("HLC", "Hb", "CDT"):
        assert torch.allclose(expected[key], actual[key], atol=1e-6)
