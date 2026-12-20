"""Tests M5 — LSTM sur séries temporelles brutes (layout NTC (B,240,2))."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from coenergy.config import load_series_config
from coenergy.explainability.adapters import (
    load_model_from_checkpoint,
    model_input_layout,
    prepare_model_input,
)
from coenergy.models import build_model, model_metadata
from coenergy.models.base import validate_model_output
from coenergy.models.registry import get_model_record, load_registry
from coenergy.training.artifact_contract import get_artifact_contract
from coenergy.training.checkpoint import load_checkpoint, save_checkpoint
from coenergy.training.seeding import seed_everything


def _model(**kwargs):
    defaults = {"hb_means": (4.0, 2.0), "cdt_means": (2.0, 3.0, 4.0)}
    defaults.update(kwargs)
    return build_model("lstm", **defaults)


def test_registry_metadata_contract_and_config():
    record = get_model_record("lstm")
    assert record.model_id == "M5"
    assert record.name == "M5_LSTM"
    assert record.implemented is True
    assert "lstm" in load_registry()
    metadata = model_metadata("lstm")
    assert metadata["model_id"] == "M5"
    assert metadata["name"] == "M5_LSTM"
    config = load_series_config("configs/models/m5_lstm.yaml")
    assert config.model.key == "lstm"
    assert config.model.input_layout == "NTC"
    assert config.data.split_manifest.name == "internal_v001.json"
    assert config.training.seed == 42
    contract = get_artifact_contract("lstm")
    assert contract.model_id == "M5"
    assert "best_model.pt" in contract.mandatory
    assert "last_model.pt" in contract.optional


def test_lstm_forms_positivity_reconstruction_and_determinism():
    seed_everything(42, device="cpu")
    model = _model().eval()
    x = prepare_model_input(torch.randn(4, 2, 240), "NTC")
    assert tuple(x.shape) == (4, 240, 2)
    with torch.no_grad():
        outputs = model(x)
    validate_model_output(outputs, batch_size=4)
    assert tuple(outputs["HLC"].shape) == (4, 1)
    assert tuple(outputs["Hb"].shape) == (4, 2)
    assert tuple(outputs["CDT"].shape) == (4, 3)
    assert torch.isfinite(outputs["HLC"]).all()
    assert (outputs["Hb"] > 0).all() and (outputs["CDT"] > 0).all()
    reconstructed = outputs["Hb"].sum(dim=1, keepdim=True)
    assert torch.allclose(outputs["HLC"], reconstructed, atol=1e-5)
    with torch.no_grad():
        again = model(x.clone())
    for key in outputs:
        assert torch.allclose(outputs[key], again[key], atol=0.0)
    config = model.architecture_config()
    assert config["input_layout"] == "NTC"
    assert config["hlc_reconstruction"] == "HLC = HLC_mit + HLC_ext"


def test_lstm_configurable_and_validation_errors():
    model = _model(hidden_size=32, num_layers=2, dropout=0.1, bidirectional=True)
    assert model.architecture_config()["hidden_size"] == 32
    assert model.architecture_config()["num_layers"] == 2
    assert model.architecture_config()["dropout"] == 0.1
    assert model.architecture_config()["hidden_dim"] == 64
    with pytest.raises(ValueError, match="3 dimensions"):
        model(torch.zeros(2, 240))
    with pytest.raises(ValueError, match="attendue"):
        model(torch.zeros(2, 239, 2))
    with pytest.raises(ValueError, match="dropout"):
        _model(dropout=1.0)
    with pytest.raises(ValueError, match="hidden_size"):
        _model(hidden_size=0)
    with pytest.raises(ValueError, match="hb_dim"):
        _model(hb_dim=3)


def test_lstm_save_load_checkpoint_and_explainability_adapter(tmp_path: Path):
    model = _model().eval()
    x = torch.zeros(2, 240, 2)
    with torch.no_grad():
        expected = model(x)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        scheduler=None,
        epoch=1,
        config={"model": {"key": "lstm"}},
        normalization={"targets": {
            "HLC_mit": {"mean": 4.0}, "HLC_ext": {"mean": 2.0},
            "tau_b": {"mean": 2.0}, "tau_n": {"mean": 3.0}, "tau_inf": {"mean": 4.0},
        }},
        feature_normalization={},
        seed=42,
        git_commit="0" * 40,
        best_val_loss=1.0,
    )
    loaded = load_checkpoint(path, map_location="cpu")
    assert loaded["model_state_dict"]
    restored, architecture, layout = load_model_from_checkpoint(path, model_key="lstm")
    assert layout == "NTC" == model_input_layout("lstm")
    assert architecture["input_layout"] == "NTC"
    with torch.no_grad():
        actual = restored(x)
    for key in expected:
        assert torch.allclose(expected[key], actual[key], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA indisponible")
def test_lstm_cuda_forward_and_determinism():
    seed_everything(42, device="cuda")
    model = _model().to("cuda").eval()
    x = torch.randn(2, 240, 2, device="cuda")
    with torch.no_grad():
        first = model(x)
        second = model(x.clone())
    validate_model_output(first, batch_size=2)
    for key in first:
        assert first[key].is_cuda
        assert torch.allclose(first[key], second[key], atol=0.0)
