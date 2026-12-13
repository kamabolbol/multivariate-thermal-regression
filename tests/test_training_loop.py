"""Tests de la boucle d'entraînement M1 et des checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from coenergy.data.schema import TARGET_LABELS
from coenergy.models.mlp import ThermalModel
from coenergy.training.loop import (
    LossWeights,
    build_target_statistics,
    compute_loss,
    load_checkpoint,
    plot_training_curves,
    predict_physical,
    save_checkpoint,
    train_one_epoch,
    validate_loss,
)

NORMALIZATION = {
    "inputs": {
        "T_int": {"mean": 5.0, "std": 1.0},
        "U": {"mean": 100.0, "std": 10.0},
    },
    "targets": {
        "HLC": {"mean": 10.0, "std": 2.0},
        "HLC_mit": {"mean": 4.0, "std": 1.0},
        "HLC_ext": {"mean": 6.0, "std": 1.0},
        "tau_b": {"mean": 20.0, "std": 4.0},
        "tau_n": {"mean": 8.0, "std": 2.0},
        "tau_inf": {"mean": 12.0, "std": 3.0},
    },
    "features": {"mean": [0.0] * 30, "scale": [1.0] * 30, "columns": ["f"] * 30},
}


class FakeDataset:
    """Dataset minimal exposant ``iter_batches`` comme le dataset réel."""

    def __init__(self, n_rows: int = 32, *, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.features = torch.randn(n_rows, 30, generator=generator)
        hb = torch.rand(n_rows, 2, generator=generator) * 5 + 1
        cdt = torch.rand(n_rows, 3, generator=generator) * 10 + 1
        hlc = hb.sum(dim=1, keepdim=True)
        physical = {
            "HLC": hlc.squeeze(1),
            "HLC_mit": hb[:, 0],
            "HLC_ext": hb[:, 1],
            "tau_b": cdt[:, 0],
            "tau_n": cdt[:, 1],
            "tau_inf": cdt[:, 2],
        }
        self.physical = physical
        self.targets = {
            name: (physical[name] - NORMALIZATION["targets"][name]["mean"])
            / NORMALIZATION["targets"][name]["std"]
            for name in TARGET_LABELS
        }

    @property
    def batch_ids(self):
        return [1]

    def __len__(self):
        return int(self.features.shape[0])

    def iter_batches(self, batch_size: int = 256, *, shuffle: bool = False, generator=None):
        n_rows = self.features.shape[0]
        indices = torch.randperm(n_rows, generator=generator) if shuffle else torch.arange(n_rows)
        for start in range(0, n_rows, batch_size):
            selected = indices[start : start + batch_size]
            yield {
                "features": self.features[selected],
                "targets": {name: self.targets[name][selected] for name in TARGET_LABELS},
                "targets_physical": {name: self.physical[name][selected] for name in TARGET_LABELS},
                "batch_id": torch.full((selected.numel(),), 1, dtype=torch.int64),
                "simulation_id": selected,
            }


def perfect_outputs(dataset: FakeDataset, start: int = 0, stop: int | None = None) -> dict:
    stop = dataset.features.shape[0] if stop is None else stop
    physical = {name: dataset.physical[name][start:stop] for name in TARGET_LABELS}
    return {
        "HLC": physical["HLC"].unsqueeze(1),
        "Hb": torch.stack([physical["HLC_mit"], physical["HLC_ext"]], dim=1),
        "CDT": torch.stack([physical["tau_b"], physical["tau_n"], physical["tau_inf"]], dim=1),
    }


def test_target_statistics():
    statistics = build_target_statistics(NORMALIZATION, torch.device("cpu"))
    assert torch.allclose(statistics["hb_mean"], torch.tensor([4.0, 6.0]))
    assert torch.allclose(statistics["cdt_std"], torch.tensor([4.0, 2.0, 3.0]))
    assert statistics["hlc_mean"].item() == 10.0


def test_loss_is_zero_for_perfect_predictions():
    dataset = FakeDataset()
    statistics = build_target_statistics(NORMALIZATION, torch.device("cpu"))
    targets = {name: dataset.targets[name] for name in TARGET_LABELS}
    outputs = perfect_outputs(dataset)
    loss, parts = compute_loss(
        outputs, targets, statistics, LossWeights(), nn.SmoothL1Loss(beta=1.0)
    )
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    for value in parts.values():
        assert value.item() == pytest.approx(0.0, abs=1e-6)


def test_loss_is_positive_for_wrong_predictions():
    dataset = FakeDataset()
    statistics = build_target_statistics(NORMALIZATION, torch.device("cpu"))
    targets = {name: dataset.targets[name] for name in TARGET_LABELS}
    outputs = perfect_outputs(dataset)
    outputs = {name: value + 1.0 for name, value in outputs.items()}
    loss, parts = compute_loss(
        outputs, targets, statistics, LossWeights(), nn.SmoothL1Loss(beta=1.0)
    )
    assert loss.item() > 0
    assert all(value.item() > 0 for value in parts.values())


def test_train_one_epoch_updates_parameters():
    dataset = FakeDataset(n_rows=32, seed=1)
    model = ThermalModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    statistics = build_target_statistics(NORMALIZATION, torch.device("cpu"))
    before = [parameter.detach().clone() for parameter in model.parameters()]
    metrics = train_one_epoch(
        model,
        dataset,
        optimizer,
        nn.SmoothL1Loss(beta=1.0),
        statistics,
        LossWeights(),
        device=torch.device("cpu"),
        batch_size=8,
        grad_clip=1.0,
    )
    assert metrics["n_rows"] == 32
    assert np.isfinite(metrics["train_loss"])
    assert np.isfinite(metrics["grad_norm"])
    assert any(
        not torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=True)
    )


def test_validate_loss_is_finite():
    dataset = FakeDataset(n_rows=16)
    model = ThermalModel()
    statistics = build_target_statistics(NORMALIZATION, torch.device("cpu"))
    value = validate_loss(
        model,
        dataset,
        nn.SmoothL1Loss(beta=1.0),
        statistics,
        LossWeights(),
        device=torch.device("cpu"),
        batch_size=8,
    )
    assert np.isfinite(value)


def test_predict_physical_shapes_and_consistency():
    dataset = FakeDataset(n_rows=10)
    model = ThermalModel()
    predictions, truths = predict_physical(model, dataset, device=torch.device("cpu"), batch_size=4)
    assert set(predictions) == set(TARGET_LABELS)
    assert set(truths) == set(TARGET_LABELS)
    for name in TARGET_LABELS:
        assert predictions[name].shape == (10,)
        assert truths[name].shape == (10,)
        assert np.isfinite(predictions[name]).all()
    assert np.allclose(
        predictions["HLC"], predictions["HLC_mit"] + predictions["HLC_ext"], rtol=1e-5
    )


def test_checkpoint_roundtrip(tmp_path):
    model = ThermalModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    path = save_checkpoint(
        tmp_path / "best_model.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=3,
        config={"seed": 42},
        normalization=NORMALIZATION,
        feature_normalization=NORMALIZATION["features"],
        seed=42,
        git_commit="abc123",
        best_val_loss=0.25,
    )
    assert path.is_file()

    payload = load_checkpoint(path)
    for key in (
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "config",
        "normalization",
        "feature_normalization",
        "seed",
        "git_commit",
        "best_val_loss",
    ):
        assert key in payload
    assert payload["epoch"] == 3
    assert payload["seed"] == 42
    assert payload["git_commit"] == "abc123"
    assert payload["normalization"]["targets"]["HLC"]["mean"] == 10.0

    restored = ThermalModel()
    restored.load_state_dict(payload["model_state_dict"])
    for left, right in zip(restored.parameters(), model.parameters(), strict=True):
        assert torch.equal(left, right)


def test_load_checkpoint_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")


def test_plot_training_curves(tmp_path):
    history = [
        {"epoch": 1, "train_loss": 1.0, "val_loss": 1.2, "lr": 1e-3},
        {"epoch": 2, "train_loss": 0.8, "val_loss": 0.9, "lr": 5e-4},
    ]
    path = plot_training_curves(history, tmp_path / "curves.png")
    assert path.is_file()
    assert path.stat().st_size > 0


def test_json_normalization_payload_is_serializable():
    assert json.loads(json.dumps(NORMALIZATION)) == NORMALIZATION
    assert Path("/tmp").is_dir()
