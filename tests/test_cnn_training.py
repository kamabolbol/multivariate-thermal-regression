"""Tests M2 — boucle d'entraînement, checkpoint, métriques et MLflow."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from m2_helpers import make_batch, write_batches
from torch import nn

from coenergy import tracking as tracking_module
from coenergy.config import TrackingConfig, load_m2_config, reload_project_config
from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_dataset import SeriesSimulationDataset
from coenergy.data.series_normalization import (
    fit_series_normalization,
    load_series_normalization,
)
from coenergy.models.cnn1d import ThermalCNN1D
from coenergy.training.checkpoint import load_checkpoint, save_checkpoint
from coenergy.training.cnn_experiment import (
    compute_extra_metrics,
    run_cnn_experiment,
    sha256_file,
)
from coenergy.training.loop import (
    LossWeights,
    build_target_statistics,
    train_one_epoch,
    validate_loss,
)
from coenergy.training.loop import (
    load_checkpoint as loop_load_checkpoint,
)


def _tiny_model(sequence_length: int = 240) -> ThermalCNN1D:
    return ThermalCNN1D(
        sequence_length=sequence_length,
        conv_channels=(4, 8, 8),
        kernels=(7, 5, 3),
        paddings=(3, 2, 1),
        pool_sizes=(2, 2, None),
    )


def _tiny_data(tmp_path):
    root = tmp_path / "data"
    write_batches(
        root,
        {
            1: make_batch(6, seed=1),
            2: make_batch(4, seed=2),
            29: make_batch(5, seed=29),
            30: make_batch(5, seed=30),
        },
    )
    # Sentinelle : ne doit jamais être ouverte par le pipeline.
    (root / "batch_35.pt").write_bytes(b"sentinel-do-not-read")
    normalization = fit_series_normalization(root, [1, 2])
    return root, normalization


def _tiny_config():
    config = load_m2_config()
    model = dataclasses.replace(
        config.model,
        conv_channels=(4, 8, 8),
    )
    training = dataclasses.replace(
        config.training,
        epochs=1,
        batch_size=4,
        patience=1,
        device="cpu",
    )
    return dataclasses.replace(config, model=model, training=training)


# ---------------------------------------------------------------------------
# Loss, optimizer step, validation
# ---------------------------------------------------------------------------
def test_loss_is_finite_and_optimizer_step_updates_parameters(tmp_path):
    root, normalization = _tiny_data(tmp_path)
    dataset = SeriesSimulationDataset(root, [1, 2], normalization)
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    statistics = build_target_statistics(normalization, torch.device("cpu"))
    before = [parameter.detach().clone() for parameter in model.parameters()]

    metrics = train_one_epoch(
        model,
        dataset,
        optimizer,
        nn.SmoothL1Loss(beta=1.0),
        statistics,
        LossWeights(),
        device=torch.device("cpu"),
        batch_size=4,
        grad_clip=1.0,
        input_key="series",
    )
    assert metrics["n_rows"] == 10
    assert np.isfinite(metrics["train_loss"])
    assert np.isfinite(metrics["grad_norm"])
    assert any(
        not torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=True)
    )

    value = validate_loss(
        model,
        dataset,
        nn.SmoothL1Loss(beta=1.0),
        statistics,
        LossWeights(),
        device=torch.device("cpu"),
        batch_size=4,
        input_key="series",
    )
    assert np.isfinite(value)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
def test_checkpoint_roundtrip_with_cnn(tmp_path):
    _root, normalization = _tiny_data(tmp_path)
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    path = save_checkpoint(
        tmp_path / "best_model.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=2,
        config={"seed": 42},
        normalization=normalization,
        feature_normalization=normalization["targets"],
        seed=42,
        git_commit="abc123",
        best_val_loss=0.25,
    )
    payload = load_checkpoint(path)
    assert payload["epoch"] == 2
    assert payload["seed"] == 42
    assert (
        payload["normalization"]["targets"]["HLC"]["mean"]
        == (normalization["targets"]["HLC"]["mean"])
    )
    assert payload["model_config"]["input_channels"] == 2
    assert payload["model_config"]["hlc_reconstruction"] == "HLC = HLC_mit + HLC_ext"

    restored = _tiny_model()
    restored.load_state_dict(payload["model_state_dict"])
    with torch.no_grad():
        sample = torch.randn(2, 2, 240)
        left = model(sample)
        right = restored(sample)
    assert torch.allclose(left["HLC"], right["HLC"])
    assert isinstance(loop_load_checkpoint(path), dict)


# ---------------------------------------------------------------------------
# Métriques M2 supplémentaires
# ---------------------------------------------------------------------------
def test_extra_metrics_positivity_and_hlc_residual():
    predictions = {target: np.ones(4, dtype=np.float64) for target in TARGET_LABELS}
    predictions["HLC"] = np.array([3.0, 3.0, 3.0, 3.0])
    predictions["HLC_mit"] = np.array([1.0, 1.0, 1.0, 1.0])
    predictions["HLC_ext"] = np.array([2.0, 2.0, 2.0, 2.0])
    metrics = compute_extra_metrics(predictions)
    for target in TARGET_LABELS:
        assert metrics[f"pct_positive_{target}"] == 100.0
    assert metrics["hlc_residual_max_abs"] == pytest.approx(0.0)
    assert metrics["hlc_residual_mae"] == pytest.approx(0.0)

    # Résidus : HLC - HLC_mit - HLC_ext = [2, -2, -3, -1].
    predictions["HLC"] = np.array([5.0, 1.0, 0.0, 2.0])
    metrics = compute_extra_metrics(predictions)
    assert metrics["hlc_residual_max_abs"] == pytest.approx(3.0)
    assert metrics["hlc_residual_mae"] == pytest.approx(2.0)
    # Positivité stricte : un zéro n'est pas compté comme positif.
    assert metrics["pct_positive_HLC"] == 75.0

    # Un tableau non fini ne doit pas produire une positivité artificielle.
    predictions["HLC"] = np.array([1.0, float("nan"), 1.0, 1.0])
    non_finite = compute_extra_metrics(predictions)
    assert np.isnan(non_finite["pct_positive_HLC"])

    # Précision : toutes les cibles à zéro => 0 % de positivité stricte.
    zeros = {target: np.zeros(3, dtype=np.float64) for target in TARGET_LABELS}
    metrics = compute_extra_metrics(zeros)
    for target in TARGET_LABELS:
        assert metrics[f"pct_positive_{target}"] == 0.0


# ---------------------------------------------------------------------------
# MLflow / expérience complète
# ---------------------------------------------------------------------------
@pytest.fixture()
def isolated_tracking(tmp_path, monkeypatch):
    base = reload_project_config()
    tracking = TrackingConfig(
        tracking_uri=(tmp_path / "mlruns").absolute().as_uri(),
        experiments={
            "sprint1_baselines": "T_Baselines",
            "sprint1_mlp": "T_MLP",
            "m2_cnn1d": "CoEnergy-M2-CNN1D",
        },
    )
    patched = dataclasses.replace(base, tracking=tracking)
    monkeypatch.setattr(tracking_module, "load_project_config", lambda: patched)
    yield patched
    import mlflow

    mlflow.end_run()


def test_run_cnn_experiment_logs_mlflow_and_artifacts(tmp_path, isolated_tracking):
    from mlflow.tracking import MlflowClient

    root, normalization = _tiny_data(tmp_path)
    config = _tiny_config()
    reports_root = tmp_path / "reports"
    checkpoint_root = tmp_path / "checkpoints"
    outcome = run_cnn_experiment(
        config=config,
        data_dir=root,
        normalization=normalization,
        normalization_source="fitted_train_only_test",
        train_batch_ids=[1, 2],
        val_batch_ids=[29, 30],
        checkpoint_root=checkpoint_root,
        reports_root=reports_root,
        eval_batch_size=4,
        run_name="unit_m2",
        command="pytest",
    )

    assert outcome.run_id
    assert outcome.run_dir.is_dir()
    assert outcome.normalization_hash == normalization["hash"]
    assert outcome.checkpoint_sha256 == sha256_file(outcome.checkpoint_path)
    assert outcome.checkpoint_path.is_file()

    # Artefacts obligatoires
    expected_artifacts = {
        "config.yaml",
        "metrics.json",
        "normalization.json",
        "model_summary.txt",
        "environment.json",
        "lineage.json",
        "training_history.csv",
        "training_curves.png",
        "validation_predictions.csv",
        "validation_residuals.csv",
        "best_model.pt",
        "last_model.pt",
        "evaluation_summary.json",
    }
    assert expected_artifacts <= {path.name for path in outcome.run_dir.iterdir()}
    assert outcome.last_checkpoint_sha256 == sha256_file(outcome.run_dir / "last_model.pt")

    metrics = json.loads((outcome.run_dir / "metrics.json").read_text(encoding="utf-8"))
    for target in TARGET_LABELS:
        for metric_name in ("mae", "rmse", "r2"):
            assert f"{metric_name}_{target}" in metrics
        assert f"pct_positive_{target}" in metrics
    assert "hlc_residual_max_abs" in metrics
    assert "hlc_residual_mae" in metrics
    assert "mape" not in {name.split("_")[0] for name in metrics}

    summary = json.loads((outcome.run_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    assert summary["test_used"] is False
    assert summary["hlc_consistency"]["ok"] is True
    assert summary["evaluation_ok"] is True
    assert summary["nan_metrics"] == []
    assert summary["normalization_hash"] == normalization["hash"]
    assert summary["checkpoint_sha256"] == outcome.checkpoint_sha256
    assert summary["last_checkpoint_sha256"] == outcome.last_checkpoint_sha256
    assert summary["units"]["HLC"] == "W/K"
    assert summary["units"]["tau_b"] == "h"

    # Le normalizer sauvegardé est rechargeable et inchangé.
    saved = load_series_normalization(outcome.run_dir / "normalization.json")
    assert saved["hash"] == normalization["hash"]

    # Le checkpoint est rechargeable.
    payload = load_checkpoint(outcome.run_dir / "best_model.pt")
    model = _tiny_model()
    model.load_state_dict(payload["model_state_dict"])
    with torch.no_grad():
        outputs = model(torch.zeros(2, 2, 240))
    assert outputs["HLC"].shape == (2, 1)

    # Le fichier sentinelle n'a jamais été lu.
    assert (root / "batch_35.pt").read_bytes() == b"sentinel-do-not-read"

    # Vérifications MLflow
    client = MlflowClient(tracking_uri=isolated_tracking.tracking.tracking_uri)
    stored = client.get_run(outcome.run_id)
    experiment = client.get_experiment(stored.info.experiment_id)
    assert experiment.name == "CoEnergy-M2-CNN1D"
    assert stored.data.params["model_id"] == "M2"
    assert stored.data.params["dataset_id"] == "boulbebabouchelliga/coenergy-development"
    assert stored.data.params["dataset_version"] == "1"
    assert stored.data.params["normalizer_hash"] == normalization["hash"]
    assert stored.data.params["checkpoint_sha256"] == outcome.checkpoint_sha256
    assert stored.data.params["last_checkpoint_sha256"] == outcome.last_checkpoint_sha256
    assert stored.data.tags["last_checkpoint_sha256"] == outcome.last_checkpoint_sha256
    assert stored.data.params["seed"] == "42"
    assert stored.data.params["batch_size"] == "4"
    assert stored.data.params["test_used"] == "false"
    assert "architecture_config" in stored.data.params
    assert stored.data.tags["model_id"] == "M2"
    assert stored.data.tags["test_used"] == "false"
    assert stored.data.tags["normalization"] == "train_only"
    assert stored.data.tags["artifact_status"] == "complete"
    assert "git_commit" in stored.data.tags
    assert "val_mae_HLC" in stored.data.metrics
    assert "val_rmse_HLC" in stored.data.metrics
    assert "val_r2_HLC" in stored.data.metrics
    assert "val_pct_positive_HLC" in stored.data.metrics
    assert "best_val_loss" in stored.data.metrics
    assert "elapsed_seconds" in stored.data.metrics
    assert "mean_epoch_seconds" in stored.data.metrics

    checkpoint_artifacts = {
        Path(item.path).name for item in client.list_artifacts(outcome.run_id, "checkpoint")
    }
    report_artifacts = {
        Path(item.path).name for item in client.list_artifacts(outcome.run_id, "reports")
    }
    assert "best_model.pt" in checkpoint_artifacts
    assert "last_model.pt" in checkpoint_artifacts
    assert {"metrics.json", "normalization.json", "training_curves.png"} <= report_artifacts


def test_run_cnn_experiment_can_disable_last_checkpoint(tmp_path, isolated_tracking):
    root, normalization = _tiny_data(tmp_path)
    config = dataclasses.replace(_tiny_config(), save_last=False)
    outcome = run_cnn_experiment(
        config=config,
        data_dir=root,
        normalization=normalization,
        normalization_source="fitted_train_only_test",
        train_batch_ids=[1, 2],
        val_batch_ids=[29, 30],
        checkpoint_root=tmp_path / "checkpoints",
        reports_root=tmp_path / "reports",
        eval_batch_size=4,
        run_name="unit_m2_no_last",
        command="pytest",
    )
    assert outcome.last_checkpoint_sha256 is None
    assert not (outcome.run_dir / "last_model.pt").exists()
    summary = json.loads((outcome.run_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    assert summary["last_checkpoint_sha256"] is None
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=isolated_tracking.tracking.tracking_uri)
    stored = client.get_run(outcome.run_id)
    assert stored.data.params["last_checkpoint_sha256"] == "disabled"
    checkpoint_artifacts = {
        Path(item.path).name for item in client.list_artifacts(outcome.run_id, "checkpoint")
    }
    assert "best_model.pt" in checkpoint_artifacts
    assert "last_model.pt" not in checkpoint_artifacts
