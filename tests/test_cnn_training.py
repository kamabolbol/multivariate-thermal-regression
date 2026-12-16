"""Tests M2 — boucle d'entraînement, checkpoint, métriques et MLflow."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from m2_helpers import make_batch, write_batches
from torch import nn

from coenergy import lineage as lineage_module
from coenergy import tracking as tracking_module
from coenergy.config import (
    M2_100E_CONFIG_PATH,
    M2_DEFAULT_CONFIG_PATH,
    TrackingConfig,
    load_m2_config,
    reload_project_config,
)
from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_dataset import SeriesSimulationDataset
from coenergy.data.series_normalization import (
    fit_series_normalization,
    load_series_normalization,
)
from coenergy.models.cnn1d import ThermalCNN1D
from coenergy.training import trainer as trainer_module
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
    assert summary["epochs_configured"] == 1
    assert summary["epochs_run"] == 1
    assert summary["early_stopped"] is False
    assert summary["best_epoch"] == 1
    assert summary["stop_reason"] == "max_epochs"

    # Monitoring par epoch : métriques physiques, meilleure epoch, patience.
    history_rows = list(
        csv.DictReader((outcome.run_dir / "training_history.csv").open(encoding="utf-8"))
    )
    assert len(history_rows) == 1
    first_row = history_rows[0]
    assert "best_epoch" in first_row and "patience_counter" in first_row
    for target in TARGET_LABELS:
        for metric_name in ("mae", "rmse", "r2"):
            assert f"{metric_name}_{target}" in first_row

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
    assert stored.data.tags["stop_reason"] == "max_epochs"
    assert stored.data.tags["early_stopped"] == "False"
    assert "git_commit" in stored.data.tags
    assert "git_parent_commit" in stored.data.tags
    assert stored.data.params["git_commit"] == stored.data.tags["git_commit"]
    assert stored.data.params["git_parent_commit"] == stored.data.tags["git_parent_commit"]
    lineage = json.loads((outcome.run_dir / "lineage.json").read_text(encoding="utf-8"))
    assert lineage["commit"] == stored.data.tags["git_commit"]
    assert lineage["parent_commit"] == stored.data.tags["git_parent_commit"]
    import yaml

    run_config = yaml.safe_load((outcome.run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert run_config["git_commit"] == stored.data.tags["git_commit"]
    assert run_config["git_parent_commit"] == stored.data.tags["git_parent_commit"]
    assert stored.data.tags["mlflow.runName"] == "unit_m2"
    assert stored.data.params["epochs_run"] == "1"
    assert stored.data.params["stop_reason"] == "max_epochs"
    assert "val_mae_HLC" in stored.data.metrics
    assert "val_rmse_HLC" in stored.data.metrics
    assert "val_r2_HLC" in stored.data.metrics
    assert "val_pct_positive_HLC" in stored.data.metrics
    assert "best_val_loss" in stored.data.metrics
    assert "best_epoch" in stored.data.metrics
    assert "epochs_run" in stored.data.metrics
    assert "elapsed_seconds" in stored.data.metrics
    assert "mean_epoch_seconds" in stored.data.metrics
    epoch_metrics = {
        "train_loss",
        "val_loss",
        "grad_norm",
        "lr",
        "epoch_seconds",
        "epoch_best_epoch",
        "epoch_best_val_loss",
        "epoch_patience_counter",
    }
    for target in TARGET_LABELS:
        for metric_name in ("mae", "rmse", "r2"):
            epoch_metrics.add(f"epoch_val_{metric_name}_{target}")
    assert epoch_metrics <= set(stored.data.metrics)
    assert len(client.get_metric_history(outcome.run_id, "epoch_val_mae_HLC")) == 1
    assert len(client.get_metric_history(outcome.run_id, "lr")) == 1

    checkpoint_artifacts = {
        Path(item.path).name for item in client.list_artifacts(outcome.run_id, "checkpoint")
    }
    report_artifacts = {
        Path(item.path).name for item in client.list_artifacts(outcome.run_id, "reports")
    }
    assert "best_model.pt" in checkpoint_artifacts
    assert "last_model.pt" in checkpoint_artifacts
    assert {"metrics.json", "normalization.json", "training_curves.png"} <= report_artifacts


def test_run_cnn_experiment_logs_consistent_snapshot_provenance(
    tmp_path, isolated_tracking, monkeypatch
):
    from mlflow.tracking import MlflowClient

    commit = "e4ceda7cf641354eaa72b556666470719a0e36f4"
    parent = "ab14dcc51427ed6374972b1a311636c158f40479"
    branch = "experiment/m2-cnn1d-kaggle"
    provenance_root = tmp_path / "coenergy"
    provenance_root.mkdir()
    manifest = {
        "schema_version": "coenergy_snapshot_provenance_v1",
        "snapshot_id": "boulbebabouchelliga/coenergy-code-e4ceda7",
        "source_commit": commit,
        "source_parent_commit": parent,
        "source_tree_sha": "e" * 40,
        "source_branch": branch,
        "source_commit_subject": "test fixture",
        "built_at_utc": "2026-12-16T03:01:39+00:00",
        "build_method": f"git archive {commit}",
        "git_history_included": False,
        "parent_verification": "declared from source repository",
        "expected_python_version": "==3.12.*",
        "python_version_file": "3.12",
        "tracked_files_count": 1,
        "included_files_count": 1,
        "included_total_bytes": 5,
        "snapshot_content_sha256": "a" * 64,
        "manifest_self_excluded": True,
        "dataset_metadata_self_excluded": True,
        "included_files": [
            {"path": "coenergy/pyproject.toml", "size_bytes": 5, "sha256": "b" * 64}
        ],
    }
    (provenance_root / "SNAPSHOT_PROVENANCE.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    monkeypatch.setattr(lineage_module, "PROJECT_ROOT", provenance_root)

    root, normalization = _tiny_data(tmp_path)
    outcome = run_cnn_experiment(
        config=_tiny_config(),
        data_dir=root,
        normalization=normalization,
        normalization_source="fitted_train_only_test",
        train_batch_ids=[1, 2],
        val_batch_ids=[29, 30],
        checkpoint_root=tmp_path / "checkpoints",
        reports_root=tmp_path / "reports",
        eval_batch_size=4,
        run_name="M2_CNN1D_100E_{git_commit_short}_seed42",
        command="pytest",
    )

    assert outcome.lineage["commit"] == commit
    assert outcome.lineage["parent_commit"] == parent
    assert outcome.lineage["branch"] == branch
    assert outcome.lineage["provenance_source"] == "snapshot_manifest"
    assert outcome.lineage["git_available"] is False
    assert outcome.lineage["git_history_included"] is False
    assert outcome.lineage["parent_verification"] == "declared_in_manifest"
    assert outcome.lineage["source_tree_clean"] is True

    lineage = json.loads((outcome.run_dir / "lineage.json").read_text(encoding="utf-8"))
    assert lineage == outcome.lineage
    assert lineage["dirty"] is None

    environment = json.loads((outcome.run_dir / "environment.json").read_text(encoding="utf-8"))
    env_tags = environment["tags"]
    assert env_tags["git_commit"] == commit
    assert env_tags["git_parent_commit"] == parent
    assert env_tags["git_branch"] == branch
    assert env_tags["git_dirty"] == "unknown"
    assert env_tags["provenance_source"] == "snapshot_manifest"
    assert env_tags["git_available"] == "False"
    assert env_tags["git_history_included"] == "False"
    assert env_tags["parent_verification"] == "declared_in_manifest"
    assert env_tags["source_tree_clean"] == "True"

    import yaml

    run_config = yaml.safe_load((outcome.run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert run_config["run_name"] == "M2_CNN1D_100E_e4ceda7_seed42"
    for key in (
        "provenance_source",
        "git_available",
        "git_history_included",
        "parent_verification",
        "source_tree_clean",
    ):
        assert run_config[key] == outcome.lineage[key]
    assert run_config["git_commit"] == commit
    assert run_config["git_parent_commit"] == parent
    assert run_config["git_branch"] == branch
    assert run_config["git_dirty"] == "unknown"

    summary = json.loads((outcome.run_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    assert summary["git_commit"] == commit
    assert summary["git_parent_commit"] == parent
    assert summary["git_branch"] == branch
    assert summary["git_dirty"] == "unknown"
    assert summary["provenance_source"] == "snapshot_manifest"
    assert summary["git_available"] is False
    assert summary["git_history_included"] is False
    assert summary["parent_verification"] == "declared_in_manifest"
    assert summary["source_tree_clean"] is True

    client = MlflowClient(tracking_uri=isolated_tracking.tracking.tracking_uri)
    stored = client.get_run(outcome.run_id)
    assert stored.data.tags["mlflow.runName"] == "M2_CNN1D_100E_e4ceda7_seed42"
    assert stored.data.tags["git_commit"] == commit
    assert stored.data.tags["git_parent_commit"] == parent
    assert stored.data.tags["git_branch"] == branch
    assert stored.data.tags["git_dirty"] == "unknown"
    assert stored.data.tags["provenance_source"] == "snapshot_manifest"
    assert stored.data.tags["git_available"] == "False"
    assert stored.data.tags["git_history_included"] == "False"
    assert stored.data.tags["parent_verification"] == "declared_in_manifest"
    assert stored.data.tags["source_tree_clean"] == "True"

    assert stored.data.params["git_commit"] == commit
    assert stored.data.params["git_parent_commit"] == parent
    assert stored.data.params["git_branch"] == branch
    assert stored.data.params["git_dirty"] == "unknown"
    assert stored.data.params["provenance_source"] == "snapshot_manifest"
    assert stored.data.params["git_available"] == "False"
    assert stored.data.params["git_history_included"] == "False"
    assert stored.data.params["parent_verification"] == "declared_in_manifest"
    assert stored.data.params["source_tree_clean"] == "True"
    assert stored.data.params["run_name"] == "M2_CNN1D_100E_e4ceda7_seed42"


def test_run_cnn_experiment_blocks_without_git_or_manifest(
    tmp_path, isolated_tracking, monkeypatch
):
    from coenergy.lineage import LineageError

    root, normalization = _tiny_data(tmp_path)
    provenance_root = tmp_path / "no_manifest_root"
    provenance_root.mkdir()
    monkeypatch.setattr(lineage_module, "PROJECT_ROOT", provenance_root)
    reports_root = tmp_path / "reports_blocked"
    checkpoint_root = tmp_path / "checkpoints_blocked"

    with pytest.raises(LineageError, match="introuvable"):
        run_cnn_experiment(
            config=_tiny_config(),
            data_dir=root,
            normalization=normalization,
            normalization_source="fitted_train_only_test",
            train_batch_ids=[1, 2],
            val_batch_ids=[29, 30],
            checkpoint_root=checkpoint_root,
            reports_root=reports_root,
            eval_batch_size=4,
            run_name="M2_CNN1D_100E_{git_commit_short}_seed42",
            command="pytest",
        )
    assert not reports_root.exists()
    assert not checkpoint_root.exists()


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


def test_m2_100e_config_only_changes_epoch_budget_and_identifiers():
    reference = load_m2_config(M2_DEFAULT_CONFIG_PATH)
    candidate = load_m2_config(M2_100E_CONFIG_PATH)
    assert candidate.model == reference.model
    assert candidate.data == reference.data
    assert candidate.normalization == reference.normalization
    assert candidate.training.seed == reference.training.seed == 42
    assert candidate.training.batch_size == reference.training.batch_size == 128
    assert candidate.training.optimizer == reference.training.optimizer == "AdamW"
    assert candidate.training.lr == reference.training.lr == 0.001
    assert candidate.training.weight_decay == reference.training.weight_decay == 0.0001
    assert candidate.training.loss_name == reference.training.loss_name == "smooth_l1"
    assert candidate.training.loss_beta == reference.training.loss_beta == 1.0
    assert candidate.training.loss_weights == reference.training.loss_weights
    assert candidate.training.scheduler == reference.training.scheduler == "ReduceLROnPlateau"
    assert candidate.training.scheduler_factor == reference.training.scheduler_factor == 0.5
    assert candidate.training.scheduler_patience == reference.training.scheduler_patience == 3
    assert candidate.training.grad_clip == reference.training.grad_clip == 1.0
    assert candidate.training.deterministic is True
    reference_training = dataclasses.asdict(reference.training)
    candidate_training = dataclasses.asdict(candidate.training)
    assert reference_training.pop("epochs") == 30
    assert reference_training.pop("patience") == 8
    assert candidate_training.pop("epochs") == 100
    assert candidate_training.pop("patience") == 12
    assert candidate_training == reference_training
    assert candidate.checkpoint_root != reference.checkpoint_root
    assert "{git_commit_short}" in candidate.default_run_name
    assert "ab14dcc" not in candidate.default_run_name
    resolved = lineage_module.resolve_run_name(
        candidate.default_run_name,
        commit="1234567890abcdef1234567890abcdef12345678",
    )
    assert resolved == "M2_CNN1D_100E_1234567_seed42"


def test_git_snapshot_records_parent_commit(monkeypatch):
    responses = {
        "rev-parse HEAD": "1234567890abcdef1234567890abcdef12345678",
        "rev-parse HEAD^": "ab14dcc51427ed6374972b1a311636c158f40479",
        "rev-parse --abbrev-ref HEAD": "experiment/m2-cnn1d-kaggle",
        "status --porcelain": "",
        "diff HEAD": "",
    }
    monkeypatch.setattr(lineage_module, "_git", lambda *args: responses.get(" ".join(args), ""))
    snapshot = lineage_module.git_snapshot()
    assert snapshot["commit"] == "1234567890abcdef1234567890abcdef12345678"
    assert snapshot["parent_commit"] == "ab14dcc51427ed6374972b1a311636c158f40479"
    assert snapshot["dirty"] is False


def test_m2_epoch_metrics_use_single_validation_pass(tmp_path, isolated_tracking, monkeypatch):
    root, normalization = _tiny_data(tmp_path)
    config = dataclasses.replace(
        _tiny_config(),
        training=dataclasses.replace(_tiny_config().training, epochs=2, patience=2),
    )
    calls = {"validate_epoch_with_metrics": 0}
    original = trainer_module.validate_epoch_with_metrics

    def counted(*args, **kwargs):
        calls["validate_epoch_with_metrics"] += 1
        return original(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("validate_loss ne doit pas être appelé en plus des métriques")

    monkeypatch.setattr(trainer_module, "validate_epoch_with_metrics", counted)
    monkeypatch.setattr(trainer_module, "validate_loss", forbidden)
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
        run_name="unit_m2_single_val_pass",
        command="pytest",
    )
    assert outcome.result.epochs_run == 2
    assert calls["validate_epoch_with_metrics"] == 2


def test_cnn_early_stopping_records_reason_and_patience(tmp_path, isolated_tracking):
    root, normalization = _tiny_data(tmp_path)
    config = _tiny_config()
    frozen_training = dataclasses.replace(
        config.training,
        epochs=5,
        patience=2,
        lr=0.0,
    )
    config = dataclasses.replace(config, training=frozen_training)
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
        run_name="unit_m2_early_stop",
        command="pytest",
    )
    summary = json.loads((outcome.run_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    assert outcome.result.epochs_run == 3
    assert outcome.result.best_epoch == 1
    assert outcome.result.stopped_early is True
    assert outcome.result.stop_reason == "early_stopping"
    assert summary["epochs_configured"] == 5
    assert summary["epochs_run"] == 3
    assert summary["best_epoch"] == 1
    assert summary["early_stopped"] is True
    assert summary["stop_reason"] == "early_stopping"
    history = outcome.result.history
    assert len(history) == 3
    assert [row["patience_counter"] for row in history] == [0, 1, 2]
    assert [row["best_epoch"] for row in history] == [1, 1, 1]
    for target in TARGET_LABELS:
        for metric_name in ("mae", "rmse", "r2"):
            assert np.isfinite(history[-1][f"{metric_name}_{target}"])
    payload = load_checkpoint(outcome.run_dir / "best_model.pt")
    assert payload["epoch"] == 1
    assert payload["best_val_loss"] == pytest.approx(history[0]["val_loss"])
    last_payload = load_checkpoint(outcome.run_dir / "last_model.pt")
    assert last_payload["epoch"] == 3
