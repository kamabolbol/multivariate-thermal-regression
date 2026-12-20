"""Tests P3/P4 — moteur générique séries sur validation interne 1–28."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from m2_helpers import make_batch, write_batches
from mlflow.tracking import MlflowClient

from coenergy import tracking as tracking_module
from coenergy.config import (
    SeriesConfig,
    TrackingConfig,
    load_series_config,
    reload_project_config,
)
from coenergy.data.internal_splits import build_internal_split
from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_normalization import dataset_fingerprint, fit_series_normalization
from coenergy.training.series_experiment import (
    SERIES_MANDATORY_ARTIFACTS,
    SeriesExperimentError,
    run_series_experiment,
    sha256_file,
)


@pytest.fixture()
def isolated_tracking(tmp_path, monkeypatch):
    base = reload_project_config()
    tracking = TrackingConfig(
        tracking_uri=(tmp_path / "mlruns").absolute().as_uri(),
        experiments=dict(base.tracking.experiments),
    )
    patched = dataclasses.replace(base, tracking=tracking)
    monkeypatch.setattr(tracking_module, "load_project_config", lambda: patched)
    monkeypatch.setattr(
        "coenergy.training.series_experiment.start_model_run",
        lambda model_key, **kwargs: tracking_module.start_model_run(model_key, **kwargs),
    )
    yield patched
    import mlflow

    mlflow.end_run()


def _tiny_series_data(tmp_path: Path):
    root = tmp_path / "data"
    batches = {1: make_batch(8, seed=11), 2: make_batch(8, seed=12)}
    write_batches(root, batches)
    # Sentinelles qui ne doivent jamais être ouvertes par le moteur.
    (root / "batch_35.pt").write_bytes(b"DO-NOT-READ-TEST")
    (root / "batch_29.pt").write_bytes(b"DO-NOT-READ-HIST-VAL")
    fingerprint = dataset_fingerprint(root, [1, 2])
    manifest = build_internal_split(
        [1, 2],
        strategy="row_random",
        seed=42,
        val_fraction=0.25,
        batch_lengths={1: 8, 2: 8},
        dataset_fingerprint=fingerprint,
        created_at="2026-01-01T00:00:00+00:00",
    )
    return root, manifest


def _tiny_series_config(tmp_path: Path, model_key: str, manifest: dict) -> SeriesConfig:
    source = {
        "gru": Path("configs/models/m3_gru.yaml"),
        "cnn_gru": Path("configs/models/m4_cnn_gru.yaml"),
        "lstm": Path("configs/models/m5_lstm.yaml"),
    }[model_key]
    base = load_series_config(source)
    manifest_path = tmp_path / f"split_{model_key}.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    training = dataclasses.replace(
        base.training,
        epochs=1,
        patience=5,
        batch_size=4,
        device="cpu",
        seed=42,
        deterministic=True,
    )
    data = dataclasses.replace(
        base.data,
        split_manifest=manifest_path,
        split_name="internal_v001_test",
        batch_size=4,
    )
    return dataclasses.replace(
        base,
        training=training,
        data=data,
        checkpoint_root=tmp_path / f"checkpoints_{model_key}",
        default_run_name=f"unit_{model_key}",
    )


@pytest.mark.parametrize(
    ("model_key", "model_id", "phase", "layout", "expected_val_rows"),
    [
        ("gru", "M3", "phase3", "NTC", 4),
        ("cnn_gru", "M4", "phase4", "NCT", 4),
        ("lstm", "M5", "phase5", "NTC", 4),
    ],
)
def test_run_series_experiment_smoke_artifacts_and_tracking(
    tmp_path, isolated_tracking, model_key, model_id, phase, layout, expected_val_rows
):
    root, manifest = _tiny_series_data(tmp_path)
    config = _tiny_series_config(tmp_path, model_key, manifest)
    reports_root = tmp_path / f"reports_{model_key}"
    outcome = run_series_experiment(
        model_key,
        config,
        manifest,
        data_dir=root,
        checkpoint_root=config.checkpoint_root,
        reports_root=reports_root,
        eval_batch_size=4,
        run_name=f"unit_{model_key}",
        command="pytest",
    )
    assert outcome.run_id
    assert outcome.run_dir.is_dir()
    assert outcome.normalization["metadata"]["fit_on"] == "train_only"
    assert outcome.normalization["metadata"]["batch_ids"] == [1, 2]
    assert outcome.normalization["metadata"]["n_rows_fit"] == 12
    assert outcome.normalization["metadata"]["split_manifest_hash"] == manifest["hash"]
    assert outcome.normalization_hash == outcome.normalization["hash"]
    assert outcome.checkpoint_path.is_file()
    assert outcome.checkpoint_sha256 == sha256_file(outcome.checkpoint_path)
    assert outcome.execution_environment == "local"

    files = {path.name for path in outcome.run_dir.iterdir()}
    assert set(SERIES_MANDATORY_ARTIFACTS) <= files
    assert "last_model.pt" in files
    assert outcome.last_checkpoint_sha256 == sha256_file(outcome.run_dir / "last_model.pt")

    summary = json.loads((outcome.run_dir / "evaluation_summary.json").read_text())
    assert summary["split"] == "internal_validation_1_28"
    assert summary["split_manifest_hash"] == manifest["hash"]
    assert summary["split_strategy"] == "row_random"
    assert summary["test_used"] is False
    assert summary["historical_29_34_used_for_selection"] is False
    assert summary["n_rows"] == expected_val_rows
    assert summary["normalization_fit_on"] == "train_only"
    assert summary["hlc_consistency"]["ok"] is True
    assert summary["evaluation_ok"] is True
    assert summary["model_id"] == model_id
    assert summary["model_key"] == model_key
    assert summary["execution_environment"] == "local"
    assert summary["execution"]["environment"] == "local"
    assert summary["checkpoint_sha256"] == outcome.checkpoint_sha256

    run_config = json.loads(json.dumps({
        "model": summary["model"],
        "split": summary["split"],
        "test_used": summary["test_used"],
    }))
    assert run_config["test_used"] is False

    metrics = json.loads((outcome.run_dir / "metrics.json").read_text())
    for target in TARGET_LABELS:
        for name in ("mae", "rmse", "r2", "pct_positive"):
            assert f"{name}_{target}" in metrics
    assert "hlc_residual_max_abs" in metrics
    assert "hlc_residual_mae" in metrics

    stored_normalization = json.loads((outcome.run_dir / "normalization.json").read_text())
    assert stored_normalization["hash"] == outcome.normalization_hash
    assert stored_normalization["metadata"]["row_selection_sha256"]
    assert stored_normalization["metadata"]["split_manifest_hash"] == manifest["hash"]
    stored_manifest = json.loads((outcome.run_dir / "split_manifest.json").read_text())
    assert stored_manifest["hash"] == manifest["hash"]
    assert stored_manifest["test_batches_accessed"] is False

    client = MlflowClient(tracking_uri=isolated_tracking.tracking.tracking_uri)
    stored = client.get_run(outcome.run_id)
    assert stored.data.params["model_id"] == model_id
    assert stored.data.params["model_key"] == model_key
    assert stored.data.params["input_layout"] == layout
    assert stored.data.params["seed"] == "42"
    assert stored.data.params["split_manifest_hash"] == manifest["hash"]
    assert stored.data.params["split_strategy"] == "row_random"
    assert stored.data.params["test_used"] == "false"
    assert stored.data.params["execution_environment"] == "local"
    assert stored.data.params["normalizer_hash"] == outcome.normalization_hash
    assert stored.data.params["checkpoint_sha256"] == outcome.checkpoint_sha256
    assert stored.data.tags["test_used"] == "false"
    assert stored.data.tags["split"] == "internal_validation_1_28"
    assert stored.data.tags["phase"] == phase
    assert stored.data.tags["input_layout"] == layout
    assert stored.data.tags["execution_environment"] == "local"
    assert stored.data.tags["artifact_status"] == "complete"
    assert stored.data.params["architecture_config"]
    assert stored.data.tags["mlflow.runName"] == f"unit_{model_key}"
    assert "val_mae_HLC" in stored.data.metrics
    assert "val_r2_tau_b" in stored.data.metrics

    # Les sentinelles n'ont jamais été lues.
    assert (root / "batch_35.pt").read_bytes() == b"DO-NOT-READ-TEST"
    assert (root / "batch_29.pt").read_bytes() == b"DO-NOT-READ-HIST-VAL"


def test_run_series_experiment_rejects_key_manifest_and_normalization_mismatches(
    tmp_path, isolated_tracking
):
    root, manifest = _tiny_series_data(tmp_path)
    gru_config = _tiny_series_config(tmp_path, "gru", manifest)
    cnn_config = _tiny_series_config(tmp_path, "cnn_gru", manifest)
    with pytest.raises(SeriesExperimentError, match="incohérent"):
        run_series_experiment(
            "gru",
            cnn_config,
            manifest,
            data_dir=root,
            reports_root=tmp_path / "reports",
            checkpoint_root=tmp_path / "checkpoints",
        )

    tampered = json.loads(json.dumps(manifest))
    tampered["n_val_rows"] += 1
    with pytest.raises(SeriesExperimentError, match="invalide"):
        run_series_experiment(
            "gru",
            gru_config,
            tampered,
            data_dir=root,
            reports_root=tmp_path / "reports",
            checkpoint_root=tmp_path / "checkpoints",
        )

    # Normalizer déjà ajusté sur le split : hash stable (created_at exclu).
    norm_manifest = json.loads(json.dumps(manifest))
    first = fit_series_normalization(root, [1, 2], ddof=0, epsilon=1e-8)
    second = fit_series_normalization(root, [1, 2], ddof=0, epsilon=1e-8)
    assert first["hash"] == second["hash"]
    norm_manifest["normalization_hash"] = "f" * 64
    from coenergy.data.internal_splits import build_internal_split as build_again

    norm_manifest = build_again(
        [1, 2],
        strategy="row_random",
        seed=42,
        val_fraction=0.25,
        batch_lengths={1: 8, 2: 8},
        dataset_fingerprint=dataset_fingerprint(root, [1, 2]),
        created_at="2026-01-01T00:00:00+00:00",
        normalization_hash="f" * 64,
    )
    with pytest.raises(SeriesExperimentError, match="normalization_hash"):
        run_series_experiment(
            "gru",
            gru_config,
            norm_manifest,
            data_dir=root,
            reports_root=tmp_path / "reports",
            checkpoint_root=tmp_path / "checkpoints",
        )


def test_train_series_script_dry_run_is_default_and_touches_no_data(tmp_path, capsys):
    root, manifest = _tiny_series_data(tmp_path)
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    # Config YAML explicite minimale pointant sur les données synthétiques.
    import yaml

    config_path = tmp_path / "m3_test.yaml"
    config_payload = {
        "seed": 42,
        "model": {
            "key": "gru",
            "input_layout": "NTC",
            "input_channels": 2,
            "sequence_length": 240,
            "hidden_size": 64,
            "num_layers": 1,
            "dropout": 0.0,
            "output_dim": 6,
            "hb_dim": 2,
            "cdt_dim": 3,
            "output_activation": "softplus",
            "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
        },
        "data": {
            "dataset_id": "synthetic",
            "dataset_version": "0",
            "split_name": "internal_test",
            "split_manifest": str(manifest_path),
            "test_batch_ids": [35, 36, 37, 38, 39, 40],
            "batch_size": 4,
        },
        "training": {
            "optimizer": "AdamW",
            "lr": 0.001,
            "weight_decay": 0.0001,
            "epochs": 1,
            "patience": 2,
            "grad_clip": 1.0,
            "scheduler": "ReduceLROnPlateau",
            "scheduler_factor": 0.5,
            "scheduler_patience": 1,
            "device": "cpu",
            "deterministic": True,
        },
        "loss": {
            "name": "smooth_l1",
            "beta": 1.0,
            "weights": {"HLC": 1.0, "Hb": 1.0, "CDT": 2.0},
        },
        "normalization": {
            "method": "standard",
            "fit_on": "train_only",
            "ddof": 0,
            "epsilon": 1.0e-8,
        },
        "checkpointing": {"root": str(tmp_path / "ckpt"), "save_last": True},
        "mlflow": {"experiment_name": "T_M3", "run_name": "unit_m3"},
        "execution": {"environment": "local"},
    }
    config_path.write_text(yaml.safe_dump(config_payload), encoding="utf-8")

    import scripts.train_series as train_series_module

    assert train_series_module.main(
        ["--config", str(config_path), "--split-manifest", str(manifest_path), "--dry-run"]
    ) == 0
    output = capsys.readouterr().out
    plan = json.loads(output)
    assert plan["dry_run"] is True
    assert plan["test_used"] is False
    assert plan["test_batches_used"] is False
    assert plan["historical_29_34_used"] is False
    assert plan["split_manifest_hash"] == manifest["hash"]
    assert plan["model"]["key"] == "gru"
    assert plan["model"]["input_layout"] == "NTC"
    assert plan["test_batches_used"] is False
    assert not (tmp_path / "ckpt").exists()
    assert not (tmp_path / "mlruns").exists()
    assert not (tmp_path / "reports").exists()

    # Sans --execute, même avec --data-dir, aucun entraînement.
    assert train_series_module.main(
        [
            "--config",
            str(config_path),
            "--split-manifest",
            str(manifest_path),
            "--data-dir",
            str(root),
            "--smoke-test",
        ]
    ) == 0
    capsys.readouterr()
    assert not (tmp_path / "ckpt").exists()
    assert not (tmp_path / "reports").exists()
    assert (root / "batch_35.pt").read_bytes() == b"DO-NOT-READ-TEST"


def test_train_series_script_execute_refuses_nonzero_without_data(tmp_path, capsys):
    _, manifest = _tiny_series_data(tmp_path)
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    import scripts.train_series as train_series_module

    exit_code = train_series_module.main(
        [
            "--config",
            str(Path("configs/models/m3_gru.yaml")),
            "--split-manifest",
            str(manifest_path),
            "--execute",
        ]
    )
    assert exit_code == 2
    assert "data-dir" in capsys.readouterr().err
