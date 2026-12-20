"""Tests du gel, de la vérification et du smoke test de release M4."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from coenergy.data.schema import INPUT_LABELS, TARGET_LABELS, T
from coenergy.data.series_normalization import normalization_hash
from coenergy.evaluation import release_m4
from coenergy.evaluation.final_test_guard import (
    P14_ACCESS_IMPLEMENTED,
    FinalTestAccessError,
    require_test_access,
)
from coenergy.evaluation.release_m4 import (
    M4_CHECKPOINT_SHA256,
    M4_LOCK_SHA256,
    M4_PREDICTIONS_SHA256,
    M4_RELEASE_ID,
    ReleaseM4Error,
    candidate_definition_conflicts,
    load_m4_inference_bundle,
    predefined_evaluation_plan,
    predict_series_physical,
    recompute_metrics_from_predictions,
    run_dir,
    run_m4_smoke_test,
    sha256_file,
    verify_m4_artifacts,
)
from coenergy.models.factory import build_model
from coenergy.training.checkpoint import save_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_M4_RUN_DIR = run_dir(PROJECT_ROOT)
REAL_M4_REQUIRED_FILES = (
    "best_model.pt",
    "validation_predictions.csv",
    "normalization.json",
    "config.yaml",
    "evaluation_summary.json",
    "metrics.json",
    "artifact_manifest.json",
    "split_manifest.json",
)
REAL_M4_ARTIFACTS_AVAILABLE = REAL_M4_RUN_DIR.is_dir() and all(
    (REAL_M4_RUN_DIR / name).is_file() for name in REAL_M4_REQUIRED_FILES
)
requires_real_m4_artifacts = pytest.mark.skipif(
    not REAL_M4_ARTIFACTS_AVAILABLE,
    reason="artefacts M4 historiques absents (reports/kaggle/raw exclu de Git)",
)


def _synthetic_predictions_frame() -> pd.DataFrame:
    """Construit un CSV de prédictions synthétique complet (140 000 lignes, 28 batches)."""

    n_rows = 140_000
    rows_per_batch = 5_000
    indexes = np.arange(n_rows, dtype=np.int64)
    batch_ids = indexes // rows_per_batch + 1
    rows = indexes % rows_per_batch
    pattern = indexes.astype(np.float64)

    true_values = {
        "HLC_mit": 50.0 + (pattern % 17.0) * 0.5,
        "HLC_ext": 30.0 + (pattern % 13.0) * 0.25,
        "tau_b": 100.0 + (pattern % 19.0) * 0.5,
        "tau_n": 40.0 + (pattern % 11.0) * 0.25,
        "tau_inf": 90.0 + (pattern % 23.0) * 0.5,
    }
    true_values["HLC"] = true_values["HLC_mit"] + true_values["HLC_ext"]
    pred_values = {
        "HLC_mit": true_values["HLC_mit"] + 1.0,
        "HLC_ext": true_values["HLC_ext"] - 0.5,
        "tau_b": true_values["tau_b"] + 1.5,
        "tau_n": true_values["tau_n"] - 0.25,
        "tau_inf": true_values["tau_inf"] + 1.0,
    }
    pred_values["HLC"] = pred_values["HLC_mit"] + pred_values["HLC_ext"]

    data: dict[str, np.ndarray] = {
        "batch_id": batch_ids,
        "row": rows,
    }
    for target in TARGET_LABELS:
        data[f"true_{target}"] = true_values[target]
        data[f"pred_{target}"] = pred_values[target]
    return pd.DataFrame(data)


def _build_synthetic_m4_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Crée un projet M4 synthétique complet, explicitement non historique.

    Les hashes attendus du module sont patchés vers ceux de cette fixture
    synthétique. Aucun artefact Kaggle brut n'est lu ou remplacé.
    """

    root = tmp_path / "synthetic_m4_project"
    run_relative = Path("reports/kaggle/raw/synthetic/381c3194a2ab4888a0fabe1de1938e45")
    directory = root / run_relative
    directory.mkdir(parents=True)

    # Le verrou P13 est un fichier suivi du dépôt, pas un artefact Kaggle brut.
    (root / "configs").mkdir(parents=True)
    shutil.copy2(
        PROJECT_ROOT / "configs/final_protocol.lock.json",
        root / "configs/final_protocol.lock.json",
    )

    normalization = {
        "version": "series_standard_v001",
        "metadata": {
            "method": "standard",
            "fit_on": "train_only",
            "ddof": 0,
            "epsilon": 1e-8,
            "batch_ids": list(range(1, 29)),
            "n_rows_fit": 1_260_000,
            "n_series_values": 302_400_000,
            "input_channels": list(INPUT_LABELS),
            "sequence_length": T,
            "max_rows_per_batch": None,
            "dataset_fingerprint": release_m4.M4_DATASET_FINGERPRINT,
            "source_layout": "train_validation",
            "created_at": "2026-01-01T00:00:00+00:00",
            "row_selection_sha256": "0" * 64,
            "row_key_definition": "(batch_id, row)",
            # Valeur protocolaire vérifiée en dur par verify_m4_artifacts.
            "split_manifest_hash": "36c8e01dcfca90c4b116b4ba8a4c9e75e4939d9d0ebea635ad22f0568057e87e",
        },
        "inputs": {
            "T_int": {"mean": 5.0, "std": 1.0},
            "U": {"mean": 5000.0, "std": 1000.0},
        },
        "targets": {
            "HLC": {"mean": 10.0, "std": 2.0},
            "HLC_mit": {"mean": 4.0, "std": 1.0},
            "HLC_ext": {"mean": 6.0, "std": 1.0},
            "tau_b": {"mean": 20.0, "std": 4.0},
            "tau_n": {"mean": 8.0, "std": 2.0},
            "tau_inf": {"mean": 12.0, "std": 3.0},
        },
    }
    normalization["hash"] = normalization_hash(normalization)
    norm_hash = str(normalization["hash"])
    (directory / "normalization.json").write_text(
        json.dumps(normalization, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    config = {
        "model": {
            "id": release_m4.M4_MODEL_ID,
            "key": release_m4.M4_MODEL_KEY,
            "architecture": {
                "input_layout": "NCT",
                "input_channels": 2,
                "sequence_length": T,
                "encoder": {
                    "input_channels": 2,
                    "sequence_length": T,
                    "conv_channels": [32],
                    "kernels": [5],
                    "paddings": [2],
                    "pool_sizes": [1],
                    "activation": "relu",
                    "dropout": 0.0,
                    "output_channels": 32,
                    "output_length": T,
                    "global_pooling_before_gru": False,
                },
                "temporal_transposition": "(B,F,T)->(B,T,F)",
                "hidden_size": 64,
                "num_layers": 1,
                "dropout": 0.0,
                "dropout_placement": "after_gru_before_heads",
                "gru_dropout": 0.0,
                "hb_dim": 2,
                "cdt_dim": 3,
                "activations": {"hb": "softplus", "cdt": "softplus"},
                "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
            },
        },
        "data": {
            "split_manifest_hash": release_m4.M4_SPLIT_MANIFEST_HASH,
            "test_batches_used": False,
        },
        "training": {"seed": release_m4.M4_SEED},
        "test_batches_used": False,
        "normalization": {"fit_on": "train_only", "hash": norm_hash},
    }
    (directory / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    split_manifest = {
        "split_version": "internal_v001",
        "hash": release_m4.M4_SPLIT_MANIFEST_HASH,
        "source_batches": list(range(1, 29)),
        "n_train_rows": 1_260_000,
        "n_val_rows": 140_000,
        "test_batches_accessed": False,
    }
    split_path = directory / "split_manifest.json"
    split_path.write_text(json.dumps(split_manifest), encoding="utf-8")
    split_file_sha = sha256_file(split_path)

    frame = _synthetic_predictions_frame()
    predictions_path = directory / "validation_predictions.csv"
    frame.to_csv(predictions_path, index=False)
    predictions_sha = sha256_file(predictions_path)

    recomputation = recompute_metrics_from_predictions(predictions_path)
    per_target = {
        target: {
            metric: recomputation["metrics"][f"{metric}_{target}"]
            for metric in ("mae", "rmse", "r2", "cv_rmse", "nmbe", "bias", "residual_std")
        }
        for target in TARGET_LABELS
    }
    evaluation_summary = {
        "model_id": release_m4.M4_MODEL_ID,
        "model_key": release_m4.M4_MODEL_KEY,
        "split_version": "internal_v001",
        "split_manifest_hash": release_m4.M4_SPLIT_MANIFEST_HASH,
        "normalization_hash": norm_hash,
        "normalization_fit_on": "train_only",
        "test_used": False,
        "historical_29_34_used_for_selection": False,
        "n_rows": 140_000,
        "n_metrics": 66,
        "evaluation_ok": True,
        "checkpoint_sha256": None,
        "per_target": per_target,
    }
    (directory / "evaluation_summary.json").write_text(
        json.dumps(evaluation_summary), encoding="utf-8"
    )
    metrics_payload = {
        "mae_HLC": 20.868941047286988,
        "r2_HLC": 0.6318887754648865,
        **{f"pct_positive_{target}": 100.0 for target in TARGET_LABELS},
        "hlc_residual_max_abs": 0.0,
    }
    (directory / "metrics.json").write_text(
        json.dumps(metrics_payload), encoding="utf-8"
    )

    target_stats = normalization["targets"]
    torch.manual_seed(1234)
    model = build_model(
        release_m4.M4_MODEL_KEY,
        device="cpu",
        validate=True,
        input_channels=2,
        sequence_length=T,
        conv_channels=[32],
        kernels=[5],
        paddings=[2],
        pool_sizes=[1],
        activation="relu",
        dropout=0.0,
        hidden_size=64,
        num_layers=1,
        hb_dim=2,
        cdt_dim=3,
        hb_means=(float(target_stats["HLC_mit"]["mean"]), float(target_stats["HLC_ext"]["mean"])),
        cdt_means=(
            float(target_stats["tau_b"]["mean"]),
            float(target_stats["tau_n"]["mean"]),
            float(target_stats["tau_inf"]["mean"]),
        ),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    checkpoint_path = directory / "best_model.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=1,
        config=config,
        normalization=normalization,
        feature_normalization={},
        seed=release_m4.M4_SEED,
        git_commit="synthetic-test-fixture",
        best_val_loss=0.0,
    )
    checkpoint_sha = sha256_file(checkpoint_path)
    evaluation_summary["checkpoint_sha256"] = checkpoint_sha
    (directory / "evaluation_summary.json").write_text(
        json.dumps(evaluation_summary), encoding="utf-8"
    )

    artifact_manifest = {
        "run_id": release_m4.M4_RUN_ID,
        "contract_model_id": release_m4.M4_MODEL_ID,
        "model_key": release_m4.M4_MODEL_KEY,
        "seed": release_m4.M4_SEED,
        "training_completed": True,
        "test_used": False,
        "verification_status": "VERIFIED",
        "split_hash": release_m4.M4_SPLIT_MANIFEST_HASH,
        "normalization_hash": norm_hash,
        "artifacts": [
            {"path": "best_model.pt", "sha256": checkpoint_sha},
            {"path": "validation_predictions.csv", "sha256": predictions_sha},
        ],
    }
    (directory / "artifact_manifest.json").write_text(
        json.dumps(artifact_manifest), encoding="utf-8"
    )

    monkeypatch.setattr(release_m4, "M4_RUN_RELATIVE_DIR", run_relative)
    monkeypatch.setattr(release_m4, "M4_CHECKPOINT_SHA256", checkpoint_sha)
    monkeypatch.setattr(release_m4, "M4_PREDICTIONS_SHA256", predictions_sha)
    monkeypatch.setattr(release_m4, "M4_SPLIT_FILE_SHA256", split_file_sha)
    monkeypatch.setattr(release_m4, "M4_NORMALIZATION_HASH", norm_hash)
    return root


@requires_real_m4_artifacts
def test_verify_m4_artifacts_recomputes_internal_metrics() -> None:
    report = verify_m4_artifacts(PROJECT_ROOT, recompute_metrics=True)
    assert report["overall_status"] == "PASS"
    assert report["failures"] == []
    assert report["hashes"]["checkpoint_sha256"] == M4_CHECKPOINT_SHA256
    assert report["hashes"]["predictions_sha256"] == M4_PREDICTIONS_SHA256
    assert report["hashes"]["lock_sha256"] == M4_LOCK_SHA256
    assert report["recomputation"]["max_abs_metric_delta"] < 1e-6
    physical = report["recomputation"]["physical_checks"]
    assert physical["rows"] == 140_000
    assert physical["batches"] == list(range(1, 29))
    assert physical["duplicates"] == 0
    assert physical["non_finite"] == 0
    assert physical["positivity_ok"] is True
    assert physical["hlc_identity_ok"] is True


def test_verify_m4_artifacts_recomputes_internal_metrics_synthetic_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_synthetic_m4_project(tmp_path, monkeypatch)
    report = verify_m4_artifacts(root, recompute_metrics=True)
    assert report["overall_status"] == "PASS"
    assert report["failures"] == []
    assert report["hashes"]["checkpoint_sha256"] == release_m4.M4_CHECKPOINT_SHA256
    assert report["hashes"]["predictions_sha256"] == release_m4.M4_PREDICTIONS_SHA256
    assert report["hashes"]["lock_sha256"] == release_m4.M4_LOCK_SHA256
    assert report["recomputation"]["max_abs_metric_delta"] < 1e-6
    physical = report["recomputation"]["physical_checks"]
    assert physical["rows"] == 140_000
    assert physical["batches"] == list(range(1, 29))
    assert physical["duplicates"] == 0
    assert physical["non_finite"] == 0
    assert physical["positivity_ok"] is True
    assert physical["hlc_identity_ok"] is True


def test_candidate_definition_conflicts_are_explicit_and_blocking() -> None:
    conflicts = candidate_definition_conflicts()
    codes = {conflict["code"] for conflict in conflicts}
    assert codes == {"CANDIDATE_INPUT_MISMATCH", "CANDIDATE_OUTPUT_ORDER_MISMATCH"}
    assert all(conflict["blocking"] is True for conflict in conflicts)


@requires_real_m4_artifacts
def test_smoke_test_is_deterministic_and_never_accesses_test_batches() -> None:
    report = run_m4_smoke_test(PROJECT_ROOT, sample_size=3, seed=42)
    assert report["status"] == "PASS"
    assert report["failures"] == []
    assert report["checks"]["deterministic_inference"] is True
    assert report["checks"]["p14_guard_blocks_test"] is True
    assert report["checks"]["require_test_access_refuses_batch_35"] is True
    assert report["checks"]["hlc_identity"] is True
    assert report["p14"]["test_access_authorized"] is False


def test_smoke_test_synthetic_fixture_is_deterministic_and_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_synthetic_m4_project(tmp_path, monkeypatch)
    report = run_m4_smoke_test(root, sample_size=3, seed=42)
    assert report["status"] == "PASS"
    assert report["failures"] == []
    assert report["checks"]["deterministic_inference"] is True
    assert report["checks"]["p14_guard_blocks_test"] is True
    assert report["checks"]["require_test_access_refuses_batch_35"] is True
    assert report["checks"]["hlc_identity"] is True
    assert report["p14"]["test_access_authorized"] is False


@requires_real_m4_artifacts
def test_inference_bundle_rejects_malformed_series() -> None:
    bundle = load_m4_inference_bundle(PROJECT_ROOT, device="cpu")
    with pytest.raises(ReleaseM4Error):
        predict_series_physical(bundle, [[0.0] * T])
    with pytest.raises(ReleaseM4Error):
        predict_series_physical(bundle, [[[float("nan")] * T]] * 2)


def test_inference_bundle_rejects_malformed_series_synthetic_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_synthetic_m4_project(tmp_path, monkeypatch)
    bundle = load_m4_inference_bundle(root, device="cpu")
    with pytest.raises(ReleaseM4Error):
        predict_series_physical(bundle, [[0.0] * T])
    with pytest.raises(ReleaseM4Error):
        predict_series_physical(bundle, np.full((1, 2, T), np.nan))


def test_release_m4_reports_missing_artifacts_explicitly(tmp_path: Path) -> None:
    report = verify_m4_artifacts(tmp_path, recompute_metrics=True)
    assert report["overall_status"] == "FAIL"
    assert report["failures"]
    assert "run_dir_exists" in report["failures"]
    with pytest.raises(ReleaseM4Error, match="Artefacts M4 incomplets"):
        load_m4_inference_bundle(tmp_path, device="cpu")


def test_guard_refuses_every_test_access_even_with_authorization_payload(
    tmp_path: Path,
) -> None:
    assert P14_ACCESS_IMPLEMENTED is False
    lock_path = PROJECT_ROOT / "configs" / "final_protocol.lock.json"
    with pytest.raises(FinalTestAccessError):
        require_test_access(lock_path=lock_path, target_batch_ids=[35])
    with pytest.raises(FinalTestAccessError):
        require_test_access(
            lock_path=lock_path,
            authorization={"human_approval": True},
            target_batch_ids=[40],
        )


def test_predefined_plan_is_frozen_and_separates_final_test() -> None:
    plan = predefined_evaluation_plan()
    assert plan["release_id"] == M4_RELEASE_ID
    assert plan["test_batches"] == [35, 36, 37, 38, 39, 40]
    assert plan["mission2"]["causal_claim"] is False
    assert "merging_internal_and_final_rows_for_single_metric" in plan["forbidden"]
    assert plan["outputs_expected"]["report"] == "docs/reports/release/final_test_report_m4.md"


def test_recompute_metrics_rejects_non_internal_batches(tmp_path: Path) -> None:
    header = ["batch_id", "row"] + [
        f"{kind}_{target}" for target in TARGET_LABELS for kind in ("true", "pred")
    ]
    bad = tmp_path / "bad_predictions.csv"
    bad.write_text(
        ",".join(header) + "\n" + ",".join(["35", "0"] + ["1"] * 12) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ReleaseM4Error, match="batches 1–28"):
        recompute_metrics_from_predictions(bad)


def test_manifest_hash_helper_is_stable(tmp_path: Path) -> None:
    empty = tmp_path / "synthetic_empty.bin"
    empty.write_bytes(b"")
    assert sha256_file(empty) == hashlib.sha256(b"").hexdigest()
    payload = tmp_path / "synthetic_payload.bin"
    payload.write_bytes(b"abc")
    assert sha256_file(payload) == hashlib.sha256(b"abc").hexdigest()
    assert sha256_file(payload) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
