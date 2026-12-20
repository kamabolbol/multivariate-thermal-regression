"""Tests synthétiques P1/P2 : contrats d'artefacts, manifestes et publication."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from coenergy.training.artifact_contract import (
    ARTIFACT_CONTRACTS,
    ARTIFACT_MANIFEST_SCHEMA_VERSION,
    MANIFEST_FILENAME,
    PUBLICATION_REPORT_FILENAME,
    ArtifactContractError,
    canonical_git_dirty,
    compute_split_hash,
    create_artifact_manifest,
    get_artifact_contract,
    validate_manifest_payload,
    verify_artifact_manifest,
    write_artifact_manifest,
)
from coenergy.training.artifacts import ArtifactWriter
from coenergy.training.publication import (
    ResilientModelRun,
    finalize_run_publication,
    log_training_epochs,
)

COMMIT = "a" * 40
PARENT = "b" * 40
RUN_ID = "c" * 32
SPLIT_HASH = "1" * 64
NORM_HASH = "2" * 64


def _git_snapshot(**overrides) -> dict:
    snapshot = {
        "commit": COMMIT,
        "parent_commit": PARENT,
        "branch": "main",
        "provenance_source": "git",
        "parent_verification": "verified_by_git",
        "git_available": True,
        "git_history_included": True,
        "source_tree_clean": True,
        "dirty": False,
        "diff_chars": 0,
    }
    snapshot.update(overrides)
    return snapshot


def _snapshot_manifest(**overrides) -> dict:
    snapshot = {
        "commit": COMMIT,
        "parent_commit": PARENT,
        "branch": "main",
        "provenance_source": "snapshot_manifest",
        "parent_verification": "declared_in_manifest",
        "git_available": False,
        "git_history_included": False,
        "source_tree_clean": True,
        "dirty": None,
        "diff_chars": 0,
    }
    snapshot.update(overrides)
    return snapshot


def _populate_required(run_dir: Path, model_key: str) -> None:
    for name in get_artifact_contract(model_key).mandatory:
        if name == "lineage.json":
            continue
        (run_dir / name).write_text(f"contenu synthétique {name}\n", encoding="utf-8")


def _make_run(
    root: Path,
    *,
    model_key: str = "mean_baseline",
    snapshot: dict | None = None,
) -> tuple:
    root.mkdir(parents=True, exist_ok=True)
    _populate_required(root, model_key)
    effective_snapshot = snapshot or _git_snapshot()
    (root / "lineage.json").write_text(
        json.dumps(effective_snapshot), encoding="utf-8"
    )
    contract = get_artifact_contract(model_key)
    manifest = create_artifact_manifest(
        root,
        contract=contract,
        run_id=RUN_ID,
        git_commit=effective_snapshot["commit"],
        git_dirty=canonical_git_dirty(effective_snapshot),
        split_version="internal_v001",
        split_hash=SPLIT_HASH,
        normalization_hash=NORM_HASH,
        seed=42,
        training_completed=True,
    )
    write_artifact_manifest(root, manifest)
    return contract, manifest


class _FakeContext:
    def __enter__(self):
        return SimpleNamespace(
            info=SimpleNamespace(run_id=RUN_ID, experiment_id="experiment-1")
        )

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class _RecordingTracker:
    mlflow_succeeded = True
    available = True
    failures: ClassVar[list[dict[str, str]]] = []
    run_id = RUN_ID

    def __init__(self) -> None:
        self.calls: list[tuple[dict, int | None]] = []

    def log_metrics(self, metrics, *, step=None) -> None:
        self.calls.append((dict(metrics), step))


def test_contracts_cover_m0_to_m5_and_manifest_fields():
    assert set(ARTIFACT_CONTRACTS) == {
        "mean_baseline",
        "mlp",
        "cnn1d",
        "gru",
        "cnn_gru",
        "lstm",
    }
    for model_key, contract in ARTIFACT_CONTRACTS.items():
        assert contract.model_key == model_key
        assert contract.mandatory
        assert not set(contract.mandatory) & set(contract.optional)
        assert "git_diff.patch" in contract.optional
        if model_key in {"gru", "cnn_gru", "lstm"}:
            assert "split_manifest.json" in contract.mandatory
        assert contract.schema_version == "coenergy_artifact_contract_v1"


def test_split_hash_is_deterministic_and_sensitive():
    first = compute_split_hash(
        split_version="internal_v001",
        dataset_id="coenergy-development",
        dataset_version="v001",
        train_batch_ids=[1, 2],
        val_batch_ids=[3],
    )
    second = compute_split_hash(
        split_version="internal_v001",
        dataset_id="coenergy-development",
        dataset_version="v001",
        train_batch_ids=[1, 2],
        val_batch_ids=[3],
    )
    changed = compute_split_hash(
        split_version="internal_v001",
        dataset_id="coenergy-development",
        dataset_version="v001",
        train_batch_ids=[1],
        val_batch_ids=[2, 3],
    )
    assert re.fullmatch(r"[0-9a-f]{64}", first)
    assert first == second
    assert changed != first


def test_valid_manifest_verifies_with_optional_diff_omission(tmp_path):
    root = tmp_path / "run"
    contract, manifest = _make_run(root, snapshot=_git_snapshot())
    assert manifest["schema_version"] == ARTIFACT_MANIFEST_SCHEMA_VERSION
    assert manifest["verification_status"] == "VERIFIED"
    assert manifest["test_used"] is False
    assert manifest["training_completed"] is True
    assert manifest["git_dirty"] == "false"
    assert all(entry["verification"] == "VERIFIED" for entry in manifest["artifacts"])
    assert all(entry["size_bytes"] > 0 for entry in manifest["artifacts"])
    assert all(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) for entry in manifest["artifacts"])
    omissions = {item["path"]: item["reason"] for item in manifest["omissions"]}
    assert omissions["git_diff.patch"] == "optional_artifact_not_present"
    assert not (root / "git_diff.patch").exists()

    verification = verify_artifact_manifest(root, contract=contract)
    assert verification.verified is True
    assert verification.status == "VERIFIED"
    assert verification.issues == ()


def test_snapshot_manifest_omits_git_diff_with_explicit_reason(tmp_path):
    root = tmp_path / "snapshot_run"
    contract, manifest = _make_run(root, snapshot=_snapshot_manifest())
    assert manifest["git_dirty"] == "unknown"
    omissions = {item["path"]: item["reason"] for item in manifest["omissions"]}
    assert omissions["git_diff.patch"] == "snapshot_manifest_without_git_history"
    assert not (root / "git_diff.patch").exists()
    assert verify_artifact_manifest(root, contract=contract).verified is True


def test_snapshot_with_git_diff_is_rejected(tmp_path):
    root = tmp_path / "snapshot_bad"
    root.mkdir()
    _populate_required(root, "mean_baseline")
    (root / "lineage.json").write_text(json.dumps(_snapshot_manifest()), encoding="utf-8")
    (root / "git_diff.patch").write_text("faux diff\n", encoding="utf-8")
    with pytest.raises(ArtifactContractError, match="git_diff.patch"):
        create_artifact_manifest(
            root,
            contract=get_artifact_contract("mean_baseline"),
            run_id=RUN_ID,
            git_commit=COMMIT,
            git_dirty="unknown",
            split_version="internal_v001",
            split_hash=SPLIT_HASH,
            normalization_hash=NORM_HASH,
            seed=42,
            training_completed=True,
        )


def test_dirty_git_requires_git_diff_patch_when_diff_recorded(tmp_path):
    dirty = _git_snapshot(dirty=True, source_tree_clean=False, diff_chars=12)
    root = tmp_path / "dirty_missing_diff"
    root.mkdir()
    _populate_required(root, "mean_baseline")
    (root / "lineage.json").write_text(json.dumps(dirty), encoding="utf-8")
    with pytest.raises(ArtifactContractError, match="git_diff.patch"):
        create_artifact_manifest(
            root,
            contract=get_artifact_contract("mean_baseline"),
            run_id=RUN_ID,
            git_commit=COMMIT,
            git_dirty="true",
            split_version="internal_v001",
            split_hash=SPLIT_HASH,
            normalization_hash=NORM_HASH,
            seed=42,
            training_completed=True,
        )
    (root / "git_diff.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")
    manifest = create_artifact_manifest(
        root,
        contract=get_artifact_contract("mean_baseline"),
        run_id=RUN_ID,
        git_commit=COMMIT,
        git_dirty="true",
        split_version="internal_v001",
        split_hash=SPLIT_HASH,
        normalization_hash=NORM_HASH,
        seed=42,
        training_completed=True,
    )
    assert "git_diff.patch" in {entry["path"] for entry in manifest["artifacts"]}
    write_artifact_manifest(root, manifest)
    assert verify_artifact_manifest(root).verified is True


def test_missing_artifact_is_rejected_and_blocked(tmp_path):
    root = tmp_path / "missing"
    contract, manifest = _make_run(root)
    (root / "metrics.json").unlink()
    verification = verify_artifact_manifest(root, contract=contract)
    assert verification.status == "BLOCKED"
    assert not verification.verified
    assert any("metrics.json" in issue for issue in verification.issues)
    with pytest.raises(ArtifactContractError, match="metrics.json"):
        create_artifact_manifest(
            root,
            contract=contract,
            run_id=RUN_ID,
            git_commit=COMMIT,
            git_dirty="false",
            split_version="internal_v001",
            split_hash=SPLIT_HASH,
            normalization_hash=NORM_HASH,
            seed=42,
            training_completed=True,
        )
    assert manifest["verification_status"] == "VERIFIED"


def test_empty_artifact_is_rejected_and_blocked(tmp_path):
    root = tmp_path / "empty"
    contract, _ = _make_run(root)
    (root / "metrics.json").write_text("", encoding="utf-8")
    verification = verify_artifact_manifest(root, contract=contract)
    assert verification.status == "BLOCKED"
    assert any("vide" in issue for issue in verification.issues)
    with pytest.raises(ArtifactContractError, match="vide"):
        create_artifact_manifest(
            root,
            contract=contract,
            run_id=RUN_ID,
            git_commit=COMMIT,
            git_dirty="false",
            split_version="internal_v001",
            split_hash=SPLIT_HASH,
            normalization_hash=NORM_HASH,
            seed=42,
            training_completed=True,
        )


def test_bad_hash_and_manifest_structure_errors(tmp_path):
    root = tmp_path / "hash"
    contract, manifest = _make_run(root)
    (root / "metrics.json").write_text("contenu modifié\n", encoding="utf-8")
    verification = verify_artifact_manifest(root, contract=contract)
    assert verification.status == "BLOCKED"
    assert any("SHA-256" in issue for issue in verification.issues)

    bad = dict(manifest)
    bad["artifacts"] = [dict(entry) for entry in manifest["artifacts"]]
    bad["artifacts"][0]["sha256"] = "not-a-sha"
    with pytest.raises(ArtifactContractError, match="sha256"):
        validate_manifest_payload(bad, contract=contract)

    incomplete = dict(manifest)
    incomplete.pop("seed")
    with pytest.raises(ArtifactContractError, match="seed"):
        validate_manifest_payload(incomplete, contract=contract)

    duplicate = dict(manifest)
    duplicate["artifacts"] = [dict(manifest["artifacts"][0])] * 2
    with pytest.raises(ArtifactContractError, match="dupliqué"):
        validate_manifest_payload(duplicate, contract=contract)

    test_used = dict(manifest, test_used=True)
    with pytest.raises(ArtifactContractError, match="test_used"):
        validate_manifest_payload(test_used, contract=contract)

    unknown = dict(manifest)
    unknown["artifacts"] = [dict(manifest["artifacts"][0])]
    unknown["artifacts"][0]["path"] = "inconnu.bin"
    with pytest.raises(ArtifactContractError, match="inconnu"):
        validate_manifest_payload(unknown, contract=contract)


def test_invalid_paths_are_rejected(tmp_path):
    root = tmp_path / "paths"
    contract, manifest = _make_run(root)
    for bad_path in ("../metrics.json", "/etc/passwd", "sub/metrics.json", "a\\b", ""):
        payload = dict(manifest)
        payload["artifacts"] = [dict(manifest["artifacts"][0], path=bad_path)]
        with pytest.raises(ArtifactContractError):
            validate_manifest_payload(payload, contract=contract)
    with pytest.raises(ArtifactContractError):
        ArtifactWriter(root / "unused", mandatory=["../escape"])


def test_incomplete_provenance_is_blocked(tmp_path):
    root = tmp_path / "provenance"
    contract, _ = _make_run(root)
    lineage = json.loads((root / "lineage.json").read_text(encoding="utf-8"))
    lineage.pop("commit")
    (root / "lineage.json").write_text(json.dumps(lineage), encoding="utf-8")
    verification = verify_artifact_manifest(root, contract=contract)
    assert verification.status == "BLOCKED"
    assert any("commit" in issue for issue in verification.issues)
    with pytest.raises(ArtifactContractError, match="commit"):
        create_artifact_manifest(
            root,
            contract=contract,
            run_id=RUN_ID,
            git_commit=COMMIT,
            git_dirty="false",
            split_version="internal_v001",
            split_hash=SPLIT_HASH,
            normalization_hash=NORM_HASH,
            seed=42,
            training_completed=True,
        )


def test_writer_omission_produces_no_fake_empty_diff(tmp_path, monkeypatch):
    from coenergy import lineage as lineage_module

    root = tmp_path / "writer_run"
    writer = ArtifactWriter(root, mandatory=[], contract="mean_baseline")
    monkeypatch.setattr(lineage_module, "write_git_diff", lambda destination: None)
    result = writer.write_git_diff(
        {"provenance_source": "snapshot_manifest", "git_available": False}
    )
    assert result is None
    assert not (root / "git_diff.patch").exists()
    assert writer.omissions == [
        {"path": "git_diff.patch", "reason": "snapshot_manifest_without_git_history"}
    ]


def test_resilient_run_fallback_redacts_failure_and_finalizes_partially(tmp_path):
    root = tmp_path / "partial"
    contract, manifest = _make_run(root)
    tracker = ResilientModelRun(
        "mean_baseline",
        run_name="fallback",
        start_fn=lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("token=super-secret-value échec de démarrage")
        ),
    )
    with tracker as run:
        assert re.fullmatch(r"[0-9a-f]{32}", run.run_id)
        tracker.log_params({"unused": 1})
        tracker.set_tag("artifact_status", "complete")
    assert tracker.available is False
    assert tracker.mlflow_succeeded is False
    assert len(tracker.failures) == 1
    assert tracker.failures[0]["stage"] == "start_model_run"
    assert "super-secret-value" not in tracker.failures[0]["message"]
    assert "[REDACTED]" in tracker.failures[0]["message"]

    report = finalize_run_publication(
        root,
        contract=contract,
        manifest=manifest,
        tracker=tracker,
        training_completed=True,
        artifacts_written=True,
    )
    assert report["verification_status"] == "PARTIALLY_VERIFIED"
    assert report["mlflow_status"] == "FAILED"
    assert report["publication_status"] == "PUBLICATION_COMPLETED"
    assert report["statuses"] == {
        "TRAINING_COMPLETED": "COMPLETED",
        "ARTIFACTS_WRITTEN": "COMPLETED",
        "ARTIFACTS_VERIFIED": "COMPLETED",
        "MLFLOW_LOGGED": "FAILED",
        "PUBLICATION_COMPLETED": "COMPLETED",
    }
    assert report["mlflow"]["failure_count"] == 1
    assert report["expected_artifacts"] == list(contract.expected)
    assert "git_diff.patch" not in report["present_artifacts"]
    assert (root / PUBLICATION_REPORT_FILENAME).is_file()
    stored = json.loads((root / PUBLICATION_REPORT_FILENAME).read_text(encoding="utf-8"))
    assert stored["verification_status"] == "PARTIALLY_VERIFIED"
    assert any(
        entry["path"] == "metrics.json"
        and entry["size_bytes"] > 0
        and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        and entry["verification"] == "VERIFIED"
        for entry in report["artifacts"]
    )


def test_tracking_failure_mid_run_is_sealed_and_reported(tmp_path, monkeypatch):
    import mlflow

    root = tmp_path / "midrun"
    contract, manifest = _make_run(root)

    def fail_log_params(params):
        raise RuntimeError("password=hidden-password panne de log")

    monkeypatch.setattr(mlflow, "log_params", fail_log_params)
    tracker = ResilientModelRun(
        "mean_baseline",
        run_name="midrun",
        start_fn=lambda *args, **kwargs: _FakeContext(),
    )
    with tracker as run:
        assert run.run_id == RUN_ID
        tracker.log_params({"a": 1})
        assert tracker.failed is True
        tracker.set_tag("after_failure", "ignored")
        tracker.log_metrics({"val_mae": 1.0})
    assert tracker.mlflow_succeeded is False
    assert len(tracker.failures) == 1
    assert tracker.failures[0]["stage"] == "log_params"
    assert "hidden-password" not in tracker.failures[0]["message"]
    report = finalize_run_publication(
        root, contract=contract, manifest=manifest, tracker=tracker
    )
    assert report["verification_status"] == "PARTIALLY_VERIFIED"
    assert report["mlflow"]["failure_count"] == 1


def test_full_publication_is_verified_with_all_statuses(tmp_path):
    root = tmp_path / "complete"
    contract, manifest = _make_run(root)
    tracker = ResilientModelRun(
        "mean_baseline",
        run_name="complete",
        start_fn=lambda *args, **kwargs: _FakeContext(),
    )
    with tracker as run:
        assert run.run_id == RUN_ID
    assert tracker.mlflow_succeeded is True
    report = finalize_run_publication(
        root,
        contract=contract,
        manifest=manifest,
        tracker=tracker,
        training_completed=True,
        artifacts_written=True,
    )
    assert report["verification_status"] == "VERIFIED"
    assert report["mlflow_status"] == "COMPLETED"
    assert report["publication_status"] == "PUBLICATION_COMPLETED"
    assert all(value == "COMPLETED" for value in report["statuses"].values())
    assert report["verification_issues"] == []
    assert report["manifest"]["present"] is True
    assert re.fullmatch(r"[0-9a-f]{64}", report["manifest"]["sha256"])


def test_incomplete_artifact_set_blocks_publication(tmp_path):
    root = tmp_path / "blocked"
    contract, manifest = _make_run(root)
    (root / "normalization.json").unlink()
    tracker = ResilientModelRun(
        "mean_baseline",
        run_name="blocked",
        start_fn=lambda *args, **kwargs: _FakeContext(),
    )
    with tracker:
        pass
    report = finalize_run_publication(
        root, contract=contract, manifest=manifest, tracker=tracker
    )
    assert report["verification_status"] == "BLOCKED"
    assert report["statuses"]["ARTIFACTS_VERIFIED"] == "BLOCKED"
    assert report["publication_status"] == "BLOCKED"
    assert any("normalization.json" in issue for issue in report["verification_issues"])


def test_log_training_epochs_filters_non_finite_and_maps_diagnostics():
    tracker = _RecordingTracker()
    history = [
        {
            "epoch": 1,
            "train_loss": 1.0,
            "val_loss": 2.0,
            "grad_norm": 0.5,
            "lr": 0.001,
            "epoch_seconds": 3.0,
            "best_epoch": 1,
            "best_val_loss": 2.0,
            "patience_counter": 0,
            "mae_HLC": 0.5,
            "rmse_HLC": 0.7,
            "mae_tau_b": float("nan"),
        },
        {
            "epoch": 2,
            "train_loss": float("inf"),
            "val_loss": 1.5,
            "grad_norm": 0.4,
            "lr": 0.0005,
            "epoch_seconds": 2.0,
            "best_epoch": 2,
            "best_val_loss": 1.5,
            "patience_counter": 0,
            "mae_HLC": 0.4,
        },
    ]
    log_training_epochs(tracker, history, include_diagnostics=True)
    assert len(tracker.calls) == 2
    first_payload, first_step = tracker.calls[0]
    assert first_step == 1
    assert first_payload["train_loss"] == 1.0
    assert first_payload["epoch_best_epoch"] == 1.0
    assert first_payload["epoch_val_mae_HLC"] == 0.5
    assert first_payload["epoch_val_rmse_HLC"] == 0.7
    assert "epoch_val_mae_tau_b" not in first_payload
    second_payload, second_step = tracker.calls[1]
    assert second_step == 2
    assert "train_loss" not in second_payload
    assert second_payload["val_loss"] == 1.5


def test_manifest_file_is_written_atomically_and_verified(tmp_path):
    root = tmp_path / "atomic"
    contract, manifest = _make_run(root)
    manifest_path = root / MANIFEST_FILENAME
    assert manifest_path.is_file()
    assert not (root / f".{MANIFEST_FILENAME}.tmp").exists()
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert stored == manifest
    verification = verify_artifact_manifest(root, contract=contract)
    assert verification.verified is True
    assert verification.manifest_sha256 is not None


def test_mlflow_file_backend_requires_process_local_opt_in_and_sqlite_is_portable(monkeypatch):
    import os

    from coenergy import tracking as tracking_module

    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    file_backend = tracking_module.validate_mlflow_backend("file:///tmp/coenergy_fake_mlruns")
    assert file_backend == {
        "tracking_uri": "file:///tmp/coenergy_fake_mlruns",
        "backend": "file",
        "allow_file_store": True,
    }
    assert os.environ["MLFLOW_ALLOW_FILE_STORE"] == "true"

    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    sqlite_backend = tracking_module.validate_mlflow_backend("sqlite:///tmp/fake.db")
    assert sqlite_backend == {
        "tracking_uri": "sqlite:///tmp/fake.db",
        "backend": "sqlite",
        "allow_file_store": False,
    }
    assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ

    with pytest.raises(RuntimeError, match="vide"):
        tracking_module.validate_mlflow_backend("   ")
