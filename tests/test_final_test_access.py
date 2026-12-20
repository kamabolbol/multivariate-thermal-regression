"""Tests du mécanisme P14 d'accès contrôlé au test 35–40 (fixtures synthétiques)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

from coenergy.data.loader import ToSaveSimul
from coenergy.data.schema import HB_LABELS, SOLICITATION_FIELD_NAMES, T
from coenergy.evaluation.final_test_guard import (
    AUTHORIZATION_SCHEMA_VERSION,
    AUTHORIZED_BATCHES,
    AUTHORIZED_PURPOSE,
    FinalTestAccessError,
    authorization_checksum,
    authorized_final_test_session,
    require_test_access,
    sha256_file,
    validate_authorization_record,
)

ROOT = Path(__file__).resolve().parents[1]
REAL_LOCK = ROOT / "configs/final_protocol.lock.json"
REAL_COHORT = ROOT / "docs/reports/phase_g_preregistration/model_cohort_manifest.json"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_batch(path: Path, batch_id: int, n_rows: int = 4) -> None:
    generator = torch.Generator().manual_seed(1000 + batch_id)
    temperature = 5.0 + torch.rand((n_rows, T), generator=generator)
    power = 100.0 * torch.rand((n_rows, T), generator=generator)
    hb = 10.0 + torch.rand((n_rows, 2), generator=generator)
    cdt = 5.0 + torch.rand((n_rows, 3), generator=generator)
    hlc = hb.sum(dim=1, keepdim=True)
    payload = ToSaveSimul(
        HLC=hlc,
        CDT=cdt,
        indoor_temperature=temperature,
        indoor_U=power,
        solicitation=torch.zeros((n_rows, len(SOLICITATION_FIELD_NAMES))),
        solicitation_field_names=list(SOLICITATION_FIELD_NAMES),
        Hb=hb,
        Hb_labels=list(HB_LABELS),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _build_synthetic_campaign_project(tmp_path: Path) -> dict[str, Any]:
    project = tmp_path / "project"
    project.mkdir()
    lock = json.loads(REAL_LOCK.read_text(encoding="utf-8"))
    (project / "configs").mkdir(parents=True)
    shutil.copy2(REAL_LOCK, project / "configs/final_protocol.lock.json")
    for relative in lock["locked_files"]:
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    cohort_destination = project / "docs/reports/phase_g_preregistration/model_cohort_manifest.json"
    cohort_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_COHORT, cohort_destination)
    cohort = json.loads(cohort_destination.read_text(encoding="utf-8"))

    dataset = tmp_path / "coenergy-final-test"
    raw = dataset / "raw"
    raw.mkdir(parents=True)
    batch_hashes: dict[str, str] = {}
    files: list[dict[str, Any]] = []
    sha_lines: list[str] = []
    total_bytes = 0
    for batch_id in AUTHORIZED_BATCHES:
        path = raw / f"batch_{batch_id}.pt"
        _make_batch(path, batch_id)
        size = path.stat().st_size
        sha = sha256_file(path)
        batch_hashes[str(batch_id)] = sha
        files.append({"batch": batch_id, "path": f"raw/batch_{batch_id}.pt", "bytes": size})
        sha_lines.append(f"{sha}  raw/batch_{batch_id}.pt")
        total_bytes += size

    manifests = dataset / "manifests"
    manifests.mkdir()
    sha_sums = manifests / "SHA256SUMS"
    sha_sums.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    split = {
        "dataset": "coenergy-final-test",
        "groups": {
            "test": {
                "batches": [35, 40],
                "n_files": 6,
                "bytes": total_bytes,
                "files": files,
            }
        },
    }
    split_path = manifests / "split.json"
    split_path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "title": "Synthetic final test",
        "id": "synthetic/coenergy-final-test",
        "isPrivate": True,
    }
    metadata_path = manifests / "dataset-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    manifest_files = {
        "manifests/SHA256SUMS": sha256_file(sha_sums),
        "manifests/split.json": sha256_file(split_path),
        "manifests/dataset-metadata.json": sha256_file(metadata_path),
    }
    manifest_bundle = authorization_checksum(manifest_files)
    models = []
    for item in cohort["models"]:
        normalizer = item.get("normalizer") or {}
        checkpoint = item.get("checkpoint") or {}
        models.append(
            {
                "id": item["id"],
                "model_name": item["model_name"],
                "run_id": item["run_id"],
                "config_sha256": item["config_sha256"],
                "normalizer_sha256": normalizer["artifact_sha256"],
                "checkpoint_sha256": checkpoint.get("reported_sha256"),
            }
        )
    record: dict[str, Any] = {
        "schema_version": AUTHORIZATION_SCHEMA_VERSION,
        "authorization_id": "synthetic_final_test_m0_m5_v001",
        "approved_at_utc": "2026-12-20T15:00:00+00:00",
        "approver": {
            "role": "project_owner",
            "approval_channel": "synthetic_test_fixture",
            "approval_text": "Autorisation synthétique de test uniquement.",
            "cryptographic_signature": None,
            "signature_claimed": False,
        },
        "scope": {
            "batches": list(AUTHORIZED_BATCHES),
            "models": ["M0", "M1", "M2", "M3", "M4", "M5"],
            "purpose": AUTHORIZED_PURPOSE,
            "single_pass": True,
            "no_training": True,
            "no_tuning": True,
            "no_selection": True,
            "forbidden_operations": [
                "training",
                "fine_tuning",
                "calibration",
                "hyperparameter_tuning",
                "model_selection",
                "test_data_modification",
            ],
        },
        "models": models,
        "protocol": {
            "protocol_version": "coenergy_final_v001",
            "lock_path": "configs/final_protocol.lock.json",
            "lock_sha256": sha256_file(project / "configs/final_protocol.lock.json"),
            "cohort_manifest_path": "docs/reports/phase_g_preregistration/model_cohort_manifest.json",
            "cohort_manifest_sha256": sha256_file(cohort_destination),
        },
        "test_dataset": {
            "dataset_id": "synthetic/coenergy-final-test",
            "batches": list(AUTHORIZED_BATCHES),
            "n_files": 6,
            "total_bytes": total_bytes,
            "manifest_files": manifest_files,
            "manifest_bundle_sha256": manifest_bundle,
            "batch_sha256": batch_hashes,
        },
        "state": "RECORDED_ACTIVE_SINGLE_PASS",
        "audit_trail": [
            {
                "event": "synthetic_authorization_recorded",
                "recorded_at_utc": "2026-12-20T15:00:00+00:00",
                "detail": "Fixture de test",
            }
        ],
    }
    record["checksum"] = authorization_checksum(record)
    record_path = project / "configs/authorizations/synthetic_m0_m5_v001.json"
    record_path.parent.mkdir(parents=True)
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "project": project,
        "dataset": dataset,
        "record_path": record_path,
        "record": record,
        "batch_hashes": batch_hashes,
    }


def test_authorization_record_and_single_pass_session_accept_valid_access(tmp_path: Path) -> None:
    fixture = _build_synthetic_campaign_project(tmp_path)
    validated = validate_authorization_record(
        fixture["record_path"], project_root=fixture["project"]
    )
    assert validated["authorization_id"] == "synthetic_final_test_m0_m5_v001"
    approved = require_test_access(
        project_root=fixture["project"],
        authorization_record_path=fixture["record_path"],
        target_batch_ids=list(AUTHORIZED_BATCHES),
        models=["M0", "M1", "M2", "M3", "M4", "M5"],
    )
    assert approved is not None
    log_dir = tmp_path / "logs"
    opened: list[int] = []
    with authorized_final_test_session(
        authorization_record_path=fixture["record_path"],
        dataset_root=fixture["dataset"],
        project_root=fixture["project"],
        log_dir=log_dir,
    ) as session:
        for batch_id, batch, meta in session.iter_batches():
            opened.append(batch_id)
            assert int(batch.HLC.shape[0]) == 4
            assert meta["sha256"] == fixture["batch_hashes"][str(batch_id)]
        assert session.loaded_batches == list(AUTHORIZED_BATCHES)
    assert opened == list(AUTHORIZED_BATCHES)
    assert (log_dir / "access_lease.json").is_file()
    journal = (log_dir / "access_journal.jsonl").read_text(encoding="utf-8")
    assert "session_start" in journal
    assert "batch_open_end" in journal
    assert "all_six_loaded" in journal

    with (
        pytest.raises(FinalTestAccessError, match="déjà consommé"),
        authorized_final_test_session(
            authorization_record_path=fixture["record_path"],
            dataset_root=fixture["dataset"],
            project_root=fixture["project"],
            log_dir=log_dir,
        ),
    ):
        pass


def test_access_refused_without_valid_authorization_record(tmp_path: Path) -> None:
    fixture = _build_synthetic_campaign_project(tmp_path)
    with pytest.raises(FinalTestAccessError, match="enregistrement"):
        require_test_access(target_batch_ids=[35])
    with pytest.raises(FinalTestAccessError, match="enregistrement"):
        require_test_access(
            project_root=fixture["project"],
            authorization={"human_approval": True},
            target_batch_ids=[35],
        )
    with pytest.raises(FinalTestAccessError, match="hors périmètre"):
        require_test_access(
            project_root=fixture["project"],
            authorization_record_path=fixture["record_path"],
            target_batch_ids=[34],
        )
    with pytest.raises(FinalTestAccessError, match="hors périmètre"):
        require_test_access(
            project_root=fixture["project"],
            authorization_record_path=fixture["record_path"],
            models=["M0", "M6"],
        )


def test_tampered_authorization_or_dataset_is_refused_before_lease(tmp_path: Path) -> None:
    fixture = _build_synthetic_campaign_project(tmp_path)
    record = json.loads(fixture["record_path"].read_text(encoding="utf-8"))
    record["scope"]["models"] = ["M0", "M1"]
    record["checksum"] = authorization_checksum(record)
    tampered = tmp_path / "tampered_record.json"
    tampered.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(FinalTestAccessError, match="Périmètre modèles"):
        validate_authorization_record(tampered, project_root=fixture["project"])

    # Altération du batch réel : refus avant consommation du lease.
    batch_35 = fixture["dataset"] / "raw/batch_35.pt"
    batch_35.write_bytes(batch_35.read_bytes() + b"tampered")
    log_dir = tmp_path / "logs_tampered"
    with (
        pytest.raises(FinalTestAccessError, match="Taille|SHA-256|Intégrité"),
        authorized_final_test_session(
            authorization_record_path=fixture["record_path"],
            dataset_root=fixture["dataset"],
            project_root=fixture["project"],
            log_dir=log_dir,
        ),
    ):
        pass
    assert not (log_dir / "access_lease.json").exists()


def test_production_authorization_record_is_valid_without_reading_batches() -> None:
    record_path = (
        ROOT / "configs/authorizations/final_test_campaign_m0_m5_v001.json"
    )
    if not record_path.is_file():
        pytest.skip("Enregistrement d'autorisation de production pas encore créé.")
    record = validate_authorization_record(record_path, project_root=ROOT)
    assert record["state"] == "RECORDED_ACTIVE_SINGLE_PASS"
    assert record["scope"]["models"] == ["M0", "M1", "M2", "M3", "M4", "M5"]
    assert record["approver"]["signature_claimed"] is False
    assert record["approver"]["cryptographic_signature"] is None
    assert _sha256_text(record["authorization_id"]) in {
        _sha256_text("coenergy_final_test_m0_m5_v001")
    }
