"""Tests P14 — garde préparatoire : refus par défaut, aucun accès test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coenergy.data.schema import TEST_BATCHES
from coenergy.evaluation.final_test_guard import (
    P14_ACCESS_IMPLEMENTED,
    P14_STATUS,
    FinalTestAccessError,
    require_test_access,
    verify_p13_prerequisites,
)

ROOT = Path(__file__).resolve().parents[1]


def test_p14_preparation_reports_blocked_and_verifies_p13_lock(tmp_path):
    assert P14_ACCESS_IMPLEMENTED is True
    assert P14_STATUS.startswith("authorized_access")
    report = verify_p13_prerequisites(ROOT / "configs" / "final_protocol.lock.json")
    assert report["p13_lock_ok"] is True
    assert report["test_access_authorized"] is False
    assert report["access_implemented"] is True
    assert report["test_batches_forbidden"] == list(TEST_BATCHES)
    assert report["authorization_required"] is True
    assert "P14" in report["note"] or "verrouillé" in report["note"].lower()


def test_require_test_access_always_refused_before_any_disk_access(tmp_path):
    fake_lock = tmp_path / "fake_lock.json"
    # Aucune lecture du chemin n'est même nécessaire : refus immédiat.
    with pytest.raises(FinalTestAccessError, match="35–40"):
        require_test_access(target_batch_ids=[35, 36, 37, 38, 39, 40])
    with pytest.raises(FinalTestAccessError, match="absent|absente"):
        require_test_access(authorization={"human_approval": False})
    with pytest.raises(FinalTestAccessError, match="aucun mécanisme"):
        require_test_access(authorization={"human_approval": True})
    with pytest.raises(FinalTestAccessError, match="Prérequis P13 invalides"):
        require_test_access(lock_path=fake_lock)
    assert not fake_lock.exists()


def test_test_authorization_doc_is_blocked_and_lists_prerequisites():
    doc = (ROOT / "docs" / "protocols" / "final_test_authorization_v001.md").read_text(
        encoding="utf-8"
    )
    assert "BLOCKED" in doc
    assert "Aucune commande d'accès" in doc or "aucune commande d'accès" in doc.lower()
    assert "autorisation humaine" in doc.lower()
    assert "test_access_authorized" in doc
    assert "35–40" in doc
    lock = json.loads((ROOT / "configs" / "final_protocol.lock.json").read_text())
    assert lock["test_access_authorized"] is False
