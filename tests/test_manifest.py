"""Tests du manifeste de données."""

from __future__ import annotations

import hashlib
import json

import pytest

from coenergy.data.manifest import (
    aggregate_sha256,
    build_dataset_manifest,
    describe_batch,
    load_manifest,
    sha256_file,
    verify_manifest,
    write_manifest,
)


def test_sha256_fichier_connu(tmp_path):
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_sha256_deterministe(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"x" * 10_000)
    assert sha256_file(path) == sha256_file(path, chunk_size=7)


def test_batch_test_verrouille_non_inspecte():
    """Le manifeste ne doit pas inventer les dimensions d'un batch de test."""

    entry = describe_batch(35, dataset_version="v001")
    assert entry["inspected"] is False
    assert entry["validation_status"] == "not_run_test_locked"
    assert entry["tensor_shapes"] is None
    assert entry["n_simulations"] is None
    assert len(entry["sha256"]) == 64
    assert entry["size_bytes"] > 0


def test_batch_train_inspecte_et_valide():
    entry = describe_batch(1, dataset_version="v001")
    assert entry["inspected"] is True
    assert entry["validation_status"] == "validated"
    assert entry["n_simulations"] == 50_000
    assert entry["n_timesteps"] == 240
    assert entry["tensor_shapes"]["Hb"] == [50_000, 2]
    assert entry["tensor_shapes"]["CDT"] == [50_000, 3]
    assert entry["hb_labels"] == ["HLC_mit", "HLC_ext"]
    assert entry["validation"]["constraint_max_abs_error"] < 1e-3


def test_manifeste_aller_retour(tmp_path):
    manifest = build_dataset_manifest([1, 35], dataset_version="v001")
    assert manifest["n_batches_listed"] == 2
    assert manifest["n_batches_inspected"] == 1
    assert manifest["n_simulations_inspected"] == 50_000
    assert len(manifest["aggregate_sha256"]) == 64

    destination = write_manifest(manifest, tmp_path / "manifest.json")
    reloaded = load_manifest(destination)
    assert reloaded["aggregate_sha256"] == manifest["aggregate_sha256"]
    assert json.loads(destination.read_text(encoding="utf-8"))["dataset_version"] == "v001"


def test_aggregate_hash_independant_de_ordre():
    entries = [
        {"batch_id": 2, "sha256": "b" * 64},
        {"batch_id": 1, "sha256": "a" * 64},
    ]
    assert aggregate_sha256(entries) == aggregate_sha256(list(reversed(entries)))


def test_verification_detecte_taille_divergente(tmp_path):
    manifest = build_dataset_manifest([1], dataset_version="v001")
    manifest["batches"][0]["size_bytes"] += 1
    problems = verify_manifest(manifest)
    assert any("taille" in problem for problem in problems)


def test_manifeste_incomplet_refuse(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplet"):
        load_manifest(path)


def test_batchs_dupliques_refuses():
    with pytest.raises(ValueError, match="plusieurs fois"):
        build_dataset_manifest([1, 1], dataset_version="v001")
