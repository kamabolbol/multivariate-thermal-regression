"""Tests du split déterministe et de son manifeste."""

from __future__ import annotations

import pytest

from coenergy.data.schema import TEST_BATCHES, TRAIN_BATCHES, VAL_BATCHES
from coenergy.data.splits import (
    build_split_manifest,
    load_split_manifest,
    split_for_batch,
    validate_split_manifest,
    write_split_manifest,
)


def test_affectation_par_batch():
    assert split_for_batch(1) == "train"
    assert split_for_batch(28) == "train"
    assert split_for_batch(29) == "validation"
    assert split_for_batch(34) == "validation"
    assert split_for_batch(35) == "test"
    assert split_for_batch(40) == "test"
    with pytest.raises(ValueError):
        split_for_batch(0)
    with pytest.raises(ValueError):
        split_for_batch(41)


def test_manifeste_valide_et_verrouille():
    manifest = build_split_manifest(dataset_version="v001", feature_version="features_30_v002")
    assert validate_split_manifest(manifest) == []
    assert manifest["train"]["batch_ids"] == list(TRAIN_BATCHES)
    assert manifest["validation"]["batch_ids"] == list(VAL_BATCHES)
    assert manifest["test"]["batch_ids"] == list(TEST_BATCHES)
    assert manifest["test"]["locked"] is True


def test_manifeste_detecte_les_incoherences():
    manifest = build_split_manifest(dataset_version="v001", feature_version="features_30_v002")
    manifest["test"]["batch_ids"] = [35, 36, 37, 38, 39]
    manifest["test"]["locked"] = False
    problems = validate_split_manifest(manifest)
    assert any("test" in problem for problem in problems)
    assert any("verrouillé" in problem for problem in problems)


def test_aller_retour_fichier(tmp_path):
    manifest = build_split_manifest(dataset_version="v001", feature_version="features_30_v002")
    path = write_split_manifest(manifest, tmp_path / "split.json")
    loaded = load_split_manifest(path)
    assert loaded["split_version"] == manifest["split_version"]
    assert loaded["train"]["batch_ids"] == manifest["train"]["batch_ids"]


def test_fichier_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split_manifest(tmp_path / "absent.json")


def test_split_invalide_rejete(tmp_path):
    manifest = build_split_manifest(dataset_version="v001", feature_version="features_30_v002")
    manifest["validation"]["batch_ids"] = manifest["train"]["batch_ids"]
    path = write_split_manifest(manifest, tmp_path / "split.json")
    with pytest.raises(ValueError, match="Split invalide"):
        load_split_manifest(path)
