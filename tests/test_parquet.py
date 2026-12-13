"""Tests du stockage Parquet : écriture atomique, reprise, relecture."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coenergy.data.dataset import (
    is_partition_valid,
    load_marker,
    partition_path,
    read_partition,
    sha256_file,
    write_partition,
)
from coenergy.data.manifest import build_partition_manifest
from coenergy.features.schema import FEATURE_NAMES

DATASET_VERSION = "v001"
FEATURE_VERSION = "features_30_v002"


def _frame(rows: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {
        "simulation_id": np.arange(rows, dtype=np.int64),
        "batch_id": np.full(rows, 1, dtype=np.int32),
        "split": np.full(rows, "train", dtype=object),
    }
    for name in FEATURE_NAMES:
        data[name] = rng.normal(size=rows).astype(np.float32)
    for name in ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"):
        data[name] = rng.random(rows).astype(np.float32)
    return pd.DataFrame(data)


def test_ecriture_relecture_identique(tmp_path):
    frame = _frame()
    info = write_partition(
        frame,
        tmp_path,
        1,
        dataset_version=DATASET_VERSION,
        feature_version=FEATURE_VERSION,
    )

    assert info["rows"] == len(frame)
    assert info["sha256"] == sha256_file(partition_path(tmp_path, 1))
    back = read_partition(tmp_path, 1)
    assert back.shape == frame.shape
    assert list(back.columns) == list(frame.columns)
    pd.testing.assert_frame_equal(back, frame)


def test_marqueur_et_sha256(tmp_path):
    frame = _frame()
    write_partition(
        frame, tmp_path, 2, dataset_version=DATASET_VERSION, feature_version=FEATURE_VERSION
    )
    marker = load_marker(tmp_path, 2)
    assert marker["batch_id"] == 2
    assert marker["rows"] == len(frame)
    assert marker["sha256"] == sha256_file(partition_path(tmp_path, 2))
    assert marker["dataset_version"] == DATASET_VERSION


def test_reprise_rejette_version_ou_lignes_differentes(tmp_path):
    frame = _frame()
    write_partition(
        frame, tmp_path, 3, dataset_version=DATASET_VERSION, feature_version=FEATURE_VERSION
    )

    assert is_partition_valid(
        tmp_path,
        3,
        dataset_version=DATASET_VERSION,
        feature_version=FEATURE_VERSION,
        expected_rows=len(frame),
        verify_hash=True,
    )
    assert not is_partition_valid(
        tmp_path,
        3,
        dataset_version=DATASET_VERSION,
        feature_version="features_30_v001",
        expected_rows=len(frame),
    )
    assert not is_partition_valid(
        tmp_path,
        3,
        dataset_version=DATASET_VERSION,
        feature_version=FEATURE_VERSION,
        expected_rows=len(frame) + 1,
    )
    assert not is_partition_valid(
        tmp_path,
        4,
        dataset_version=DATASET_VERSION,
        feature_version=FEATURE_VERSION,
        expected_rows=len(frame),
    )


def test_hash_corrompu_invalide_la_partition(tmp_path):
    frame = _frame()
    write_partition(
        frame, tmp_path, 5, dataset_version=DATASET_VERSION, feature_version=FEATURE_VERSION
    )
    path = partition_path(tmp_path, 5)
    path.write_bytes(path.read_bytes()[:-10] + b"0000000000")

    assert not is_partition_valid(
        tmp_path,
        5,
        dataset_version=DATASET_VERSION,
        feature_version=FEATURE_VERSION,
        expected_rows=len(frame),
        verify_hash=True,
    )


def test_aucun_fichier_temporaire_apres_ecriture(tmp_path):
    frame = _frame()
    write_partition(
        frame, tmp_path, 6, dataset_version=DATASET_VERSION, feature_version=FEATURE_VERSION
    )
    leftovers = list((tmp_path / "raw").glob("*.tmp"))
    assert leftovers == []


def test_manifeste_partitions(tmp_path):
    frames = {batch_id: _frame(10) for batch_id in (1, 2, 3)}
    for batch_id, frame in frames.items():
        write_partition(
            frame,
            tmp_path,
            batch_id,
            dataset_version=DATASET_VERSION,
            feature_version=FEATURE_VERSION,
        )

    manifest = build_partition_manifest(
        tmp_path, [1, 2, 3], dataset_version=DATASET_VERSION, feature_version=FEATURE_VERSION
    )
    assert manifest["n_partitions"] == 3
    assert manifest["n_rows"] == 30
    assert len(manifest["aggregate_sha256"]) == 64


def test_partition_absente(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_partition(tmp_path, 42)
