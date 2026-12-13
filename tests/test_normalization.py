"""Tests de la normalisation : ajustement train-only, persistance, absence de fuite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from coenergy.data.dataset import write_partition
from coenergy.data.normalization import (
    DEFAULT_NORMALIZATION_PATH,
    NormalizationError,
    fit_standard_scaler,
    load_normalization,
    load_scaler,
    save_scaler,
    transform_frame,
)
from coenergy.features.schema import FEATURE_NAMES

COLUMNS = list(FEATURE_NAMES)


def _frame(rows: int, offset: float) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    data = {
        "simulation_id": np.arange(rows, dtype=np.int64),
        "batch_id": np.full(rows, 1, dtype=np.int32),
        "split": np.full(rows, "train", dtype=object),
    }
    for index, name in enumerate(COLUMNS):
        data[name] = (rng.normal(loc=offset + index, scale=1.0 + index / 10, size=rows)).astype(
            np.float32
        )
    for name in ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"):
        data[name] = rng.random(rows).astype(np.float32)
    return pd.DataFrame(data)


@pytest.fixture()
def two_partitions(tmp_path):
    write_partition(
        _frame(300, offset=0.0), tmp_path, 1, dataset_version="v001", feature_version="f_test"
    )
    write_partition(
        _frame(200, offset=50.0), tmp_path, 29, dataset_version="v001", feature_version="f_test"
    )
    return tmp_path


def test_fit_uniquement_sur_les_batchs_fournis(two_partitions):
    scaler, meta = fit_standard_scaler(two_partitions, [1], COLUMNS, chunk_rows=64)

    expected = StandardScaler().fit(_frame(300, offset=0.0)[COLUMNS].to_numpy(np.float64))
    assert np.allclose(scaler.mean_, expected.mean_)
    assert np.allclose(scaler.scale_, expected.scale_)
    assert meta["train_batch_ids"] == [1]
    assert meta["n_rows_fit"] == 300
    assert meta["n_samples_seen"] == 300
    assert meta["targets_normalized"] is False


def test_absence_de_fuite_train_plus_validation(two_partitions):
    scaler_train, _ = fit_standard_scaler(two_partitions, [1], COLUMNS)
    scaler_all, _ = fit_standard_scaler(two_partitions, [1, 29], COLUMNS)

    # Si la validation avait fuité, les deux scalers seraient identiques.
    assert not np.allclose(scaler_train.mean_, scaler_all.mean_)
    assert np.abs(scaler_train.mean_ - scaler_all.mean_).max() > 1.0


def test_transform_ne_modifie_pas_l_entree(two_partitions):
    scaler, _ = fit_standard_scaler(two_partitions, [1], COLUMNS)
    frame = _frame(10, offset=3.0)
    original = frame.copy(deep=True)

    transformed = transform_frame(frame, scaler, COLUMNS)
    pd.testing.assert_frame_equal(frame, original)
    assert not np.allclose(transformed[COLUMNS].to_numpy(), original[COLUMNS].to_numpy())

    values = frame[COLUMNS].to_numpy(np.float64)
    expected = (values - scaler.mean_) / scaler.scale_
    assert np.allclose(transformed[COLUMNS].to_numpy(), expected, atol=1e-5)


def test_aller_retour_scaler(tmp_path, two_partitions):
    scaler, meta = fit_standard_scaler(two_partitions, [1], COLUMNS)
    path = save_scaler(scaler, meta, tmp_path / "scaler.json")
    restored, payload = load_scaler(path)

    assert np.allclose(restored.mean_, scaler.mean_)
    assert np.allclose(restored.scale_, scaler.scale_)
    assert payload["scaler_version"] == "standard_v001"
    assert payload["train_batch_ids"] == [1]
    assert payload["columns"] == COLUMNS


def test_scaler_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_scaler(tmp_path / "absent.json")


def test_scaler_incomplet_rejete(tmp_path):
    path = tmp_path / "scaler.json"
    path.write_text('{"columns": ["a"]}')
    with pytest.raises(ValueError, match="incomplet"):
        load_scaler(path)


def test_normalization_json_canonique_est_chargeable():
    """``normalization.json`` est l'artefact unique consommé par le projet."""

    if not DEFAULT_NORMALIZATION_PATH.is_file():
        pytest.skip(f"Artefact absent : {DEFAULT_NORMALIZATION_PATH}")

    payload = load_normalization(DEFAULT_NORMALIZATION_PATH)

    assert "inputs" in payload
    assert "targets" in payload
    assert set(payload["targets"]) >= {"HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"}
    recomposed = payload["targets"]["HLC_mit"]["mean"] + payload["targets"]["HLC_ext"]["mean"]
    assert abs(payload["targets"]["HLC"]["mean"] - recomposed) < 1.0e-3


def test_normalization_section_manquante_rejetee(tmp_path):
    path = tmp_path / "normalization.json"
    path.write_text('{"inputs": {}, "targets": {}}', encoding="utf-8")
    with pytest.raises(NormalizationError, match="features"):
        load_normalization(path)
