"""Tests du pipeline par batch : lignes, colonnes, split, identifiants."""

from __future__ import annotations

import numpy as np
import pytest
from phase2_helpers import requires_dataset

from coenergy.data.schema import N_PER_BATCH
from coenergy.features.pipeline import (
    DATASET_COLUMNS,
    TARGET_COLUMNS,
    FeaturePipelineError,
    build_batch_frame,
    simulation_ids,
)
from coenergy.features.schema import FEATURE_COUNT, FEATURE_NAMES


def test_contrat_colonnes():
    assert len(FEATURE_COLUMNS := FEATURE_NAMES) == FEATURE_COUNT == 30
    assert TARGET_COLUMNS == ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf")
    assert DATASET_COLUMNS[:3] == ("simulation_id", "batch_id", "split")
    assert DATASET_COLUMNS[3 : 3 + FEATURE_COUNT] == FEATURE_COLUMNS
    assert DATASET_COLUMNS[-6:] == TARGET_COLUMNS


def test_identifiants_deterministes():
    first = simulation_ids(1, 5)
    assert first.tolist() == [0, 1, 2, 3, 4]
    assert simulation_ids(2, 3).tolist() == [N_PER_BATCH, N_PER_BATCH + 1, N_PER_BATCH + 2]
    assert np.array_equal(simulation_ids(3, 10), simulation_ids(3, 10))


@requires_dataset
def test_batch_entier_construit_et_coherent():
    result = build_batch_frame(1, chunk_size=4096, validate=False)

    assert result.rows == N_PER_BATCH
    assert result.frame.shape == (N_PER_BATCH, 3 + FEATURE_COUNT + 6)
    assert result.frame["simulation_id"].tolist() == simulation_ids(1, N_PER_BATCH).tolist()
    assert (result.frame["batch_id"] == 1).all()
    assert (result.frame["split"] == "train").all()

    features = result.frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    assert np.isfinite(features).all()
    for name in ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"):
        assert np.isfinite(result.frame[name]).all(), name

    # HLC = HLC_mit + HLC_ext dans les cibles du dataset
    residual = (result.frame["HLC"] - result.frame["HLC_mit"] - result.frame["HLC_ext"]).abs()
    assert residual.max() < 1e-3


@requires_dataset
def test_split_validation_respecte():
    result = build_batch_frame(29, chunk_size=8192, validate=False)
    assert (result.frame["split"] == "validation").all()


def test_batch_de_test_verrouille():
    with pytest.raises(PermissionError):
        build_batch_frame(35, chunk_size=1024, validate=False)


def test_chunk_size_invalide():
    with pytest.raises(ValueError):
        build_batch_frame(1, chunk_size=0)


def test_lignes_non_finies_detectees(monkeypatch):
    import torch

    from coenergy.features import pipeline as pipeline_module

    class FakeTensor:
        def __init__(self, array):
            self.array = array

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class FakeBatch:
        indoor_temperature = torch.zeros(4, 240)
        indoor_U = torch.zeros(4, 240)
        HLC = FakeTensor(np.zeros(4, dtype=np.float32))
        Hb = FakeTensor(np.zeros((4, 2), dtype=np.float32))
        CDT = FakeTensor(np.zeros((4, 3), dtype=np.float32))

    def broken_extract(temperature, power, **kwargs):
        features = {name: torch.zeros(temperature.shape[0]) for name in FEATURE_NAMES}
        features[FEATURE_NAMES[0]][1] = float("nan")
        return features

    monkeypatch.setattr(pipeline_module, "load_batch", lambda *a, **k: FakeBatch())
    monkeypatch.setattr(pipeline_module, "extract_features", broken_extract)

    with pytest.raises(FeaturePipelineError, match="simulation_id"):
        build_batch_frame(1, chunk_size=2, validate=False)
