"""Garanties de non-utilisation du jeu de test 35–40."""

from __future__ import annotations

import pytest
from phase2_helpers import normalization_payload

import coenergy.data.torch_dataset as module
from coenergy.data.schema import TEST_BATCHES, TRAIN_BATCHES, VAL_BATCHES
from coenergy.data.torch_dataset import ALLOWED_BATCHES, ThermalSimulationDataset


def test_allowed_batches_are_exactly_train_and_validation():
    assert ALLOWED_BATCHES == tuple(TRAIN_BATCHES + VAL_BATCHES)
    assert not set(ALLOWED_BATCHES) & set(TEST_BATCHES)


@pytest.mark.parametrize("batch_id", TEST_BATCHES)
def test_all_test_batches_are_refused(batch_id, tmp_path):
    with pytest.raises(PermissionError, match="interdits"):
        ThermalSimulationDataset(
            [batch_id],
            normalization_payload(),
            feature_root=tmp_path,
            source="parquet",
        )


def test_refusal_happens_before_any_loader_call(monkeypatch, tmp_path):
    calls = []

    def forbidden_loader(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Un loader a été appelé pour un batch de test.")

    monkeypatch.setattr(module, "load_batch", forbidden_loader)
    with pytest.raises(PermissionError):
        ThermalSimulationDataset(
            [35],
            normalization_payload(),
            batch_dir=tmp_path,
            source="pt",
        )
    assert calls == []


def test_train_and_validation_ids_are_accepted(tmp_path):
    dataset = ThermalSimulationDataset(
        [1, 34],
        normalization_payload(),
        feature_root=tmp_path,
        source="parquet",
    )
    assert dataset.batch_ids == [1, 34]
