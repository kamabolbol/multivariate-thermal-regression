"""Tests du contrat de données."""

from coenergy.data.schema import (
    HB_LABELS,
    IDX_HLC_EXT,
    IDX_HLC_MIT,
    N_PER_BATCH,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
    T,
)


def test_hb_labels_order():
    assert HB_LABELS == ["HLC_mit", "HLC_ext"]
    assert IDX_HLC_MIT == 0
    assert IDX_HLC_EXT == 1


def test_dimensions():
    assert N_PER_BATCH == 50_000
    assert T == 240


def test_splits_disjoints_et_complets():
    assert len(TRAIN_BATCHES) == 28
    assert len(VAL_BATCHES) == 6
    assert len(TEST_BATCHES) == 6
    assert set(TRAIN_BATCHES).isdisjoint(VAL_BATCHES)
    assert set(TRAIN_BATCHES).isdisjoint(TEST_BATCHES)
    assert set(VAL_BATCHES).isdisjoint(TEST_BATCHES)
    assert set(TRAIN_BATCHES + VAL_BATCHES + TEST_BATCHES) == set(range(1, 41))
