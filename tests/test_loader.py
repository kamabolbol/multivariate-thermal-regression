"""Tests du loader : tri numérique, fichiers absents, chargement réel."""

import pytest
from phase2_helpers import requires_dataset

from coenergy.data.loader import batch_path, list_batch_ids, list_batches, load_batch


@requires_dataset
def test_batches_sorted_numeriquement():
    paths = list_batches()
    assert len(paths) == 40
    nums = [int(path.stem.split("_")[1]) for path in paths]
    assert nums == sorted(nums)
    assert nums == list(range(1, 41))


def test_list_batches_ignore_les_copies(tmp_path):
    for name in ["batch_10.pt", "batch_2.pt", "batch_1.pt", "batch_1 (copier 1).pt"]:
        (tmp_path / name).touch()

    paths = list_batches(tmp_path)
    assert [path.name for path in paths] == ["batch_1.pt", "batch_2.pt", "batch_10.pt"]
    assert list_batch_ids(tmp_path) == [1, 2, 10]


def test_load_batch_1(batch_1):
    assert batch_1.HLC.shape == (50_000,)
    assert batch_1.Hb.shape == (50_000, 2)
    assert batch_1.CDT.shape == (50_000, 3)
    assert batch_1.indoor_temperature.shape == (50_000, 240)
    assert batch_1.indoor_U.shape == (50_000, 240)
    assert batch_1.Hb_labels == ["HLC_mit", "HLC_ext"]


def test_batch_absent_leve_une_erreur(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_batch(99, tmp_path)


def test_batch_path_rejette_un_identifiant_invalide():
    with pytest.raises(ValueError):
        batch_path(0)
    with pytest.raises(ValueError):
        batch_path(-3)


@pytest.mark.parametrize("batch_id", [35, 36, 37, 38, 39, 40])
def test_jeu_de_test_inaccessible(batch_id):
    with pytest.raises(PermissionError, match="jeu de test"):
        load_batch(batch_id)
