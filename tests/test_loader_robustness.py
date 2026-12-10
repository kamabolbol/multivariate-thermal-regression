"""Tests de robustesse du loader : corruption, type inattendu, budget mémoire."""

from __future__ import annotations

import pytest
import torch

from coenergy.data.loader import iter_batches, load_batch

TENSOR_ATTRIBUTES = (
    "HLC",
    "Hb",
    "CDT",
    "indoor_temperature",
    "indoor_U",
    "solicitation",
)


def test_fichier_corrompu_leve_runtimeerror(tmp_path):
    (tmp_path / "batch_1.pt").write_bytes(b"ceci n'est pas un fichier torch")
    with pytest.raises(RuntimeError, match="Échec du chargement"):
        load_batch(1, tmp_path)


def test_objet_inattendu_leve_typeerror(tmp_path):
    torch.save({"pas": "un batch"}, tmp_path / "batch_1.pt")
    with pytest.raises(TypeError, match="Objet inattendu"):
        load_batch(1, tmp_path)


def test_batch_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_batch(7, tmp_path)


def test_budget_memoire_d_un_batch(batch_1):
    """Un batch doit rester compatible avec la RAM disponible (~7,5 Go)."""

    total_bytes = sum(
        getattr(batch_1, attribute).numel() * getattr(batch_1, attribute).element_size()
        for attribute in TENSOR_ATTRIBUTES
    )
    total_mib = total_bytes / (1024**2)
    assert total_mib < 150, f"batch trop volumineux : {total_mib:.1f} Mio"


def test_iter_batches_vide():
    assert list(iter_batches([])) == []
