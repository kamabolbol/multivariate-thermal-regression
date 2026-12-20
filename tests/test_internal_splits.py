"""Tests P1 — split interne reproductible, anti-fuite et sélection de lignes."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from m2_helpers import make_batch, write_batches

from coenergy.data.internal_splits import (
    InternalSplitError,
    build_internal_split,
    manifest_hash,
    row_selection_from_manifest,
    selection_from_manifest_with_data,
    split_batches,
    validate_internal_split,
)
from coenergy.data.series_dataset import SeriesDatasetError, SeriesSimulationDataset
from coenergy.data.series_normalization import (
    NormalizationError,
    fit_series_normalization,
    normalization_hash,
)


def _two_batches(n=20):
    return {1: make_batch(n, seed=11), 2: make_batch(n, seed=12)}


def test_row_random_manifest_is_deterministic_disjoint_and_complete():
    lengths = {1: 20, 2: 20}
    first = build_internal_split(
        [1, 2],
        strategy="row_random",
        seed=42,
        val_fraction=0.1,
        batch_lengths=lengths,
        dataset_fingerprint="a" * 64,
        created_at="2026-01-01T00:00:00+00:00",
    )
    second = build_internal_split(
        [1, 2],
        strategy="row_random",
        seed=42,
        val_fraction=0.1,
        batch_lengths=lengths,
        dataset_fingerprint="a" * 64,
        created_at="2026-01-01T00:00:00+00:00",
    )
    assert first == second
    validate_internal_split(first)
    assert first["n_train_rows"] == 36
    assert first["n_val_rows"] == 4
    assert first["row_key_definition"] == "(batch_id, row)"
    assert first["test_batches_accessed"] is False
    assert first["hash"] == manifest_hash(first)
    train = selection_from_manifest_with_data(first, Path("."))[0]
    val = selection_from_manifest_with_data(first, Path("."))[1]
    train_keys = {(b, r) for b, rows in train.items() for r in rows}
    val_keys = {(b, r) for b, rows in val.items() for r in rows}
    assert not (train_keys & val_keys)
    assert len(train_keys | val_keys) == 40
    # Un autre seed déplace le split.
    other = build_internal_split([1, 2], strategy="row_random", seed=7, batch_lengths=lengths)
    assert row_selection_from_manifest(other, "validation") != val


def test_manifest_tamper_and_invalid_selection_refused():
    manifest = build_internal_split(
        [1, 2], strategy="row_random", seed=42, batch_lengths={1: 10, 2: 10}
    )
    tampered = json.loads(json.dumps(manifest))
    tampered["n_val_rows"] += 1
    with pytest.raises(InternalSplitError, match="Hash"):
        validate_internal_split(tampered)
    with pytest.raises(InternalSplitError):
        build_internal_split([1, 29], strategy="row_random", batch_lengths={1: 10, 29: 10})
    with pytest.raises(InternalSplitError):
        build_internal_split(
            [1, 28], strategy="batch_holdout", val_batch_ids=[5], batch_lengths={1: 10, 28: 10}
        )


def test_test_batches_refused_before_any_disk_access(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    # Sentinelle qui ne doit jamais être ouverte.
    sentinel = root / "batch_35.pt"
    sentinel.write_bytes(b"DO-NOT-READ")
    with pytest.raises(PermissionError):
        build_internal_split([1, 35], strategy="row_random", data_dir=root)
    with pytest.raises(PermissionError):
        build_internal_split([35], strategy="batch_holdout", data_dir=root)
    assert sentinel.read_bytes() == b"DO-NOT-READ"


def test_batch_holdout_and_solicitation_regime(tmp_path):
    root = tmp_path / "data"
    batches = _two_batches(12)
    # Renseigner des sollicitations variables : 3 paramètres utiles.
    names = list(batches[1].solicitation_field_names)
    idx = {name: i for i, name in enumerate(names)}
    for offset, (bid, batch) in enumerate(batches.items()):
        sol = torch.zeros(12, len(names))
        for row in range(12):
            sol[row, idx["max_power_wat"]] = 4000.0 + 500.0 * row
            sol[row, idx["prbs_min_duration_hours"]] = 0.1 * row
            sol[row, idx["prbs_probability_on"]] = 0.4 + 0.05 * row
        batch.solicitation = sol
    write_batches(root, batches)
    holdout = build_internal_split(
        [1, 2],
        strategy="batch_holdout",
        val_batch_ids=[2],
        data_dir=root,
        batch_lengths={1: 12, 2: 12},
    )
    assert split_batches(holdout) == ([1], [2])
    assert selection_from_manifest_with_data(holdout, root) == (None, None)
    validate_internal_split(holdout)
    regime = build_internal_split(
        [1, 2],
        strategy="solicitation_regime",
        seed=42,
        data_dir=root,
        batch_lengths={1: 12, 2: 12},
        holdout_cells=[[0, 0, 0]],
    )
    validate_internal_split(regime)
    assert regime["n_train_rows"] > 0 and regime["n_val_rows"] > 0
    train_sel, val_sel = selection_from_manifest_with_data(regime, root)
    assert train_sel is not None and val_sel is not None
    assert not (set(train_sel[1]) & set(val_sel[1]))
    assert set(train_sel[1]) | set(val_sel[1]) == set(range(12))


def test_normalization_row_selection_is_train_only_and_hash_tracked(tmp_path):
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    batches_a = {1: make_batch(6, seed=1), 2: make_batch(6, seed=2)}
    batches_b = {bid: copy.deepcopy(batch) for bid, batch in batches_a.items()}
    # Modifier fortement les lignes de validation (indices 4,5) uniquement.
    for batch in batches_b.values():
        batch.indoor_temperature[4:, :] += 100.0
        batch.indoor_U[4:, :] += 10000.0
        batch.HLC[4:] += 50.0
        batch.Hb[4:, 0] += 25.0
        batch.CDT[4:, 0] += 50.0
    write_batches(root_a, batches_a)
    write_batches(root_b, batches_b)
    selection = {1: [0, 1, 2, 3], 2: [0, 1, 2, 3]}
    norm_a = fit_series_normalization(root_a, [1, 2], row_selection=selection)
    norm_b = fit_series_normalization(root_b, [1, 2], row_selection=selection)
    # Mêmes statistiques sur les lignes train ; la fingerprint globale diffère
    # légitimement car elle couvre tout le contenu des batches.
    assert norm_a["inputs"] == norm_b["inputs"]
    assert norm_a["targets"] == norm_b["targets"]
    assert normalization_hash(norm_a) != normalization_hash(norm_b)
    assert norm_a["metadata"]["n_rows_fit"] == 8
    assert norm_a["metadata"]["fit_on"] == "train_only"
    assert len(norm_a["metadata"]["row_selection_sha256"]) == 64
    assert norm_a["metadata"]["row_key_definition"] == "(batch_id, row)"
    full = fit_series_normalization(root_a, [1, 2])
    assert normalization_hash(full) != normalization_hash(norm_a)
    # Les lignes de validation ne peuvent pas être hors bornes.
    with pytest.raises(NormalizationError):
        fit_series_normalization(root_a, [1, 2], row_selection={1: [6]})
    with pytest.raises(NormalizationError):
        fit_series_normalization(root_a, [1, 2], row_selection={29: [0]})


def test_dataset_row_selection_exposes_row_and_simulation_id(tmp_path):
    root = tmp_path / "data"
    write_batches(root, _two_batches(8))
    normalization = fit_series_normalization(root, [1, 2], row_selection={1: [1, 3], 2: [2]})
    dataset = SeriesSimulationDataset(
        root, [1, 2], normalization, row_selection={1: [1, 3], 2: [2]}
    )
    assert len(dataset) == 3
    item = dataset[0]
    assert item["batch_id"] == 1 and item["row"] == 1
    assert item["simulation_id"] == 1
    item = dataset[2]
    assert item["batch_id"] == 2 and item["row"] == 2
    assert item["simulation_id"] == 50_000 + 2
    batch = next(dataset.iter_batches(batch_size=2, shuffle=False))
    assert torch.equal(batch["row"], torch.tensor([1, 3]))
    assert torch.equal(batch["simulation_id"], torch.tensor([1, 3]))
    with pytest.raises(SeriesDatasetError):
        SeriesSimulationDataset(root, [1, 2], normalization, row_selection={1: [1, 1]})


def test_script_build_and_dry_run(tmp_path):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "build_internal_split_under_test", root / "scripts" / "build_internal_split.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    data = tmp_path / "data"
    write_batches(data, _two_batches(10))
    manifest = module.build_and_maybe_normalize(
        data_dir=data,
        strategy="row_random",
        seed=42,
        val_fraction=0.1,
        split_version="test_v001",
        fit_normalization=True,
        max_rows_per_batch=None,
        batch_ids=[1, 2],
    )
    assert manifest["normalization_hash"] and len(manifest["normalization_hash"]) == 64
    assert manifest["dataset_fingerprint"] and len(manifest["dataset_fingerprint"]) == 64
    validate_internal_split(manifest)
    from coenergy.data.internal_splits import normalization_binding_hash

    train_selection, _ = selection_from_manifest_with_data(manifest, data)
    binding_hash = normalization_binding_hash(manifest)
    assert binding_hash != manifest["hash"]
    refit = fit_series_normalization(
        data,
        [1, 2],
        row_selection=train_selection,
        split_manifest_hash=binding_hash,
    )
    assert normalization_hash(refit) == manifest["normalization_hash"]
    wrong_binding = fit_series_normalization(
        data,
        [1, 2],
        row_selection=train_selection,
        split_manifest_hash=manifest["hash"],
    )
    assert normalization_hash(wrong_binding) != manifest["normalization_hash"]
