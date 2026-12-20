"""Tests M2 — dataset séries brutes, splits, normalisation temporelle."""

from __future__ import annotations

import json

import pytest
import torch
from m2_helpers import make_batch, write_batches

from coenergy.data.normalization import NormalizationError
from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_dataset import (
    SeriesDatasetError,
    SeriesSimulationDataset,
    detect_layout,
    extract_batch_arrays,
    resolve_batch_path,
    validate_allowed_batch_ids,
)
from coenergy.data.series_normalization import (
    fit_series_normalization,
    load_or_fit_series_normalization,
    load_series_normalization,
    normalization_hash,
    save_series_normalization,
)


def _flat_dataset(tmp_path):
    root = tmp_path / "data"
    write_batches(
        root,
        {
            1: make_batch(6, seed=1),
            2: make_batch(4, seed=2),
            29: make_batch(5, seed=29),
        },
    )
    return root


# ---------------------------------------------------------------------------
# Extraction et layout
# ---------------------------------------------------------------------------
def test_extract_batch_arrays_two_series_and_targets():
    batch = make_batch(6, seed=3)
    raw = extract_batch_arrays(batch, 1)
    assert raw.series.shape == (6, 2, 240)
    assert raw.length == 6
    assert set(raw.targets_physical) == set(TARGET_LABELS)
    assert torch.equal(raw.series[:, 0, :], batch.indoor_temperature)
    assert torch.equal(raw.series[:, 1, :], batch.indoor_U)
    assert torch.equal(raw.targets_physical["HLC_mit"], batch.Hb[:, 0])
    assert torch.equal(raw.targets_physical["HLC_ext"], batch.Hb[:, 1])
    assert torch.equal(raw.targets_physical["tau_n"], batch.CDT[:, 1])
    assert torch.allclose(
        raw.targets_physical["HLC"],
        raw.targets_physical["HLC_mit"] + raw.targets_physical["HLC_ext"],
    )


def test_extract_rejects_non_finite_and_wrong_dimensions():
    batch = make_batch(4)
    batch.indoor_temperature[0, 0] = float("nan")
    with pytest.raises(SeriesDatasetError, match="NaN"):
        extract_batch_arrays(batch, 1)

    bad = make_batch(4)
    bad.Hb = torch.ones(4, 3)
    with pytest.raises(SeriesDatasetError, match="Dimensions Hb"):
        extract_batch_arrays(bad, 1)

    bad_seq = make_batch(4, sequence_length=10)
    with pytest.raises(SeriesDatasetError, match="Longueur temporelle"):
        extract_batch_arrays(bad_seq, 1)

    incomplete = object()
    with pytest.raises(SeriesDatasetError, match="incomplet"):
        extract_batch_arrays(incomplete, 1)


def test_detect_layout_flat_and_kaggle(tmp_path):
    flat = _flat_dataset(tmp_path)
    assert detect_layout(flat) == (None, None)
    assert resolve_batch_path(flat, 1) == flat / "batch_1.pt"
    assert resolve_batch_path(flat, 29) == flat / "batch_29.pt"

    kaggle = tmp_path / "kaggle"
    write_batches(kaggle / "train", {1: make_batch(2)})
    write_batches(kaggle / "validation", {29: make_batch(2)})
    assert detect_layout(kaggle) == (kaggle / "train", kaggle / "validation")
    assert resolve_batch_path(kaggle, 1) == kaggle / "train" / "batch_1.pt"
    assert resolve_batch_path(kaggle, 29) == kaggle / "validation" / "batch_29.pt"

    incomplete = tmp_path / "incomplete"
    write_batches(incomplete / "train", {1: make_batch(2)})
    with pytest.raises(SeriesDatasetError, match="Layout incomplet"):
        detect_layout(incomplete)


def test_test_batches_are_refused_before_any_disk_access(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    # Fichier volontairement illisible : s'il était ouvert, le test échouerait.
    (root / "batch_35.pt").write_bytes(b"not a torch file")

    with pytest.raises(PermissionError, match="test"):
        validate_allowed_batch_ids([35])
    with pytest.raises(PermissionError, match="test"):
        resolve_batch_path(root, 35)

    normalization = fit_series_normalization(root, [1]) if False else None  # noqa: F841
    with pytest.raises(PermissionError, match="test"):
        fit_series_normalization(root, [35])
    with pytest.raises(PermissionError, match="test"):
        SeriesSimulationDataset(root, [35], {"inputs": {}, "targets": {}})


# ---------------------------------------------------------------------------
# Dataset et transformation train/validation
# ---------------------------------------------------------------------------
def test_dataset_shapes_normalization_and_iteration(tmp_path):
    root = _flat_dataset(tmp_path)
    normalization = fit_series_normalization(root, [1, 2])
    dataset = SeriesSimulationDataset(root, [1, 2], normalization)
    assert len(dataset) == 10

    sample = dataset[0]
    assert sample["series"].shape == (2, 240)
    assert set(sample["targets"]) == set(TARGET_LABELS)
    assert sample["targets"]["HLC"].ndim == 0
    assert sample["batch_id"] == 1
    assert torch.isfinite(sample["series"]).all()

    # La moyenne normalisée sur le train complet est nulle (à l'ordre du bruit).
    rows = []
    for batch in dataset.iter_batches(batch_size=3, shuffle=False):
        assert batch["series"].shape[1:] == (2, 240)
        assert set(batch["targets_physical"]) == set(TARGET_LABELS)
        rows.append(batch["series"])
    combined = torch.cat(rows, dim=0)
    assert combined.shape == (10, 2, 240)
    assert float(combined.mean()) == pytest.approx(0.0, abs=5e-2)


def test_dataset_transforms_validation_without_refit(tmp_path):
    root = tmp_path / "data"
    train = make_batch(4, seed=1)
    validation = make_batch(4, seed=2, temperature_offset=1000.0)
    write_batches(root, {1: train, 29: validation})
    normalization = fit_series_normalization(root, [1])

    val_dataset = SeriesSimulationDataset(root, [29], normalization)
    sample = val_dataset[0]
    train_mean = normalization["inputs"]["T_int"]["mean"]
    train_std = normalization["inputs"]["T_int"]["std"]
    expected_first = (float(validation.indoor_temperature[0, 0]) - train_mean) / train_std
    assert float(sample["series"][0, 0]) == pytest.approx(expected_first, rel=1e-5)
    # Si le normalizer avait été refitté sur validation, la moyenne serait ~0.
    all_val = torch.cat(
        [batch["series"] for batch in val_dataset.iter_batches(batch_size=4, shuffle=False)], dim=0
    )
    assert float(all_val[:, 0, :].mean()) > 100.0
    assert normalization["metadata"]["batch_ids"] == [1]


def test_dataset_max_rows_per_batch(tmp_path):
    root = _flat_dataset(tmp_path)
    normalization = fit_series_normalization(root, [1, 2], max_rows_per_batch=2)
    dataset = SeriesSimulationDataset(root, [1, 2], normalization, max_rows_per_batch=2)
    assert len(dataset) == 4
    assert normalization["metadata"]["n_rows_fit"] == 4
    rows = sum(
        int(batch["series"].shape[0]) for batch in dataset.iter_batches(batch_size=8, shuffle=False)
    )
    assert rows == 4


# ---------------------------------------------------------------------------
# Normalizer : fit train-only, sauvegarde, rechargement, hash
# ---------------------------------------------------------------------------
def test_fit_is_train_only_and_matches_reference_statistics(tmp_path):
    root = tmp_path / "data"
    train = make_batch(6, seed=5)
    validation = make_batch(6, seed=6, temperature_offset=5000.0, power_offset=100_000.0)
    write_batches(root, {1: train, 29: validation})

    payload = fit_series_normalization(root, [1])
    assert payload["metadata"]["fit_on"] == "train_only"
    assert payload["metadata"]["batch_ids"] == [1]
    assert payload["metadata"]["n_rows_fit"] == 6
    assert payload["metadata"]["n_series_values"] == 6 * 240

    temp = train.indoor_temperature.to(torch.float64)
    assert payload["inputs"]["T_int"]["mean"] == pytest.approx(float(temp.mean()), rel=1e-6)
    assert payload["inputs"]["T_int"]["std"] == pytest.approx(
        float(temp.std(unbiased=False)), rel=1e-5
    )
    assert payload["targets"]["HLC"]["mean"] == pytest.approx(float(train.HLC.mean()), rel=1e-6)
    assert payload["targets"]["tau_inf"]["std"] == pytest.approx(
        float(train.CDT[:, 2].to(torch.float64).std(unbiased=False)), rel=1e-5
    )
    # La validation n'influence pas les statistiques.
    assert payload["inputs"]["T_int"]["mean"] < 100.0


def test_fit_refuses_validation_batch(tmp_path):
    root = _flat_dataset(tmp_path)
    with pytest.raises(NormalizationError, match="uniquement sur le train"):
        fit_series_normalization(root, [29])


def test_save_load_roundtrip_and_hash(tmp_path):
    root = _flat_dataset(tmp_path)
    payload = fit_series_normalization(root, [1, 2])
    path = tmp_path / "norm.json"
    save_series_normalization(payload, path)
    loaded = load_series_normalization(path)
    assert loaded == payload
    assert loaded["hash"] == normalization_hash(loaded)
    assert loaded["hash"] == payload["hash"]

    save_series_normalization(payload, path)
    assert load_series_normalization(path)["hash"] == payload["hash"]

    # Un normalizer différent a un hash différent.
    other = fit_series_normalization(root, [1])
    assert other["hash"] != payload["hash"]


def test_load_detects_tampering(tmp_path):
    root = _flat_dataset(tmp_path)
    payload = fit_series_normalization(root, [1])
    path = tmp_path / "norm.json"
    save_series_normalization(payload, path)
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["inputs"]["T_int"]["mean"] += 1.0
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(NormalizationError, match="Hash"):
        load_series_normalization(path)


def test_load_or_fit_reloads_and_checks_train_split(tmp_path):
    root = _flat_dataset(tmp_path)
    path = tmp_path / "canonical" / "series_normalization.json"
    payload, source = load_or_fit_series_normalization(root, [1, 2], path=path)
    assert source.startswith("fitted_train_only")
    assert path.is_file()
    assert payload["metadata"]["batch_ids"] == [1, 2]

    reloaded, source_reloaded = load_or_fit_series_normalization(root, [1, 2], path=path)
    assert source_reloaded == f"loaded:{path}"
    assert reloaded["hash"] == payload["hash"]

    with pytest.raises(NormalizationError, match="split train"):
        load_or_fit_series_normalization(root, [1], path=path)

    refitted, source_refitted = load_or_fit_series_normalization(root, [1], path=path, refit=True)
    assert source_refitted.startswith("fitted_train_only")
    assert refitted["metadata"]["batch_ids"] == [1]


def test_dataset_rejects_invalid_normalization(tmp_path):
    root = _flat_dataset(tmp_path)
    with pytest.raises(SeriesDatasetError, match="entrée"):
        SeriesSimulationDataset(root, [1], {"inputs": {}, "targets": {}})
