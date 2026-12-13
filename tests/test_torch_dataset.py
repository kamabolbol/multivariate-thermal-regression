"""Tests du dataset PyTorch lazy de la Phase 2."""

from __future__ import annotations

import pytest
import torch
from phase2_helpers import (
    FakeBatch,
    normalization_payload,
    write_parquet_partition,
)

import coenergy.data.torch_dataset as module
from coenergy.data.schema import N_PER_BATCH, TARGET_LABELS
from coenergy.data.torch_dataset import DatasetError, ThermalSimulationDataset


def make_dataset(tmp_path, batch_ids=(1,), **kwargs):
    return ThermalSimulationDataset(
        list(batch_ids),
        normalization_payload(),
        feature_root=tmp_path,
        source="parquet",
        **kwargs,
    )


def test_sample_shapes_and_types(tmp_path):
    write_parquet_partition(tmp_path, 1)
    dataset = make_dataset(tmp_path)
    assert len(dataset) == 4

    sample = dataset[0]
    assert sample["features"].shape == (30,)
    assert sample["features"].dtype == torch.float32
    assert sample["targets"].keys() == set(TARGET_LABELS)
    assert sample["targets_physical"].keys() == set(TARGET_LABELS)
    assert all(value.dtype == torch.float32 for value in sample["targets"].values())
    assert "series" not in sample
    assert "solicitation" not in sample
    assert sample["batch_id"] == 1
    assert sample["simulation_id"] == 0


def test_targets_are_normalized_with_train_statistics(tmp_path):
    write_parquet_partition(tmp_path, 1)
    dataset = make_dataset(tmp_path)
    sample = dataset[0]
    payload = normalization_payload()

    for name in TARGET_LABELS:
        expected = (sample["targets_physical"][name] - payload["targets"][name]["mean"]) / payload[
            "targets"
        ][name]["std"]
        assert torch.allclose(sample["targets"][name], expected, atol=1e-6)


def test_hlc_physical_consistency(tmp_path):
    write_parquet_partition(tmp_path, 1)
    sample = make_dataset(tmp_path)[0]
    reconstructed = sample["targets_physical"]["HLC_mit"] + sample["targets_physical"]["HLC_ext"]
    assert torch.allclose(sample["targets_physical"]["HLC"], reconstructed, atol=1e-6)


def test_lru_cache_size_one(tmp_path, monkeypatch):
    write_parquet_partition(tmp_path, 1)
    write_parquet_partition(tmp_path, 29)
    dataset = make_dataset(tmp_path, batch_ids=(1, 29))

    calls: list[str] = []
    original = module.pd.read_parquet

    def counted(path, *args, **kwargs):
        calls.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(module.pd, "read_parquet", counted)

    dataset[0]
    dataset[1]
    assert len(calls) == 1
    dataset[4]  # premier élément du batch 29
    assert len(calls) == 2
    dataset[0]  # retour au batch 1 : le cache LRU=1 a été évincé
    assert len(calls) == 3


def test_nan_feature_is_rejected(tmp_path):
    write_parquet_partition(tmp_path, 1, nan_feature=True)
    dataset = make_dataset(tmp_path)
    with pytest.raises(DatasetError, match="non finies"):
        dataset[0]


def test_invalid_batch_ids_are_rejected(tmp_path):
    with pytest.raises(DatasetError, match="vide"):
        ThermalSimulationDataset([], normalization_payload(), feature_root=tmp_path)
    with pytest.raises(DatasetError, match="dupliqués"):
        ThermalSimulationDataset([1, 1], normalization_payload(), feature_root=tmp_path)
    with pytest.raises(DatasetError, match="non autorisés"):
        ThermalSimulationDataset([0], normalization_payload(), feature_root=tmp_path)
    with pytest.raises(DatasetError, match="non autorisés"):
        ThermalSimulationDataset([41], normalization_payload(), feature_root=tmp_path)


def test_noise_is_reproducible_and_targets_are_untouched(tmp_path):
    write_parquet_partition(tmp_path, 1)
    clean = make_dataset(tmp_path)
    noisy_a = make_dataset(tmp_path, noise_std=0.1, seed=42)
    noisy_b = make_dataset(tmp_path, noise_std=0.1, seed=42)

    sample_clean = clean[0]
    sample_a = noisy_a[0]
    sample_b = noisy_b[0]

    assert not torch.equal(sample_clean["features"], sample_a["features"])
    assert torch.equal(sample_a["features"], sample_b["features"])
    for name in TARGET_LABELS:
        assert torch.equal(sample_clean["targets"][name], sample_a["targets"][name])
        assert torch.equal(
            sample_clean["targets_physical"][name], sample_a["targets_physical"][name]
        )


def test_iter_batches_partitioned(tmp_path):
    write_parquet_partition(tmp_path, 1, n=5)
    write_parquet_partition(tmp_path, 29, n=3)
    dataset = make_dataset(tmp_path, batch_ids=(1, 29))

    batches = list(dataset.iter_batches(batch_size=2, shuffle=False))
    assert [batch["features"].shape[0] for batch in batches] == [2, 2, 1, 2, 1]
    assert [int(batch["batch_id"][0]) for batch in batches] == [1, 1, 1, 29, 29]
    assert batches[0]["simulation_id"][0].item() == 0
    assert batches[-1]["simulation_id"][0].item() == (29 - 1) * N_PER_BATCH + 2


def test_pt_source_returns_series_and_solicitation(tmp_path):
    fake = FakeBatch(n=4, t=5)
    dataset = ThermalSimulationDataset(
        [1],
        normalization_payload(),
        batch_dir=tmp_path,
        source="pt",
        loader=lambda batch_id, batch_dir: fake,
    )
    batch = next(dataset.iter_batches(batch_size=2, shuffle=False))

    assert batch["features"].shape == (2, 30)
    assert batch["series"].shape == (2, 2, 5)
    assert batch["solicitation"].shape == (2, 12)
    assert torch.allclose(batch["series"][:, 0], fake.indoor_temperature[:2])
    assert torch.allclose(batch["series"][:, 1], fake.indoor_U[:2])
    assert torch.allclose(batch["targets_physical"]["HLC"], fake.HLC[:2])
    assert torch.allclose(
        batch["targets_physical"]["HLC"],
        batch["targets_physical"]["HLC_mit"] + batch["targets_physical"]["HLC_ext"],
    )


def test_pt_noise_is_reproducible(tmp_path):
    fake = FakeBatch(n=4, t=5)

    def loader(batch_id, batch_dir):
        return fake

    clean = ThermalSimulationDataset(
        [1],
        normalization_payload(),
        batch_dir=tmp_path,
        source="pt",
        loader=loader,
    )
    noisy_a = ThermalSimulationDataset(
        [1],
        normalization_payload(),
        batch_dir=tmp_path,
        source="pt",
        noise_std=0.05,
        seed=42,
        loader=loader,
    )
    noisy_b = ThermalSimulationDataset(
        [1],
        normalization_payload(),
        batch_dir=tmp_path,
        source="pt",
        noise_std=0.05,
        seed=42,
        loader=loader,
    )

    clean_batch = next(clean.iter_batches(batch_size=4, shuffle=False))
    noisy_a_batch = next(noisy_a.iter_batches(batch_size=4, shuffle=False))
    noisy_b_batch = next(noisy_b.iter_batches(batch_size=4, shuffle=False))

    assert not torch.equal(clean_batch["series"], noisy_a_batch["series"])
    assert torch.equal(noisy_a_batch["series"], noisy_b_batch["series"])
    assert torch.equal(noisy_a_batch["features"], noisy_b_batch["features"])
    for name in TARGET_LABELS:
        assert torch.equal(clean_batch["targets"][name], noisy_a_batch["targets"][name])


def test_normalization_validation(tmp_path):
    payload = normalization_payload()
    payload["features"]["scale"][0] = 0.0
    with pytest.raises(DatasetError, match="échelle"):
        ThermalSimulationDataset([1], payload, feature_root=tmp_path)


def test_invalid_source_and_feature_names(tmp_path):
    with pytest.raises(DatasetError, match="source"):
        ThermalSimulationDataset([1], normalization_payload(), feature_root=tmp_path, source="csv")
    with pytest.raises(DatasetError, match="feature_names"):
        ThermalSimulationDataset(
            [1],
            normalization_payload(),
            feature_root=tmp_path,
            feature_names=["mean"],
        )


def test_negative_index(tmp_path):
    write_parquet_partition(tmp_path, 1, n=4)
    dataset = make_dataset(tmp_path)
    assert dataset[-1]["simulation_id"] == 3
    assert dataset[-1]["batch_id"] == 1
