"""Dataset PyTorch lazy pour les simulations thermiques.

Deux sources sont supportées :

- ``source="parquet"`` : lit les features ``features_30_v002`` déjà
  matérialisées dans ``data/processed/features/features_30_v002/normalized``.
  C'est la voie recommandée pour M1 : elle évite de recalculer les features à
  chaque epoch.
- ``source="pt"`` : charge un fichier ``.pt`` à la fois, calcule les features
  avec :func:`coenergy.features.extraction.extract_features` et expose aussi
  les séries brutes ``(2, 240)``. Utile pour M2/M3 et pour les tests.

Un seul batch est conservé en mémoire (cache LRU de taille 1). Les batchs de
test 35–40 sont refusés avant tout accès disque.

Conventions
-----------
- Les features sont normalisées avec les statistiques train-only de
  ``normalization.json`` (section ``features``).
- Les cibles sont exposées deux fois : ``targets`` (normalisées train-only) et
  ``targets_physical`` (unités réelles).
- Le bruit ``noise_std`` ne s'applique qu'aux entrées. Pour ``source="pt"``, il
  est ajouté aux séries brutes puis les features sont recalculées afin de
  rester cohérentes. Pour ``source="parquet"``, il est ajouté aux features
  normalisées.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from coenergy.data.loader import load_batch
from coenergy.data.normalization import NormalizationError, load_normalization
from coenergy.data.paths import FEATURE_ROOT as DEFAULT_FEATURE_ROOT
from coenergy.data.paths import NORMALIZATION_PATH as DEFAULT_NORMALIZATION
from coenergy.data.schema import (
    N_PER_BATCH,
    TARGET_LABELS,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
)
from coenergy.features.extraction import extract_features
from coenergy.features.pipeline import simulation_ids
from coenergy.features.schema import FEATURE_NAMES

ALLOWED_BATCHES: tuple[int, ...] = tuple(sorted(TRAIN_BATCHES + VAL_BATCHES))
PARTITION_TEMPLATE = "part-batch_{batch_id:02d}.parquet"


class DatasetError(ValueError):
    """Entrée ou partition non conforme."""


@dataclass
class _Partition:
    features: torch.Tensor
    targets: dict[str, torch.Tensor]
    targets_physical: dict[str, torch.Tensor]
    simulation_ids: torch.Tensor
    series: torch.Tensor | None = None
    solicitation: torch.Tensor | None = None


def _validate_batch_ids(batch_ids: Sequence[int]) -> list[int]:
    ids = [int(batch_id) for batch_id in batch_ids]
    if not ids:
        raise DatasetError("La liste de batchs est vide.")
    if len(ids) != len(set(ids)):
        raise DatasetError("Identifiants de batchs dupliqués.")

    forbidden = sorted(set(ids) & set(TEST_BATCHES))
    if forbidden:
        raise PermissionError(
            f"Batchs de test interdits : {forbidden}. "
            f"Le jeu de test {TEST_BATCHES} reste verrouillé."
        )

    unknown = sorted(set(ids) - set(ALLOWED_BATCHES))
    if unknown:
        raise DatasetError(
            f"Batchs non autorisés : {unknown}. Autorisés : {ALLOWED_BATCHES[0]}..{ALLOWED_BATCHES[-1]}"
        )
    return sorted(ids)


def _finite_check(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        nan_count = int(torch.isnan(tensor).sum())
        inf_count = int(torch.isinf(tensor).sum())
        raise DatasetError(f"{name} contient {nan_count} NaN et {inf_count} Inf.")


class ThermalSimulationDataset(Dataset):
    """Dataset lazy par batch, compatible PyTorch ``DataLoader``.

    Parameters
    ----------
    batch_ids:
        Identifiants de train ou de validation. Tout identifiant de test lève
        ``PermissionError`` avant lecture.
    normalization:
        Chemin ou dictionnaire de normalisation train-only.
    batch_dir:
        Répertoire des ``.pt`` (source ``"pt"`` uniquement).
    noise_std:
        Écart-type du bruit gaussien ajouté aux entrées. Zéro par défaut.
    source:
        ``"parquet"`` (features précalculées) ou ``"pt"`` (séries brutes).
    feature_names:
        Ordre des features ; doit être exactement le contrat v002.
    feature_root:
        Racine des partitions ``features_30_v002``.
    loader:
        Fonction de chargement injectable (tests) ; ``load_batch`` par défaut.
    seed:
        Graine du bruit et des permutations.
    """

    def __init__(
        self,
        batch_ids: Sequence[int],
        normalization: str | Path | dict[str, Any],
        batch_dir: str | Path | None = None,
        noise_std: float = 0.0,
        source: str = "parquet",
        feature_names: Sequence[str] | None = None,
        *,
        feature_root: str | Path | None = None,
        loader: Any | None = None,
        seed: int = 42,
    ) -> None:
        self.batch_ids = _validate_batch_ids(batch_ids)
        self.source = str(source).lower()
        if self.source not in {"parquet", "pt"}:
            raise DatasetError("source doit valoir 'parquet' ou 'pt'.")
        self.noise_std = float(noise_std)
        if not np.isfinite(self.noise_std) or self.noise_std < 0:
            raise DatasetError("noise_std doit être fini et >= 0.")
        self.seed = int(seed)

        names = list(feature_names) if feature_names is not None else list(FEATURE_NAMES)
        if names != list(FEATURE_NAMES):
            raise DatasetError("feature_names doit être exactement le contrat features_30_v002.")
        self.feature_names = names

        try:
            self._normalization = load_normalization(normalization)
        except NormalizationError as exc:
            raise DatasetError(str(exc)) from exc
        self._feature_mean = torch.tensor(
            self._normalization["features"]["mean"], dtype=torch.float32
        )
        self._feature_scale = torch.tensor(
            self._normalization["features"]["scale"], dtype=torch.float32
        )
        if (self._feature_scale <= 0).any():
            raise DatasetError("Une échelle de feature est nulle ou négative.")

        self._target_mean = torch.tensor(
            [float(self._normalization["targets"][name]["mean"]) for name in TARGET_LABELS],
            dtype=torch.float32,
        )
        self._target_std = torch.tensor(
            [
                float(
                    self._normalization["targets"][name].get(
                        "std", self._normalization["targets"][name].get("scale")
                    )
                )
                for name in TARGET_LABELS
            ],
            dtype=torch.float32,
        )
        if (self._target_std <= 0).any():
            raise DatasetError("Un écart-type de cible est nul ou négatif.")

        self.feature_root = Path(feature_root) if feature_root is not None else DEFAULT_FEATURE_ROOT
        self.batch_dir = Path(batch_dir) if batch_dir is not None else None
        self._loader = loader if loader is not None else load_batch

        self._cache_batch_id: int | None = None
        self._cache_partition: _Partition | None = None
        self._offsets: list[int] | None = None
        self._lengths: dict[int, int] = {}

        self._noise_generator = torch.Generator().manual_seed(self.seed)
        self._shuffle_generator = torch.Generator().manual_seed(self.seed)

    # ------------------------------------------------------------------
    # Accès aux partitions
    # ------------------------------------------------------------------
    def _parquet_path(self, batch_id: int) -> Path:
        return self.feature_root / "normalized" / PARTITION_TEMPLATE.format(batch_id=batch_id)

    def _partition_length(self, batch_id: int) -> int:
        if batch_id in self._lengths:
            return self._lengths[batch_id]
        if self.source == "parquet":
            path = self._parquet_path(batch_id)
            if not path.is_file():
                raise FileNotFoundError(f"Partition introuvable : {path}")
            length = int(pq.ParquetFile(path).metadata.num_rows)
        else:
            length = N_PER_BATCH
        self._lengths[batch_id] = length
        return length

    def _ensure_offsets(self) -> None:
        if self._offsets is not None:
            return
        offsets = [0]
        for batch_id in self.batch_ids:
            offsets.append(offsets[-1] + self._partition_length(batch_id))
        self._offsets = offsets

    def _load_from_parquet(self, batch_id: int) -> _Partition:
        path = self._parquet_path(batch_id)
        if not path.is_file():
            raise FileNotFoundError(f"Partition introuvable : {path}")

        columns = ["simulation_id", "batch_id", *self.feature_names, *TARGET_LABELS]
        frame = pd.read_parquet(path, columns=columns)
        if frame.empty:
            raise DatasetError(f"Partition vide : {path}")
        if not (frame["batch_id"] == batch_id).all():
            raise DatasetError(f"batch_id incohérent dans {path}")

        feature_values = frame[self.feature_names].to_numpy(dtype=np.float32, copy=True)
        target_values = frame[list(TARGET_LABELS)].to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(feature_values).all():
            raise DatasetError(f"Features non finies dans {path}")
        if not np.isfinite(target_values).all():
            raise DatasetError(f"Cibles non finies dans {path}")

        features = torch.from_numpy(feature_values)
        _finite_check(features, f"features batch {batch_id}")
        targets_physical = {
            name: torch.from_numpy(target_values[:, index].copy())
            for index, name in enumerate(TARGET_LABELS)
        }
        targets = {
            name: (targets_physical[name] - self._target_mean[index]) / self._target_std[index]
            for index, name in enumerate(TARGET_LABELS)
        }
        return _Partition(
            features=features,
            targets=targets,
            targets_physical=targets_physical,
            simulation_ids=torch.from_numpy(frame["simulation_id"].to_numpy(dtype=np.int64).copy()),
        )

    def _features_from_series(self, series: torch.Tensor) -> torch.Tensor:
        extracted = extract_features(series[:, 0, :], series[:, 1, :])
        return torch.stack([extracted[name] for name in self.feature_names], dim=1)

    def _normalize_features(self, raw_features: torch.Tensor) -> torch.Tensor:
        return (raw_features - self._feature_mean) / self._feature_scale

    def _load_from_pt(self, batch_id: int) -> _Partition:
        if self.batch_dir is None:
            batch = self._loader(batch_id)
        else:
            batch = self._loader(batch_id, self.batch_dir)

        required = ("HLC", "Hb", "CDT", "indoor_temperature", "indoor_U", "solicitation")
        missing = [name for name in required if not hasattr(batch, name)]
        if missing:
            raise DatasetError(f"Batch {batch_id} incomplet : {missing}")

        hlc = batch.HLC.detach().cpu().to(torch.float32)
        hb = batch.Hb.detach().cpu().to(torch.float32)
        cdt = batch.CDT.detach().cpu().to(torch.float32)
        temperature = batch.indoor_temperature.detach().cpu().to(torch.float32)
        power = batch.indoor_U.detach().cpu().to(torch.float32)
        solicitation = batch.solicitation.detach().cpu().to(torch.float32)

        if temperature.ndim != 2 or power.shape != temperature.shape:
            raise DatasetError(f"Dimensions T_int/U invalides pour le batch {batch_id}.")
        if hb.shape != (temperature.shape[0], 2) or cdt.shape != (temperature.shape[0], 3):
            raise DatasetError(f"Dimensions Hb/CDT invalides pour le batch {batch_id}.")
        if solicitation.ndim != 2 or solicitation.shape[0] != temperature.shape[0]:
            raise DatasetError(f"Dimensions solicitation invalides pour le batch {batch_id}.")

        series = torch.stack([temperature, power], dim=1)
        features = self._normalize_features(self._features_from_series(series))
        _finite_check(features, f"features batch {batch_id}")

        targets_physical = {
            "HLC": hlc,
            "HLC_mit": hb[:, 0],
            "HLC_ext": hb[:, 1],
            "tau_b": cdt[:, 0],
            "tau_n": cdt[:, 1],
            "tau_inf": cdt[:, 2],
        }
        for name, values in targets_physical.items():
            _finite_check(values, f"cible {name} batch {batch_id}")
        targets = {
            name: (targets_physical[name] - self._target_mean[index]) / self._target_std[index]
            for index, name in enumerate(TARGET_LABELS)
        }
        ids = torch.from_numpy(simulation_ids(batch_id, int(temperature.shape[0])))
        return _Partition(
            features=features,
            targets=targets,
            targets_physical=targets_physical,
            simulation_ids=ids,
            series=series,
            solicitation=solicitation,
        )

    def _load_partition(self, batch_id: int) -> _Partition:
        if self._cache_batch_id == batch_id and self._cache_partition is not None:
            return self._cache_partition
        partition = (
            self._load_from_parquet(batch_id)
            if self.source == "parquet"
            else self._load_from_pt(batch_id)
        )
        self._cache_batch_id = batch_id
        self._cache_partition = partition
        return partition

    # ------------------------------------------------------------------
    # Interface Dataset
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        self._ensure_offsets()
        assert self._offsets is not None
        return self._offsets[-1]

    def _index_to_batch(self, index: int) -> tuple[int, int]:
        self._ensure_offsets()
        assert self._offsets is not None
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        for position, batch_id in enumerate(self.batch_ids):
            if index < self._offsets[position + 1]:
                return batch_id, index - self._offsets[position]
        raise IndexError(index)

    def _noise(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.noise_std == 0.0:
            return tensor
        noise = torch.randn(tensor.shape, generator=self._noise_generator, dtype=tensor.dtype)
        return tensor + self.noise_std * noise

    def _sample(
        self,
        partition: _Partition,
        row: int,
        batch_id: int,
        *,
        noisy: bool = False,
    ) -> dict[str, Any]:
        if noisy and partition.series is not None:
            series = self._noise(partition.series[row : row + 1])
            features = self._normalize_features(self._features_from_series(series))[0]
        else:
            series = partition.series[row] if partition.series is not None else None
            features = partition.features[row]
            if noisy:
                features = self._noise(features)
                if series is not None:
                    series = self._noise(series)

        _finite_check(features, "features")
        sample: dict[str, Any] = {
            "features": features,
            "targets": {name: partition.targets[name][row] for name in TARGET_LABELS},
            "targets_physical": {
                name: partition.targets_physical[name][row] for name in TARGET_LABELS
            },
            "batch_id": batch_id,
            "simulation_id": int(partition.simulation_ids[row]),
        }
        if series is not None:
            sample["series"] = series
        if partition.solicitation is not None:
            sample["solicitation"] = partition.solicitation[row]
        return sample

    def __getitem__(self, index: int) -> dict[str, Any]:
        batch_id, row = self._index_to_batch(index)
        partition = self._load_partition(batch_id)
        return self._sample(partition, row, batch_id, noisy=self.noise_std > 0)

    # ------------------------------------------------------------------
    # Itération efficace par partition
    # ------------------------------------------------------------------
    def iter_batches(
        self,
        batch_size: int = 256,
        *,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Itère par partition, un batch à la fois, sans concaténer le dataset.

        Les lignes sont mélangées à l'intérieur de chaque partition. L'ordre des
        partitions est également mélangé, ce qui évite le thrashing du cache LRU.
        """

        if batch_size <= 0:
            raise ValueError("batch_size doit être > 0.")
        rng = generator if generator is not None else self._shuffle_generator

        batch_order = list(self.batch_ids)
        if shuffle:
            permutation = torch.randperm(len(batch_order), generator=rng).tolist()
            batch_order = [batch_order[index] for index in permutation]

        for batch_id in batch_order:
            partition = self._load_partition(batch_id)
            features = partition.features
            series = partition.series
            if self.noise_std > 0:
                if series is not None:
                    series = self._noise(series)
                    features = self._normalize_features(self._features_from_series(series))
                else:
                    features = self._noise(features)
            _finite_check(features, f"features batch {batch_id}")

            n_rows = features.shape[0]
            indices = (
                torch.randperm(n_rows, generator=rng)
                if shuffle
                else torch.arange(n_rows, dtype=torch.int64)
            )
            for start in range(0, n_rows, batch_size):
                selected = indices[start : start + batch_size]
                batch: dict[str, Any] = {
                    "features": features[selected],
                    "targets": {name: partition.targets[name][selected] for name in TARGET_LABELS},
                    "targets_physical": {
                        name: partition.targets_physical[name][selected] for name in TARGET_LABELS
                    },
                    "batch_id": torch.full((int(selected.numel()),), batch_id, dtype=torch.int64),
                    "simulation_id": partition.simulation_ids[selected],
                }
                if series is not None:
                    batch["series"] = series[selected]
                if partition.solicitation is not None:
                    batch["solicitation"] = partition.solicitation[selected]
                yield batch


__all__ = [
    "ALLOWED_BATCHES",
    "DEFAULT_FEATURE_ROOT",
    "DEFAULT_NORMALIZATION",
    "DatasetError",
    "ThermalSimulationDataset",
]
