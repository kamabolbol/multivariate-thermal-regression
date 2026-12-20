"""Dataset PyTorch lazy pour les séries temporelles brutes (M2 CNN1D).

Deux layouts de répertoire sont supportés :

- **plat** (dépôt local) : ``data_dir/batch_<id>.pt`` ;
- **Kaggle décompressé** : ``data_dir/train/batch_<id>.pt`` (batches 1–28) et
  ``data_dir/validation/batch_<id>.pt`` (batches 29–34).

Un seul batch est conservé en mémoire (cache de taille 1). Les batches de
test 35–40 sont refusés avant tout accès disque. Chaque échantillon est exposé
comme ``(2, 240)`` : canal 0 = ``indoor_temperature`` (``T_int``), canal 1 =
``indoor_U`` (``U``), les deux séries étant normalisées avec les statistiques
train-only du normalizer fourni.

Le dataset expose le même contrat d'itération que
:class:`coenergy.data.torch_dataset.ThermalSimulationDataset`
(``iter_batches``), avec la clé d'entrée ``"series"``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from coenergy.data.loader import load_batch
from coenergy.data.schema import (
    INPUT_LABELS,
    N_INPUT_CHANNELS,
    N_PER_BATCH,
    TARGET_LABELS,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
    T,
)

ALLOWED_BATCHES: tuple[int, ...] = tuple(sorted(TRAIN_BATCHES + VAL_BATCHES))
TRAIN_ALLOWED: frozenset[int] = frozenset(TRAIN_BATCHES)


class SeriesDatasetError(ValueError):
    """Données, split ou normalisation non conformes."""


def validate_allowed_batch_ids(batch_ids: Sequence[int]) -> list[int]:
    """Valide une liste de batches : uniquement train/validation (1–34).

    Raises:
        PermissionError: si un batch de test (35–40) est demandé.
        SeriesDatasetError: liste vide, doublons ou identifiants inconnus.
    """

    ids = [int(batch_id) for batch_id in batch_ids]
    if not ids:
        raise SeriesDatasetError("La liste de batchs est vide.")
    if len(ids) != len(set(ids)):
        raise SeriesDatasetError("Identifiants de batchs dupliqués.")
    forbidden = sorted(set(ids) & set(TEST_BATCHES))
    if forbidden:
        raise PermissionError(
            f"Batchs de test interdits : {forbidden}. "
            f"Le jeu de test {TEST_BATCHES} reste verrouillé."
        )
    unknown = sorted(set(ids) - set(ALLOWED_BATCHES))
    if unknown:
        raise SeriesDatasetError(
            f"Batchs non autorisés : {unknown}. "
            f"Autorisés : {ALLOWED_BATCHES[0]}..{ALLOWED_BATCHES[-1]}"
        )
    return sorted(ids)


def detect_layout(data_dir: str | Path) -> tuple[Path | None, Path | None]:
    """Retourne ``(train_dir, validation_dir)`` si le layout Kaggle est détecté.

    Si aucun sous-répertoire ``train``/``validation`` n'existe, retourne
    ``(None, None)`` : le layout plat est utilisé. Un sous-répertoire présent
    sans l'autre est refusé (configuration ambiguë).
    """

    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Répertoire de données introuvable : {root}")
    train_dir = root / "train"
    validation_dir = root / "validation"
    has_train = train_dir.is_dir()
    has_validation = validation_dir.is_dir()
    if has_train != has_validation:
        missing = "validation" if has_train else "train"
        raise SeriesDatasetError(
            f"Layout incomplet dans {root} : sous-répertoire '{missing}' manquant. "
            "Fournir soit un répertoire plat de batchs, soit train/ et validation/."
        )
    if has_train and has_validation:
        return train_dir, validation_dir
    return None, None


def resolve_batch_path(data_dir: str | Path, batch_id: int) -> Path:
    """Résout le chemin d'un batch autorisé (1–34) selon le layout détecté."""

    identifier = int(batch_id)
    if identifier not in ALLOWED_BATCHES:
        if identifier in TEST_BATCHES:
            raise PermissionError(
                f"Batch {identifier} appartient au jeu de test {TEST_BATCHES} : accès interdit."
            )
        raise SeriesDatasetError(f"Batch non autorisé : {identifier}.")

    root = Path(data_dir)
    train_dir, validation_dir = detect_layout(root)
    if train_dir is not None and validation_dir is not None:
        target_dir = train_dir if identifier in TRAIN_ALLOWED else validation_dir
    else:
        target_dir = root
    path = target_dir / f"batch_{identifier}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Batch {identifier} introuvable : {path}")
    return path


@dataclass
class _RawBatch:
    series: torch.Tensor
    targets_physical: dict[str, torch.Tensor]
    length: int


@dataclass
class _Partition:
    series: torch.Tensor
    targets: dict[str, torch.Tensor]
    targets_physical: dict[str, torch.Tensor]
    simulation_ids: torch.Tensor
    rows: torch.Tensor
    length: int


def _as_finite_float32(tensor: Any, name: str) -> torch.Tensor:
    values = torch.as_tensor(tensor).detach().cpu().to(torch.float32)
    if not torch.isfinite(values).all():
        nan_count = int(torch.isnan(values).sum())
        inf_count = int(torch.isinf(values).sum())
        raise SeriesDatasetError(f"{name} contient {nan_count} NaN et {inf_count} Inf.")
    return values


def extract_batch_arrays(
    batch: Any,
    batch_id: int,
    *,
    input_channels: int = N_INPUT_CHANNELS,
    sequence_length: int = T,
) -> _RawBatch:
    """Extrait séries brutes ``(N, 2, T)`` et cibles physiques d'un batch.

    Vérifie l'interface, les dimensions, la cohérence des longueurs et
    l'absence de NaN/Inf. Aucune transformation de valeurs.
    """

    if input_channels != N_INPUT_CHANNELS:
        raise SeriesDatasetError(
            f"Nombre de canaux attendu {N_INPUT_CHANNELS}, reçu {input_channels}."
        )
    required = ("HLC", "Hb", "CDT", "indoor_temperature", "indoor_U")
    missing = [name for name in required if not hasattr(batch, name)]
    if missing:
        raise SeriesDatasetError(f"Batch {batch_id} incomplet : attributs manquants {missing}.")

    temperature = _as_finite_float32(batch.indoor_temperature, f"T_int batch {batch_id}")
    power = _as_finite_float32(batch.indoor_U, f"U batch {batch_id}")
    if temperature.ndim != 2 or power.shape != temperature.shape:
        raise SeriesDatasetError(
            f"Dimensions T_int/U invalides pour le batch {batch_id} : "
            f"T_int={tuple(temperature.shape)}, U={tuple(power.shape)}."
        )
    n_rows, n_steps = temperature.shape
    if n_steps != sequence_length:
        raise SeriesDatasetError(
            f"Longueur temporelle invalide pour le batch {batch_id} : "
            f"{n_steps} ≠ {sequence_length}."
        )
    if n_rows == 0:
        raise SeriesDatasetError(f"Batch {batch_id} vide.")

    hb = _as_finite_float32(batch.Hb, f"Hb batch {batch_id}")
    cdt = _as_finite_float32(batch.CDT, f"CDT batch {batch_id}")
    hlc = _as_finite_float32(batch.HLC, f"HLC batch {batch_id}")
    if hb.shape != (n_rows, 2):
        raise SeriesDatasetError(
            f"Dimensions Hb invalides pour le batch {batch_id} : {tuple(hb.shape)}."
        )
    if cdt.shape != (n_rows, 3):
        raise SeriesDatasetError(
            f"Dimensions CDT invalides pour le batch {batch_id} : {tuple(cdt.shape)}."
        )
    if hlc.shape == (n_rows, 1):
        hlc = hlc.squeeze(1)
    if hlc.shape != (n_rows,):
        raise SeriesDatasetError(
            f"Dimensions HLC invalides pour le batch {batch_id} : {tuple(hlc.shape)}."
        )

    series = torch.stack([temperature, power], dim=1).contiguous()
    targets_physical = {
        "HLC": hlc.contiguous(),
        "HLC_mit": hb[:, 0].contiguous(),
        "HLC_ext": hb[:, 1].contiguous(),
        "tau_b": cdt[:, 0].contiguous(),
        "tau_n": cdt[:, 1].contiguous(),
        "tau_inf": cdt[:, 2].contiguous(),
    }
    return _RawBatch(series=series, targets_physical=targets_physical, length=int(n_rows))


def _normalization_tensors(
    normalization: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if not isinstance(normalization, dict):
        raise SeriesDatasetError("La normalisation doit être un dictionnaire.")
    for section in ("inputs", "targets"):
        if section not in normalization or not isinstance(normalization[section], dict):
            raise SeriesDatasetError(f"Section de normalisation manquante : {section}")

    input_means: list[float] = []
    input_scales: list[float] = []
    for channel in INPUT_LABELS:
        stats = normalization["inputs"].get(channel)
        if not isinstance(stats, dict) or "mean" not in stats:
            raise SeriesDatasetError(f"Statistiques d'entrée manquantes : {channel}")
        mean = float(stats["mean"])
        scale = float(stats.get("std", stats.get("scale", float("nan"))))
        if not (torch.isfinite(torch.tensor(mean)) and torch.isfinite(torch.tensor(scale))):
            raise SeriesDatasetError(f"Statistiques d'entrée non finies : {channel}")
        if scale <= 0:
            raise SeriesDatasetError(f"Échelle d'entrée nulle ou négative : {channel}")
        input_means.append(mean)
        input_scales.append(scale)

    target_means: dict[str, torch.Tensor] = {}
    target_stds: dict[str, torch.Tensor] = {}
    for target in TARGET_LABELS:
        stats = normalization["targets"].get(target)
        if not isinstance(stats, dict) or "mean" not in stats:
            raise SeriesDatasetError(f"Statistiques de cible manquantes : {target}")
        std = stats.get("std", stats.get("scale"))
        if std is None:
            raise SeriesDatasetError(f"Écart-type de cible manquant : {target}")
        mean_value = float(stats["mean"])
        std_value = float(std)
        if not (
            torch.isfinite(torch.tensor(mean_value)) and torch.isfinite(torch.tensor(std_value))
        ):
            raise SeriesDatasetError(f"Statistiques de cible non finies : {target}")
        if std_value <= 0:
            raise SeriesDatasetError(f"Écart-type de cible nul ou négatif : {target}")
        target_means[target] = torch.tensor(mean_value, dtype=torch.float32)
        target_stds[target] = torch.tensor(std_value, dtype=torch.float32)

    return (
        torch.tensor(input_means, dtype=torch.float32),
        torch.tensor(input_scales, dtype=torch.float32),
        target_means,
        target_stds,
    )


class SeriesSimulationDataset:
    """Dataset lazy par batch pour M2 : ``series (N, 2, 240)`` + cibles.

    Parameters
    ----------
    data_dir:
        Répertoire plat de batchs ou racine contenant ``train/`` et
        ``validation/``.
    batch_ids:
        Identifiants de train (1–28) ou validation (29–34). Tout batch de test
        lève ``PermissionError`` avant accès disque.
    normalization:
        Dictionnaire issu de :mod:`coenergy.data.series_normalization`
        (sections ``inputs`` et ``targets``).
    max_rows_per_batch:
        Plafonne le nombre de lignes lues par batch (smoke tests uniquement).
        ``None`` = toutes les lignes.
    """

    def __init__(
        self,
        data_dir: str | Path,
        batch_ids: Sequence[int],
        normalization: dict[str, Any],
        *,
        seed: int = 42,
        sequence_length: int = T,
        input_channels: int = N_INPUT_CHANNELS,
        max_rows_per_batch: int | None = None,
        row_selection: dict[int, Sequence[int]] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Répertoire de données introuvable : {self.data_dir}")
        self.batch_ids = validate_allowed_batch_ids(batch_ids)
        if sequence_length <= 0 or input_channels <= 0:
            raise SeriesDatasetError("sequence_length et input_channels doivent être > 0.")
        if max_rows_per_batch is not None and int(max_rows_per_batch) <= 0:
            raise SeriesDatasetError("max_rows_per_batch doit être > 0 ou None.")
        self.sequence_length = int(sequence_length)
        self.input_channels = int(input_channels)
        self.max_rows_per_batch = None if max_rows_per_batch is None else int(max_rows_per_batch)
        self.seed = int(seed)
        self.row_selection: dict[int, list[int]] | None = self._normalize_row_selection(
            row_selection
        )

        (
            self._input_mean,
            self._input_scale,
            self._target_mean,
            self._target_std,
        ) = _normalization_tensors(normalization)

        # Détection immédiate du layout (échoue tôt si ambigu) sans lire de batch.
        self.layout = "train_validation" if detect_layout(self.data_dir)[0] else "flat"

        self._cache_batch_id: int | None = None
        self._cache_partition: _Partition | None = None
        self._offsets: list[int] | None = None
        self._lengths: dict[int, int] = {}
        self._shuffle_generator = torch.Generator().manual_seed(self.seed)

    def _normalize_row_selection(
        self, row_selection: dict[int, Sequence[int]] | None
    ) -> dict[int, list[int]] | None:
        if row_selection is None:
            return None
        if not isinstance(row_selection, dict):
            raise SeriesDatasetError(
                "row_selection doit être un mapping batch_id -> indices de lignes."
            )
        normalized: dict[int, list[int]] = {}
        allowed = set(self.batch_ids)
        for raw_batch_id, raw_rows in row_selection.items():
            if not isinstance(raw_batch_id, int) or isinstance(raw_batch_id, bool):
                raise SeriesDatasetError("row_selection : batch_id doit être un entier.")
            batch_id = int(raw_batch_id)
            if batch_id not in allowed:
                raise SeriesDatasetError(
                    f"row_selection référence le batch {batch_id} hors de batch_ids={self.batch_ids}."
                )
            if raw_rows is None:
                raise SeriesDatasetError(f"row_selection vide (None) pour le batch {batch_id}.")
            rows = list(raw_rows)
            if any(not isinstance(row, int) or isinstance(row, bool) for row in rows):
                raise SeriesDatasetError(
                    f"row_selection du batch {batch_id} doit contenir uniquement des entiers."
                )
            if len(rows) != len(set(rows)):
                raise SeriesDatasetError(
                    f"row_selection du batch {batch_id} contient des doublons."
                )
            if any(row < 0 for row in rows):
                raise SeriesDatasetError(
                    f"row_selection du batch {batch_id} contient un indice négatif."
                )
            normalized[batch_id] = sorted(rows)
        if not normalized:
            return None
        return normalized

    # ------------------------------------------------------------------
    # Partitions
    # ------------------------------------------------------------------
    def _load_partition(self, batch_id: int) -> _Partition:
        if self._cache_batch_id == batch_id and self._cache_partition is not None:
            return self._cache_partition
        path = resolve_batch_path(self.data_dir, batch_id)
        batch = load_batch(batch_id, path.parent, allow_test=False)
        raw = extract_batch_arrays(
            batch,
            batch_id,
            input_channels=self.input_channels,
            sequence_length=self.sequence_length,
        )
        series = raw.series
        targets_physical = raw.targets_physical
        rows = torch.arange(raw.length, dtype=torch.int64)
        if self.row_selection is not None:
            selected = self.row_selection.get(batch_id, [])
            if selected:
                if selected[-1] >= raw.length:
                    raise SeriesDatasetError(
                        f"row_selection du batch {batch_id} dépasse sa longueur ({raw.length})."
                    )
                rows = torch.as_tensor(selected, dtype=torch.int64)
                series = series.index_select(0, rows)
                targets_physical = {
                    name: values.index_select(0, rows)
                    for name, values in targets_physical.items()
                }
            else:
                rows = rows[:0]
                series = series[:0]
                targets_physical = {name: values[:0] for name, values in targets_physical.items()}
        if self.max_rows_per_batch is not None:
            limit = min(self.max_rows_per_batch, int(series.shape[0]))
            series = series[:limit].contiguous()
            rows = rows[:limit].contiguous()
            targets_physical = {
                name: values[:limit].contiguous() for name, values in targets_physical.items()
            }
        length = int(series.shape[0])

        input_mean = self._input_mean.view(1, -1, 1)
        input_scale = self._input_scale.view(1, -1, 1)
        normalized_series = (series - input_mean) / input_scale
        if not torch.isfinite(normalized_series).all():
            raise SeriesDatasetError(f"Séries normalisées non finies pour le batch {batch_id}.")

        normalized_targets: dict[str, torch.Tensor] = {}
        for name in TARGET_LABELS:
            values = (targets_physical[name] - self._target_mean[name]) / self._target_std[name]
            if not torch.isfinite(values).all():
                raise SeriesDatasetError(f"Cible normalisée non finie : {name} batch {batch_id}.")
            normalized_targets[name] = values

        start = (batch_id - 1) * N_PER_BATCH
        ids = start + rows
        partition = _Partition(
            series=normalized_series,
            targets=normalized_targets,
            targets_physical=targets_physical,
            simulation_ids=ids,
            rows=rows,
            length=length,
        )
        self._cache_batch_id = batch_id
        self._cache_partition = partition
        return partition

    def _partition_length(self, batch_id: int) -> int:
        if batch_id not in self._lengths:
            self._lengths[batch_id] = self._load_partition(batch_id).length
        return self._lengths[batch_id]

    def _ensure_offsets(self) -> None:
        if self._offsets is not None:
            return
        offsets = [0]
        for batch_id in self.batch_ids:
            offsets.append(offsets[-1] + self._partition_length(batch_id))
        self._offsets = offsets

    # ------------------------------------------------------------------
    # Interface dataset
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        self._ensure_offsets()
        assert self._offsets is not None
        return self._offsets[-1]

    def __getitem__(self, index: int) -> dict[str, Any]:
        self._ensure_offsets()
        assert self._offsets is not None
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        for position, batch_id in enumerate(self.batch_ids):
            if index < self._offsets[position + 1]:
                partition = self._load_partition(batch_id)
                row = index - self._offsets[position]
                return {
                    "series": partition.series[row],
                    "targets": {name: partition.targets[name][row] for name in TARGET_LABELS},
                    "targets_physical": {
                        name: partition.targets_physical[name][row] for name in TARGET_LABELS
                    },
                    "batch_id": batch_id,
                    "row": int(partition.rows[row]),
                    "simulation_id": int(partition.simulation_ids[row]),
                }
        raise IndexError(index)

    def iter_batches(
        self,
        batch_size: int = 256,
        *,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Itère partition par partition sans concaténer le dataset."""

        if batch_size <= 0:
            raise ValueError("batch_size doit être > 0.")
        rng = generator if generator is not None else self._shuffle_generator

        batch_order = list(self.batch_ids)
        if shuffle:
            permutation = torch.randperm(len(batch_order), generator=rng).tolist()
            batch_order = [batch_order[index] for index in permutation]

        for batch_id in batch_order:
            partition = self._load_partition(batch_id)
            n_rows = partition.length
            indices = (
                torch.randperm(n_rows, generator=rng)
                if shuffle
                else torch.arange(n_rows, dtype=torch.int64)
            )
            for start in range(0, n_rows, batch_size):
                selected = indices[start : start + batch_size]
                yield {
                    "series": partition.series[selected],
                    "targets": {name: partition.targets[name][selected] for name in TARGET_LABELS},
                    "targets_physical": {
                        name: partition.targets_physical[name][selected] for name in TARGET_LABELS
                    },
                    "batch_id": torch.full((int(selected.numel()),), batch_id, dtype=torch.int64),
                    "row": partition.rows[selected],
                    "simulation_id": partition.simulation_ids[selected],
                }


__all__ = [
    "ALLOWED_BATCHES",
    "SeriesDatasetError",
    "SeriesSimulationDataset",
    "detect_layout",
    "extract_batch_arrays",
    "resolve_batch_path",
    "validate_allowed_batch_ids",
]
