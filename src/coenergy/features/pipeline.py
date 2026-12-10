"""Construction d'une partition de features pour un batch.

Le calcul est fait par blocs (``chunk_size``) pour borner la mémoire : un
batch de 50 000 simulations n'est jamais matérialisé en entier sous forme de
tenseurs intermédiaires.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from coenergy.data.loader import load_batch
from coenergy.data.schema import N_PER_BATCH, TARGET_LABELS
from coenergy.data.splits import split_for_batch
from coenergy.data.validation import validate_batch
from coenergy.features.extraction import extract_features
from coenergy.features.schema import FEATURE_NAMES

DEFAULT_CHUNK_SIZE = 8192
ID_COLUMNS = ("simulation_id", "batch_id", "split")
TARGET_COLUMNS = tuple(TARGET_LABELS)
FEATURE_COLUMNS = FEATURE_NAMES
DATASET_COLUMNS = ID_COLUMNS + FEATURE_COLUMNS + TARGET_COLUMNS


class FeaturePipelineError(RuntimeError):
    """Partition invalide : lignes, colonnes ou valeurs non conformes."""


@dataclass(frozen=True)
class PartitionResult:
    batch_id: int
    rows: int
    frame: pd.DataFrame


def simulation_ids(batch_id: int, count: int) -> np.ndarray:
    """Identifiants globaux déterministes : ``(batch-1) * 50000 + index``."""

    start = (batch_id - 1) * N_PER_BATCH
    return np.arange(start, start + count, dtype=np.int64)


def _targets_frame(batch) -> dict[str, np.ndarray]:
    hb = batch.Hb.detach().cpu().numpy()
    cdt = batch.CDT.detach().cpu().numpy()
    return {
        "HLC": batch.HLC.detach().cpu().numpy().astype(np.float32),
        "HLC_mit": hb[:, 0].astype(np.float32),
        "HLC_ext": hb[:, 1].astype(np.float32),
        "tau_b": cdt[:, 0].astype(np.float32),
        "tau_n": cdt[:, 1].astype(np.float32),
        "tau_inf": cdt[:, 2].astype(np.float32),
    }


def build_batch_frame(
    batch_id: int,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    batch_dir: str | Path | None = None,
    allow_test: bool = False,
    validate: bool = True,
) -> PartitionResult:
    """Charge un batch, calcule les 30 features et retourne la partition.

    Raises:
        FeaturePipelineError: si la partition produite n'est pas conforme.
        PermissionError: si ``batch_id`` est un batch de test non autorisé.
    """

    if chunk_size <= 0:
        raise ValueError(f"chunk_size doit être > 0, reçu {chunk_size}")

    batch = (
        load_batch(batch_id, batch_dir, allow_test=allow_test)
        if batch_dir
        else load_batch(batch_id, allow_test=allow_test)
    )
    if validate:
        validate_batch(batch, name=f"batch_{batch_id}")

    temperature = batch.indoor_temperature
    power = batch.indoor_U
    n_simulations = int(temperature.shape[0])

    parts: dict[str, list[np.ndarray]] = {name: [] for name in FEATURE_NAMES}
    for start in range(0, n_simulations, chunk_size):
        stop = min(start + chunk_size, n_simulations)
        features = extract_features(temperature[start:stop], power[start:stop])
        for name in FEATURE_NAMES:
            parts[name].append(features[name].cpu().numpy())

    data: dict[str, np.ndarray] = {
        "simulation_id": simulation_ids(batch_id, n_simulations),
        "batch_id": np.full(n_simulations, batch_id, dtype=np.int32),
        "split": np.full(n_simulations, split_for_batch(batch_id), dtype=object),
    }
    for name in FEATURE_NAMES:
        data[name] = np.concatenate(parts[name]).astype(np.float32, copy=False)
    data.update(_targets_frame(batch))

    frame = pd.DataFrame(data)

    if len(frame) != n_simulations:
        raise FeaturePipelineError(f"batch {batch_id}: {len(frame)} lignes ≠ {n_simulations}")
    missing = [column for column in DATASET_COLUMNS if column not in frame.columns]
    if missing:
        raise FeaturePipelineError(f"batch {batch_id}: colonnes manquantes {missing}")

    feature_values = frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    if not np.isfinite(feature_values).all():
        nan_count = int(np.isnan(feature_values).sum())
        inf_count = int(np.isinf(feature_values).sum())
        bad_rows = np.unique(np.argwhere(~np.isfinite(feature_values))[:, 0])[:20]
        bad_ids = frame["simulation_id"].to_numpy()[bad_rows].tolist()
        raise FeaturePipelineError(
            f"batch {batch_id}: features non finies (NaN={nan_count}, Inf={inf_count}) — "
            f"simulation_id concernés (max 20) : {bad_ids}"
        )

    return PartitionResult(batch_id=batch_id, rows=len(frame), frame=frame)


__all__ = [
    "DATASET_COLUMNS",
    "DEFAULT_CHUNK_SIZE",
    "FEATURE_COLUMNS",
    "ID_COLUMNS",
    "TARGET_COLUMNS",
    "FeaturePipelineError",
    "PartitionResult",
    "build_batch_frame",
    "simulation_ids",
]
