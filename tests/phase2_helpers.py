"""Fixtures synthétiques partagées pour les tests de la Phase 2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from coenergy.data.schema import N_PER_BATCH, SOLICITATION_FIELD_NAMES, TARGET_LABELS
from coenergy.features.schema import FEATURE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_AVAILABLE = (PROJECT_ROOT / "Batchs" / "batch_1.pt").is_file()
requires_dataset = pytest.mark.skipif(
    not DATASET_AVAILABLE,
    reason="jeu de données local absent (Batchs/batch_1.pt)",
)

TARGET_MEANS = {
    "HLC": 10.0,
    "HLC_mit": 4.0,
    "HLC_ext": 6.0,
    "tau_b": 20.0,
    "tau_n": 8.0,
    "tau_inf": 12.0,
}
TARGET_STDS = {
    "HLC": 2.0,
    "HLC_mit": 1.0,
    "HLC_ext": 1.0,
    "tau_b": 4.0,
    "tau_n": 2.0,
    "tau_inf": 3.0,
}


def normalization_payload() -> dict:
    return {
        "inputs": {
            "T_int": {"mean": 5.0, "std": 1.0, "count": 1},
            "U": {"mean": 100.0, "std": 10.0, "count": 1},
        },
        "targets": {
            name: {"mean": TARGET_MEANS[name], "std": TARGET_STDS[name], "count": 1}
            for name in TARGET_LABELS
        },
        "features": {
            "reference": "standard_v001.json",
            "hash": "0" * 64,
            "feature_version": "features_30_v002",
            "columns": list(FEATURE_NAMES),
            "mean": [0.0] * len(FEATURE_NAMES),
            "scale": [1.0] * len(FEATURE_NAMES),
        },
    }


def write_parquet_partition(
    root: Path,
    batch_id: int,
    *,
    n: int = 4,
    nan_feature: bool = False,
) -> Path:
    """Écrit une petite partition normalized/part-batch_XX.parquet."""

    rows = []
    for index in range(n):
        hlc_mit = TARGET_MEANS["HLC_mit"] + 0.1 * index
        hlc_ext = TARGET_MEANS["HLC_ext"] + 0.2 * index
        row = {
            "simulation_id": (batch_id - 1) * N_PER_BATCH + index,
            "batch_id": batch_id,
            "split": "train" if batch_id <= 28 else "validation",
        }
        for position, name in enumerate(FEATURE_NAMES):
            row[name] = 0.01 * position + 0.001 * index
        row.update(
            {
                "HLC": hlc_mit + hlc_ext,
                "HLC_mit": hlc_mit,
                "HLC_ext": hlc_ext,
                "tau_b": TARGET_MEANS["tau_b"] + 0.3 * index,
                "tau_n": TARGET_MEANS["tau_n"] + 0.1 * index,
                "tau_inf": TARGET_MEANS["tau_inf"] + 0.2 * index,
            }
        )
        rows.append(row)

    if nan_feature:
        rows[0][FEATURE_NAMES[0]] = np.nan

    frame = pd.DataFrame(rows)
    directory = root / "normalized"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"part-batch_{batch_id:02d}.parquet"
    frame.to_parquet(path, index=False)
    return path


class FakeBatch:
    """Petit batch compatible avec les attributs de ``ToSaveSimul``."""

    def __init__(self, n: int = 4, t: int = 5) -> None:
        self.HLC = torch.tensor([10.0 + index for index in range(n)], dtype=torch.float32)
        hb_mit = torch.tensor([4.0 + 0.1 * index for index in range(n)], dtype=torch.float32)
        hb_ext = self.HLC - hb_mit
        self.Hb = torch.stack([hb_mit, hb_ext], dim=1)
        self.CDT = torch.stack(
            [
                torch.tensor([20.0 + 0.1 * index for index in range(n)], dtype=torch.float32),
                torch.tensor([8.0 + 0.1 * index for index in range(n)], dtype=torch.float32),
                torch.tensor([12.0 + 0.1 * index for index in range(n)], dtype=torch.float32),
            ],
            dim=1,
        )
        base = torch.linspace(5.0, 10.0, t, dtype=torch.float32)
        self.indoor_temperature = base.unsqueeze(0).repeat(n, 1)
        self.indoor_U = (
            torch.linspace(50.0, 150.0, t, dtype=torch.float32).unsqueeze(0).repeat(n, 1)
        )
        self.solicitation = torch.zeros((n, 12), dtype=torch.float32)
        self.Hb_labels = ["HLC_mit", "HLC_ext"]
        self.solicitation_field_names = list(SOLICITATION_FIELD_NAMES)
