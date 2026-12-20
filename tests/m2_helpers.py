"""Fixtures synthétiques pour les tests M2 (aucune donnée réelle lue)."""

from __future__ import annotations

from pathlib import Path

import torch

from coenergy.data.loader import ToSaveSimul
from coenergy.data.schema import SOLICITATION_FIELD_NAMES, T


def make_batch(
    n: int = 6,
    *,
    sequence_length: int = T,
    seed: int = 0,
    temperature_offset: float = 0.0,
    power_offset: float = 0.0,
) -> ToSaveSimul:
    """Petit batch synthétique conforme au format réel des ``.pt``."""

    generator = torch.Generator().manual_seed(seed)
    hb = torch.rand(n, 2, generator=generator) * 5.0 + 1.0
    cdt = torch.rand(n, 3, generator=generator) * 10.0 + 1.0
    hlc = hb.sum(dim=1)
    temperature = (
        torch.rand(n, sequence_length, generator=generator) * 2.0 + 5.0 + temperature_offset
    )
    power = torch.rand(n, sequence_length, generator=generator) * 500.0 + 1000.0 + power_offset
    solicitation = torch.zeros(n, len(SOLICITATION_FIELD_NAMES), dtype=torch.float32)
    return ToSaveSimul(
        HLC=hlc,
        Hb=hb,
        CDT=cdt,
        indoor_temperature=temperature,
        indoor_U=power,
        solicitation=solicitation,
        solicitation_field_names=list(SOLICITATION_FIELD_NAMES),
        Hb_labels=["HLC_mit", "HLC_ext"],
    )


def write_batches(directory: Path, batches: dict[int, ToSaveSimul]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for batch_id, obj in batches.items():
        torch.save(obj, directory / f"batch_{batch_id}.pt")
