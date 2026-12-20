"""Échantillonnage déterministe dans le split interne 1–28 (P2)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from coenergy.data.internal_splits import (
    _batch_lengths_from_manifest,
    selection_from_manifest_with_data,
    validate_internal_split,
)


class SamplingError(ValueError):
    """Plan d'échantillonnage invalide ou tentative d'accès hors 1–28."""


@dataclass(frozen=True)
class SamplingPlan:
    split_manifest_hash: str
    split_version: str
    seed: int
    sample_size: int
    available_rows: int
    keys: tuple[dict[str, int], ...]
    selection_note: str = "validation interne 1–28 ; aucun batch 29–40"

    def as_dict(self) -> dict[str, Any]:
        return {
            "split_manifest_hash": self.split_manifest_hash,
            "split_version": self.split_version,
            "seed": int(self.seed),
            "sample_size": int(self.sample_size),
            "available_rows": int(self.available_rows),
            "keys": [dict(item) for item in self.keys],
            "selection_note": self.selection_note,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }


def _key_order(seed: int, batch_id: int, row: int) -> str:
    payload = f"{int(seed)}:{int(batch_id)}:{int(row)}".encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def deterministic_sample(
    keys: Sequence[Mapping[str, int] | tuple[int, int]],
    *,
    sample_size: int,
    seed: int = 42,
) -> tuple[dict[str, int], ...]:
    """Sélectionne ``sample_size`` clés par hash déterministe (aucun RNG système)."""

    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size <= 0:
        raise SamplingError("sample_size doit être un entier > 0.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise SamplingError("seed doit être un entier >= 0.")
    normalized: list[tuple[int, int]] = []
    for item in keys:
        if isinstance(item, Mapping):
            batch_id, row = int(item["batch_id"]), int(item["row"])
        else:
            batch_id, row = int(item[0]), int(item[1])
        if batch_id in range(35, 41):
            raise SamplingError(f"Batch de test {batch_id} interdit.")
        if batch_id not in range(1, 29):
            raise SamplingError(f"Batch {batch_id} hors 1–28.")
        if row < 0:
            raise SamplingError("row doit être >= 0.")
        normalized.append((batch_id, row))
    if len(set(normalized)) != len(normalized):
        raise SamplingError("Clés dupliquées dans le tirage.")
    if sample_size > len(normalized):
        raise SamplingError(
            f"sample_size={sample_size} dépasse les {len(normalized)} lignes disponibles."
        )
    ordered = sorted(
        normalized, key=lambda item: (_key_order(seed, item[0], item[1]), item[0], item[1])
    )
    return tuple(
        {"batch_id": batch_id, "row": row}
        for batch_id, row in sorted(ordered[:sample_size])
    )


def sample_internal_validation(
    split_manifest: Mapping[str, Any],
    data_dir: str | Path | None,
    *,
    sample_size: int,
    seed: int = 42,
) -> SamplingPlan:
    """Construit un plan d'échantillonnage sur la validation interne du manifeste."""

    validate_internal_split(split_manifest)
    manifest = dict(split_manifest)
    _, val_selection = selection_from_manifest_with_data(manifest, data_dir) if data_dir is not None else (None, None)
    lengths = _batch_lengths_from_manifest(manifest)
    keys: list[tuple[int, int]] = []
    if manifest["strategy"] == "batch_holdout":
        val_batches = manifest.get("val_batch_ids") or []
        if set(val_batches) & set(range(35, 41)):
            raise SamplingError("Batch de test détecté dans val_batch_ids.")
        for batch_id in val_batches:
            keys.extend((int(batch_id), row) for row in range(int(lengths[int(batch_id)])))
    elif manifest["strategy"] == "row_random":
        if val_selection is None:
            from coenergy.data.internal_splits import row_selection_from_manifest

            val_selection = row_selection_from_manifest(manifest, "validation") or {}
        for batch_id, rows in val_selection.items():
            keys.extend((int(batch_id), int(row)) for row in rows)
    else:
        if val_selection is None:
            raise SamplingError(
                "solicitation_regime exige data_dir pour reconstruire les lignes de validation."
            )
        for batch_id, rows in val_selection.items():
            keys.extend((int(batch_id), int(row)) for row in rows)
    if any(batch_id in range(35, 41) or batch_id not in range(1, 29) for batch_id, _ in keys):
        raise SamplingError("Clé d'échantillon hors split interne 1–28.")
    chosen = deterministic_sample(keys, sample_size=sample_size, seed=seed)
    return SamplingPlan(
        split_manifest_hash=str(manifest["hash"]),
        split_version=str(manifest["split_version"]),
        seed=int(seed),
        sample_size=int(sample_size),
        available_rows=len(keys),
        keys=chosen,
    )


__all__ = [
    "SamplingError",
    "SamplingPlan",
    "deterministic_sample",
    "sample_internal_validation",
]
