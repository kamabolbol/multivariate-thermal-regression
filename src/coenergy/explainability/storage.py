"""Stockage progressif JSONL + NPZ avec reprise des explications (P2)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from coenergy.explainability.contracts import ExplanationContractError


class ExplanationStoreError(RuntimeError):
    """Stockage d'explications incohérent ou incomplet."""


class ExplanationStore:
    """Un run = un dossier ; reprise par index d'échantillon/cible/méthode."""

    def __init__(self, root: str | Path, *, run_id: str) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ExplanationStoreError("run_id manquant.")
        self.root = Path(root) / run_id
        self.run_id = run_id
        self.chunks_dir = self.root / "chunks"
        self.records_path = self.root / "explanations.jsonl"
        self.manifest_path = self.root / "manifest.json"

    def initialize(self, metadata: Mapping[str, Any]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing.get("run_id") != self.run_id:
                raise ExplanationStoreError("Manifeste existant avec un run_id différent.")
            return self.manifest_path
        payload = {"run_id": self.run_id, **dict(metadata)}
        self.manifest_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return self.manifest_path

    def completed_keys(self) -> set[tuple[Any, ...]]:
        if not self.records_path.is_file():
            return set()
        completed: set[tuple[Any, ...]] = set()
        with self.records_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                completed.add(
                    (
                        int(record["sample_index"]),
                        str(record["target"]),
                        str(record["method"]),
                    )
                )
        return completed

    def append_sample(
        self,
        *,
        sample_index: int,
        key: Mapping[str, int],
        target: str,
        method: str,
        attribution: np.ndarray,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Écrit un chunk NPZ atomique puis une ligne JSONL (reprise)."""

        if not isinstance(sample_index, int) or isinstance(sample_index, bool) or sample_index < 0:
            raise ExplanationStoreError("sample_index invalide.")
        if not isinstance(key, Mapping) or "batch_id" not in key or "row" not in key:
            raise ExplanationStoreError("key doit contenir batch_id et row.")
        if int(key["batch_id"]) in range(35, 41):
            raise ExplanationStoreError("Batch de test interdit dans le stockage.")
        values = np.asarray(attribution, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ExplanationStoreError("Attribution non finie : stockage refusé.")
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        chunk_name = f"sample_{sample_index:06d}_{method}_{target}.npz".replace("/", "_")
        chunk_path = self.chunks_dir / chunk_name
        temporary = chunk_path.with_suffix(".npz.tmp")
        # np.savez apposerait .npz à un chemin .tmp : utiliser un descripteur.
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, attribution=values)
        os.replace(temporary, chunk_path)
        record = {
            "sample_index": int(sample_index),
            "key": {"batch_id": int(key["batch_id"]), "row": int(key["row"])},
            "target": str(target),
            "method": str(method),
            "chunk": str(chunk_path.relative_to(self.root)),
            "shape": list(values.shape),
            "dtype": str(values.dtype),
            "extra": dict(extra or {}),
        }
        with self.records_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return chunk_path

    def load_records(self) -> list[dict[str, Any]]:
        if not self.records_path.is_file():
            return []
        records: list[dict[str, Any]] = []
        with self.records_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        return records

    def load_attribution(self, record: Mapping[str, Any]) -> np.ndarray:
        path = self.root / str(record["chunk"])
        if not path.is_file():
            raise ExplanationStoreError(f"Chunk manquant : {path}")
        with np.load(path) as payload:
            if "attribution" not in payload:
                raise ExplanationStoreError(f"Chunk sans clé attribution : {path}")
            values = np.asarray(payload["attribution"], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ExplanationStoreError(f"Chunk non fini : {path}")
        return values

    def assert_complete(self, expected: Sequence[tuple[int, str, str]]) -> None:
        completed = self.completed_keys()
        missing = [tuple(item) for item in expected if tuple(item) not in completed]
        if missing:
            raise ExplanationStoreError(f"Explications manquantes : {len(missing)} (ex. {missing[:3]}).")
        for record in self.load_records():
            if not (self.root / str(record["chunk"])).is_file():
                raise ExplanationStoreError(f"Chunk référencé absent : {record['chunk']}")

    def summary(self) -> dict[str, Any]:
        records = self.load_records()
        manifest = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.is_file()
            else {}
        )
        return {
            "run_id": self.run_id,
            "root": str(self.root),
            "n_records": len(records),
            "manifest_present": self.manifest_path.is_file(),
            "manifest": manifest,
            "records": records,
        }


def aggregate_channel(attribution: Any) -> dict[str, float]:
    """Agrège une attribution canonique ``(2, 240)`` par canal."""

    values = np.asarray(attribution, dtype=np.float64)
    if values.ndim == 3:
        values = values.mean(axis=0)
    if values.ndim != 2 or values.shape[0] != 2:
        raise ExplanationContractError("Attribution attendue (2, 240) ou (B, 2, 240).")
    return {
        "T_int_sum": float(np.sum(values[0])),
        "T_int_abs_sum": float(np.sum(np.abs(values[0]))),
        "U_sum": float(np.sum(values[1])),
        "U_abs_sum": float(np.sum(np.abs(values[1]))),
    }


def aggregate_windows(attribution: Any, *, window_size: int = 10) -> list[dict[str, float]]:
    """Agrège une attribution canonique ``(2, 240)`` par fenêtres temporelles."""

    values = np.asarray(attribution, dtype=np.float64)
    if values.ndim == 3:
        values = values.mean(axis=0)
    if values.ndim != 2 or values.shape[0] != 2:
        raise ExplanationContractError("Attribution attendue (2, 240) ou (B, 2, 240).")
    if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size <= 0:
        raise ExplanationContractError("window_size doit être un entier > 0.")
    windows: list[dict[str, float]] = []
    length = values.shape[1]
    for start in range(0, length, window_size):
        stop = min(start + window_size, length)
        block = values[:, start:stop]
        windows.append(
            {
                "start": int(start),
                "stop": int(stop),
                "T_int_mean": float(np.mean(block[0])),
                "U_mean": float(np.mean(block[1])),
                "T_int_abs_mean": float(np.mean(np.abs(block[0]))),
                "U_abs_mean": float(np.mean(np.abs(block[1]))),
            }
        )
    return windows


__all__ = [
    "ExplanationStore",
    "ExplanationStoreError",
    "aggregate_channel",
    "aggregate_windows",
]
