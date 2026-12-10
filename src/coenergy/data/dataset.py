"""Dataset Parquet partitionné par batch : écriture atomique, reprise, relecture.

Structure produite ::

    <root>/
      raw/part-batch_01.parquet
      normalized/part-batch_01.parquet
      _SUCCESS/part-batch_01.json
      manifest.json

Un partition n'est considérée valide que si son marqueur existe, que le
SHA-256 du fichier correspond, que le nombre de lignes est exact et que les
versions (dataset / features) sont celles attendues.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from coenergy.config import PROJECT_ROOT

COMPRESSION = "snappy"
PARTITION_PREFIX = "part-batch_"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def partition_name(batch_id: int) -> str:
    return f"{PARTITION_PREFIX}{batch_id:02d}.parquet"


def partition_path(root: str | Path, batch_id: int, *, layer: str = "raw") -> Path:
    return Path(root) / layer / partition_name(batch_id)


def marker_path(root: str | Path, batch_id: int, *, layer: str = "raw") -> Path:
    return Path(root) / "_SUCCESS" / f"{layer}-part-batch_{batch_id:02d}.json"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_table_atomic(table: pa.Table, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    pq.write_table(table, temporary, compression=COMPRESSION)
    os.replace(temporary, destination)


def write_partition(
    frame: pd.DataFrame,
    root: str | Path,
    batch_id: int,
    *,
    layer: str = "raw",
    dataset_version: str,
    feature_version: str,
    extra_metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Écrit une partition puis son marqueur. Aucun fichier partiel ne subsiste."""

    destination = partition_path(root, batch_id, layer=layer)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = {
        b"batch_id": str(batch_id).encode(),
        b"dataset_version": dataset_version.encode(),
        b"feature_version": feature_version.encode(),
        b"layer": layer.encode(),
    }
    for key, value in (extra_metadata or {}).items():
        metadata[str(key).encode()] = str(value).encode()
    table = table.replace_schema_metadata(metadata)

    _write_table_atomic(table, destination)

    info = {
        "batch_id": batch_id,
        "layer": layer,
        "path": str(destination.relative_to(PROJECT_ROOT))
        if destination.is_relative_to(PROJECT_ROOT)
        else str(destination),
        "rows": int(table.num_rows),
        "columns": list(table.column_names),
        "size_bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "dataset_version": dataset_version,
        "feature_version": feature_version,
        "written_at": _utc_now(),
    }
    for key, value in (extra_metadata or {}).items():
        info[str(key)] = str(value)

    marker = marker_path(root, batch_id, layer=layer)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return info


def load_marker(root: str | Path, batch_id: int, *, layer: str = "raw") -> dict[str, Any] | None:
    path = marker_path(root, batch_id, layer=layer)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def is_partition_valid(
    root: str | Path,
    batch_id: int,
    *,
    dataset_version: str,
    feature_version: str,
    expected_rows: int,
    layer: str = "raw",
    verify_hash: bool = False,
) -> bool:
    """Vérifie qu'une partition peut être réutilisée sans recalcul."""

    path = partition_path(root, batch_id, layer=layer)
    if not path.is_file():
        return False
    marker = load_marker(root, batch_id, layer=layer)
    if marker is None:
        return False
    if marker.get("dataset_version") != dataset_version:
        return False
    if marker.get("feature_version") != feature_version:
        return False
    if marker.get("rows") != expected_rows:
        return False
    hash_ok = not verify_hash or marker.get("sha256") == sha256_file(path)
    return hash_ok


def read_partition(
    root: str | Path,
    batch_id: int,
    *,
    columns: list[str] | None = None,
    layer: str = "raw",
) -> pd.DataFrame:
    path = partition_path(root, batch_id, layer=layer)
    if not path.is_file():
        raise FileNotFoundError(f"Partition absente : {path}")
    table = pq.read_table(path, columns=columns)
    return table.to_pandas()


def iter_partitions(
    root: str | Path,
    batch_ids: list[int],
    *,
    columns: list[str] | None = None,
    layer: str = "raw",
) -> Iterator[tuple[int, pd.DataFrame]]:
    for batch_id in batch_ids:
        yield batch_id, read_partition(root, batch_id, columns=columns, layer=layer)


def write_manifest(root: str | Path, manifest: dict[str, Any]) -> Path:
    destination = Path(root) / "manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return destination


def build_manifest(
    root: str | Path,
    batch_ids: list[int],
    *,
    dataset_version: str,
    feature_version: str,
    layer: str = "raw",
) -> dict[str, Any]:
    """Manifeste d'un dataset Parquet (partitions + hash agrégé)."""

    entries = []
    for batch_id in batch_ids:
        path = partition_path(root, batch_id, layer=layer)
        if not path.is_file():
            continue
        entries.append(
            {
                "batch_id": batch_id,
                "path": str(path.relative_to(PROJECT_ROOT))
                if path.is_relative_to(PROJECT_ROOT)
                else str(path),
                "rows": int(pq.ParquetFile(path).metadata.num_rows),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    canonical = "\n".join(f"{entry['batch_id']}:{entry['sha256']}" for entry in entries)
    return {
        "manifest_version": "1.0",
        "layer": layer,
        "dataset_version": dataset_version,
        "feature_version": feature_version,
        "generated_at": _utc_now(),
        "n_partitions": len(entries),
        "n_rows": sum(entry["rows"] for entry in entries),
        "aggregate_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "partitions": entries,
    }


__all__ = [
    "COMPRESSION",
    "build_manifest",
    "is_partition_valid",
    "iter_partitions",
    "load_marker",
    "marker_path",
    "partition_path",
    "read_partition",
    "sha256_file",
    "write_manifest",
    "write_partition",
]
