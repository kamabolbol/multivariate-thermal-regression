"""Manifeste et versionnement des données CoEnergy.

Objectif : rendre chaque batch **identifiable** et chaque run **reproductible**.

Le manifeste décrit les fichiers réellement présents sans jamais inventer de
métadonnée. Les batchs de test (35–40) restent **verrouillés** pendant les
Sprints 1 et 2 : leur empreinte SHA-256 et leur taille sont enregistrées, mais
leurs dimensions ne sont pas inspectées (``validation_status =
"not_run_test_locked"``, champs de forme à ``null``).

Format de fichier : JSON UTF-8, stable et diff-able.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from coenergy.config import PROJECT_ROOT
from coenergy.data.loader import batch_path, load_batch
from coenergy.data.paths import partition_path
from coenergy.data.schema import (
    BATCH_DIR,
    CDT_LABELS,
    HB_LABELS,
    N_BATCHES,
    N_PER_BATCH,
    SOLICITATION_FIELD_NAMES,
    TARGET_LABELS,
    TEST_BATCHES,
    T,
)
from coenergy.data.validation import BatchValidationError, validate_batch_report

MANIFEST_VERSION = "1.0"
FORMAT_TORCH_PICKLE = "torch-pickle"
DEFAULT_MANIFESTS_DIR = PROJECT_ROOT / "data" / "manifests"
DEFAULT_MANIFEST_PATH = DEFAULT_MANIFESTS_DIR / "dataset_manifest.json"

_TENSOR_ATTRIBUTES = (
    "HLC",
    "Hb",
    "CDT",
    "indoor_temperature",
    "indoor_U",
    "solicitation",
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Calcule le SHA-256 d'un fichier par blocs (mémoire constante)."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:  # fichier hors du projet
        return str(path.resolve())


def _tensor_metadata(batch: Any) -> tuple[dict[str, list[int]], dict[str, str]]:
    shapes: dict[str, list[int]] = {}
    dtypes: dict[str, str] = {}
    for attribute in _TENSOR_ATTRIBUTES:
        tensor = getattr(batch, attribute)
        shapes[attribute] = [int(dimension) for dimension in tensor.shape]
        dtypes[attribute] = str(tensor.dtype)
    return shapes, dtypes


def describe_batch(
    batch_id: int,
    *,
    dataset_version: str,
    batch_dir: str | Path = BATCH_DIR,
    allow_test: bool = False,
    validate: bool = True,
) -> dict[str, Any]:
    """Décrit un batch : fichier, hash, et — si autorisé — contenu.

    Parameters
    ----------
    allow_test:
        Autorise l'inspection du contenu des batchs 35–40. Faux par défaut :
        le manifeste ne contient alors que les métadonnées de fichier.
    validate:
        Lance la validation physique complète (uniquement si le contenu est
        inspecté).
    """

    path = batch_path(batch_id, batch_dir)
    entry: dict[str, Any] = {
        "batch_id": batch_id,
        "filename": path.name,
        "path": _relative(path),
        "size_bytes": path.stat().st_size,
        "format": FORMAT_TORCH_PICKLE,
        "sha256": sha256_file(path),
        "dataset_version": dataset_version,
        "discovered_at": _utc_now(),
        "inspected": False,
        "n_simulations": None,
        "n_timesteps": None,
        "tensor_shapes": None,
        "tensor_dtypes": None,
        "target_labels": TARGET_LABELS,
        "hb_labels": HB_LABELS,
        "cdt_labels": CDT_LABELS,
        "validation_status": None,
        "validation_errors": [],
    }

    if batch_id in TEST_BATCHES and not allow_test:
        entry["validation_status"] = "not_run_test_locked"
        return entry

    batch = load_batch(batch_id, batch_dir, allow_test=allow_test)
    shapes, dtypes = _tensor_metadata(batch)
    entry.update(
        inspected=True,
        n_simulations=int(batch.HLC.shape[0]),
        n_timesteps=int(batch.indoor_temperature.shape[1]),
        tensor_shapes=shapes,
        tensor_dtypes=dtypes,
        solicitation_fields=list(batch.solicitation_field_names),
    )

    if not validate:
        entry["validation_status"] = "not_run"
        return entry

    try:
        report = validate_batch_report(batch, name=f"batch_{batch_id}")
    except BatchValidationError as exc:
        entry["validation_status"] = "invalid"
        entry["validation_errors"] = list(exc.issues)
        return entry

    entry["validation_status"] = "validated"
    entry["validation"] = {
        "constraint_max_abs_error": report.constraint_max_abs_error,
        "nan_count": report.nan_count,
        "inf_count": report.inf_count,
        "hlc_min": report.hlc_min,
        "hlc_max": report.hlc_max,
        "hb_min": report.hb_min,
        "cdt_min": report.cdt_min,
        "u_min": report.u_min,
        "u_max": report.u_max,
        "t_int_min": report.t_int_min,
        "t_int_max": report.t_int_max,
    }
    return entry


def aggregate_sha256(entries: list[dict[str, Any]]) -> str:
    """Hash déterministe de l'ensemble du dataset (indépendant de l'ordre)."""

    canonical = "\n".join(
        f"{entry['batch_id']}:{entry['sha256']}"
        for entry in sorted(entries, key=lambda e: e["batch_id"])
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_dataset_manifest(
    batch_ids: list[int] | None = None,
    *,
    dataset_version: str,
    batch_dir: str | Path = BATCH_DIR,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Construit le manifeste complet d'un ensemble de batchs."""

    ids = list(batch_ids) if batch_ids is not None else list(range(1, N_BATCHES + 1))
    if not ids:
        raise ValueError("Aucun batch demandé.")
    duplicates = sorted({batch_id for batch_id in ids if ids.count(batch_id) > 1})
    if duplicates:
        raise ValueError(f"Batchs demandés plusieurs fois : {duplicates}")

    entries = [
        describe_batch(
            batch_id,
            dataset_version=dataset_version,
            batch_dir=batch_dir,
            allow_test=allow_test,
        )
        for batch_id in ids
    ]
    inspected = [entry for entry in entries if entry["inspected"]]
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset_version": dataset_version,
        "generated_at": _utc_now(),
        "project_root": str(PROJECT_ROOT),
        "batch_dir": _relative(Path(batch_dir)),
        "n_batches_listed": len(entries),
        "n_batches_inspected": len(inspected),
        "n_simulations_inspected": sum(entry["n_simulations"] for entry in inspected),
        "n_simulations_declared_per_batch": N_PER_BATCH,
        "n_timesteps": T,
        "target_labels": TARGET_LABELS,
        "hb_labels": HB_LABELS,
        "cdt_labels": CDT_LABELS,
        "solicitation_fields": SOLICITATION_FIELD_NAMES,
        "aggregate_sha256": aggregate_sha256(entries),
        "batches": entries,
    }


def build_partition_manifest(
    root: str | Path,
    batch_ids: list[int],
    *,
    dataset_version: str,
    feature_version: str,
    layer: str = "raw",
) -> dict[str, Any]:
    """Manifeste d'une couche Parquet (partitions + hash agrégé canonique).

    Le hash agrégé est calculé par :func:`aggregate_sha256`, qui trie les
    entrées par ``batch_id`` : deux ordres d'entrée produisent le même hash.
    """

    # ``partition_path`` provient de ``coenergy.data.paths`` (module feuille) :
    # aucun cycle avec ``coenergy.data.dataset``.

    entries: list[dict[str, Any]] = []
    for batch_id in batch_ids:
        path = partition_path(root, batch_id, layer=layer)
        if not path.is_file():
            continue
        entries.append(
            {
                "batch_id": int(batch_id),
                "path": _relative(path),
                "rows": int(pq.ParquetFile(path).metadata.num_rows),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "manifest_version": MANIFEST_VERSION,
        "layer": layer,
        "dataset_version": dataset_version,
        "feature_version": feature_version,
        "generated_at": _utc_now(),
        "n_partitions": len(entries),
        "n_rows": sum(entry["rows"] for entry in entries),
        "aggregate_sha256": aggregate_sha256(entries),
        "partitions": entries,
    }


def write_manifest(manifest: dict[str, Any], path: str | Path = DEFAULT_MANIFEST_PATH) -> Path:
    """Écrit le manifeste en JSON UTF-8 (crée les parents)."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_manifest(path: str | Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Charge un manifeste JSON et vérifie ses clés de premier niveau."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Manifeste introuvable : {source}")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    required = ("manifest_version", "dataset_version", "aggregate_sha256", "batches")
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"Manifeste incomplet ({source}) : clés manquantes {missing}")
    return manifest


def verify_manifest(
    manifest: dict[str, Any],
    *,
    check_hashes: bool = False,
) -> list[str]:
    """Vérifie qu'un manifeste correspond toujours au disque.

    Returns:
        Liste de problèmes (vide si tout est conforme).
    """

    problems: list[str] = []
    for entry in manifest.get("batches", []):
        path = PROJECT_ROOT / entry["path"]
        if not path.is_file():
            problems.append(f"batch {entry['batch_id']} : fichier absent ({entry['path']})")
            continue
        size = path.stat().st_size
        if size != entry["size_bytes"]:
            problems.append(
                f"batch {entry['batch_id']} : taille {size} ≠ manifeste {entry['size_bytes']}"
            )
        if check_hashes and sha256_file(path) != entry["sha256"]:
            problems.append(f"batch {entry['batch_id']} : SHA-256 divergent")
    return problems


__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "MANIFEST_VERSION",
    "aggregate_sha256",
    "build_dataset_manifest",
    "build_partition_manifest",
    "describe_batch",
    "load_manifest",
    "sha256_file",
    "verify_manifest",
    "write_manifest",
]
