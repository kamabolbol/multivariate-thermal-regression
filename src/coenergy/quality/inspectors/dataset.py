"""Inspecteur d'integrite des datasets Parquet raw et normalized."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from coenergy.data.manifest import sha256_file
from coenergy.data.paths import marker_path, partition_path
from coenergy.data.schema import (
    CONSTRAINT_TOLERANCE,
    N_PER_BATCH,
    TARGET_LABELS,
    TEST_BATCHES,
)
from coenergy.data.splits import split_for_batch
from coenergy.features.pipeline import DATASET_COLUMNS, simulation_ids
from coenergy.features.schema import FEATURE_NAMES
from coenergy.quality.inspectors.base import QualityInspector, Timer
from coenergy.quality.types import Domain, InspectionReport

ID_COLUMNS = ("simulation_id", "batch_id", "split")
FEATURE_COLUMNS = tuple(FEATURE_NAMES)
TARGET_COLUMNS = tuple(TARGET_LABELS)
LAYER_MANIFESTS = {"raw": "manifest.json", "normalized": "normalized_manifest.json"}


class DatasetIntegrityInspector(QualityInspector):
    """Controle les partitions, les identifiants, les manifestes et l'alignement."""

    domain = Domain.DATASET

    def inspect(
        self,
        root: str | Path,
        batch_ids: Sequence[int],
        *,
        layers: Sequence[str] = ("raw", "normalized"),
        expected_rows: int = N_PER_BATCH,
        verify_hashes: bool = False,
        compare_layers: bool = True,
    ) -> InspectionReport:
        timer = Timer()
        root = Path(root)
        requested = [int(batch_id) for batch_id in batch_ids]
        test_ids = [batch_id for batch_id in requested if batch_id in TEST_BATCHES]
        results = []
        if test_ids:
            results.append(
                self.fail(
                    "DS-008",
                    observed={"requested_test_batches": test_ids},
                    message="Inspection du jeu de test interdite.",
                    affected={"batches": test_ids},
                )
            )
        authorized = [batch_id for batch_id in requested if batch_id not in TEST_BATCHES]
        layer = str(layers[0]) if layers else "raw"
        dataset_version = self.project_config.data.dataset_version
        feature_version = self.project_config.features.feature_version

        records: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in layers}
        unreadable: dict[str, dict[int, str]] = {name: {} for name in layers}
        schema_issues: dict[str, dict[int, list[str]]] = {name: {} for name in layers}
        dtype_issues_map: dict[str, dict[int, list[str]]] = {name: {} for name in layers}
        missing_ids: dict[str, dict[int, int]] = {name: {} for name in layers}
        duplicate_ids: dict[str, dict[int, int]] = {name: {} for name in layers}
        row_mismatch: dict[str, dict[int, dict[str, int]]] = {name: {} for name in layers}
        metadata_issues: dict[str, dict[int, list[str]]] = {name: {} for name in layers}
        split_issues: dict[str, dict[int, str]] = {name: {} for name in layers}
        target_issues: dict[str, dict[int, list[str]]] = {name: {} for name in layers}
        order_issues: dict[str, dict[int, str]] = {name: {} for name in layers}

        for layer_name in layers:
            for batch_id in authorized:
                path = partition_path(root, batch_id, layer=layer_name)
                marker = marker_path(root, batch_id, layer=layer_name)
                if not path.is_file():
                    unreadable[layer_name][batch_id] = f"partition absente: {path}"
                    continue
                try:
                    pq.ParquetFile(path)
                except Exception as exc:  # noqa: BLE001
                    unreadable[layer_name][batch_id] = f"{type(exc).__name__}: {exc}"
                    continue

                table = pq.read_table(path)
                columns = list(table.column_names)
                expected_columns = list(DATASET_COLUMNS)
                if columns != expected_columns:
                    schema_issues[layer_name][batch_id] = [
                        f"colonnes: {columns} != {expected_columns}"
                    ]
                dtype_issues = _dtype_issues(table.schema)
                if dtype_issues:
                    dtype_issues_map[layer_name][batch_id] = dtype_issues

                rows = int(table.num_rows)
                if rows != expected_rows:
                    row_mismatch[layer_name][batch_id] = {
                        "observed": rows,
                        "expected": expected_rows,
                    }

                ids = table.column("simulation_id").to_numpy(zero_copy_only=False)
                expected_ids = simulation_ids(batch_id, expected_rows)
                if rows != expected_rows:
                    expected_ids = expected_ids[: min(rows, expected_rows)]
                missing = np.setdiff1d(expected_ids, ids, assume_unique=False)
                duplicates = int(rows - np.unique(ids).size)
                if missing.size:
                    missing_ids[layer_name][batch_id] = int(missing.size)
                if duplicates:
                    duplicate_ids[layer_name][batch_id] = duplicates
                if ids.size and not np.all(np.diff(ids) > 0):
                    order_issues[layer_name][batch_id] = "simulation_id non strictement croissant"

                batch_values = table.column("batch_id").to_numpy(zero_copy_only=False)
                split_values = table.column("split").to_pylist()
                expected_split = split_for_batch(batch_id)
                if not np.all(batch_values == batch_id):
                    split_issues[layer_name][batch_id] = "batch_id incoherent"
                elif any(value != expected_split for value in split_values):
                    split_issues[layer_name][batch_id] = f"split attendu {expected_split}"

                metadata = table.schema.metadata or {}
                required_metadata = {
                    "batch_id": str(batch_id),
                    "dataset_version": dataset_version,
                    "feature_version": feature_version,
                    "layer": layer_name,
                }
                absent = [
                    key
                    for key, expected in required_metadata.items()
                    if metadata.get(key.encode()) != expected.encode()
                ]
                if absent:
                    metadata_issues[layer_name][batch_id] = absent

                if rows:
                    frame = table.to_pandas()
                    target_problems = _target_problems(frame)
                    if target_problems:
                        target_issues[layer_name][batch_id] = target_problems
                if verify_hashes:
                    marker_payload = _read_marker(marker)
                    if marker_payload is None:
                        metadata_issues.setdefault(layer_name, {}).setdefault(batch_id, []).append(
                            "marqueur absent"
                        )
                    elif marker_payload.get("sha256") != sha256_file(path):
                        target_issues.setdefault(layer_name, {}).setdefault(batch_id, []).append(
                            "hash de partition different du marqueur"
                        )

                records[layer_name][batch_id] = {
                    "rows": rows,
                    "columns": len(columns),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "marker": marker.is_file(),
                    "dtypes": {field.name: str(field.type) for field in table.schema},
                }
                del table

        results.extend(_unreadable_results(self, unreadable, authorized))
        results.extend(_schema_results(self, schema_issues, dtype_issues_map, authorized))
        results.extend(_id_results(self, missing_ids, duplicate_ids, order_issues, authorized))
        results.extend(_row_results(self, row_mismatch, authorized))
        results.extend(_target_results(self, target_issues, authorized))
        results.extend(_split_results(self, split_issues, authorized))
        results.extend(_metadata_results(self, metadata_issues, authorized))

        results.append(self._manifest_result(root, layers, records, authorized, verify_hashes))
        results.append(self._incomplete_result(root, layers, authorized, records))
        if compare_layers and {"raw", "normalized"}.issubset(layers):
            results.append(self._alignment_result(root, authorized))
        else:
            results.append(
                self.not_applicable("DS-012", message="Comparaison inter-couches non demandee.")
            )

        manifest = _load_manifest(root, LAYER_MANIFESTS.get(layer, "manifest.json"))
        return self.make_report(
            results,
            target="parquet_dataset",
            dataset_version=dataset_version,
            dataset_hash=manifest.get("aggregate_sha256") if manifest else None,
            feature_version=feature_version,
            batch_scope=authorized,
            metadata={
                "root": str(root),
                "layers": list(layers),
                "expected_rows": expected_rows,
                "records": records,
                "inspection_duration_ms": round(timer.elapsed_ms, 3),
            },
        )

    # ------------------------------------------------------------------
    def _manifest_result(self, root, layers, records, authorized, verify_hashes):
        problems: dict[str, Any] = {}
        summaries: dict[str, Any] = {}
        for layer_name in layers:
            manifest = _load_manifest(root, LAYER_MANIFESTS.get(layer_name, "manifest.json"))
            if manifest is None:
                problems[layer_name] = "manifeste absent"
                continue
            entries = {
                int(entry["batch_id"]): entry
                for entry in manifest.get("partitions", [])
                if isinstance(entry, dict) and "batch_id" in entry
            }
            layer_problems: dict[str, Any] = {}
            for batch_id, record in sorted(records[layer_name].items()):
                entry = entries.get(batch_id)
                if entry is None:
                    layer_problems[f"batch_{batch_id:02d}"] = "entree absente du manifeste"
                    continue
                if entry.get("rows") != record["rows"]:
                    layer_problems[f"batch_{batch_id:02d}.rows"] = {
                        "manifest": entry.get("rows"),
                        "observed": record["rows"],
                    }
                if verify_hashes and entry.get("sha256") != record["sha256"]:
                    layer_problems[f"batch_{batch_id:02d}.sha256"] = "hash different"
            full_scope = set(authorized) == set(entries) and bool(entries)
            if full_scope:
                observed_rows = sum(item["rows"] for item in records[layer_name].values())
                if manifest.get("n_rows") != observed_rows:
                    layer_problems["n_rows"] = {
                        "manifest": manifest.get("n_rows"),
                        "observed": observed_rows,
                    }
                if manifest.get("n_partitions") != len(records[layer_name]):
                    layer_problems["n_partitions"] = {
                        "manifest": manifest.get("n_partitions"),
                        "observed": len(records[layer_name]),
                    }
            if verify_hashes and not manifest.get("aggregate_sha256"):
                layer_problems["aggregate_sha256"] = "hash absent"
            summaries[layer_name] = {
                "scope": "complet" if full_scope else "partiel",
                "n_rows_manifest": manifest.get("n_rows"),
                "n_partitions_manifest": manifest.get("n_partitions"),
                "n_rows_inspectes": sum(item["rows"] for item in records[layer_name].values()),
                "aggregate_sha256": manifest.get("aggregate_sha256"),
            }
            if layer_problems:
                problems[layer_name] = layer_problems
        if problems:
            return self.fail(
                "DS-010",
                observed=problems,
                message="Manifeste absent ou incoherent avec les partitions inspectees.",
                evidence=summaries,
                action="Regenerer le manifeste ; ne pas modifier les partitions.",
            )
        return self.pass_("DS-010", observed=summaries, message="Manifeste coherent.")

    def _incomplete_result(self, root, layers, authorized, records):
        problems: dict[str, list[int]] = {}
        for layer_name in layers:
            for batch_id in authorized:
                path = partition_path(root, batch_id, layer=layer_name)
                marker = marker_path(root, batch_id, layer=layer_name)
                if path.is_file() and not marker.is_file():
                    problems.setdefault(f"{layer_name}:marqueur_absent", []).append(batch_id)
                if not path.is_file() and marker.is_file():
                    problems.setdefault(f"{layer_name}:partition_absente", []).append(batch_id)
        temporary = sorted(str(path) for path in Path(root).rglob("*.tmp"))
        if temporary:
            problems["fichiers_temporaires"] = temporary[:50]
        if problems:
            return self.warn(
                "DS-011",
                observed=problems,
                message="Sorties incompletes ou temporaires detectees.",
                action="Relancer la materialisation du batch concerne.",
            )
        return self.pass_(
            "DS-011", observed={"temporary_files": 0}, message="Aucune sortie partielle."
        )

    def _alignment_result(self, root, authorized):
        problems: dict[int, list[str]] = {}
        for batch_id in authorized:
            try:
                raw = pq.read_table(partition_path(root, batch_id, layer="raw"))
                normalized = pq.read_table(partition_path(root, batch_id, layer="normalized"))
            except Exception as exc:  # noqa: BLE001
                problems[batch_id] = [f"lecture: {type(exc).__name__}: {exc}"]
                continue
            raw_ids = raw.column("simulation_id").to_numpy(zero_copy_only=False)
            norm_ids = normalized.column("simulation_id").to_numpy(zero_copy_only=False)
            if raw_ids.shape != norm_ids.shape or not np.array_equal(raw_ids, norm_ids):
                problems[batch_id] = ["simulation_id differents ou reordonnes"]
                continue
            for target in TARGET_COLUMNS:
                left = raw.column(target).to_numpy(zero_copy_only=False)
                right = normalized.column(target).to_numpy(zero_copy_only=False)
                if not np.array_equal(left, right, equal_nan=True):
                    problems.setdefault(batch_id, []).append(f"cible {target} modifiee")
            del raw, normalized
        if problems:
            return self.fail(
                "DS-012",
                observed=problems,
                message="Les couches raw et normalized ne sont pas alignees.",
                affected={"batches": sorted(problems)},
                action="Bloquer l'entrainement ; reconstruire la couche normalisee.",
            )
        return self.pass_(
            "DS-012",
            observed={"batches": len(authorized)},
            message="Couches raw et normalized alignees, cibles inchangees.",
        )


def _dtype_issues(schema: pa.Schema) -> list[str]:
    issues = []
    expected = {
        "simulation_id": pa.int64(),
        "batch_id": pa.int32(),
    }
    names = set(schema.names)
    for name, dtype in expected.items():
        if name not in names:
            issues.append(f"{name}: absent")
        elif schema.field(name).type != dtype:
            issues.append(f"{name}:{schema.field(name).type} != {dtype}")
    if "split" not in names:
        issues.append("split: absent")
    else:
        split = schema.field("split").type
        if not (pa.types.is_string(split) or pa.types.is_large_string(split)):
            issues.append(f"split:{split} non textuel")
    for name in FEATURE_COLUMNS + TARGET_COLUMNS:
        if name not in names:
            issues.append(f"{name}: absent")
        elif not pa.types.is_floating(schema.field(name).type):
            issues.append(f"{name}:{schema.field(name).type} non flottant")
    return issues


def _target_problems(frame: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    for target in TARGET_COLUMNS:
        values = frame[target].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            problems.append(f"{target}: valeurs non finies")
        elif (values <= 0).any():
            problems.append(f"{target}: valeurs non positives")
    if all(target in frame.columns for target in ("HLC", "HLC_mit", "HLC_ext")):
        error = np.abs(
            frame["HLC"].to_numpy(dtype=np.float64)
            - frame["HLC_mit"].to_numpy(dtype=np.float64)
            - frame["HLC_ext"].to_numpy(dtype=np.float64)
        )
        if error.size and float(error.max()) >= CONSTRAINT_TOLERANCE:
            problems.append(f"HLC: contrainte violee (max {float(error.max()):.3e})")
    return problems


def _read_marker(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_manifest(root: Path, name: str) -> dict | None:
    path = root / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _has_issues(mapping: dict) -> bool:
    """Vrai si un mapping imbrique contient au moins une entree non vide."""

    return any(bool(value) for value in mapping.values())


def _batches(mapping: dict) -> list[int]:
    return sorted({batch for values in mapping.values() for batch in values})


def _unreadable_results(inspector, unreadable, authorized):
    if _has_issues(unreadable):
        return [
            inspector.fail(
                "DS-001",
                observed=unreadable,
                message="Partitions absentes ou illisibles.",
                affected={"batches": _batches(unreadable)},
                action="Verifier le manifeste et relancer la materialisation.",
            )
        ]
    return [inspector.pass_("DS-001", observed={"batches": len(authorized)})]


def _schema_results(inspector, issues, dtype_issues, authorized):
    results = []
    if _has_issues(issues):
        results.append(
            inspector.fail(
                "DS-002",
                observed=issues,
                message="Schema ou ordre de colonnes non conforme.",
                affected={"batches": _batches(issues)},
                action="Reconstruire les partitions.",
            )
        )
    else:
        results.append(inspector.pass_("DS-002", observed={"batches": len(authorized)}))
    if _has_issues(dtype_issues):
        results.append(
            inspector.fail(
                "DS-003",
                observed=dtype_issues,
                message="Types de colonnes non conformes.",
                affected={"batches": _batches(dtype_issues)},
            )
        )
    else:
        results.append(inspector.pass_("DS-003", observed={"batches": len(authorized)}))
    return results


def _id_results(inspector, missing, duplicate, order, authorized):
    results = []
    if _has_issues(missing):
        results.append(
            inspector.fail(
                "DS-005",
                observed=missing,
                message="Identifiants de simulation manquants.",
                affected={"batches": _batches(missing)},
            )
        )
    else:
        results.append(inspector.pass_("DS-005", observed={"batches": len(authorized)}))
    if _has_issues(duplicate) or _has_issues(order):
        results.append(
            inspector.fail(
                "DS-004",
                observed={"duplicates": duplicate, "order": order},
                message="Doublons ou ordre d'identifiants invalide.",
                affected={"batches": sorted(set(_batches(duplicate)) | set(_batches(order)))},
            )
        )
    else:
        results.append(inspector.pass_("DS-004", observed={"duplicates": {}}))
    return results


def _row_results(inspector, mismatch, authorized):
    if _has_issues(mismatch):
        return [
            inspector.fail(
                "DS-006",
                observed=mismatch,
                message="Nombre de lignes par partition incorrect.",
                affected={"batches": _batches(mismatch)},
            )
        ]
    return [inspector.pass_("DS-006", observed={"batches": len(authorized)})]


def _target_results(inspector, issues, authorized):
    if _has_issues(issues):
        return [
            inspector.fail(
                "DS-007",
                observed=issues,
                message="Cibles invalides ou desalignees.",
                affected={"batches": _batches(issues)},
                action="Bloquer l'entrainement.",
            )
        ]
    return [inspector.pass_("DS-007", observed={"batches": len(authorized)})]


def _split_results(inspector, issues, authorized):
    if _has_issues(issues):
        return [
            inspector.fail(
                "DS-008",
                observed=issues,
                message="Coherence batch/split invalide.",
                affected={"batches": _batches(issues)},
            )
        ]
    return [inspector.pass_("DS-008", observed={"batches": len(authorized)})]


def _metadata_results(inspector, issues, authorized):
    if _has_issues(issues):
        return [
            inspector.fail(
                "DS-009",
                observed=issues,
                message="Metadonnees de partition absentes ou differentes.",
                affected={"batches": _batches(issues)},
            )
        ]
    return [inspector.pass_("DS-009", observed={"batches": len(authorized)})]


__all__ = ["DatasetIntegrityInspector"]
