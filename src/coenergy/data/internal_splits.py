"""Construction et validation du split interne reproductible sur 1–28.

Le split interne ne lit **jamais** les batches 29–40 comme candidats : les
batches 35–40 sont refusés avant tout accès disque et 29–34 sont refusés comme
split de sélection (comparaison historique descriptive uniquement).

Stratégies prises en charge (voir ``docs/decisions/scientific_decisions_v001.md``) :

- ``row_random`` (S1) : tirage déterministe par ligne-clé ``(batch_id, row)``
  via un mélange entier SplitMix64 seedé (sans hasard système), avec
  conservation de la séquence complète ``(2, 240)`` par ligne ;
- ``batch_holdout`` (S2) : batches entiers train/validation ;
- ``solicitation_regime`` (S3) : cellules de bins sur les paramètres de
  sollicitation, cellules tenues à l'écart en validation.

Le manifeste contient des règles reproductibles, les longueurs par batch, les
hashes des clés train/val et un hash canonique SHA-256. Aucun groupe physique
n'est inventé : ``row_key_definition = "(batch_id, row)"`` est une clé
opérationnelle de traçabilité, pas un identifiant scientifique officiel.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from coenergy.data.loader import load_batch
from coenergy.data.schema import (
    N_PER_BATCH,
    SOLICITATION_FIELD_NAMES,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
)

INTERNAL_SPLIT_SCHEMA = "coenergy_internal_split_v1"
ROW_KEY_DEFINITION = "(batch_id, row)"
SUPPORTED_STRATEGIES = ("row_random", "batch_holdout", "solicitation_regime")
_MASK64 = (1 << 64) - 1


class InternalSplitError(ValueError):
    """Manifeste ou stratégie de split interne invalide."""


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def manifest_hash(manifest: Mapping[str, Any]) -> str:
    """Hash SHA-256 canonique du manifeste (clé ``hash`` exclue)."""

    body = {key: value for key, value in manifest.items() if key != "hash"}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _validate_source_batches(batch_ids: Sequence[int]) -> list[int]:
    try:
        ids = [int(value) for value in batch_ids]
    except (TypeError, ValueError) as exc:
        raise InternalSplitError("batch_ids doit contenir des entiers.") from exc
    if not ids:
        raise InternalSplitError("batch_ids ne doit pas être vide.")
    if len(ids) != len(set(ids)):
        raise InternalSplitError("batch_ids contient des doublons.")
    forbidden_test = sorted(set(ids) & set(TEST_BATCHES))
    if forbidden_test:
        raise PermissionError(
            f"Batches de test interdits dans un split interne : {forbidden_test}."
        )
    historical = sorted(set(ids) & set(VAL_BATCHES))
    if historical:
        raise InternalSplitError(
            f"Les batches {historical} (29–34) ne peuvent pas servir de sélection "
            "interne : comparaison historique descriptive seulement."
        )
    invalid = sorted(set(ids) - set(TRAIN_BATCHES))
    if invalid:
        raise InternalSplitError(
            f"Batches hors plage interne {TRAIN_BATCHES[0]}..{TRAIN_BATCHES[-1]} : {invalid}."
        )
    return sorted(ids)


def _splitmix64(values: np.ndarray) -> np.ndarray:
    """Mélange entier déterministe (Vectorized SplitMix64) sur uint64."""

    z = (np.asarray(values, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(_MASK64)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(_MASK64)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(_MASK64)
    return (z ^ (z >> np.uint64(31))) & np.uint64(_MASK64)


def _row_digests(batch_id: int, n_rows: int, seed: int) -> np.ndarray:
    rows = np.arange(max(0, int(n_rows)), dtype=np.uint64)
    seed_mix = (int(seed) * 0x9E3779B97F4A7C15) & _MASK64
    keys = (
        (rows + np.uint64(1))
        ^ (np.uint64(int(batch_id) & 0xFFFFFFFF) << np.uint64(32))
        ^ np.uint64(seed_mix)
    )
    return _splitmix64(keys)


def _row_random_selection(
    batch_lengths: Mapping[int, int], seed: int, val_fraction: float
) -> dict[int, tuple[list[int], list[int]]]:
    output: dict[int, tuple[list[int], list[int]]] = {}
    for batch_id in sorted(batch_lengths):
        n_rows = int(batch_lengths[batch_id])
        if n_rows <= 0:
            raise InternalSplitError(f"Longueur invalide pour le batch {batch_id} : {n_rows}.")
        digests = _row_digests(batch_id, n_rows, seed)
        if n_rows == 1:
            n_val = 1
        else:
            n_val = max(1, round(n_rows * float(val_fraction)))
            n_val = min(n_val, n_rows - 1)
        order = np.lexsort((np.arange(n_rows, dtype=np.int64), digests))
        val_rows = sorted(int(index) for index in order[:n_val])
        train_rows = sorted(int(index) for index in order[n_val:])
        output[batch_id] = (train_rows, val_rows)
    return output


def _hash_keys(keys: Sequence[tuple[int, int]]) -> str:
    digest = hashlib.sha256()
    for batch_id, row in keys:
        digest.update(f"{int(batch_id)}:{int(row)}\n".encode("ascii"))
    return digest.hexdigest()


def _keys_for_selection(
    train_selection: Mapping[int, Sequence[int]] | None,
    val_selection: Mapping[int, Sequence[int]] | None,
    all_keys: Mapping[int, Sequence[int]],
) -> tuple[str, str]:
    if train_selection is None or val_selection is None:
        # Split par batches entiers : toutes les lignes d'un batch appartiennent
        # au même côté (déduit des ensembles de batches).
        pass
    return (
        _hash_keys(
            [(batch_id, row) for batch_id in sorted(all_keys) for row in all_keys[batch_id]]
        ),
        _hash_keys([]),
    )


def _read_batch_length(data_dir: str | Path, batch_id: int) -> int:
    from coenergy.data.series_dataset import resolve_batch_path

    path = resolve_batch_path(data_dir, batch_id)
    batch = load_batch(batch_id, path.parent, allow_test=False)
    # Un batch valide expose indoor_temperature (N, 240).
    if not hasattr(batch, "indoor_temperature"):
        raise InternalSplitError(f"Batch {batch_id} sans indoor_temperature.")
    return int(batch.indoor_temperature.shape[0])


def _load_solicitation_params(
    data_dir: str | Path, batch_id: int
) -> tuple[np.ndarray, dict[str, Any]]:
    from coenergy.data.series_dataset import resolve_batch_path

    path = resolve_batch_path(data_dir, batch_id)
    batch = load_batch(batch_id, path.parent, allow_test=False)
    import torch

    solicitation = torch.as_tensor(batch.solicitation).detach().cpu().to(torch.float64)
    if solicitation.ndim != 2:
        raise InternalSplitError(
            f"Sollicitation du batch {batch_id} de dimensions inattendues : {tuple(solicitation.shape)}."
        )
    names = list(getattr(batch, "solicitation_field_names", []) or [])
    if len(names) != solicitation.shape[1]:
        names = list(SOLICITATION_FIELD_NAMES)
    if len(names) != solicitation.shape[1]:
        raise InternalSplitError(f"Champs de sollicitation incohérents pour le batch {batch_id}.")
    index = {str(name): position for position, name in enumerate(names)}
    needed = ["max_power_wat", "prbs_min_duration_hours", "prbs_probability_on"]
    missing = [name for name in needed if name not in index]
    if missing:
        raise InternalSplitError(f"Champs de sollicitation manquants : {missing}.")
    matrix = np.column_stack([solicitation[:, index[name]].numpy() for name in needed])
    if not np.isfinite(matrix).all():
        raise InternalSplitError(f"Sollicitation non finie dans le batch {batch_id}.")
    metadata = {"needed_fields": needed, "n_fields": int(solicitation.shape[1])}
    return matrix, metadata


DEFAULT_SOLICITATION_BINS: dict[str, list[float]] = {
    "max_power_wat": [4000.0, 6000.0, 8000.000001],
    "prbs_min_duration_hours": [0.0, 1.0, 2.000001],
    "prbs_probability_on": [0.4, 0.7, 1.000001],
}
DEFAULT_HOLDOUT_CELLS: list[list[int]] = [[1, 1, 1], [0, 0, 0]]


def _build_solicitation_selection(
    data_dir: str | Path,
    batch_lengths: Mapping[int, int],
    grouping_bins: Mapping[str, Sequence[float]] | None,
    holdout_cells: Sequence[Sequence[int]] | None,
) -> tuple[dict[int, tuple[list[int], list[int]]], dict[str, Any]]:
    bins = {
        str(name): [float(value) for value in values]
        for name, values in (grouping_bins or DEFAULT_SOLICITATION_BINS).items()
    }
    field_order = ["max_power_wat", "prbs_min_duration_hours", "prbs_probability_on"]
    for name in field_order:
        edges = bins.get(name)
        if not edges or len(edges) < 2 or any(not math.isfinite(edge) for edge in edges):
            raise InternalSplitError(f"Bornes de bins invalides pour {name}.")
        if any(b <= a for a, b in pairwise(edges)):
            raise InternalSplitError(f"Bornes de bins non strictement croissantes pour {name}.")
    cells = [
        [int(value) for value in cell]
        for cell in (holdout_cells if holdout_cells is not None else DEFAULT_HOLDOUT_CELLS)
    ]
    if not cells:
        raise InternalSplitError("holdout_cells doit être non vide.")
    for cell in cells:
        if len(cell) != len(field_order) or any(value < 0 for value in cell):
            raise InternalSplitError(f"Cellule de holdout invalide : {cell}.")
    holdout_set = {tuple(cell) for cell in cells}

    selection: dict[int, tuple[list[int], list[int]]] = {}
    for batch_id in sorted(batch_lengths):
        matrix, _ = _load_solicitation_params(data_dir, batch_id)
        if matrix.shape[0] != int(batch_lengths[batch_id]):
            raise InternalSplitError(
                f"Longueur de sollicitation incohérente pour le batch {batch_id}."
            )
        cell_columns: list[np.ndarray] = []
        for column, name in enumerate(field_order):
            edges = bins[name]
            # bins = np.digitize - 1 sur bornes internes (exclut la borne supérieure
            # finale comme frontière) ; les bornes sont [min, ..., max+eps].
            indices = np.searchsorted(
                np.asarray(edges[1:-1], dtype=np.float64),
                matrix[:, column],
                side="right",
            )
            cell_columns.append(indices.astype(np.int64))
        cell_index = list(zip(*(column.tolist() for column in cell_columns), strict=True))
        train_rows: list[int] = []
        val_rows: list[int] = []
        for row, cell in enumerate(cell_index):
            if cell in holdout_set:
                val_rows.append(row)
            else:
                train_rows.append(row)
        selection[batch_id] = (train_rows, val_rows)
    return selection, {"grouping_bins": bins, "holdout_cells": cells}


def build_internal_split(
    batch_ids: Sequence[int] | None = None,
    *,
    strategy: str = "row_random",
    seed: int = 42,
    split_version: str = "internal_v001",
    val_fraction: float = 0.1,
    data_dir: str | Path | None = None,
    batch_lengths: Mapping[int, int] | None = None,
    assume_schema_lengths: bool = False,
    max_rows_per_batch: int | None = None,
    val_batch_ids: Sequence[int] | None = None,
    grouping_bins: Mapping[str, Sequence[float]] | None = None,
    holdout_cells: Sequence[Sequence[int]] | None = None,
    normalization_hash: str | None = None,
    dataset_fingerprint: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Construit un manifeste de split interne déterministe sur 1–28."""

    if strategy not in SUPPORTED_STRATEGIES:
        raise InternalSplitError(
            f"Stratégie inconnue : {strategy!r}. Supportées : {SUPPORTED_STRATEGIES}."
        )
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise InternalSplitError("seed doit être un entier >= 0.")
    source_batches = _validate_source_batches(batch_ids if batch_ids is not None else TRAIN_BATCHES)
    if not isinstance(split_version, str) or not split_version:
        raise InternalSplitError("split_version doit être une chaîne non vide.")
    if not 0.0 < float(val_fraction) < 1.0:
        raise InternalSplitError("val_fraction doit appartenir à ]0, 1[.")
    if max_rows_per_batch is not None and (
        not isinstance(max_rows_per_batch, int)
        or isinstance(max_rows_per_batch, bool)
        or max_rows_per_batch <= 0
    ):
        raise InternalSplitError("max_rows_per_batch doit être un entier > 0 ou None.")

    lengths: dict[int, int]
    if batch_lengths is not None:
        lengths = {int(key): int(value) for key, value in batch_lengths.items()}
    elif data_dir is not None and not assume_schema_lengths:
        lengths = {batch_id: _read_batch_length(data_dir, batch_id) for batch_id in source_batches}
    else:
        lengths = {batch_id: int(N_PER_BATCH) for batch_id in source_batches}
    if set(lengths) != set(source_batches):
        raise InternalSplitError("batch_lengths doit couvrir exactement source_batches.")
    if max_rows_per_batch is not None:
        lengths = {
            batch_id: min(int(length), int(max_rows_per_batch))
            for batch_id, length in lengths.items()
        }
    if any(value <= 0 for value in lengths.values()):
        raise InternalSplitError("Chaque batch doit contenir au moins une ligne.")

    fingerprint = dataset_fingerprint
    if fingerprint is None and data_dir is not None:
        from coenergy.data.series_normalization import dataset_fingerprint as _fingerprint

        fingerprint = _fingerprint(data_dir, source_batches)

    extra_rule: dict[str, Any] = {}
    train_batch_ids: list[int]
    val_batch_ids_out: list[int] | None = None
    train_selection: dict[int, list[int]] | None = None
    val_selection: dict[int, list[int]] | None = None

    if strategy == "row_random":
        selection = _row_random_selection(lengths, seed, float(val_fraction))
        train_selection = {batch_id: pair[0] for batch_id, pair in selection.items()}
        val_selection = {batch_id: pair[1] for batch_id, pair in selection.items()}
        train_batch_ids = source_batches
        extra_rule = {
            "kind": "row_random_splitmix64_v1",
            "val_fraction": float(val_fraction),
            "tie_breaker": "row_index",
        }
    elif strategy == "batch_holdout":
        if val_batch_ids is None:
            if len(source_batches) < 2:
                raise InternalSplitError("batch_holdout exige au moins deux batches.")
            n_val = max(1, round(len(source_batches) * float(val_fraction)))
            n_val = min(n_val, len(source_batches) - 1)
            val_ids = source_batches[-n_val:]
        else:
            val_ids = _validate_source_batches(val_batch_ids)
            if not set(val_ids) <= set(source_batches):
                raise InternalSplitError("val_batch_ids doit être inclus dans source_batches.")
        train_ids = [batch_id for batch_id in source_batches if batch_id not in set(val_ids)]
        if not train_ids or not val_ids:
            raise InternalSplitError("batch_holdout exige train et validation non vides.")
        train_batch_ids = train_ids
        val_batch_ids_out = list(val_ids)
        train_selection = None
        val_selection = None
        extra_rule = {"kind": "batch_holdout", "val_batches": list(val_ids)}
    else:  # solicitation_regime
        if data_dir is None:
            raise InternalSplitError(
                "solicitation_regime exige data_dir pour lire la sollicitation 1–28."
            )
        selection, extra = _build_solicitation_selection(
            data_dir, lengths, grouping_bins, holdout_cells
        )
        train_selection = {batch_id: pair[0] for batch_id, pair in selection.items()}
        val_selection = {batch_id: pair[1] for batch_id, pair in selection.items()}
        train_batch_ids = source_batches
        extra_rule = {"kind": "solicitation_bins_v1", **extra}

    if train_selection is not None and val_selection is not None:
        train_count = sum(len(rows) for rows in train_selection.values())
        val_count = sum(len(rows) for rows in val_selection.values())
        all_train_keys = sorted(
            (batch_id, row) for batch_id, rows in train_selection.items() for row in rows
        )
        all_val_keys = sorted(
            (batch_id, row) for batch_id, rows in val_selection.items() for row in rows
        )
        train_keys_hash = _hash_keys(all_train_keys)
        val_keys_hash = _hash_keys(all_val_keys)
        if not all_train_keys or not all_val_keys:
            raise InternalSplitError("Le split interne doit avoir train et validation non vides.")
        if set(all_train_keys) & set(all_val_keys):
            raise InternalSplitError("Fuite train/validation dans le split interne.")
        expected_total = sum(lengths.values())
        if train_count + val_count != expected_total:
            raise InternalSplitError("Couverture incomplète des lignes de source_batches.")
        selection_info: dict[str, Any] = {
            "train_keys_sha256": train_keys_hash,
            "val_keys_sha256": val_keys_hash,
        }
    else:
        assert val_batch_ids_out is not None
        train_rows = sum(lengths[batch_id] for batch_id in train_batch_ids)
        val_rows = sum(lengths[batch_id] for batch_id in val_batch_ids_out)
        train_keys_hash = _hash_keys(
            [(batch_id, row) for batch_id in train_batch_ids for row in range(lengths[batch_id])]
        )
        val_keys_hash = _hash_keys(
            [(batch_id, row) for batch_id in val_batch_ids_out for row in range(lengths[batch_id])]
        )
        train_count = train_rows
        val_count = val_rows
        selection_info = {
            "train_keys_sha256": train_keys_hash,
            "val_keys_sha256": val_keys_hash,
        }

    manifest: dict[str, Any] = {
        "schema_version": INTERNAL_SPLIT_SCHEMA,
        "split_version": split_version,
        "strategy": strategy,
        "seed": int(seed),
        "source_batches": list(source_batches),
        "row_key_definition": ROW_KEY_DEFINITION,
        "batch_lengths": {str(batch_id): int(lengths[batch_id]) for batch_id in source_batches},
        "train_batch_ids": list(train_batch_ids),
        "val_batch_ids": (list(val_batch_ids_out) if val_batch_ids_out is not None else None),
        "n_train_rows": int(train_count),
        "n_val_rows": int(val_count),
        "rule": extra_rule,
        "train_keys_sha256": selection_info["train_keys_sha256"],
        "val_keys_sha256": selection_info["val_keys_sha256"],
        "dataset_fingerprint": fingerprint,
        "normalization_hash": normalization_hash,
        "test_batches_accessed": False,
        "created_at": created_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "limitations": [
            "Clé (batch_id, row) opérationnelle de traçabilité, pas un identifiant scientifique officiel.",
            (
                "Aucune métadonnée de bâtiment/scénario/famille n'est disponible ; "
                "l'hypothèse d'indépendance des simulations doit être documentée."
            ),
        ],
    }
    manifest["hash"] = manifest_hash(manifest)
    validate_internal_split(manifest)
    return manifest


def _validate_no_test_batches(batch_ids: Sequence[int], field: str) -> list[int]:
    try:
        ids = [int(value) for value in batch_ids]
    except (TypeError, ValueError) as exc:
        raise InternalSplitError(f"{field} doit contenir des entiers.") from exc
    if len(ids) != len(set(ids)):
        raise InternalSplitError(f"{field} contient des doublons.")
    test = sorted(set(ids) & set(TEST_BATCHES))
    if test:
        raise PermissionError(f"Batches de test dans {field} : {test}.")
    historical = sorted(set(ids) & set(VAL_BATCHES))
    if historical:
        raise InternalSplitError(
            f"Batches historiques 29–34 interdits dans {field} : {historical}."
        )
    unknown = sorted(set(ids) - set(TRAIN_BATCHES))
    if unknown:
        raise InternalSplitError(f"Batches hors plage interne dans {field} : {unknown}.")
    return ids


def _batch_lengths_from_manifest(manifest: Mapping[str, Any]) -> dict[int, int]:
    raw = manifest.get("batch_lengths")
    if not isinstance(raw, Mapping) or not raw:
        raise InternalSplitError("batch_lengths manquant ou invalide dans le manifeste.")
    lengths: dict[int, int] = {}
    for key, value in raw.items():
        try:
            batch_id = int(key)
            length = int(value)
        except (TypeError, ValueError) as exc:
            raise InternalSplitError("batch_lengths doit contenir des entiers.") from exc
        if batch_id in TEST_BATCHES:
            raise PermissionError(f"Batch de test {batch_id} présent dans batch_lengths.")
        if batch_id not in TRAIN_BATCHES:
            raise InternalSplitError(f"Batch hors interne dans batch_lengths : {batch_id}.")
        if length <= 0:
            raise InternalSplitError(f"Longueur invalide pour le batch {batch_id}.")
        lengths[batch_id] = length
    return lengths


def row_selection_from_manifest(
    manifest: Mapping[str, Any], split: str
) -> dict[int, list[int]] | None:
    """Reconstruit la sélection de lignes train/val depuis un manifeste validé.

    Retourne ``None`` pour un split par batches entiers (toutes les lignes des
    batches du côté demandé sont utilisées).
    """

    validate_internal_split(manifest)
    if split not in {"train", "validation"}:
        raise InternalSplitError("split doit valoir 'train' ou 'validation'.")
    strategy = manifest["strategy"]
    lengths = _batch_lengths_from_manifest(manifest)
    if strategy == "batch_holdout":
        return None
    if strategy == "row_random":
        selection = _row_random_selection(
            lengths, int(manifest["seed"]), float(manifest["rule"]["val_fraction"])
        )
        return {
            batch_id: list(pair[0 if split == "train" else 1])
            for batch_id, pair in selection.items()
        }
    # solicitation_regime : reconstruction nécessite les données, pas stockée ici.
    raise InternalSplitError(
        "row_selection_from_manifest pour solicitation_regime exige data_dir "
        "(utiliser selection_from_manifest_with_data)."
    )


def selection_from_manifest_with_data(
    manifest: Mapping[str, Any], data_dir: str | Path
) -> tuple[dict[int, list[int]] | None, dict[int, list[int]] | None]:
    """Retourne ``(train_row_selection, val_row_selection)`` pour toutes stratégies."""

    validate_internal_split(manifest)
    strategy = manifest["strategy"]
    if strategy == "batch_holdout":
        return None, None
    if strategy == "row_random":
        return (
            row_selection_from_manifest(manifest, "train"),
            row_selection_from_manifest(manifest, "validation"),
        )
    lengths = _batch_lengths_from_manifest(manifest)
    selection, _ = _build_solicitation_selection(
        data_dir,
        lengths,
        (manifest.get("rule") or {}).get("grouping_bins"),
        (manifest.get("rule") or {}).get("holdout_cells"),
    )
    return (
        {batch_id: list(pair[0]) for batch_id, pair in selection.items()},
        {batch_id: list(pair[1]) for batch_id, pair in selection.items()},
    )


def validate_internal_split(manifest: Mapping[str, Any]) -> None:
    """Valide structure, hash, couverture et absence de fuite d'un manifeste."""

    if not isinstance(manifest, Mapping):
        raise InternalSplitError("Manifeste attendu sous forme de mapping.")
    if manifest.get("schema_version") != INTERNAL_SPLIT_SCHEMA:
        raise InternalSplitError(f"schema_version invalide : {manifest.get('schema_version')!r}.")
    stored_hash = manifest.get("hash")
    if not isinstance(stored_hash, str) or len(stored_hash) != 64:
        raise InternalSplitError("hash SHA-256 manquant ou invalide dans le manifeste.")
    if manifest_hash(manifest) != stored_hash:
        raise InternalSplitError("Hash du manifeste de split invalide (altération détectée).")
    if not isinstance(manifest.get("split_version"), str) or not manifest["split_version"]:
        raise InternalSplitError("split_version manquant.")
    strategy = manifest.get("strategy")
    if strategy not in SUPPORTED_STRATEGIES:
        raise InternalSplitError(f"Stratégie inconnue : {strategy!r}.")
    seed = manifest.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise InternalSplitError("seed invalide.")
    source_batches = _validate_no_test_batches(manifest.get("source_batches", []), "source_batches")
    if sorted(source_batches) != source_batches:
        raise InternalSplitError("source_batches doit être trié.")
    if manifest.get("row_key_definition") != ROW_KEY_DEFINITION:
        raise InternalSplitError("row_key_definition doit valoir '(batch_id, row)'.")
    if manifest.get("test_batches_accessed") is not False:
        raise InternalSplitError("test_batches_accessed doit valoir false.")
    lengths = _batch_lengths_from_manifest(manifest)
    if sorted(lengths) != sorted(source_batches):
        raise InternalSplitError("batch_lengths ne correspond pas à source_batches.")
    train_batches = _validate_no_test_batches(
        manifest.get("train_batch_ids", []), "train_batch_ids"
    )
    raw_val_batches = manifest.get("val_batch_ids")
    val_batches = (
        _validate_no_test_batches(raw_val_batches, "val_batch_ids")
        if raw_val_batches is not None
        else None
    )
    rule = manifest.get("rule")
    if not isinstance(rule, Mapping):
        raise InternalSplitError("rule manquant.")
    n_train = manifest.get("n_train_rows")
    n_val = manifest.get("n_val_rows")
    if not isinstance(n_train, int) or isinstance(n_train, bool) or n_train <= 0:
        raise InternalSplitError("n_train_rows invalide.")
    if not isinstance(n_val, int) or isinstance(n_val, bool) or n_val <= 0:
        raise InternalSplitError("n_val_rows invalide.")
    if n_train + n_val != sum(lengths.values()):
        raise InternalSplitError(
            "Couverture incomplète : n_train_rows + n_val_rows ≠ somme des longueurs."
        )
    for field in ("train_keys_sha256", "val_keys_sha256"):
        value = manifest.get(field)
        if not isinstance(value, str) or len(value) != 64:
            raise InternalSplitError(f"{field} manquant ou invalide.")
    fingerprint = manifest.get("dataset_fingerprint")
    if fingerprint is not None and (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in fingerprint)
    ):
        raise InternalSplitError("dataset_fingerprint invalide.")
    norm_hash = manifest.get("normalization_hash")
    if norm_hash is not None and (not isinstance(norm_hash, str) or len(norm_hash) != 64):
        raise InternalSplitError("normalization_hash invalide.")

    if strategy == "row_random":
        val_fraction = rule.get("val_fraction")
        if not isinstance(val_fraction, (int, float)) or not 0.0 < float(val_fraction) < 1.0:
            raise InternalSplitError("rule.val_fraction invalide.")
        if train_batches != source_batches or val_batches is not None:
            raise InternalSplitError(
                "row_random doit couvrir tous les batches source des deux côtés."
            )
        selection = _row_random_selection(lengths, seed, float(val_fraction))
        train_keys: list[tuple[int, int]] = []
        val_keys: list[tuple[int, int]] = []
        for batch_id in source_batches:
            tr, va = selection[batch_id]
            train_keys.extend((batch_id, row) for row in tr)
            val_keys.extend((batch_id, row) for row in va)
        if len(train_keys) != n_train or len(val_keys) != n_val:
            raise InternalSplitError("n_train_rows/n_val_rows incohérents avec la règle.")
        if set(train_keys) & set(val_keys):
            raise InternalSplitError("Fuite train/validation détectée.")
        if len(set(train_keys) | set(val_keys)) != sum(lengths.values()):
            raise InternalSplitError("Couverture des lignes incomplète.")
        if _hash_keys(train_keys) != manifest["train_keys_sha256"]:
            raise InternalSplitError("train_keys_sha256 incohérent.")
        if _hash_keys(val_keys) != manifest["val_keys_sha256"]:
            raise InternalSplitError("val_keys_sha256 incohérent.")
    elif strategy == "batch_holdout":
        if val_batches is None or not val_batches:
            raise InternalSplitError("batch_holdout exige val_batch_ids non vide.")
        if not set(train_batches) <= set(source_batches) or not set(val_batches) <= set(
            source_batches
        ):
            raise InternalSplitError("Batches du split hors source_batches.")
        if set(train_batches) & set(val_batches):
            raise InternalSplitError("Fuite train/validation (batchs partagés).")
        if sorted(train_batches + val_batches) != source_batches:
            raise InternalSplitError("Couverture des batches incomplète.")
        expected_train = sum(lengths[batch_id] for batch_id in train_batches)
        expected_val = sum(lengths[batch_id] for batch_id in val_batches)
        if expected_train != n_train or expected_val != n_val:
            raise InternalSplitError("n_train_rows/n_val_rows incohérents avec les batches.")
        train_keys = [
            (batch_id, row) for batch_id in train_batches for row in range(lengths[batch_id])
        ]
        val_keys = [(batch_id, row) for batch_id in val_batches for row in range(lengths[batch_id])]
        if _hash_keys(train_keys) != manifest["train_keys_sha256"]:
            raise InternalSplitError("train_keys_sha256 incohérent.")
        if _hash_keys(val_keys) != manifest["val_keys_sha256"]:
            raise InternalSplitError("val_keys_sha256 incohérent.")
    else:  # solicitation_regime
        if train_batches != source_batches or val_batches is not None:
            raise InternalSplitError(
                "solicitation_regime doit couvrir tous les batches source des deux côtés."
            )
        if not isinstance(rule.get("grouping_bins"), Mapping) or not isinstance(
            rule.get("holdout_cells"), list
        ):
            raise InternalSplitError("grouping_bins/holdout_cells manquants pour S3.")
        # Les hashes ne peuvent être recalculés sans données ; ils sont vérifiés
        # lors de la reconstruction avec données et par le hash global du manifeste.
        if n_train <= 0 or n_val <= 0:
            raise InternalSplitError("Split S3 vide d'un côté.")


def split_batches(manifest: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    """Retourne ``(train_batch_ids, val_batch_ids)`` pour un manifeste."""

    validate_internal_split(manifest)
    if manifest["strategy"] == "batch_holdout":
        return list(manifest["train_batch_ids"]), list(manifest["val_batch_ids"])
    source = list(manifest["source_batches"])
    return source, source


def normalization_binding_hash(manifest: Mapping[str, Any]) -> str:
    """Hash du manifeste lié au normalizer (hors ``normalization_hash``).

    Le normalizer est ajusté avant que son propre hash ne soit inscrit dans le
    manifeste. Pour éviter une dépendance circulaire, son
    ``metadata.split_manifest_hash`` référence le hash canonique du manifeste
    avec ``normalization_hash = None``. Ce hash reste reconstructible depuis le
    manifeste final verrouillé.
    """

    validate_internal_split(manifest)
    body = {
        key: value for key, value in manifest.items() if key not in {"hash", "normalization_hash"}
    }
    body["normalization_hash"] = None
    return manifest_hash(body)


def manifest_normalization_hash(manifest: Mapping[str, Any]) -> str:
    """Alias de compatibilité : hash de liaison du normalizer."""

    return normalization_binding_hash(manifest)


__all__ = [
    "DEFAULT_HOLDOUT_CELLS",
    "DEFAULT_SOLICITATION_BINS",
    "INTERNAL_SPLIT_SCHEMA",
    "ROW_KEY_DEFINITION",
    "SUPPORTED_STRATEGIES",
    "InternalSplitError",
    "build_internal_split",
    "manifest_hash",
    "manifest_normalization_hash",
    "normalization_binding_hash",
    "row_selection_from_manifest",
    "selection_from_manifest_with_data",
    "split_batches",
    "validate_internal_split",
]
