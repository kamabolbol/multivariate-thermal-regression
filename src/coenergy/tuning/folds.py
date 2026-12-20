"""Folds internes disjoints strictement dans 1–28 et agrégation par cible (P7)."""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

from coenergy.data.internal_splits import (
    InternalSplitError,
    build_internal_split,
    validate_internal_split,
)
from coenergy.data.schema import TARGET_LABELS, TEST_BATCHES, TRAIN_BATCHES

ALLOWED_TARGET_METRICS = ("mae", "rmse", "r2")
FORBIDDEN_OBJECTIVE_KEYS = {"global_r2", "global_score", "single_score", "r2_global"}
_FOLD_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}


class TuningFoldError(ValueError):
    """Folds de tuning invalides ou fuite détectée."""


def _ordered_batches(batch_ids: Sequence[int], seed: int) -> list[int]:
    """Ordre déterministe par digest SHA-256, sans hasard système."""

    def digest(batch_id: int) -> str:
        return hashlib.sha256(f"{seed}:{int(batch_id)}".encode("ascii")).hexdigest()

    return sorted((int(value) for value in batch_ids), key=lambda value: (digest(value), value))


def build_tuning_folds(
    manifest: Mapping[str, Any],
    *,
    n_folds: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Construit ``n_folds`` manifestes ``batch_holdout`` disjoints dans 1–28.

    Chaque fold utilise un groupe de batches comme validation et tous les autres
    batches 1–28 comme entraînement. Les groupes de validation sont disjoints et
    leur union couvre exactement les batches source du manifeste canonique.
    Aucun batch 29–34 ou 35–40 n'est accepté.
    """

    cache_key = (str(manifest.get("hash")), int(n_folds), int(seed))
    if cache_key in _FOLD_CACHE:
        from coenergy.data.internal_splits import manifest_hash

        if manifest_hash(manifest) == manifest.get("hash"):
            return copy.deepcopy(_FOLD_CACHE[cache_key])
    try:
        validate_internal_split(manifest)
    except InternalSplitError as exc:
        raise TuningFoldError(f"Manifeste canonique invalide : {exc}") from exc
    if manifest.get("test_batches_accessed") is not False:
        raise TuningFoldError("Le manifeste doit déclarer test_batches_accessed=false.")
    source = [int(value) for value in manifest.get("source_batches", [])]
    if any(value in TEST_BATCHES for value in source):
        raise PermissionError("Batches de test 35–40 interdits dans les folds.")
    if not set(source) <= set(TRAIN_BATCHES):
        raise TuningFoldError("Les folds doivent rester strictement dans 1–28.")
    if int(n_folds) < 2:
        raise TuningFoldError("n_folds doit être >= 2.")
    if int(n_folds) > len(source):
        raise TuningFoldError("n_folds ne peut pas dépasser le nombre de batches source.")
    lengths = {int(key): int(value) for key, value in manifest["batch_lengths"].items()}
    ordered = _ordered_batches(source, int(seed))
    groups: list[list[int]] = [[] for _ in range(int(n_folds))]
    for index, batch_id in enumerate(ordered):
        groups[index % int(n_folds)].append(batch_id)
    groups = [sorted(group) for group in groups]
    if any(not group for group in groups):
        raise TuningFoldError("Un fold de validation serait vide.")
    folds: list[dict[str, Any]] = []
    for index, val_batches in enumerate(groups):
        try:
            fold = build_internal_split(
                source,
                strategy="batch_holdout",
                seed=int(seed),
                split_version=f"{manifest['split_version']}_fold{index + 1:02d}_of_{int(n_folds):02d}",
                val_batch_ids=val_batches,
                batch_lengths={batch_id: lengths[batch_id] for batch_id in source},
                dataset_fingerprint=manifest.get("dataset_fingerprint"),
                normalization_hash=None,
                created_at=manifest.get("created_at"),
            )
        except (InternalSplitError, PermissionError) as exc:
            raise TuningFoldError(f"Construction du fold {index + 1} impossible : {exc}") from exc
        fold["tuning_fold"] = {
            "index": index + 1,
            "n_folds": int(n_folds),
            "seed": int(seed),
            "source_manifest_hash": str(manifest["hash"]),
            "normalization_fit_on": "train_only_per_fold",
        }
        # Recalcul du hash après ajout du bloc de traçabilité.
        from coenergy.data.internal_splits import manifest_hash

        fold["hash"] = manifest_hash(fold)
        validate_internal_split(fold)
        folds.append(fold)
    validate_folds(folds, expected_source=source)
    _FOLD_CACHE[cache_key] = copy.deepcopy(folds)
    return folds


def validate_folds(
    folds: Sequence[Mapping[str, Any]], *, expected_source: Sequence[int] | None = None
) -> dict[str, Any]:
    """Vérifie la validité et la disjointure des folds internes."""

    if len(folds) < 2:
        raise TuningFoldError("Au moins deux folds sont requis.")
    validation_sets: list[set[int]] = []
    train_sets: list[set[int]] = []
    seen_hashes: set[str] = set()
    for index, fold in enumerate(folds):
        try:
            validate_internal_split(fold)
        except InternalSplitError as exc:
            raise TuningFoldError(f"Fold {index + 1} invalide : {exc}") from exc
        if fold.get("strategy") != "batch_holdout":
            raise TuningFoldError("Les folds de tuning doivent utiliser batch_holdout.")
        source = {int(v) for v in fold.get("source_batches", [])}
        if not source <= set(TRAIN_BATCHES):
            raise TuningFoldError("Fold hors plage interne 1–28.")
        if source & set(TEST_BATCHES):
            raise PermissionError("Fold référençant un batch de test 35–40.")
        val = {int(v) for v in fold.get("val_batch_ids") or []}
        train = {int(v) for v in fold.get("train_batch_ids") or []}
        if not val or not train or val & train:
            raise TuningFoldError(f"Fold {index + 1} sans séparation train/validation.")
        if val | train != source:
            raise TuningFoldError(f"Fold {index + 1} ne couvre pas ses batches source.")
        if fold["hash"] in seen_hashes:
            raise TuningFoldError("Hash de fold dupliqué.")
        seen_hashes.add(str(fold["hash"]))
        validation_sets.append(val)
        train_sets.append(train)
    for left in range(len(validation_sets)):
        for right in range(left + 1, len(validation_sets)):
            if validation_sets[left] & validation_sets[right]:
                raise TuningFoldError(
                    "Fuite entre folds : batches de validation partagés "
                    f"{sorted(validation_sets[left] & validation_sets[right])}."
                )
    union_val = set().union(*validation_sets)
    if expected_source is not None and union_val != {int(v) for v in expected_source}:
        raise TuningFoldError("Les folds ne couvrent pas exactement les batches source.")
    return {
        "n_folds": len(folds),
        "validation_batches_by_fold": [sorted(v) for v in validation_sets],
        "disjoint_validation_batches": True,
        "coverage_complete": True,
        "test_batches_used": False,
        "historical_29_34_used": False,
    }


def aggregate_fold_objectives(
    fold_metrics: Sequence[Mapping[str, float]],
    *,
    target: str,
    metric: str = "mae",
) -> dict[str, Any]:
    """Agrège des métriques par fold pour une cible donnée (jamais de score global).

    L'objectif scalaire retourné est la moyenne des ``metric`` de ``target`` sur
    les folds. Les autres cibles restent des diagnostics par cible, jamais
    combinées en un R² ou score global.
    """

    if metric not in ALLOWED_TARGET_METRICS:
        raise TuningFoldError(f"Métrique non autorisée : {metric!r}.")
    if target not in TARGET_LABELS:
        raise TuningFoldError(f"Cible inconnue : {target!r}.")
    if not fold_metrics:
        raise TuningFoldError("Aucune métrique de fold fournie.")
    key = f"{metric}_{target}"
    values: list[float] = []
    for index, row in enumerate(fold_metrics):
        if key not in row:
            raise TuningFoldError(f"Métrique {key} absente du fold {index + 1}.")
        values.append(float(row[key]))
    if any(not math.isfinite(value) for value in values):
        raise TuningFoldError(f"Métrique non finie pour {key} : {values}.")
    per_target: dict[str, dict[str, Any]] = {}
    for label in TARGET_LABELS:
        per_target[label] = {}
        for name in ALLOWED_TARGET_METRICS:
            metric_key = f"{name}_{label}"
            collected = [float(row[metric_key]) for row in fold_metrics if metric_key in row]
            if collected:
                per_target[label][name] = {
                    "fold_values": collected,
                    "mean": sum(collected) / len(collected),
                }
    result: dict[str, Any] = {
        "objective_target": target,
        "objective_metric": metric,
        "objective_value": sum(values) / len(values),
        "fold_values": values,
        "per_target": per_target,
        "n_folds": len(values),
        "single_global_score": False,
        "note": "Objectif scalaire défini pour une seule cible ; aucun score global unique.",
    }
    if FORBIDDEN_OBJECTIVE_KEYS & set(result):
        raise TuningFoldError("Clé de score global interdite détectée.")
    return result


__all__ = [
    "ALLOWED_TARGET_METRICS",
    "FORBIDDEN_OBJECTIVE_KEYS",
    "TuningFoldError",
    "aggregate_fold_objectives",
    "build_tuning_folds",
    "validate_folds",
]
