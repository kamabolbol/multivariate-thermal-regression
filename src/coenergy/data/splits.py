"""Split déterministe par batch — contrat unique du projet.

Le split est défini dans ``schema.py`` (train 1–28, validation 29–34, test
35–40) et matérialisé dans un fichier JSON traçable.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from coenergy.config import PROJECT_ROOT
from coenergy.data.schema import (
    DEFAULT_SEED,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
)

SPLIT_VERSION = "split_42_v001"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / f"{SPLIT_VERSION}.json"


def split_for_batch(batch_id: int) -> str:
    """Retourne ``"train"``, ``"validation"`` ou ``"test"`` ; ``ValueError`` sinon."""

    if batch_id in TRAIN_BATCHES:
        return "train"
    if batch_id in VAL_BATCHES:
        return "validation"
    if batch_id in TEST_BATCHES:
        return "test"
    raise ValueError(f"Batch {batch_id} hors du split 1..40")


def build_split_manifest(
    *,
    seed: int = DEFAULT_SEED,
    split_version: str = SPLIT_VERSION,
    dataset_version: str,
    feature_version: str,
) -> dict:
    """Construit le manifeste de split (déterministe)."""

    train = sorted(TRAIN_BATCHES)
    validation = sorted(VAL_BATCHES)
    test = sorted(TEST_BATCHES)
    return {
        "split_version": split_version,
        "seed": int(seed),
        "strategy": "by_batch",
        "dataset_version": dataset_version,
        "feature_version": feature_version,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "train": {"batch_ids": train, "n_batches": len(train)},
        "validation": {"batch_ids": validation, "n_batches": len(validation)},
        "test": {"batch_ids": test, "n_batches": len(test), "locked": True},
    }


def validate_split_manifest(manifest: dict) -> list[str]:
    """Retourne la liste des incohérences (vide si le split est valide)."""

    problems: list[str] = []
    train = manifest.get("train", {}).get("batch_ids", [])
    validation = manifest.get("validation", {}).get("batch_ids", [])
    test = manifest.get("test", {}).get("batch_ids", [])

    if sorted(train) != sorted(TRAIN_BATCHES):
        problems.append(f"train {train} ≠ {TRAIN_BATCHES}")
    if sorted(validation) != sorted(VAL_BATCHES):
        problems.append(f"validation {validation} ≠ {VAL_BATCHES}")
    if sorted(test) != sorted(TEST_BATCHES):
        problems.append(f"test {test} ≠ {TEST_BATCHES}")

    sets = [set(train), set(validation), set(test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        problems.append("splits non disjoints")
    if set().union(*sets) != set(range(1, 41)):
        problems.append("les splits ne couvrent pas les batchs 1..40")
    if manifest.get("strategy") != "by_batch":
        problems.append("stratégie attendue : by_batch")
    if not manifest.get("test", {}).get("locked", False):
        problems.append("le jeu de test doit rester verrouillé")
    return problems


def write_split_manifest(manifest: dict, path: str | Path = DEFAULT_SPLIT_PATH) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return destination


def load_split_manifest(path: str | Path = DEFAULT_SPLIT_PATH) -> dict:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Split introuvable : {source}")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    problems = validate_split_manifest(manifest)
    if problems:
        raise ValueError(f"Split invalide ({source}) : {problems}")
    return manifest


__all__ = [
    "DEFAULT_SPLIT_PATH",
    "SPLIT_VERSION",
    "build_split_manifest",
    "load_split_manifest",
    "split_for_batch",
    "validate_split_manifest",
    "write_split_manifest",
]
