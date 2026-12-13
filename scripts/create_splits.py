#!/usr/bin/env python
"""Génère le split déterministe par batch.

Le split canonique est écrit dans
``data/processed/splits/split_42_v001.json`` via les fonctions existantes de
:mod:`coenergy.data.splits`. Un fichier de compatibilité
``data/processed/splits.json`` est également produit au format simple
``{"train": [...], "val": [...], "test": [...]}``.

Le script ne lit aucun fichier ``.pt`` : il ne manipule que les identifiants
déclarés dans :mod:`coenergy.data.schema`. Les batchs de test 35–40 restent
donc totalement inaccessibles.

Usage
-----
    uv run python scripts/create_splits.py
    uv run python scripts/create_splits.py --canonical data/processed/splits/split_42_v001.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from coenergy.config import PROJECT_ROOT, load_project_config
from coenergy.data.schema import TEST_BATCHES, TRAIN_BATCHES, VAL_BATCHES
from coenergy.data.splits import (
    DEFAULT_SPLIT_PATH,
    build_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)

DEFAULT_COMPAT_PATH = PROJECT_ROOT / "data" / "processed" / "splits.json"


def compatibility_payload(manifest: dict) -> dict[str, list[int]]:
    """Retourne le format simple demandé, sans métadonnées redondantes."""

    return {
        "train": list(manifest["train"]["batch_ids"]),
        "val": list(manifest["validation"]["batch_ids"]),
        "test": list(manifest["test"]["batch_ids"]),
    }


def validate_compatibility(payload: dict) -> list[str]:
    """Vérifie doublons, disjonction, couverture et identifiants imposés."""

    problems: list[str] = []
    expected = {
        "train": list(TRAIN_BATCHES),
        "val": list(VAL_BATCHES),
        "test": list(TEST_BATCHES),
    }

    for key, expected_ids in expected.items():
        ids = payload.get(key)
        if not isinstance(ids, list):
            problems.append(f"'{key}' doit être une liste, reçu {type(ids).__name__}")
            continue
        if len(ids) != len(set(ids)):
            problems.append(f"'{key}' contient des doublons")
        if sorted(ids) != sorted(expected_ids):
            problems.append(f"'{key}' = {ids}, attendu {expected_ids}")

    train = set(payload.get("train", []))
    val = set(payload.get("val", []))
    test = set(payload.get("test", []))

    if train & val or train & test or val & test:
        problems.append("les splits train / val / test ne sont pas disjoints")
    if train | val | test != set(range(1, 41)):
        problems.append("les splits ne couvrent pas exactement les batchs 1..40")

    return problems


def write_compatibility(payload: dict, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def run(args: argparse.Namespace) -> int:
    config = load_project_config()

    manifest = build_split_manifest(
        seed=config.training.seed,
        dataset_version=config.data.dataset_version,
        feature_version=config.features.feature_version,
    )

    problems = validate_split_manifest(manifest)
    if problems:
        raise SystemExit("Manifeste de split invalide :\n- " + "\n- ".join(problems))

    canonical_path = write_split_manifest(manifest, Path(args.canonical))
    payload = compatibility_payload(manifest)
    compat_problems = validate_compatibility(payload)
    if compat_problems:
        raise SystemExit("Split de compatibilité invalide :\n- " + "\n- ".join(compat_problems))

    compat_path = write_compatibility(payload, Path(args.compatibility))

    # Relecture depuis le disque : le rapport porte sur ce qui a été écrit.
    written_manifest = json.loads(canonical_path.read_text(encoding="utf-8"))
    written_payload = json.loads(compat_path.read_text(encoding="utf-8"))
    problems = validate_split_manifest(written_manifest) + validate_compatibility(written_payload)
    if problems:
        raise SystemExit("Fichiers relus invalides :\n- " + "\n- ".join(problems))

    print("Split          :", manifest["split_version"])
    print("Seed           :", manifest["seed"])
    print("Dataset        :", manifest["dataset_version"])
    print("Features       :", manifest["feature_version"])
    print("Canonique      :", canonical_path)
    print("Compatibilité  :", compat_path)
    print(
        "Train          :",
        len(payload["train"]),
        f"batchs {payload['train'][0]}..{payload['train'][-1]}",
    )
    print(
        "Validation     :", len(payload["val"]), f"batchs {payload['val'][0]}..{payload['val'][-1]}"
    )
    print(
        "Test           :",
        len(payload["test"]),
        f"batchs {payload['test'][0]}..{payload['test'][-1]} (verrouillé)",
    )
    print("Disjonction    : OK")
    print("Couverture     :", "OK (1..40)")
    print("Doublons       : OK (aucun)")
    print("Batchs .pt lus : aucun")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Génère le split train / validation / test.")
    parser.add_argument(
        "--canonical",
        default=str(DEFAULT_SPLIT_PATH),
        help="Chemin du manifeste canonique versionné.",
    )
    parser.add_argument(
        "--compatibility",
        default=str(DEFAULT_COMPAT_PATH),
        help="Chemin du fichier de compatibilité splits.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
