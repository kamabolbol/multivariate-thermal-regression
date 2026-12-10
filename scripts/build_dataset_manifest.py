#!/usr/bin/env python
"""Génère le manifeste de données CoEnergy.

Exemples
--------
    uv run python scripts/build_dataset_manifest.py
    uv run python scripts/build_dataset_manifest.py --batches 1 2 3
    uv run python scripts/build_dataset_manifest.py --verify
    uv run python scripts/build_dataset_manifest.py --verify --check-hashes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from coenergy.config import load_project_config
from coenergy.data.manifest import (
    DEFAULT_MANIFEST_PATH,
    build_dataset_manifest,
    load_manifest,
    verify_manifest,
    write_manifest,
)
from coenergy.data.schema import N_BATCHES


def _parse_batches(values: list[str] | None) -> list[int] | None:
    if not values:
        return None
    ids: list[int] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start, end = part.split("-", 1)
                ids.extend(range(int(start), int(end) + 1))
            else:
                ids.append(int(part))
    unknown = [batch_id for batch_id in ids if not 1 <= batch_id <= N_BATCHES]
    if unknown:
        raise SystemExit(f"Identifiants de batch hors 1..{N_BATCHES} : {unknown}")
    return ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches",
        nargs="*",
        help="Sous-ensemble de batchs (ex. '1,2' ou '1-5'). Défaut : les 40.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Chemin du manifeste (défaut : {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Inspecte le contenu des batchs de test. Interdit en Sprint 1/2.",
    )
    parser.add_argument("--verify", action="store_true", help="Vérifie un manifeste existant.")
    parser.add_argument(
        "--check-hashes",
        action="store_true",
        help="Avec --verify : recalcule les SHA-256 (lent).",
    )
    args = parser.parse_args(argv)

    if args.verify:
        manifest = load_manifest(args.output)
        problems = verify_manifest(manifest, check_hashes=args.check_hashes)
        if problems:
            for problem in problems:
                print(f"  ✗ {problem}")
            print(f"{len(problems)} problème(s) détecté(s).")
            return 1
        print(f"Manifeste conforme : {len(manifest['batches'])} batchs.")
        return 0

    if args.allow_test:
        print("AVERTISSEMENT : inspection du jeu de test demandée (--allow-test).", file=sys.stderr)

    config = load_project_config()
    batch_ids = _parse_batches(args.batches)
    manifest = build_dataset_manifest(
        batch_ids,
        dataset_version=config.data.dataset_version,
        batch_dir=config.data.batch_dir,
        allow_test=args.allow_test,
    )
    destination = write_manifest(manifest, args.output)

    locked = [e for e in manifest["batches"] if e["validation_status"] == "not_run_test_locked"]
    invalid = [e for e in manifest["batches"] if e["validation_status"] == "invalid"]
    print(f"Manifeste écrit : {destination}")
    print(f"  dataset_version  : {manifest['dataset_version']}")
    print(f"  batchs listés    : {manifest['n_batches_listed']}")
    print(f"  batchs inspectés : {manifest['n_batches_inspected']}")
    print(f"  simulations      : {manifest['n_simulations_inspected']:,}".replace(",", " "))
    print(f"  verrouillés      : {len(locked)}")
    print(f"  invalides        : {len(invalid)}")
    print(f"  aggregate_sha256 : {manifest['aggregate_sha256']}")
    return 0 if not invalid else 2


if __name__ == "__main__":
    raise SystemExit(main())
