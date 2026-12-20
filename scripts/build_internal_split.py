#!/usr/bin/env python
"""P1 — Construction d'un manifeste de split interne reproductible sur 1–28.

Le script n'accepte jamais 29–34 ni 35–40 comme source. Par défaut il construit
le split S1 (`row_random`, seed 42, validation interne 10 %) sur les batches
1–28 et peut calculer le normalizer train-only correspondant pour graver son
hash dans le manifeste. `--dry-run` imprime le manifeste sans l'écrire.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.data.internal_splits import (
    build_internal_split,
    selection_from_manifest_with_data,
    validate_internal_split,
)
from coenergy.data.schema import TRAIN_BATCHES


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_data_dir(value: str | Path | None) -> Path:
    if value is None:
        return PROJECT_ROOT / "Batchs"
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_and_maybe_normalize(
    *,
    data_dir: Path,
    strategy: str,
    seed: int,
    val_fraction: float,
    split_version: str,
    fit_normalization: bool,
    max_rows_per_batch: int | None = None,
    batch_ids: list[int] | None = None,
) -> dict[str, Any]:
    source_batches = list(batch_ids) if batch_ids is not None else list(TRAIN_BATCHES)
    manifest = build_internal_split(
        batch_ids=source_batches,
        strategy=strategy,
        seed=seed,
        val_fraction=val_fraction,
        split_version=split_version,
        data_dir=data_dir,
        max_rows_per_batch=max_rows_per_batch,
        normalization_hash=None,
    )
    if fit_normalization:
        from coenergy.data.series_normalization import (
            dataset_fingerprint,
            fit_series_normalization,
            normalization_hash,
        )

        train_selection, _ = selection_from_manifest_with_data(manifest, data_dir)
        from coenergy.data.internal_splits import normalization_binding_hash

        normalization = fit_series_normalization(
            data_dir,
            source_batches,
            max_rows_per_batch=max_rows_per_batch,
            row_selection=train_selection,
            split_manifest_hash=normalization_binding_hash(manifest),
        )
        manifest = build_internal_split(
            batch_ids=source_batches,
            strategy=strategy,
            seed=seed,
            val_fraction=val_fraction,
            split_version=split_version,
            data_dir=data_dir,
            max_rows_per_batch=max_rows_per_batch,
            normalization_hash=normalization_hash(normalization),
            dataset_fingerprint=dataset_fingerprint(data_dir, source_batches),
            created_at=manifest.get("created_at"),
        )
    validate_internal_split(manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategy",
        choices=("row_random", "batch_holdout", "solicitation_regime"),
        default="row_random",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split-version", default="internal_v001")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--max-rows-per-batch", type=int, default=None)
    parser.add_argument(
        "--batch-ids",
        default=None,
        help="Sous-ensemble de batches 1–28 pour tests synthétiques (défaut : 1–28).",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "configs" / "splits" / "internal_v001.json"
    )
    parser.add_argument("--no-fit-normalization", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    data_dir = _resolve_data_dir(args.data_dir)
    manifest = build_and_maybe_normalize(
        data_dir=data_dir,
        strategy=args.strategy,
        seed=args.seed,
        val_fraction=args.val_fraction,
        split_version=args.split_version,
        fit_normalization=not args.no_fit_normalization,
        max_rows_per_batch=args.max_rows_per_batch,
        batch_ids=(
            [int(value) for value in args.batch_ids.split(",") if value.strip()]
            if args.batch_ids
            else None
        ),
    )
    payload = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    if args.dry_run:
        print(payload, end="")
    else:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(payload, encoding="utf-8")
        print(
            f"Manifeste écrit : {destination} "
            f"(hash={manifest['hash']}, n_train={manifest['n_train_rows']}, "
            f"n_val={manifest['n_val_rows']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
