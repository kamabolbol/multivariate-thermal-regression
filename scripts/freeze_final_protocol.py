#!/usr/bin/env python
"""P13 — Produit le verrou hashé du protocole final (dry-run par défaut)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.evaluation.final_comparison import (
    DEFAULT_LOCKED_FILES,
    FinalProtocolError,
    freeze_protocol,
    write_protocol_lock,
)


def _default_rule():
    from coenergy.evaluation.final_comparison import default_selection_rule

    return default_selection_rule()



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="Racine contenant docs/protocols/coenergy_final_protocol.md et configs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "configs" / "final_protocol.lock.json",
    )
    parser.add_argument("--selected-candidate", default=None)
    parser.add_argument("--candidate-run-ids", default="")
    parser.add_argument("--release-run-ids", default="")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--notes", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        run_ids = [item.strip() for item in args.candidate_run_ids.split(",") if item.strip()]
        release_ids = [item.strip() for item in args.release_run_ids.split(",") if item.strip()]
        seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
        lock = freeze_protocol(
            protocol_dir=args.root,
            selection_rule=_default_rule(),
            locked_files=DEFAULT_LOCKED_FILES,
            selected_candidate=args.selected_candidate,
            candidate_run_ids=run_ids,
            seeds=seeds,
            notes=args.notes,
        )
        lock["release_run_ids"] = release_ids
        # Recalcul du checksum après ajout des run IDs de publication.
        from coenergy.evaluation.final_comparison import _canonical, _sha256_bytes

        body = {k: v for k, v in lock.items() if k != "checksum"}
        lock["checksum"] = _sha256_bytes(_canonical(body))
    except (OSError, ValueError, FinalProtocolError, KeyError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    if not args.execute:
        print(json.dumps(lock, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    path = write_protocol_lock(lock, args.output)
    print(f"Verrou écrit : {path} (checksum={lock['checksum']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
