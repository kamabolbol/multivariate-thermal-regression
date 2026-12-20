#!/usr/bin/env python
"""P13 — Vérifie le verrou de protocole final (lecture seule, sans MLflow)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.evaluation.final_comparison import (
    FinalProtocolError,
    check_protocol_lock,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock",
        type=Path,
        default=PROJECT_ROOT / "configs" / "final_protocol.lock.json",
    )
    parser.add_argument("--protocol-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--no-verify-files", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = check_protocol_lock(
            args.lock,
            protocol_dir=args.protocol_dir,
            verify_files=not args.no_verify_files,
        )
    except (OSError, ValueError, FinalProtocolError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
