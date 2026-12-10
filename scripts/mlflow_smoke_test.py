#!/usr/bin/env python
"""Smoke test MLflow autonome — n'écrit jamais dans le store du projet.

Usage :
    uv run python scripts/mlflow_smoke_test.py
    uv run python scripts/mlflow_smoke_test.py --keep-run   # diagnostic
"""

from __future__ import annotations

import argparse
import json

from coenergy.tracking import run_smoke_test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="URI cible (défaut : FileStore temporaire jetable).",
    )
    parser.add_argument(
        "--keep-run",
        action="store_true",
        help="Conserve le run créé pour inspection manuelle.",
    )
    args = parser.parse_args(argv)

    result = run_smoke_test(args.tracking_uri, keep_run=args.keep_run)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("Smoke test MLflow : OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
