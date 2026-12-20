#!/usr/bin/env python
"""P15 — Prépare/valide un bundle code Kaggle (dry-run par défaut).

Ce script ne contacte pas Kaggle, ne télécharge rien et ne publie rien. Il
vérifie l'audit local, les notebooks, un éventuel layout de données et écrit
un bundle de code sans batchs, checkpoints ni secrets lorsque ``--execute``
est fourni.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.execution import (
    ExecutionError,
    ExecutionResourceError,
    load_execution_profile,
)
from coenergy.kaggle_integration import (
    KaggleIntegrationError,
    KaggleSecurityError,
    audit_existing_kaggle_assets,
    compatibility_report,
    package_code_bundle,
    validate_notebook,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", type=Path, default=PROJECT_ROOT / "configs/execution/kaggle_v001.yaml"
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--destination", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        profile = load_execution_profile(args.profile)
        audit = audit_existing_kaggle_assets(PROJECT_ROOT)
        notebooks = [
            validate_notebook(PROJECT_ROOT / "notebooks" / name)
            for name in ("coenergy_gru_kaggle.ipynb", "coenergy_cnn1d_gru_kaggle.ipynb")
        ]
        compatibility = compatibility_report(profile, data_root=args.data_root)
        bundle = None
        if args.destination is not None:
            bundle = package_code_bundle(
                args.destination, project_root=PROJECT_ROOT, execute=args.execute
            )
        report = {
            "dry_run": not args.execute,
            "audit": audit,
            "notebooks": notebooks,
            "compatibility": compatibility,
            "bundle": bundle,
            "network_accessed": False,
            "test_batches_accessed": False,
            "published": False,
        }
    except (
        OSError,
        ValueError,
        ExecutionError,
        ExecutionResourceError,
        KaggleIntegrationError,
        KaggleSecurityError,
    ) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
