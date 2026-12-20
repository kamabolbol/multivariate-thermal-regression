#!/usr/bin/env python
"""P6 — Construit un diagnostic scientifique structuré (dry-run par défaut)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.evaluation.science import (
    ScienceDiagnosticError,
    build_science_diagnostic,
    load_hypotheses,
    render_markdown,
)


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/protocols/hypotheses_v001.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports/analysis/science_diagnostic.md")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        config = load_hypotheses(_resolve(args.config))
        report = build_science_diagnostic(
            config,
            context={"config_path": str(args.config), "dry_run": not args.execute},
        )
    except (OSError, ValueError, ScienceDiagnosticError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    if not args.execute:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    destination = _resolve(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_markdown(report), encoding="utf-8")
    destination.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Diagnostic écrit : {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
