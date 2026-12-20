#!/usr/bin/env python
"""P13 — Comparaison finale multi-cibles (dry-run par défaut, sans MLflow)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.evaluation.final_comparison import (
    FinalProtocolError,
    compare_candidates,
    default_selection_rule,
    rank_candidates,
    validate_selection_rule,
)


def _load_candidates(value: str) -> list[dict[str, Any]]:
    path = Path(value)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "candidates" in payload:
        raw = payload["candidates"]
        if isinstance(raw, dict):
            normalized: list[dict[str, Any]] = []
            for cid, candidate in raw.items():
                if not isinstance(candidate, dict):
                    raise FinalProtocolError(f"Candidat {cid} invalide.")
                entry = dict(candidate)
                entry.setdefault("id", cid)
                normalized.append(entry)
            return normalized
        if isinstance(raw, list):
            return raw
    if isinstance(payload, list):
        return payload
    raise FinalProtocolError("Format de candidats invalide (liste ou {candidates: [...]}).")


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Comparaison finale CoEnergy — P13",
        "",
        "- Aucun score global unique (R² global interdit).",
        "- 29–34 : historique descriptif uniquement ; 35–40 jamais accédés.",
        "",
        "| Candidat | Split | Éligible sélection | MAE HLC | RMSE HLC | R² HLC | NMBE HLC |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for cid, entry in report["comparison"]["candidates"].items():
        target = entry["per_target"]["HLC"]
        def fmt(value):
            return f"{value:.6g}" if isinstance(value, (int, float)) else "n.d."
        lines.append(
            f"| {cid} | {entry['split']} | {entry['eligible_for_selection']} | "
            f"{fmt(target['mae'])} | {fmt(target['rmse'])} | {fmt(target['r2'])} | {fmt(target['nmbe'])} |"
        )
    if "ranking" in report:
        lines.extend(["", "## Classement par cible (validation interne 1–28)", ""])
        for target, ranking in report["ranking"]["per_target_ranking"].items():
            lines.append(f"- **{target}** : " + " > ".join(ranking))
        excluded = report["ranking"]["excluded_candidates"]
        if excluded:
            lines.extend(["", "### Exclus de la sélection", ""])
            for cid, reasons in excluded.items():
                lines.append(f"- `{cid}` : {', '.join(reasons)}")
    lines.extend(["", "## Limites", "", "- Les classements sont descriptifs ; décision finale humaine requise.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, help="JSON des candidats.")
    parser.add_argument("--selection-rule", type=Path, default=None)
    parser.add_argument("--descriptive-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "final_comparison")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        candidates = _load_candidates(args.candidates)
        rule = (
            json.loads(args.selection_rule.read_text(encoding="utf-8"))
            if args.selection_rule is not None
            else default_selection_rule()
        )
        validate_selection_rule(rule)
        comparison = compare_candidates(candidates)
        report: dict[str, Any] = {
            "schema_version": "final_comparison_report_v1",
            "dry_run": not args.execute,
            "descriptive_only": bool(args.descriptive_only),
            "comparison": comparison,
            "test_used": False,
            "test_batches_accessed": False,
            "mlflow_accessed": False,
        }
        if not args.descriptive_only:
            report["ranking"] = rank_candidates(candidates, rule)
    except (OSError, ValueError, json.JSONDecodeError, FinalProtocolError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    if not args.execute:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    destination = args.output_dir
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "final_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (destination / "final_comparison.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"Comparaison écrite : {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
