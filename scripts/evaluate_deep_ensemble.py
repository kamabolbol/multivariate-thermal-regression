#!/usr/bin/env python
"""P11 — Évalue un Deep Ensemble sur validation interne 1–28 (dry-run par défaut)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml

from coenergy.data.internal_splits import validate_internal_split
from coenergy.uncertainty.ensembles import summarize_ensemble


class DeepEnsembleCLIError(RuntimeError):
    """Configuration CLI d'ensemble invalide."""


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def build_plan(config: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    validate_internal_split(manifest)
    members = config.get("members")
    if not isinstance(members, list) or len(members) < 2:
        raise DeepEnsembleCLIError("Au moins deux membres sont requis.")
    ids = [str(item.get("id", "")) for item in members if isinstance(item, dict)]
    if len(ids) != len(members) or any(not identifier for identifier in ids) or len(set(ids)) != len(ids):
        raise DeepEnsembleCLIError("Identifiants de membres invalides ou dupliqués.")
    return {
        "dry_run": True,
        "protocol_version": str(config.get("protocol_version", "deep_ensemble_v001")),
        "split_manifest_hash": str(manifest["hash"]),
        "member_ids": ids,
        "n_members": len(ids),
        "interval_quantiles": config.get("interval_quantiles", [0.05, 0.5, 0.95]),
        "test_used": False,
        "test_batches_used": False,
        "historical_29_34_used_for_selection": False,
        "note": "Dry-run : aucun chemin de prédiction n'est ouvert.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/protocols/deep_ensemble_v001.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/uncertainty")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        config = yaml.safe_load(_resolve(args.config).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise DeepEnsembleCLIError("Configuration YAML invalide.")
        manifest = json.loads(_resolve(config.get("split_manifest", "configs/splits/internal_v001.json")).read_text(encoding="utf-8"))
        plan = build_plan(config, manifest)
    except (OSError, ValueError, yaml.YAMLError, KeyError, DeepEnsembleCLIError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    import importlib.util

    import numpy as np

    from coenergy.uncertainty.ensembles import DeepEnsembleError

    spec = importlib.util.spec_from_file_location("calibration_loader", PROJECT_ROOT / "scripts/report_residual_calibration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    predictions_members: list[dict[str, np.ndarray]] = []
    truths_reference: dict[str, np.ndarray] | None = None
    member_metadata: list[dict[str, Any]] = []
    try:
        for item in config["members"]:
            path = _resolve(item["predictions"])
            predictions, truths, batch_ids = module.load_predictions_csv(path)
            if truths_reference is None:
                truths_reference = truths
            elif any(
                not np.array_equal(truths[target], truths_reference[target])
                for target in truths_reference
            ):
                raise DeepEnsembleCLIError("Les membres ne partagent pas les mêmes vérités (split différent).")
            predictions_members.append(predictions)
            member_metadata.append({
                "id": str(item["id"]),
                "predictions": str(path),
                "has_batch_id": batch_ids is not None,
                "batch_ids": sorted(int(v) for v in np.unique(batch_ids)) if batch_ids is not None else None,
            })
        assert truths_reference is not None
        lower, _, upper = [float(v) for v in config.get("interval_quantiles", [0.05, 0.5, 0.95])]
        report = summarize_ensemble(
            predictions_members,
            truths_reference,
            lower_quantile=lower,
            upper_quantile=upper,
        )
    except (OSError, ValueError, DeepEnsembleCLIError, DeepEnsembleError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    report.update({
        "protocol_version": plan["protocol_version"],
        "split_manifest_hash": plan["split_manifest_hash"],
        "members": member_metadata,
        "test_used": False,
    })
    destination = _resolve(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else float(value))
    (destination / "deep_ensemble_summary.json").write_text(payload + "\n", encoding="utf-8")
    print(f"Rapport Deep Ensemble écrit : {destination / 'deep_ensemble_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
