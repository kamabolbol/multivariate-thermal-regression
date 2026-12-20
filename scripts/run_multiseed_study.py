#!/usr/bin/env python
"""P10 — Étude multi-seeds sur le split interne 1–28 (dry-run par défaut)."""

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
from coenergy.data.schema import TEST_BATCHES


class MultiSeedCLIError(RuntimeError):
    """Configuration multi-seeds invalide."""


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_plan(config: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    validate_internal_split(manifest)
    seeds = [int(value) for value in config.get("seeds", [])]
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise MultiSeedCLIError("seeds doit être une liste non vide d'entiers >= 0 sans doublon.")
    max_seeds = int(config.get("budget", {}).get("max_seeds", len(seeds)))
    if len(seeds) > max_seeds:
        raise MultiSeedCLIError("Nombre de seeds supérieur au budget déclaré.")
    if {int(v) for v in manifest.get("source_batches", [])} - set(range(1, 29)):
        raise MultiSeedCLIError("Le split doit rester strictement dans 1–28.")
    if manifest.get("test_batches_accessed") is not False:
        raise MultiSeedCLIError("Le manifeste doit déclarer test_batches_accessed=false.")
    models = config.get("models") or {}
    if not isinstance(models, dict) or not models:
        raise MultiSeedCLIError("models doit être un mapping non vide.")
    planned: list[dict[str, Any]] = []
    for model_key, model_cfg in models.items():
        cfg_path = _resolve(model_cfg["config"])
        if not cfg_path.is_file():
            raise MultiSeedCLIError(f"Config modèle introuvable : {cfg_path}")
        prefix = str(model_cfg.get("run_name_prefix") or model_key)
        for seed in seeds:
            planned.append(
                {
                    "model_key": str(model_key),
                    "config": str(cfg_path),
                    "seed": seed,
                    "run_name": f"{prefix}_seed{seed}",
                }
            )
    return {
        "dry_run": True,
        "protocol_version": str(config.get("protocol_version", "multiseed_v001")),
        "split_manifest_hash": str(manifest["hash"]),
        "split_manifest_path": str(config.get("split_manifest", "configs/splits/internal_v001.json")),
        "seeds": seeds,
        "models": sorted(str(key) for key in models),
        "planned_runs": planned,
        "n_planned_runs": len(planned),
        "test_used": False,
        "test_batches_used": False,
        "historical_29_34_used_for_selection": False,
        "test_batch_ids_forbidden": list(TEST_BATCHES),
        "selection_rule": str(config.get("selection_rule", "")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/protocols/multiseed_v001.yaml")
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        config = yaml.safe_load(_resolve(args.config).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise MultiSeedCLIError("Configuration YAML invalide.")
        manifest_path = _resolve(args.split_manifest or config.get("split_manifest", "configs/splits/internal_v001.json"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        plan = build_plan(config, manifest)
    except (OSError, ValueError, yaml.YAMLError, KeyError, MultiSeedCLIError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    # Exécution réelle : lancements séquentiels, un seul GPU à la fois, jamais de test.
    import subprocess

    for item in plan["planned_runs"]:
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "train_series.py"),
            "--config",
            item["config"],
            "--split-manifest",
            str(manifest_path),
            "--seed",
            str(item["seed"]),
            "--run-name",
            item["run_name"],
            "--execute",
        ]
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            print(f"ERREUR : run multi-seed échoué pour {item['run_name']}.", file=sys.stderr)
            return completed.returncode or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
