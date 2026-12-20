#!/usr/bin/env python
"""P7 — Étude Optuna encadrée sur split interne 1–28 (dry-run par défaut).

Le script ne lit aucun batch et n'importe pas Optuna en dry-run. ``--execute``
exige Optuna installé et un ``--data-dir`` contenant uniquement les batches
1–28 ; les batches 29–34 et 35–40 ne sont jamais utilisés.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.data.schema import TARGET_LABELS
from coenergy.tuning.config import TuningError, load_tuning_config
from coenergy.tuning.folds import TuningFoldError
from coenergy.tuning.runner import (
    build_tuning_plan,
    load_split_manifest,
    run_all_studies,
)
from coenergy.tuning.spaces import TuningDependencyError, require_optuna

DEFAULT_CONFIGS = {
    "gru": PROJECT_ROOT / "configs/tuning/gru_v001.yaml",
    "cnn_gru": PROJECT_ROOT / "configs/tuning/cnn_gru_v001.yaml",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--model", choices=sorted(DEFAULT_CONFIGS), default=None)
    parser.add_argument("--target", choices=list(TARGET_LABELS), default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--storage", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        config_path = args.config
        if config_path is None:
            config_path = DEFAULT_CONFIGS[args.model or "gru"]
        config = load_tuning_config(config_path)
        if args.model is not None and config.model_key != args.model:
            raise TuningError(
                f"--model={args.model!r} incohérent avec la config ({config.model_key!r})."
            )
        if args.split_manifest is not None:
            import dataclasses

            config = dataclasses.replace(config, split_manifest_path=args.split_manifest)
        if args.n_trials is not None and args.n_trials <= 0:
            raise TuningError("--n-trials doit être > 0.")
        if args.storage is not None and not str(args.storage).startswith("sqlite:///"):
            raise TuningError("--storage doit être une URI sqlite:/// locale.")
        manifest = load_split_manifest(config.split_manifest_path)
        plan = build_tuning_plan(config, manifest)
        if args.n_trials is not None:
            plan["n_trials"] = int(args.n_trials)
        if args.storage is not None:
            plan["storage_uri"] = str(args.storage)
        if not args.execute:
            print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.data_dir is None:
            raise TuningError("--data-dir est requis avec --execute.")
        optuna_module = require_optuna()
        results = run_all_studies(
            config,
            manifest,
            data_dir=args.data_dir,
            optuna_module=optuna_module,
            targets=[args.target] if args.target is not None else None,
            n_trials=args.n_trials,
            storage_uri=args.storage,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (
        OSError,
        ValueError,
        TuningError,
        TuningFoldError,
        TuningDependencyError,
    ) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
