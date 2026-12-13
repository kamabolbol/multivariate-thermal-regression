#!/usr/bin/env python
"""M1 — point d'entrée mince pour l'entraînement du MLP.

Toute la logique vit dans :mod:`coenergy.training.experiment` et
:mod:`coenergy.training.trainer`. Ce script se limite à :

1. lire les arguments ;
2. charger la configuration typée ;
3. appliquer les overrides CLI explicites ;
4. appeler le moteur ;
5. afficher le résultat.
"""

from __future__ import annotations

import argparse
import dataclasses
import math

from coenergy.config import ProjectConfig, load_project_config
from coenergy.data.normalization import load_normalization
from coenergy.data.paths import CHECKPOINTS_DIR
from coenergy.data.schema import TARGET_LABELS
from coenergy.models.factory import model_metadata
from coenergy.training.experiment import run_training_experiment

MODEL_KEY = "mlp"
EXPERIMENT_KEY = "sprint1_mlp"
CHECKPOINT_ROOT = CHECKPOINTS_DIR / "M1_MLP_seed42"
EVAL_BATCH_SIZE = 4096


def _apply_overrides(config: ProjectConfig, args: argparse.Namespace) -> ProjectConfig:
    if args.epochs is not None and args.epochs <= 0:
        raise SystemExit("--epochs doit être > 0.")
    if args.patience is not None and args.patience < 0:
        raise SystemExit("--patience doit être >= 0.")
    if args.batch_size is not None and args.batch_size <= 0:
        raise SystemExit("--batch-size doit être > 0.")
    if args.seed is not None and args.seed < 0:
        raise SystemExit("--seed doit être >= 0.")

    training = dataclasses.replace(
        config.training,
        epochs=args.epochs if args.epochs is not None else config.training.epochs,
        patience=args.patience if args.patience is not None else config.training.patience,
        batch_size=(args.batch_size if args.batch_size is not None else config.training.batch_size),
        seed=args.seed if args.seed is not None else config.training.seed,
        device=args.device if args.device is not None else config.training.device,
    )
    return dataclasses.replace(config, training=training)


def _model_kwargs(config: ProjectConfig, normalization: dict) -> dict:
    targets = normalization["targets"]
    return {
        "input_dim": config.model.input_dim,
        "hidden_dims": (config.model.hidden_dim, config.model.embedding_dim),
        "hb_means": (targets["HLC_mit"]["mean"], targets["HLC_ext"]["mean"]),
        "cdt_means": (
            targets["tau_b"]["mean"],
            targets["tau_n"]["mean"],
            targets["tau_inf"]["mean"],
        ),
    }


def train(args: argparse.Namespace) -> int:
    config = _apply_overrides(load_project_config(), args)
    normalization = load_normalization()
    if normalization["metadata"]["batch_ids"] != list(config.data.train_batch_ids):
        raise SystemExit("La normalisation n'est pas train-only sur le split attendu.")

    run_name = args.run_name or config.experiment.run_naming["m1"]
    outcome = run_training_experiment(
        project_config=config,
        model_key=MODEL_KEY,
        experiment_key=EXPERIMENT_KEY,
        run_name=run_name,
        normalization=normalization,
        train_batch_ids=config.data.train_batch_ids,
        val_batch_ids=config.data.val_batch_ids,
        model_kwargs=_model_kwargs(config, normalization),
        checkpoint_root=CHECKPOINT_ROOT,
        eval_batch_size=EVAL_BATCH_SIZE,
        command="uv run python scripts/train_mlp.py",
    )

    result = outcome.result
    metadata = model_metadata(MODEL_KEY)
    print(f"\nRun ID            : {outcome.run_id}")
    print(f"Répertoire        : {outcome.run_dir}")
    print(f"Checkpoint        : {result.checkpoint_path}")
    print(f"Meilleure epoch   : {result.best_epoch} (val_loss={result.best_val_loss:.5f})")
    print(f"Durée             : {result.elapsed_seconds:.1f} s")
    print(f"Modèle            : {metadata['model_id']} — {metadata['name']}")
    print("Métriques physiques de validation :")
    for target in TARGET_LABELS:
        print(
            f"  {target:8s} MAE={result.metrics[f'mae_{target}']:.4f} "
            f"RMSE={result.metrics[f'rmse_{target}']:.4f} "
            f"R²={result.metrics[f'r2_{target}']:.4f} "
            f"NMBE={result.metrics[f'nmbe_{target}']:.3f}"
        )
    print(
        "NaN               : "
        f"{[name for name, value in result.metrics.items() if not math.isfinite(value)] or 'aucun'}"
    )
    print(f"HLC cohérent      : {result.evaluation.hlc_consistency['ok']}")
    print(f"Artefacts         : {sorted(path.name for path in outcome.run_dir.iterdir())}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M1 — MLP sur features_30_v002.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return train(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
