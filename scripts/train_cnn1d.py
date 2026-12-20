#!/usr/bin/env python
"""M2 — point d'entrée CLI pour l'entraînement du CNN1D sur séries brutes.

Le script se limite à :

1. lire et documenter les arguments ;
2. charger la configuration M2 typée (``configs/models/m2_cnn1d.yaml``) ;
3. appliquer les overrides CLI explicites ;
4. préparer ou recharger le normalizer temporel train-only ;
5. appeler :func:`coenergy.training.cnn_experiment.run_cnn_experiment` ;
6. afficher le résumé du run.

Aucun batch de test (35–40) n'est jamais lu : le dataset séries refuse ces
identifiants avant tout accès disque.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from pathlib import Path

from coenergy.config import M2_DEFAULT_CONFIG_PATH, M2Config, load_m2_config
from coenergy.data.paths import PROJECT_ROOT
from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_normalization import load_or_fit_series_normalization
from coenergy.models.factory import model_metadata
from coenergy.training.cnn_experiment import run_cnn_experiment

MODEL_KEY = "cnn1d"
SMOKE_MAX_ROWS_PER_BATCH = 64
DEFAULT_EVAL_BATCH_SIZE = 2048


def _resolve_output_dir(value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _apply_overrides(config: M2Config, args: argparse.Namespace) -> tuple[M2Config, Path | None]:
    if args.epochs is not None and args.epochs <= 0:
        raise SystemExit("--epochs doit être > 0.")
    if args.batch_size is not None and args.batch_size <= 0:
        raise SystemExit("--batch-size doit être > 0.")
    if args.patience is not None and args.patience < 0:
        raise SystemExit("--patience doit être >= 0.")
    if args.seed is not None and args.seed < 0:
        raise SystemExit("--seed doit être >= 0.")
    if args.num_workers != 0:
        raise SystemExit(
            "--num-workers doit valoir 0 : le chargement est volontairement mono-processus, "
            "partition par partition (un seul batch en RAM)."
        )
    if args.max_rows_per_batch is not None and args.max_rows_per_batch <= 0:
        raise SystemExit("--max-rows-per-batch doit être > 0.")

    epochs = (
        args.epochs
        if args.epochs is not None
        else (1 if args.smoke_test else config.training.epochs)
    )
    max_rows = args.max_rows_per_batch
    if max_rows is None and args.smoke_test:
        max_rows = SMOKE_MAX_ROWS_PER_BATCH

    training = dataclasses.replace(
        config.training,
        epochs=int(epochs),
        patience=args.patience if args.patience is not None else config.training.patience,
        batch_size=(args.batch_size if args.batch_size is not None else config.training.batch_size),
        seed=args.seed if args.seed is not None else config.training.seed,
        device=args.device if args.device is not None else config.training.device,
    )
    output_dir = _resolve_output_dir(args.output_dir)
    updated = dataclasses.replace(
        config,
        training=training,
        checkpoint_root=output_dir if output_dir is not None else config.checkpoint_root,
    )
    return updated, max_rows


def train(args: argparse.Namespace) -> int:
    config = load_m2_config(args.config)
    config, max_rows_per_batch = _apply_overrides(config, args)

    if args.smoke_test and args.normalization_path is None:
        normalization_path: Path | None = None
    elif args.normalization_path is not None:
        normalization_path = Path(args.normalization_path).expanduser()
        if not normalization_path.is_absolute():
            normalization_path = PROJECT_ROOT / normalization_path
    else:
        normalization_path = config.checkpoint_root / "series_normalization.json"

    normalization, normalization_source = load_or_fit_series_normalization(
        args.data_dir,
        config.data.train_batch_ids,
        path=normalization_path,
        refit=bool(args.refit_normalization),
        ddof=config.normalization.ddof,
        epsilon=config.normalization.epsilon,
        max_rows_per_batch=max_rows_per_batch,
    )

    run_name = args.run_name
    if run_name is None:
        run_name = config.default_run_name + ("_smoke" if args.smoke_test else "")

    outcome = run_cnn_experiment(
        config=config,
        data_dir=Path(args.data_dir),
        normalization=normalization,
        normalization_source=normalization_source,
        checkpoint_root=config.checkpoint_root,
        eval_batch_size=DEFAULT_EVAL_BATCH_SIZE,
        max_rows_per_batch=max_rows_per_batch,
        run_name=run_name,
        experiment_name=args.experiment_name,
        smoke_test=bool(args.smoke_test),
        command=" ".join(["uv", "run", "python", "scripts/train_cnn1d.py", *args.argv]),
    )

    result = outcome.result
    metadata = model_metadata(MODEL_KEY)
    print(f"\nRun ID            : {outcome.run_id}")
    print(f"Répertoire        : {outcome.run_dir}")
    print(f"Checkpoint        : {outcome.checkpoint_path}")
    print(f"Normalizer        : {normalization_source}")
    print(f"Normalizer hash   : {outcome.normalization_hash}")
    print(
        "Provenance        : "
        f"{outcome.lineage['provenance_source']} | commit={outcome.lineage['commit']} | "
        f"parent={outcome.lineage['parent_commit']} | "
        f"parent_verification={outcome.lineage['parent_verification']} | "
        f"git_available={outcome.lineage['git_available']} | "
        f"git_history_included={outcome.lineage['git_history_included']}"
    )
    print(f"Checkpoint SHA256 : {outcome.checkpoint_sha256}")
    print(f"Meilleure epoch   : {result.best_epoch} (val_loss={result.best_val_loss:.5f})")
    print(
        f"Epochs exécutées  : {result.epochs_run} / {config.training.epochs} "
        f"(arrêt={result.stop_reason})"
    )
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
    print("Métriques M2 :")
    print(
        "  positivité (%)  : "
        + ", ".join(
            f"{target}={outcome.extra_metrics[f'pct_positive_{target}']:.2f}"
            for target in TARGET_LABELS
        )
    )
    print(
        f"  résidu HLC max  : {outcome.extra_metrics['hlc_residual_max_abs']:.3e} "
        f"| MAE={outcome.extra_metrics['hlc_residual_mae']:.3e}"
    )
    print(
        "NaN               : "
        f"{[name for name, value in outcome.combined_metrics.items() if not math.isfinite(value)] or 'aucun'}"
    )
    print(f"HLC cohérent      : {result.evaluation.hlc_consistency['ok']}")
    print(f"Artefacts         : {sorted(path.name for path in outcome.run_dir.iterdir())}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "M2 — CNN1D sur séries temporelles brutes (T_int, U ; batches train 1-28, "
            "validation 29-34). Le jeu de test 35-40 est inaccessible."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=M2_DEFAULT_CONFIG_PATH,
        help="Chemin du YAML de configuration M2 (défaut : configs/models/m2_cnn1d.yaml).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help=(
            "Répertoire des données : layout plat (batch_1.pt..batch_34.pt) ou "
            "layout Kaggle avec sous-répertoires train/ et validation/."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Taille de batch d'entraînement (override de la configuration).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Nombre d'epochs (override de la configuration ; 1 par défaut en smoke test).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Graine globale Python/NumPy/PyTorch (override).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Patience d'early stopping (override).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="Périphérique d'exécution (défaut : configuration, 'auto').",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Toujours 0 : chargement mono-processus partition par partition.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Mode smoke : 1 epoch par défaut et plafonne les lignes par batch "
            f"({SMOKE_MAX_ROWS_PER_BATCH} par défaut) ; le normalizer n'est pas écrit "
            "au chemin canonique."
        ),
    )
    parser.add_argument(
        "--max-rows-per-batch",
        type=int,
        default=None,
        help="Plafonne le nombre de lignes lues par batch (smoke tests).",
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help=(
            "Nom explicite de l'expérience MLflow (défaut : configuration "
            "mlflow.experiment_name = CoEnergy-M2-CNN1D)."
        ),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Nom du run MLflow (défaut : configuration ou suffixe '_smoke').",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Répertoire racine des checkpoints et du normalizer par défaut "
            "(défaut : config.checkpointing.root)."
        ),
    )
    parser.add_argument(
        "--normalization-path",
        default=None,
        help=(
            "Chemin d'un normalizer JSON. S'il existe, il est rechargé et vérifié ; "
            "sinon il est ajusté sur le train et sauvegardé."
        ),
    )
    parser.add_argument(
        "--refit-normalization",
        action="store_true",
        help="Reforce l'ajustement du normalizer train-only même si le fichier existe.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    args.argv = raw_argv
    return args


def main(argv: list[str] | None = None) -> int:
    return train(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
