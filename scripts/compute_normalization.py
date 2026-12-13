#!/usr/bin/env python
"""Calcule la normalisation train-only des entrées brutes et des cibles.

Seuls les batchs 1–28 sont parcourus. Les statistiques sont accumulées en
``float64``, un batch à la fois, sans concaténation.

Les statistiques des 30 features ne sont **pas** recalculées : elles sont
référencées depuis ``standard_v001.json`` (hash SHA-256 inclus).

Sortie : ``data/processed/normalization.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch

from coenergy.config import PROJECT_ROOT, load_project_config
from coenergy.data.loader import iter_batches
from coenergy.data.manifest import sha256_file
from coenergy.data.paths import DATASET_MANIFEST_PATH, FEATURES_DIR, NORMALIZATION_PATH
from coenergy.data.schema import (
    CDT_LABELS,
    DEFAULT_SEED,
    HB_LABELS,
    N_PER_BATCH,
    TARGET_LABELS,
    TARGET_UNITS,
    TRAIN_BATCHES,
)
from coenergy.features.schema import FEATURE_NAMES, FEATURE_VERSION

DEFAULT_OUTPUT = NORMALIZATION_PATH
DEFAULT_SCALER = PROJECT_ROOT / "data" / "processed" / "normalization" / "standard_v001.json"
DEFAULT_DATASET_MANIFEST = DATASET_MANIFEST_PATH
DEFAULT_FEATURE_MANIFEST = FEATURES_DIR / "normalized_manifest.json"
EPSILON = 1e-8
DDOF = 0


@dataclass
class Accumulator:
    """Accumulateur sum / sum-of-squares en float64."""

    count: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    batches: int = 0

    def add(self, tensor: torch.Tensor) -> None:
        values = tensor.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        if not torch.isfinite(values).all():
            raise ValueError("Valeurs non finies détectées pendant la normalisation.")
        self.count += int(values.numel())
        self.total += float(values.sum().item())
        self.total_sq += float((values * values).sum().item())
        self.batches += 1

    def summary(self) -> dict:
        if self.count == 0:
            raise ValueError("Accumulateur vide.")
        mean = self.total / self.count
        variance = self.total_sq / self.count - mean * mean
        raw_std = math.sqrt(max(variance, 0.0))
        constant = raw_std <= EPSILON
        std = max(raw_std, EPSILON)
        return {
            "mean": mean,
            "std": std,
            "count": self.count,
            "raw_std": raw_std,
            "constant": constant,
            "ddof": DDOF,
        }


def _jsonable(payload: dict) -> dict:
    """Convertit récursivement les scalaires numpy/torch en types Python."""

    if isinstance(payload, dict):
        return {key: _jsonable(value) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_jsonable(value) for value in payload]
    if isinstance(payload, (torch.Tensor,)):
        return payload.detach().cpu().tolist()
    if hasattr(payload, "item") and not isinstance(payload, (str, bytes)):
        return payload.item()
    return payload


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def compute_train_statistics(batch_ids: list[int]) -> tuple[dict, dict, list[str]]:
    input_acc = {name: Accumulator() for name in ("T_int", "U")}
    target_acc = {name: Accumulator() for name in TARGET_LABELS}
    constants: set[str] = set()

    for batch_id, batch in iter_batches(batch_ids, allow_test=False):
        input_acc["T_int"].add(batch.indoor_temperature)
        input_acc["U"].add(batch.indoor_U)

        target_values = {
            "HLC": batch.HLC,
            "HLC_mit": batch.Hb[:, 0],
            "HLC_ext": batch.Hb[:, 1],
            "tau_b": batch.CDT[:, 0],
            "tau_n": batch.CDT[:, 1],
            "tau_inf": batch.CDT[:, 2],
        }
        for name, values in target_values.items():
            target_acc[name].add(values)

        del batch, target_values
        print(
            f"  batch {batch_id:02d} — T_int count={input_acc['T_int'].count:,} "
            f"— HLC mean={target_acc['HLC'].total / max(target_acc['HLC'].count, 1):.4f}",
            flush=True,
        )

    inputs = {"T_int": input_acc["T_int"].summary(), "U": input_acc["U"].summary()}
    targets = {name: target_acc[name].summary() for name in TARGET_LABELS}
    for name, stats in {**inputs, **targets}.items():
        if stats["constant"]:
            constants.add(name)
    return inputs, targets, sorted(constants)


def build_normalization(*, seed: int = DEFAULT_SEED) -> dict:
    config = load_project_config()
    if list(config.data.train_batch_ids) != list(TRAIN_BATCHES):
        raise ValueError("Les batchs de train de la configuration ne correspondent pas au schéma.")
    if any(batch_id not in TRAIN_BATCHES for batch_id in config.data.train_batch_ids):
        raise ValueError("Un batch non-train a été demandé pour la normalisation.")

    scaler_path = DEFAULT_SCALER
    scaler = _load_json(scaler_path)
    if scaler.get("train_batch_ids") != list(TRAIN_BATCHES):
        raise ValueError("Le scaler de référence n'a pas été ajusté sur les batchs 1–28.")
    if scaler.get("targets_normalized") is not False:
        raise ValueError("Le scaler de référence ne doit pas normaliser les cibles.")
    if list(scaler.get("columns", [])) != list(FEATURE_NAMES):
        raise ValueError("Les colonnes du scaler ne correspondent pas au contrat v002.")

    dataset_manifest = _load_json(DEFAULT_DATASET_MANIFEST)
    feature_manifest = _load_json(DEFAULT_FEATURE_MANIFEST)

    print(f"Batchs train : {len(TRAIN_BATCHES)} ({TRAIN_BATCHES[0]}..{TRAIN_BATCHES[-1]})")
    inputs, targets, constants = compute_train_statistics(list(TRAIN_BATCHES))

    expected_input_count = len(TRAIN_BATCHES) * N_PER_BATCH * 240
    expected_target_count = len(TRAIN_BATCHES) * N_PER_BATCH
    for name, stats in inputs.items():
        if stats["count"] != expected_input_count:
            raise ValueError(f"{name}: count {stats['count']} ≠ attendu {expected_input_count}")
    for name, stats in targets.items():
        if stats["count"] != expected_target_count:
            raise ValueError(f"{name}: count {stats['count']} ≠ attendu {expected_target_count}")

    delta = targets["HLC"]["mean"] - (targets["HLC_mit"]["mean"] + targets["HLC_ext"]["mean"])
    if abs(delta) >= 1e-3:
        raise ValueError(f"Cohérence des moyennes HLC rompue : écart {delta:.6e}")
    if any(stats["constant"] for stats in targets.values()):
        raise ValueError("Une cible constante a été détectée : décision scientifique requise.")

    import mlflow

    payload = {
        "inputs": inputs,
        "targets": targets,
        "features": {
            "reference": scaler_path.name,
            "reference_path": str(scaler_path.relative_to(PROJECT_ROOT)),
            "hash": sha256_file(scaler_path),
            "feature_version": FEATURE_VERSION,
            "columns": list(scaler["columns"]),
            "mean": scaler["mean"],
            "scale": scaler["scale"],
            "count": scaler["n_rows_fit"],
            "targets_normalized": False,
        },
        "metadata": {
            "split": "train_only",
            "batch_ids": list(TRAIN_BATCHES),
            "n_batches": len(TRAIN_BATCHES),
            "n_rows": expected_target_count,
            "seed": int(seed),
            "method": "streaming_sum_sumsq_float64",
            "ddof": DDOF,
            "epsilon": EPSILON,
            "constant_columns": constants,
            "dataset_hash": dataset_manifest["aggregate_sha256"],
            "feature_manifest_hash": feature_manifest["aggregate_sha256"],
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "mlflow_version": mlflow.__version__,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "units": {
                "inputs": {"T_int": "°C", "U": "W"},
                "targets": TARGET_UNITS,
            },
            "target_labels": list(TARGET_LABELS),
            "hb_labels": list(HB_LABELS),
            "cdt_labels": list(CDT_LABELS),
            "source": "scripts/compute_normalization.py",
        },
    }
    return _jsonable(payload)


def write_json_atomic(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcule la normalisation train-only (batchs 1–28)."
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = Path(args.output)
    payload = build_normalization(seed=args.seed)
    write_json_atomic(payload, output)

    inputs = payload["inputs"]
    targets = payload["targets"]
    print("\nStatistiques de normalisation (train-only) :")
    for name in ("T_int", "U"):
        stats = inputs[name]
        print(
            f"  {name:8s} mean={stats['mean']:.6f} std={stats['std']:.6f} count={stats['count']:,}"
        )
    for name in TARGET_LABELS:
        stats = targets[name]
        print(
            f"  {name:8s} mean={stats['mean']:.6f} std={stats['std']:.6f} count={stats['count']:,}"
        )
    print(
        f"\nÉcart moyen HLC - (HLC_mit + HLC_ext) : {targets['HLC']['mean'] - (targets['HLC_mit']['mean'] + targets['HLC_ext']['mean']):.3e}"
    )
    print(f"Colonnes constantes : {payload['metadata']['constant_columns'] or 'aucune'}")
    print(f"Fichier : {output}")
    print(f"SHA-256 scaler features : {payload['features']['hash']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
