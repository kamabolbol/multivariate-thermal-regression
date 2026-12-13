#!/usr/bin/env python
"""Profile une epoch d'entraînement M1 sans écrire dans MLflow ni sur disque.

Le dataset est limité aux ``--max-batches`` premières partitions du train. Ce
script sert à mesurer le coût CPU/GPU et à repérer les goulots d'étranglement
(chargement Parquet vs forward/backward), pas à produire un modèle.
"""

from __future__ import annotations

import argparse
import time
from statistics import median
from typing import Any

import torch
from torch import nn

from coenergy.config import load_project_config
from coenergy.data.normalization import load_normalization
from coenergy.data.torch_dataset import ThermalSimulationDataset
from coenergy.models.factory import build_model
from coenergy.training.loop import (
    LossWeights,
    build_target_statistics,
    train_one_epoch,
)
from coenergy.training.seeding import seed_everything


class _LimitedDataset:
    """Expose ``iter_batches`` mais s'arrête après ``max_batches`` batches."""

    def __init__(self, dataset: ThermalSimulationDataset, max_batches: int) -> None:
        self._dataset = dataset
        self._max_batches = int(max_batches)

    def __len__(self) -> int:
        return min(len(self._dataset), self._max_batches * 64)

    def iter_batches(self, batch_size: int = 256, *, shuffle: bool = False, generator=None):
        for index, batch in enumerate(
            self._dataset.iter_batches(batch_size=batch_size, shuffle=shuffle, generator=generator)
        ):
            if index >= self._max_batches:
                break
            yield batch


def _model_kwargs(config, normalization: dict) -> dict[str, Any]:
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


def profile(args: argparse.Namespace) -> int:
    config = load_project_config()
    normalization = load_normalization()
    device = seed_everything(config.training.seed, device=args.device or config.training.device)

    batches = list(config.data.train_batch_ids)[: args.max_partitions]
    dataset = _LimitedDataset(
        ThermalSimulationDataset(batches, normalization, source="parquet"),
        args.max_batches,
    )
    model = build_model("mlp", device=device, **_model_kwargs(config, normalization))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.training.lr, weight_decay=config.training.weight_decay
    )
    criterion = nn.SmoothL1Loss(beta=config.training.loss_beta)
    target_stats = build_target_statistics(normalization, device)
    weights = LossWeights(
        **{key.lower(): value for key, value in config.training.loss_weights.items()}
    )

    durations: list[float] = []
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        metrics = train_one_epoch(
            model,
            dataset,
            optimizer,
            criterion,
            target_stats,
            weights,
            device=device,
            batch_size=config.training.batch_size,
            grad_clip=config.training.grad_clip,
        )
        elapsed = time.perf_counter() - started
        durations.append(elapsed)
        print(
            f"epoch {epoch:02d}  {elapsed:7.3f}s  loss={metrics['train_loss']:.4f}  "
            f"grad={metrics['grad_norm']:.3f}  rows={int(metrics['n_rows'])}",
            flush=True,
        )

    if args.record_shapes:
        _profile_epoch(model, dataset, optimizer, criterion, target_stats, weights, config, device)

    print(
        f"\nmédiane={median(durations):.3f}s  min={min(durations):.3f}s  max={max(durations):.3f}s"
    )
    return 0


def _profile_epoch(
    model, dataset, optimizer, criterion, target_stats, weights, config, device
) -> None:
    """Trace CPU/CUDA d'une epoch (activé uniquement avec ``--record-shapes``)."""

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
    ) as profiler:
        train_one_epoch(
            model,
            dataset,
            optimizer,
            criterion,
            target_stats,
            weights,
            device=device,
            batch_size=config.training.batch_size,
            grad_clip=config.training.grad_clip,
        )
    print(profiler.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile une epoch M1 (dataset réduit).")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-partitions", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--record-shapes", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return profile(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
