"""Sauvegarde et rechargement atomiques des checkpoints.

Le checkpoint contient tout ce qui est nécessaire pour reprendre un
entraînement ou auditer un run : modèle, optimiseur, scheduler, configuration,
normalisation, seed, SHA Git et meilleure perte de validation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    config: dict,
    normalization: dict,
    feature_normalization: dict,
    seed: int,
    git_commit: str,
    best_val_loss: float,
    extra_state: dict[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": config,
        "normalization": normalization,
        "feature_normalization": feature_normalization,
        "model_config": model.architecture_config()
        if hasattr(model, "architecture_config")
        else {},
        "seed": int(seed),
        "git_commit": str(git_commit),
        "best_val_loss": float(best_val_loss),
    }
    if extra_state is not None:
        payload["resume_state"] = dict(extra_state)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return destination


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {source}")
    return torch.load(source, map_location=map_location, weights_only=False)


__all__ = ["load_checkpoint", "save_checkpoint"]
