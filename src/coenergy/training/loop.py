"""Boucle d'entraînement, perte multi-sorties et checkpoint complet."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # avant pyplot : aucun serveur graphique requis

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from coenergy.data.schema import OUTPUT_SLICES, TARGET_LABELS
from coenergy.evaluation.metrics import mae, r2, rmse
from coenergy.training.checkpoint import load_checkpoint, save_checkpoint


@dataclass(frozen=True)
class LossWeights:
    hlc: float = 1.0
    hb: float = 1.0
    cdt: float = 2.0


def build_target_statistics(normalization: dict, device: torch.device) -> dict[str, torch.Tensor]:
    targets = normalization["targets"]

    def tensor(values: list[float]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32, device=device)

    return {
        "hb_mean": tensor([targets["HLC_mit"]["mean"], targets["HLC_ext"]["mean"]]),
        "hb_std": tensor([targets["HLC_mit"]["std"], targets["HLC_ext"]["std"]]),
        "cdt_mean": tensor(
            [targets["tau_b"]["mean"], targets["tau_n"]["mean"], targets["tau_inf"]["mean"]]
        ),
        "cdt_std": tensor(
            [targets["tau_b"]["std"], targets["tau_n"]["std"], targets["tau_inf"]["std"]]
        ),
        "hlc_mean": tensor([targets["HLC"]["mean"]]),
        "hlc_std": tensor([targets["HLC"]["std"]]),
    }


def compute_loss(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    statistics: dict[str, torch.Tensor],
    weights: LossWeights,
    criterion: nn.Module,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Perte Smooth L1 dans l'espace normalisé, sorties physiques.

    ``HLC`` est reconstruit en physique puis restandardisé avec ses propres
    statistiques. Il n'est jamais obtenu en additionnant des composantes
    normalisées d'échelles différentes.
    """

    hb_pred_std = (outputs["Hb"] - statistics["hb_mean"]) / statistics["hb_std"]
    hb_true_std = torch.stack([targets["HLC_mit"], targets["HLC_ext"]], dim=1)

    cdt_pred_std = (outputs["CDT"] - statistics["cdt_mean"]) / statistics["cdt_std"]
    cdt_true_std = torch.stack([targets["tau_b"], targets["tau_n"], targets["tau_inf"]], dim=1)

    hlc_pred_std = (outputs["HLC"].squeeze(1) - statistics["hlc_mean"].squeeze(0)) / (
        statistics["hlc_std"].squeeze(0)
    )
    hlc_true_std = targets["HLC"]

    loss_hlc = criterion(hlc_pred_std, hlc_true_std)
    loss_hb = criterion(hb_pred_std, hb_true_std)
    loss_cdt = criterion(cdt_pred_std, cdt_true_std)
    total = weights.hlc * loss_hlc + weights.hb * loss_hb + weights.cdt * loss_cdt
    return total, {"hlc": loss_hlc.detach(), "hb": loss_hb.detach(), "cdt": loss_cdt.detach()}


def _batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
    input_key: str = "features",
    input_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict]:
    features = batch[input_key].to(device, non_blocking=True)
    if input_transform is not None:
        features = input_transform(features)
    targets = {
        name: value.to(device, non_blocking=True) for name, value in batch["targets"].items()
    }
    return features, targets


def train_one_epoch(
    model: nn.Module,
    dataset: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    statistics: dict[str, torch.Tensor],
    weights: LossWeights,
    *,
    device: torch.device,
    batch_size: int,
    grad_clip: float,
    generator: torch.Generator | None = None,
    input_key: str = "features",
    input_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_rows = 0
    grad_norms: list[float] = []
    learning_rate = float(optimizer.param_groups[0]["lr"])

    for batch in dataset.iter_batches(batch_size=batch_size, shuffle=True, generator=generator):
        features, targets = _batch_to_device(batch, device, input_key, input_transform)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(features)
        loss, _ = compute_loss(outputs, targets, statistics, weights, criterion)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Perte non finie : {loss.item()}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        rows = int(features.shape[0])
        total_loss += float(loss.detach().item()) * rows
        total_rows += rows
        grad_norms.append(float(grad_norm.detach().item()))

    if total_rows == 0:
        raise RuntimeError("Aucune ligne d'entraînement.")
    return {
        "train_loss": total_loss / total_rows,
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else float("nan"),
        "lr": learning_rate,
        "n_rows": float(total_rows),
    }


@torch.no_grad()
def validate_loss(
    model: nn.Module,
    dataset: Any,
    criterion: nn.Module,
    statistics: dict[str, torch.Tensor],
    weights: LossWeights,
    *,
    device: torch.device,
    batch_size: int,
    input_key: str = "features",
    input_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_rows = 0
    for batch in dataset.iter_batches(batch_size=batch_size, shuffle=False):
        features, targets = _batch_to_device(batch, device, input_key, input_transform)
        outputs = model(features)
        loss, _ = compute_loss(outputs, targets, statistics, weights, criterion)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Perte de validation non finie : {loss.item()}")
        rows = int(features.shape[0])
        total_loss += float(loss.item()) * rows
        total_rows += rows
    if total_rows == 0:
        raise RuntimeError("Aucune ligne de validation.")
    return total_loss / total_rows


def _target_output(outputs: dict[str, torch.Tensor], target: str) -> torch.Tensor:
    source, column = OUTPUT_SLICES[target]
    values = outputs[source]
    if column is None:
        return values.squeeze(1)
    return values[:, column]


@torch.no_grad()
def predict_physical(
    model: nn.Module,
    dataset: Any,
    *,
    device: torch.device,
    batch_size: int,
    input_key: str = "features",
    input_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    include_batch_metadata: bool = False,
) -> Any:
    """Retourne prédictions et cibles en unités physiques.

    Si ``include_batch_metadata=True`` (nouveaux exports P9), retourne aussi le
    tableau des ``batch_id`` (ou ``None`` si le dataset ne les expose pas).
    Le schéma de retour historique (2-uplet) reste inchangé par défaut.
    """

    model.eval()
    predictions: dict[str, list[np.ndarray]] = {name: [] for name in TARGET_LABELS}
    truths: dict[str, list[np.ndarray]] = {name: [] for name in TARGET_LABELS}
    batch_id_parts: list[np.ndarray] = []

    for batch in dataset.iter_batches(batch_size=batch_size, shuffle=False):
        features = batch[input_key].to(device, non_blocking=True)
        if input_transform is not None:
            features = input_transform(features)
        outputs = model(features)
        for target in TARGET_LABELS:
            predictions[target].append(
                _target_output(outputs, target).detach().cpu().numpy().astype(np.float64)
            )
            truths[target].append(batch["targets_physical"][target].numpy().astype(np.float64))
        if include_batch_metadata and "batch_id" in batch:
            batch_id_parts.append(
                np.asarray(batch["batch_id"]).reshape(-1).astype(np.int64, copy=False)
            )

    pred_np = {name: np.concatenate(parts) for name, parts in predictions.items()}
    true_np = {name: np.concatenate(parts) for name, parts in truths.items()}
    if not include_batch_metadata:
        return pred_np, true_np
    n_rows = int(next(iter(true_np.values())).size)
    batch_ids = np.concatenate(batch_id_parts) if batch_id_parts else None
    if batch_ids is not None and batch_ids.size != n_rows:
        raise ValueError("batch_id de validation incohérent avec le nombre de prédictions.")
    return pred_np, true_np, batch_ids


@torch.no_grad()
def validate_epoch_with_metrics(
    model: nn.Module,
    dataset: Any,
    criterion: nn.Module,
    statistics: dict[str, torch.Tensor],
    weights: LossWeights,
    *,
    device: torch.device,
    batch_size: int,
    input_key: str = "features",
    input_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[float, dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Évalue une epoch : perte de validation et MAE/RMSE/R² physiques par cible.

    Un seul passage de validation est effectué : la perte est accumulée comme
    dans :func:`validate_loss` et les sorties physiques sont conservées pour le
    calcul des métriques par cible, sans modifier l'état du modèle ni le RNG.
    """

    model.eval()
    total_loss = 0.0
    total_rows = 0
    predictions: dict[str, list[np.ndarray]] = {name: [] for name in TARGET_LABELS}
    truths: dict[str, list[np.ndarray]] = {name: [] for name in TARGET_LABELS}

    for batch in dataset.iter_batches(batch_size=batch_size, shuffle=False):
        features, targets = _batch_to_device(batch, device, input_key, input_transform)
        outputs = model(features)
        loss, _ = compute_loss(outputs, targets, statistics, weights, criterion)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Perte de validation non finie : {loss.item()}")
        rows = int(features.shape[0])
        total_loss += float(loss.item()) * rows
        total_rows += rows
        for target in TARGET_LABELS:
            predictions[target].append(
                _target_output(outputs, target).detach().cpu().numpy().astype(np.float64)
            )
            truths[target].append(batch["targets_physical"][target].numpy().astype(np.float64))

    if total_rows == 0:
        raise RuntimeError("Aucune ligne de validation.")

    predictions_np = {name: np.concatenate(parts) for name, parts in predictions.items()}
    truths_np = {name: np.concatenate(parts) for name, parts in truths.items()}
    epoch_metrics: dict[str, float] = {}
    for target in TARGET_LABELS:
        y_true = truths_np[target]
        y_pred = predictions_np[target]
        epoch_metrics[f"mae_{target}"] = mae(y_true, y_pred)
        epoch_metrics[f"rmse_{target}"] = rmse(y_true, y_pred)
        epoch_metrics[f"r2_{target}"] = r2(y_true, y_pred)
    return total_loss / total_rows, epoch_metrics, predictions_np, truths_np


def plot_training_curves(history: list[dict[str, float]], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(item["epoch"]) for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]
    learning_rate = [item["lr"] for item in history]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="train_loss")
    axes[0].plot(epochs, val_loss, label="val_loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("Smooth L1 (normalisé)")
    axes[0].set_title("Pertes")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, learning_rate, color="tab:green", label="learning rate")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("lr")
    axes[1].set_title("Learning rate")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)
    return destination


__all__ = [
    "LossWeights",
    "build_target_statistics",
    "compute_loss",
    "load_checkpoint",
    "plot_training_curves",
    "predict_physical",
    "save_checkpoint",
    "train_one_epoch",
    "validate_epoch_with_metrics",
    "validate_loss",
]
