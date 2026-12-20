"""Moteur d'entraînement réutilisable (M0–M5).

Le :class:`Trainer` orchestre epochs, validation, scheduler, early stopping,
checkpoints et évaluation finale. Il ne connaît ni MLflow ni les scripts : ces
responsabilités restent dans :mod:`coenergy.training.experiment`.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.evaluator import EvaluationResult, evaluate_predictions
from coenergy.training.callbacks import Callback, EarlyStopping
from coenergy.training.checkpoint import load_checkpoint, save_checkpoint
from coenergy.training.loop import (
    LossWeights,
    predict_physical,
    train_one_epoch,
    validate_epoch_with_metrics,
    validate_loss,
)


@dataclass(frozen=True)
class RunContext:
    """Contexte minimal d'une expérience d'entraînement."""

    run_id: str
    experiment_id: str
    model_id: str
    model_key: str
    seed: int
    git_sha: str
    git_branch: str
    git_dirty: bool
    output_dir: Path
    checkpoint_dir: Path
    dataset_hash: str
    feature_version: str
    config: dict[str, Any] = field(default_factory=dict)
    test_used: bool = False


@dataclass
class TrainingResult:
    best_epoch: int
    best_val_loss: float
    history: list[dict[str, float]]
    evaluation: EvaluationResult
    predictions: dict[str, np.ndarray]
    truths: dict[str, np.ndarray]
    elapsed_seconds: float
    checkpoint_path: Path | None
    n_parameters: int
    last_checkpoint_path: Path | None = None
    epochs_run: int = 0
    stopped_early: bool = False
    stop_reason: str = "max_epochs"
    batch_ids: np.ndarray | None = None

    @property
    def metrics(self) -> dict[str, float]:
        return self.evaluation.metrics


class Trainer:
    """Boucle d'entraînement réutilisable, sans dépendance au tracking."""

    def __init__(
        self,
        *,
        model: nn.Module,
        train_dataset: Any,
        val_dataset: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        criterion: nn.Module,
        statistics: dict[str, torch.Tensor],
        weights: LossWeights,
        device: torch.device,
        checkpoint_dir: str | Path,
        normalization: dict,
        seed: int,
        git_commit: str,
        batch_size: int,
        eval_batch_size: int = 4096,
        grad_clip: float = 1.0,
        patience: int = 10,
        callbacks: Sequence[Callback] | None = None,
        logger: Any | None = None,
        input_key: str = "features",
        input_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        feature_normalization: dict | None = None,
        save_last: bool = True,
        compute_epoch_metrics: bool = False,
        resume_checkpoint: str | Path | None = None,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.statistics = statistics
        self.weights = weights
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.normalization = normalization
        self.input_key = str(input_key)
        self.input_transform = input_transform
        self.feature_normalization = (
            feature_normalization
            if feature_normalization is not None
            else normalization.get("features", {})
        )
        self.seed = int(seed)
        self.git_commit = str(git_commit)
        self.batch_size = int(batch_size)
        self.eval_batch_size = int(eval_batch_size)
        self.grad_clip = float(grad_clip)
        self.early_stopping = EarlyStopping(patience=int(patience))
        self.callbacks = list(callbacks or [])
        self.logger = logger
        self.save_last = bool(save_last)
        self.compute_epoch_metrics = bool(compute_epoch_metrics)
        self.resume_checkpoint = (
            Path(resume_checkpoint) if resume_checkpoint is not None else None
        )

    # ------------------------------------------------------------------
    def fit(self, epochs: int, *, run_config: dict[str, Any] | None = None) -> TrainingResult:
        if epochs <= 0:
            raise ValueError("epochs doit être > 0.")

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_checkpoint = self.checkpoint_dir / "best_model.pt"
        last_checkpoint = self.checkpoint_dir / "last_model.pt" if self.save_last else None
        run_config = dict(run_config or {})

        history: list[dict[str, float]] = []
        stop_reason = "max_epochs"
        start_epoch = 1
        if self.resume_checkpoint is not None:
            resume_path = Path(self.resume_checkpoint)
            checkpoint = load_checkpoint(resume_path, map_location=self.device)
            if int(checkpoint.get("seed", self.seed)) != self.seed:
                raise ValueError(
                    "Seed du checkpoint de reprise incohérente avec la configuration "
                    f"({checkpoint.get('seed')} ≠ {self.seed})."
                )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if self.scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            resume_state = checkpoint.get("resume_state")
            if isinstance(resume_state, dict):
                history = [dict(row) for row in resume_state.get("history", [])]
                early_state = resume_state.get("early_stopping")
                if isinstance(early_state, dict):
                    self.early_stopping.best = float(early_state.get("best", float("inf")))
                    self.early_stopping.best_epoch = int(early_state.get("best_epoch", -1))
                    self.early_stopping.epochs_without_improvement = int(
                        early_state.get("epochs_without_improvement", 0)
                    )
                    self.early_stopping.stopped_epoch = early_state.get("stopped_epoch")
                else:
                    self.early_stopping.best = float(checkpoint.get("best_val_loss", float("inf")))
                    self.early_stopping.best_epoch = start_epoch - 1
            else:
                self.early_stopping.best = float(checkpoint.get("best_val_loss", float("inf")))
                self.early_stopping.best_epoch = start_epoch - 1
            if not best_checkpoint.is_file():
                source_best = resume_path.with_name("best_model.pt")
                shutil.copy2(source_best if source_best.is_file() else resume_path, best_checkpoint)
        started = time.perf_counter()

        for epoch in range(start_epoch, int(epochs) + 1):
            epoch_started = time.perf_counter()
            train_metrics = train_one_epoch(
                self.model,
                self.train_dataset,
                self.optimizer,
                self.criterion,
                self.statistics,
                self.weights,
                device=self.device,
                batch_size=self.batch_size,
                grad_clip=self.grad_clip,
                input_key=self.input_key,
                input_transform=self.input_transform,
            )
            epoch_metrics: dict[str, float] = {}
            if self.compute_epoch_metrics:
                val_loss, epoch_metrics, _, _ = validate_epoch_with_metrics(
                    self.model,
                    self.val_dataset,
                    self.criterion,
                    self.statistics,
                    self.weights,
                    device=self.device,
                    batch_size=self.eval_batch_size,
                    input_key=self.input_key,
                    input_transform=self.input_transform,
                )
            else:
                val_loss = validate_loss(
                    self.model,
                    self.val_dataset,
                    self.criterion,
                    self.statistics,
                    self.weights,
                    device=self.device,
                    batch_size=self.eval_batch_size,
                    input_key=self.input_key,
                    input_transform=self.input_transform,
                )
            if self.scheduler is not None:
                self.scheduler.step(val_loss)

            previous_best_epoch = self.early_stopping.best_epoch
            continue_training = self.early_stopping.on_epoch_end(epoch, {"val_loss": val_loss})
            improved = self.early_stopping.best_epoch != previous_best_epoch

            row = {
                "epoch": epoch,
                "train_loss": float(train_metrics["train_loss"]),
                "val_loss": float(val_loss),
                "grad_norm": float(train_metrics["grad_norm"]),
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                "epoch_seconds": float(time.perf_counter() - epoch_started),
                "n_train_rows": int(train_metrics["n_rows"]),
                "best_epoch": int(self.early_stopping.best_epoch),
                "best_val_loss": float(self.early_stopping.best),
                "patience_counter": int(self.early_stopping.epochs_without_improvement),
            }
            row.update(epoch_metrics)
            history.append(row)

            resume_state = {
                "history": [dict(item) for item in history],
                "early_stopping": {
                    "best": float(self.early_stopping.best),
                    "best_epoch": int(self.early_stopping.best_epoch),
                    "epochs_without_improvement": int(
                        self.early_stopping.epochs_without_improvement
                    ),
                    "stopped_epoch": self.early_stopping.stopped_epoch,
                },
            }
            if improved or not best_checkpoint.is_file():
                save_checkpoint(
                    best_checkpoint,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    config=run_config,
                    normalization=self.normalization,
                    feature_normalization=self.feature_normalization,
                    seed=self.seed,
                    git_commit=self.git_commit,
                    best_val_loss=self.early_stopping.best,
                    extra_state=resume_state,
                )
            if last_checkpoint is not None:
                save_checkpoint(
                    last_checkpoint,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    config=run_config,
                    normalization=self.normalization,
                    feature_normalization=self.feature_normalization,
                    seed=self.seed,
                    git_commit=self.git_commit,
                    best_val_loss=self.early_stopping.best,
                    extra_state=resume_state,
                )

            if self.logger is not None:
                self.logger(epoch, row)

            stop = not continue_training
            callback_stopped = False
            for callback in self.callbacks:
                if callback.on_epoch_end(epoch, row) is False:
                    stop = True
                    callback_stopped = True
            if stop:
                if self.early_stopping.stopped_epoch == epoch:
                    stop_reason = "early_stopping"
                elif epoch >= int(epochs):
                    stop_reason = "max_epochs"
                elif callback_stopped:
                    stop_reason = "callback"
                else:
                    stop_reason = "early_stopping"
                break

        if self.early_stopping.best_epoch < 0 or not best_checkpoint.is_file():
            raise RuntimeError("Aucun checkpoint sauvegardé : la validation n'a jamais progressé.")

        checkpoint = load_checkpoint(best_checkpoint, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        predictions, truths, validation_batch_ids = predict_physical(
            self.model,
            self.val_dataset,
            device=self.device,
            batch_size=self.eval_batch_size,
            input_key=self.input_key,
            input_transform=self.input_transform,
            include_batch_metadata=True,
        )
        evaluation = evaluate_predictions(truths, predictions)
        elapsed = time.perf_counter() - started
        self.model.cpu()

        return TrainingResult(
            best_epoch=int(self.early_stopping.best_epoch),
            best_val_loss=float(self.early_stopping.best),
            history=history,
            evaluation=evaluation,
            predictions=predictions,
            truths=truths,
            elapsed_seconds=elapsed,
            checkpoint_path=best_checkpoint,
            n_parameters=int(sum(parameter.numel() for parameter in self.model.parameters())),
            last_checkpoint_path=(
                last_checkpoint
                if last_checkpoint is not None and last_checkpoint.is_file()
                else None
            ),
            epochs_run=len(history),
            stopped_early=bool(self.early_stopping.stopped_epoch is not None),
            stop_reason=stop_reason,
            batch_ids=validation_batch_ids,
        )


def target_labels() -> tuple[str, ...]:
    return tuple(TARGET_LABELS)


__all__ = ["RunContext", "Trainer", "TrainingResult", "target_labels"]
