"""Callbacks minimaux pour le moteur d'entraînement.

Pas de framework : un callback observe la fin d'une epoch et peut demander
l'arrêt en retournant ``False``. Le logging MLflow reste dans l'expérience,
pas ici.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class Callback(Protocol):
    def on_epoch_end(self, epoch: int, logs: dict[str, Any]) -> bool | None: ...


@dataclass
class EarlyStopping:
    """Arrêt lorsque ``val_loss`` ne s'améliore plus pendant ``patience`` epochs."""

    patience: int
    min_delta: float = 0.0
    best: float = float("inf")
    epochs_without_improvement: int = 0
    best_epoch: int = -1
    stopped_epoch: int | None = None

    def on_epoch_end(self, epoch: int, logs: dict[str, Any]) -> bool:
        value = float(logs["val_loss"])
        if value < self.best - self.min_delta:
            self.best = value
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
            return True
        self.epochs_without_improvement += 1
        if self.epochs_without_improvement >= self.patience:
            self.stopped_epoch = epoch
            return False
        return True


@dataclass
class LambdaCallback:
    """Adaptateur léger autour d'une fonction ``(epoch, logs) -> bool | None``."""

    function: Callable[[int, dict[str, Any]], bool | None]

    def on_epoch_end(self, epoch: int, logs: dict[str, Any]) -> bool | None:
        return self.function(epoch, logs)


__all__ = ["Callback", "EarlyStopping", "LambdaCallback"]
