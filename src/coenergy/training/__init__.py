"""Moteur d'entraînement réutilisable.

Le point d'entrée d'orchestration complet (:func:`coenergy.training.experiment.run_training_experiment`)
n'est **pas** réexporté ici : il dépend de MLflow, alors que le moteur
(:class:`Trainer`) et ses briques doivent rester utilisables sans tracking.
"""

from __future__ import annotations

from coenergy.training.artifacts import ArtifactError, ArtifactWriter
from coenergy.training.callbacks import Callback, EarlyStopping, LambdaCallback
from coenergy.training.checkpoint import load_checkpoint, save_checkpoint
from coenergy.training.seeding import seed_everything
from coenergy.training.trainer import RunContext, Trainer, TrainingResult

__all__ = [
    "ArtifactError",
    "ArtifactWriter",
    "Callback",
    "EarlyStopping",
    "LambdaCallback",
    "RunContext",
    "Trainer",
    "TrainingResult",
    "load_checkpoint",
    "save_checkpoint",
    "seed_everything",
]
