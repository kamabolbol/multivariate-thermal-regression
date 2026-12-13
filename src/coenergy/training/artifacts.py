"""Écriture centralisée des artefacts d'un run.

Un seul :class:`ArtifactWriter` est utilisé par M0 et M1. Il vérifie la liste
``mandatory_artifacts`` avant clôture : un artefact manquant rend le run
explicitement incomplet (jamais silencieusement SUCCESS).
"""

from __future__ import annotations

import csv
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from coenergy.evaluation.residuals import write_predictions_csv, write_residuals_csv
from coenergy.utils.serialization import json_number, jsonable, write_json


class ArtifactError(RuntimeError):
    """Artefact obligatoire manquant ou incohérent."""


class ArtifactWriter:
    """Écrit et vérifie les artefacts d'un répertoire de run."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        mandatory: Sequence[str] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.mandatory = list(mandatory or [])
        self.written: set[str] = set()

    # ------------------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.run_dir / name

    def write_config(self, payload: dict[str, Any], name: str = "config.yaml") -> Path:
        destination = self.path(name)
        destination.write_text(
            yaml.safe_dump(jsonable(payload), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        self.written.add(name)
        return destination

    def write_metrics(self, metrics: dict[str, float], name: str = "metrics.json") -> Path:
        destination = write_json(
            {key: json_number(value) for key, value in metrics.items()}, self.path(name)
        )
        self.written.add(name)
        return destination

    def write_json(self, payload: Any, name: str) -> Path:
        destination = write_json(payload, self.path(name))
        self.written.add(name)
        return destination

    def write_text(self, content: str, name: str) -> Path:
        destination = self.path(name)
        destination.write_text(content, encoding="utf-8")
        self.written.add(name)
        return destination

    def copy(self, source: str | Path, name: str, *, required: bool = False) -> Path | None:
        origin = Path(source)
        if not origin.is_file():
            if required:
                raise ArtifactError(f"Fichier source obligatoire introuvable : {origin}")
            return None
        destination = self.path(name)
        shutil.copy2(origin, destination)
        self.written.add(name)
        return destination

    def write_history(
        self, history: list[dict[str, float]], name: str = "training_history.csv"
    ) -> Path:
        if not history:
            raise ArtifactError("Historique vide : aucun epoch à écrire.")
        destination = self.path(name)
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        self.written.add(name)
        return destination

    def write_predictions(
        self,
        predictions: dict[str, np.ndarray],
        truths: dict[str, np.ndarray],
    ) -> tuple[Path, Path]:
        predictions_path = write_predictions_csv(
            predictions, truths, self.path("validation_predictions.csv")
        )
        residuals_path = write_residuals_csv(
            predictions, truths, self.path("validation_residuals.csv")
        )
        self.written.update({"validation_predictions.csv", "validation_residuals.csv"})
        return predictions_path, residuals_path

    # ------------------------------------------------------------------
    def missing_mandatory(self) -> list[str]:
        return [name for name in self.mandatory if not self.path(name).is_file()]

    def assert_complete(self) -> None:
        missing = self.missing_mandatory()
        if missing:
            raise ArtifactError("Artefacts obligatoires manquants : " + ", ".join(sorted(missing)))

    def files(self) -> list[str]:
        return sorted(path.name for path in self.run_dir.iterdir() if path.is_file())


__all__ = ["ArtifactError", "ArtifactWriter"]
