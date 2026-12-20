"""Écriture centralisée des artefacts d'un run.

Un seul :class:`ArtifactWriter` est utilisé par M0–M4. Il vérifie la liste
``mandatory`` avant clôture et peut produire un manifeste versionné
(:mod:`coenergy.training.artifact_contract`). Les écritures de fichiers sont
atomiques lorsque le format le permet et les chemins restent confinés au
répertoire du run.
"""

from __future__ import annotations

import csv
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from coenergy.evaluation.residuals import write_predictions_csv, write_residuals_csv
from coenergy.training.artifact_contract import (
    MANIFEST_FILENAME,
    ArtifactContract,
    create_artifact_manifest,
    get_artifact_contract,
    resolve_artifact_path,
    validate_relative_artifact_path,
    write_artifact_manifest,
)
from coenergy.utils.serialization import json_number, jsonable, write_json


class ArtifactError(RuntimeError):
    """Artefact obligatoire manquant ou incohérent."""


def _atomic_write_text(path: Path, content: str) -> Path:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)
    return path


class ArtifactWriter:
    """Écrit et vérifie les artefacts d'un répertoire de run."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        mandatory: Sequence[str] | None = None,
        contract: ArtifactContract | str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.mandatory = [
            validate_relative_artifact_path(name) for name in (mandatory or [])
        ]
        if isinstance(contract, str):
            contract = get_artifact_contract(contract)
        self.contract = contract
        self.written: set[str] = set()
        self.omissions: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    def path(self, name: str) -> Path:
        return resolve_artifact_path(self.run_dir, name)

    def write_config(self, payload: dict[str, Any], name: str = "config.yaml") -> Path:
        destination = self.path(name)
        _atomic_write_text(
            destination,
            yaml.safe_dump(jsonable(payload), sort_keys=False, allow_unicode=True),
        )
        self.written.add(name)
        return destination

    def write_metrics(self, metrics: dict[str, float], name: str = "metrics.json") -> Path:
        destination = self.path(name)
        write_json(
            {key: json_number(value) for key, value in metrics.items()}, destination
        )
        self.written.add(name)
        return destination

    def write_json(self, payload: Any, name: str) -> Path:
        destination = self.path(name)
        write_json(payload, destination)
        self.written.add(name)
        return destination

    def write_text(self, content: str, name: str) -> Path:
        destination = self.path(name)
        _atomic_write_text(destination, content)
        self.written.add(name)
        return destination

    def copy(self, source: str | Path, name: str, *, required: bool = False) -> Path | None:
        origin = Path(source)
        if not origin.is_file():
            if required:
                raise ArtifactError(f"Fichier source obligatoire introuvable : {origin}")
            return None
        destination = self.path(name)
        temporary = destination.with_name(f".{destination.name}.tmp")
        shutil.copy2(origin, temporary)
        os.replace(temporary, destination)
        self.written.add(name)
        return destination

    def write_history(
        self, history: list[dict[str, float]], name: str = "training_history.csv"
    ) -> Path:
        if not history:
            raise ArtifactError("Historique vide : aucun epoch à écrire.")
        destination = self.path(name)
        temporary = destination.with_name(f".{destination.name}.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        os.replace(temporary, destination)
        self.written.add(name)
        return destination

    def write_predictions(
        self,
        predictions: dict[str, np.ndarray],
        truths: dict[str, np.ndarray],
        *,
        batch_id: Any = None,
        precision: int = 6,
    ) -> tuple[Path, Path]:
        predictions_path = write_predictions_csv(
            predictions,
            truths,
            self.path("validation_predictions.csv"),
            batch_id=batch_id,
            precision=precision,
        )
        residuals_path = write_residuals_csv(
            predictions,
            truths,
            self.path("validation_residuals.csv"),
            batch_id=batch_id,
            precision=precision,
        )
        self.written.update({"validation_predictions.csv", "validation_residuals.csv"})
        return predictions_path, residuals_path

    # ------------------------------------------------------------------
    def record_omission(self, name: str, reason: str) -> None:
        """Consigne explicitement l'absence d'un artefact optionnel."""

        validate_relative_artifact_path(name)
        if not isinstance(reason, str) or not reason.strip():
            raise ArtifactError(f"Raison d'omission invalide pour {name!r}.")
        if not any(item["path"] == name for item in self.omissions):
            self.omissions.append({"path": name, "reason": reason})

    def write_git_diff(self, snapshot: Mapping[str, Any]) -> Path | None:
        """Écrit ``git_diff.patch`` si disponible ; sinon consigne l'omission.

        Aucun fichier vide n'est créé pour un snapshot propre sans ``.git`` :
        l'omission est portée par le manifeste et la provenance par
        ``lineage.json``.
        """

        from coenergy.lineage import write_git_diff

        destination = self.path("git_diff.patch")
        written = write_git_diff(destination)
        if written is None:
            if snapshot.get("provenance_source") == "snapshot_manifest" and not snapshot.get(
                "git_available"
            ):
                reason = "snapshot_manifest_without_git_history"
            else:
                reason = "no_git_diff_recorded"
            self.record_omission("git_diff.patch", reason)
            return None
        self.written.add("git_diff.patch")
        return written

    def write_manifest(
        self,
        *,
        run_id: str,
        model_key: str,
        git_commit: str,
        git_dirty: str,
        split_version: str,
        split_hash: str,
        normalization_hash: str,
        seed: int,
        training_completed: bool = True,
        test_used: bool = False,
    ) -> dict[str, Any]:
        """Construit, vérifie et écrit le manifeste versionné du run."""

        contract = self.contract or get_artifact_contract(model_key)
        effective_mandatory = tuple(
            dict.fromkeys((*contract.mandatory, *(self.mandatory or ())))
        )
        manifest = create_artifact_manifest(
            self.run_dir,
            contract=contract,
            run_id=run_id,
            git_commit=git_commit,
            git_dirty=git_dirty,
            split_version=split_version,
            split_hash=split_hash,
            normalization_hash=normalization_hash,
            seed=seed,
            training_completed=training_completed,
            test_used=test_used,
            effective_mandatory=effective_mandatory,
            omissions=self.omissions,
        )
        write_artifact_manifest(self.run_dir, manifest, filename=MANIFEST_FILENAME)
        self.written.add(MANIFEST_FILENAME)
        from coenergy.training.artifact_contract import verify_artifact_manifest

        verification = verify_artifact_manifest(
            self.run_dir, manifest, contract=contract
        )
        if not verification.verified:
            issues = "; ".join(verification.issues)
            raise ArtifactError(f"Vérification du manifeste échouée : {issues}")
        return manifest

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
