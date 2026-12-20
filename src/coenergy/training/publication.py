"""Finalisation résiliente des runs et publication locale des artefacts.

Le suivi MLflow est isolé dans :class:`ResilientModelRun` : une panne de
tracking (démarrage, log ou clôture) n'interrompt ni l'entraînement ni
l'écriture des checkpoints/artefacts. La publication finale produit toujours
un rapport JSON versionné avec les statuts de finalisation explicites :
``TRAINING_COMPLETED``, ``ARTIFACTS_WRITTEN``, ``ARTIFACTS_VERIFIED``,
``MLFLOW_LOGGED`` et ``PUBLICATION_COMPLETED``.

``VERIFIED`` n'est retourné que si tous les critères obligatoires sont réunis
(entraînement terminé, artefacts vérifiés, provenance complète, MLflow journalisé
et rapport publié). Des artefacts valides avec tracking en échec donnent
``PARTIALLY_VERIFIED``.
"""

from __future__ import annotations

import logging
import math
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from coenergy.data.schema import TARGET_LABELS
from coenergy.training.artifact_contract import (
    MANIFEST_FILENAME,
    PUBLICATION_REPORT_FILENAME,
    VERIFICATION_BLOCKED,
    VERIFICATION_PARTIAL,
    VERIFICATION_VERIFIED,
    ArtifactContract,
    ArtifactContractError,
    get_artifact_contract,
    resolve_artifact_path,
    sha256_file,
    verify_artifact_manifest,
)
from coenergy.utils.serialization import utc_now, write_json

LOGGER = logging.getLogger(__name__)
PUBLICATION_REPORT_SCHEMA_VERSION = "coenergy_publication_report_v1"
FINALIZER_STAGES = (
    "TRAINING_COMPLETED",
    "ARTIFACTS_WRITTEN",
    "ARTIFACTS_VERIFIED",
    "MLFLOW_LOGGED",
    "PUBLICATION_COMPLETED",
)
_SECRET_RE = re.compile(r"(?i)\b(token|password|secret|credential)\s*[=:]\s*\S+")


@dataclass
class _RunInfo:
    run_id: str
    experiment_id: str


@dataclass
class _FallbackRun:
    info: _RunInfo


def _safe_failure_message(exc: BaseException) -> str:
    message = str(exc).replace("\n", " ").strip()
    message = _SECRET_RE.sub(r"\1=[REDACTED]", message)
    return message[:400]


class ResilientModelRun:
    """Enveloppe un run MLflow sans laisser une panne supprimer les sorties."""

    def __init__(
        self,
        model_key: str,
        *,
        run_name: str,
        experiment_key: str = "sprint1_baselines",
        extra_tags: Mapping[str, Any] | None = None,
        experiment_name: str | None = None,
        start_fn: Callable[..., AbstractContextManager[Any]] | None = None,
    ) -> None:
        self.model_key = model_key
        self.run_name = run_name
        self.experiment_key = experiment_key
        self.extra_tags = dict(extra_tags or {})
        self.experiment_name = experiment_name
        self.start_fn = start_fn
        self.available = False
        self.failed = False
        self.failures: list[dict[str, str]] = []
        self._manager: AbstractContextManager[Any] | None = None
        self.run: _FallbackRun | None = None

    @property
    def info(self) -> Any:
        if self.run is None:
            raise RuntimeError("Run non initialisé.")
        return self.run.info

    @property
    def run_id(self) -> str:
        if self.run is None:
            raise RuntimeError("Run non initialisé.")
        return self.run.info.run_id

    @property
    def experiment_id(self) -> str:
        if self.run is None:
            raise RuntimeError("Run non initialisé.")
        return self.run.info.experiment_id

    @property
    def mlflow_succeeded(self) -> bool:
        return bool(self.available and not self.failed and not self.failures)

    @property
    def mlflow_status(self) -> str:
        return "COMPLETED" if self.mlflow_succeeded else "FAILED"

    def _record_failure(self, stage: str, exc: BaseException) -> None:
        self.failed = True
        entry = {
            "stage": stage,
            "type": type(exc).__name__,
            "message": _safe_failure_message(exc),
        }
        self.failures.append(entry)
        LOGGER.warning("Échec MLflow non bloquant (%s) : %s", stage, entry["message"])

    def _call(self, stage: str, callback: Callable[[], Any]) -> Any:
        if not self.available or self.failed:
            return None
        try:
            return callback()
        except Exception as exc:  # noqa: BLE001 - le tracking ne bloque jamais les artefacts
            self._record_failure(stage, exc)
            return None

    def __enter__(self) -> Self:
        start = self.start_fn
        if start is None:
            from coenergy.tracking import start_model_run

            start = start_model_run
        try:
            manager = start(
                self.model_key,
                experiment_key=self.experiment_key,
                run_name=self.run_name,
                extra_tags=self.extra_tags,
                experiment_name=self.experiment_name,
            )
            run = manager.__enter__()
        except Exception as exc:  # noqa: BLE001 - fallback local explicite
            self._record_failure("start_model_run", exc)
            self.run = _FallbackRun(_RunInfo(uuid.uuid4().hex, "local-fallback"))
            return self
        self._manager = manager
        self.run = run
        self.available = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if self._manager is None:
            return False
        try:
            suppressed = self._manager.__exit__(exc_type, exc_value, traceback)
        except Exception as exc:  # noqa: BLE001 - clôture MLflow non bloquante
            if exc_type is None:
                self._record_failure("mlflow_close", exc)
                return True
            LOGGER.warning("Échec MLflow à la clôture pendant une erreur métier : %s", exc)
            return False
        return bool(suppressed) and exc_type is None

    # ------------------------------------------------------------------
    def log_params(self, params: Mapping[str, Any]) -> None:
        def callback() -> None:
            import mlflow

            mlflow.log_params(dict(params))

        self._call("log_params", callback)

    def log_metrics(self, metrics: Mapping[str, float], *, step: int | None = None) -> None:
        def callback() -> None:
            import mlflow

            if step is None:
                mlflow.log_metrics(dict(metrics))
            else:
                mlflow.log_metrics(dict(metrics), step=int(step))

        self._call("log_metrics", callback)

    def set_tag(self, key: str, value: Any) -> None:
        def callback() -> None:
            import mlflow

            mlflow.set_tag(key, value)

        self._call("set_tag", callback)

    def log_artifact(self, local_path: str | Path, *, artifact_path: str) -> None:
        def callback() -> None:
            import mlflow

            mlflow.log_artifact(str(local_path), artifact_path=artifact_path)

        self._call("log_artifact", callback)

    def log_model_pickle(
        self,
        model: Any,
        *,
        artifact_path: str = "model",
        input_example: Any = None,
    ) -> None:
        def callback() -> None:
            from coenergy.tracking import log_model_pickle

            log_model_pickle(model, artifact_path=artifact_path, input_example=input_example)

        self._call("log_model", callback)


def log_training_epochs(
    tracker: ResilientModelRun,
    history: Sequence[Mapping[str, Any]],
    *,
    include_diagnostics: bool = False,
) -> None:
    """Journalise a posteriori les métriques par epoch (après écriture disque)."""

    base_keys = ("train_loss", "val_loss", "grad_norm", "lr", "epoch_seconds")
    diagnostic_aliases = {
        "epoch_best_epoch": "best_epoch",
        "epoch_best_val_loss": "best_val_loss",
        "epoch_patience_counter": "patience_counter",
    }
    for index, row in enumerate(history, start=1):
        payload: dict[str, float] = {}
        for key in base_keys:
            if key in row:
                value = float(row[key])
                if math.isfinite(value):
                    payload[key] = value
        if include_diagnostics:
            for output_key, source_key in diagnostic_aliases.items():
                if source_key in row:
                    value = float(row[source_key])
                    if math.isfinite(value):
                        payload[output_key] = value
                elif output_key in row:
                    value = float(row[output_key])
                    if math.isfinite(value):
                        payload[output_key] = value
            for target in TARGET_LABELS:
                for metric_name in ("mae", "rmse", "r2"):
                    source_key = f"{metric_name}_{target}"
                    if source_key in row:
                        value = float(row[source_key])
                        if math.isfinite(value):
                            payload[f"epoch_val_{source_key}"] = value
        tracker.log_metrics(payload, step=int(row.get("epoch", index)))


def _expected_artifact_details(
    run_dir: Path,
    contract: ArtifactContract,
    manifest: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_entries = {
        str(entry["path"]): dict(entry)
        for entry in (manifest or {}).get("artifacts", [])
        if isinstance(entry, Mapping) and "path" in entry
    }
    omissions = {
        str(item["path"]): str(item.get("reason", ""))
        for item in (manifest or {}).get("omissions", [])
        if isinstance(item, Mapping) and "path" in item
    }
    expected_entries: list[dict[str, Any]] = []
    present_entries: list[dict[str, Any]] = []
    for name in contract.expected:
        try:
            path = resolve_artifact_path(run_dir, name)
            is_file = path.is_file()
        except ArtifactContractError:
            path = run_dir / name
            is_file = False
        manifest_entry = manifest_entries.get(name)
        if is_file:
            size = int(path.stat().st_size)
            digest = sha256_file(path)
            verification = (
                VERIFICATION_VERIFIED
                if manifest_entry is not None
                and manifest_entry.get("size_bytes") == size
                and manifest_entry.get("sha256") == digest
                and size > 0
                else "FAILED"
            )
            entry = {
                "path": name,
                "mandatory": bool(contract.is_mandatory(name)),
                "present": True,
                "size_bytes": size,
                "sha256": digest,
                "verification": verification,
            }
            if name in omissions:
                entry["omission_reason"] = omissions[name]
            present_entries.append(dict(entry))
        else:
            entry = {
                "path": name,
                "mandatory": bool(contract.is_mandatory(name)),
                "present": False,
                "size_bytes": 0,
                "sha256": None,
                "verification": "MISSING" if contract.is_mandatory(name) else "OMITTED",
            }
            if name in omissions:
                entry["omission_reason"] = omissions[name]
        expected_entries.append(entry)
    return expected_entries, present_entries


def finalize_run_publication(
    run_dir: str | Path,
    *,
    contract: ArtifactContract | str,
    manifest: Mapping[str, Any] | None = None,
    tracker: ResilientModelRun | None = None,
    training_completed: bool = True,
    artifacts_written: bool = True,
    publication_filename: str = PUBLICATION_REPORT_FILENAME,
) -> dict[str, Any]:
    """Vérifie les artefacts et publie un rapport local avec statuts explicites."""

    root = Path(run_dir)
    resolved_contract = get_artifact_contract(contract) if isinstance(contract, str) else contract
    if manifest is None:
        manifest_path = root / MANIFEST_FILENAME
        manifest_data: Mapping[str, Any] | None = None
        if manifest_path.is_file():
            import json

            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_data = loaded if isinstance(loaded, Mapping) else None
            except (OSError, json.JSONDecodeError):
                manifest_data = None
    else:
        manifest_data = manifest
    verification = verify_artifact_manifest(root, manifest_data, contract=resolved_contract)
    expected_entries, present_entries = _expected_artifact_details(
        root, resolved_contract, manifest_data
    )
    manifest_path = root / MANIFEST_FILENAME
    manifest_info = {
        "path": MANIFEST_FILENAME,
        "present": manifest_path.is_file(),
        "sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
    }
    mlflow_ok = bool(tracker is not None and tracker.mlflow_succeeded)
    statuses = {
        "TRAINING_COMPLETED": "COMPLETED" if training_completed else "FAILED",
        "ARTIFACTS_WRITTEN": "COMPLETED" if artifacts_written else "FAILED",
        "ARTIFACTS_VERIFIED": "COMPLETED" if verification.verified else "BLOCKED",
        "MLFLOW_LOGGED": "COMPLETED" if mlflow_ok else "FAILED",
        "PUBLICATION_COMPLETED": "COMPLETED",
    }
    if not training_completed or not artifacts_written or not verification.verified:
        overall = VERIFICATION_BLOCKED
        publication_status = "BLOCKED"
    elif not mlflow_ok:
        overall = VERIFICATION_PARTIAL
        publication_status = "PUBLICATION_COMPLETED"
    else:
        overall = VERIFICATION_VERIFIED
        publication_status = "PUBLICATION_COMPLETED"

    manifest_metadata = manifest_data if isinstance(manifest_data, Mapping) else {}
    tracker_failures = list(tracker.failures) if tracker is not None else [
        {"stage": "mlflow", "type": "Unavailable", "message": "Aucun tracker fourni."}
    ]
    report: dict[str, Any] = {
        "schema_version": PUBLICATION_REPORT_SCHEMA_VERSION,
        "run_id": str(manifest_metadata.get("run_id", tracker.run_id if tracker else "unknown")),
        "model_key": str(manifest_metadata.get("model_key", resolved_contract.model_key)),
        "created_at": utc_now(),
        "publication_destination": str(root),
        "verification_status": overall,
        "mlflow_status": "COMPLETED" if mlflow_ok else "FAILED",
        "publication_status": publication_status,
        "statuses": statuses,
        "stages": list(FINALIZER_STAGES),
        "expected_artifacts": [entry["path"] for entry in expected_entries],
        "present_artifacts": [entry["path"] for entry in present_entries],
        "artifacts": expected_entries,
        "manifest": manifest_info,
        "omissions": list(manifest_metadata.get("omissions", []))
        if isinstance(manifest_metadata.get("omissions", []), list)
        else [],
        "verification": verification.as_dict(),
        "verification_issues": list(verification.issues),
        "mlflow": {
            "available": bool(tracker.available) if tracker is not None else False,
            "run_id": tracker.run_id if tracker is not None else None,
            "failure_count": len(tracker_failures),
            "failures": tracker_failures,
        },
    }
    destination = resolve_artifact_path(root, publication_filename)
    write_json(report, destination)
    return report


def write_publication_report(run_dir: str | Path, report: Mapping[str, Any]) -> Path:
    """Écrit un rapport de publication déjà construit (remplacement atomique)."""

    destination = resolve_artifact_path(
        Path(run_dir), str(report.get("publication_filename", PUBLICATION_REPORT_FILENAME))
    )
    return write_json(dict(report), destination)


__all__ = [
    "FINALIZER_STAGES",
    "PUBLICATION_REPORT_SCHEMA_VERSION",
    "ResilientModelRun",
    "finalize_run_publication",
    "log_training_epochs",
    "write_publication_report",
]
