#!/usr/bin/env python
"""Préflight réel MLflow SQLite (isolé des runs historiques).

Vérifie de bout en bout le backend SQLite SQLAlchemy sur une base dédiée :
- initialisation du backend avant tout import MLflow ;
- création/retrouvaille d'expérience et reprise ;
- run avec paramètres, tags, métriques et artefact JSON ;
- relecture du run et téléchargement de l'artefact avec contrôle SHA-256 ;
- scénarios de panne non bloquants via ``ResilientModelRun``.

Par défaut tout est créé dans un répertoire temporaire puis nettoyé. Passer
``--db`` et ``--artifact-root`` pour conserver les preuves dans un espace
exportable (ex. ``/kaggle/working/coenergy_runs``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import uuid
from pathlib import Path
from typing import Any, Self

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.tracking import configure_mlflow_environment


class PreflightError(RuntimeError):
    """Échec d'une vérification MLflow réelle."""


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sqlite_uri(db_path: Path) -> str:
    resolved = db_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{resolved.as_posix()}"


def run_preflight(
    *,
    db_path: str | Path | None = None,
    artifact_root: str | Path | None = None,
    keep: bool = False,
) -> dict[str, Any]:
    """Exécute le préflight MLflow réel et retourne un rapport JSON."""

    temporary: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None and artifact_root is None:
        temporary = tempfile.TemporaryDirectory(prefix="coenergy_mlflow_preflight_")
        base = Path(temporary.name)
        database = base / "preflight.db"
        artifacts = base / "artifacts"
    else:
        if db_path is None:
            db_path = Path(artifact_root) / "preflight.db"  # type: ignore[arg-type]
        if artifact_root is None:
            artifact_root = Path(db_path).parent / "artifacts"
        database = Path(db_path).expanduser()
        artifacts = Path(artifact_root).expanduser()

    database.parent.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    if database.exists():
        # Base de préflight dédiée : on refuse d'effacer une base existante.
        suffix = uuid.uuid4().hex[:8]
        database = database.with_name(f"{database.stem}_{suffix}{database.suffix}")
    artifacts = artifacts / f"preflight_{uuid.uuid4().hex[:8]}"
    artifacts.mkdir(parents=True, exist_ok=True)

    tracking_uri = _sqlite_uri(database)
    artifact_uri = artifacts.resolve().as_uri()
    checks: dict[str, bool] = {}
    report: dict[str, Any] = {
        "schema_version": "coenergy_mlflow_sqlite_preflight_v1",
        "tracking_uri": tracking_uri,
        "artifact_root": artifact_uri,
        "test_used": False,
        "historical_runs_modified": False,
        "checks": checks,
    }

    try:
        env_report = configure_mlflow_environment(tracking_uri)
        report["backend"] = env_report
        checks["backend_sqlite_configured"] = (
            env_report["backend"] == "sqlite"
            and env_report["tracking_uri"] == tracking_uri
        )

        import mlflow
        from mlflow.tracking import MlflowClient

        report["mlflow_version"] = mlflow.__version__
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)

        experiment_name = f"preflight_{uuid.uuid4().hex[:12]}"
        experiment_id = client.create_experiment(
            experiment_name, artifact_location=artifact_uri
        )
        created = client.get_experiment(experiment_id)
        checks["experiment_created"] = (
            created.name == experiment_name
            and created.artifact_location.rstrip("/") == artifact_uri.rstrip("/")
        )
        checks["experiment_relookup"] = (
            client.get_experiment_by_name(experiment_name).experiment_id
            == experiment_id
        )

        payload = artifacts / "preflight_payload.json"
        payload.write_text(
            json.dumps({"coenergy": "mlflow-sqlite", "ok": True}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        payload_sha256 = _file_sha256(payload)

        mlflow.set_experiment(experiment_id=experiment_id)
        with mlflow.start_run(run_name="preflight_main") as run:
            mlflow.log_param("backend", "sqlite")
            mlflow.log_param("preflight", "true")
            mlflow.set_tag("preflight_tag", "sqlite-ok")
            mlflow.log_metric("preflight_metric", 1.25)
            mlflow.log_artifact(str(payload))
            main_run_id = run.info.run_id

        stored = client.get_run(main_run_id)
        checks["run_finished"] = stored.info.status == "FINISHED"
        checks["param_retrieved"] = stored.data.params.get("backend") == "sqlite"
        checks["tag_retrieved"] = stored.data.tags.get("preflight_tag") == "sqlite-ok"
        checks["metric_retrieved"] = abs(
            stored.data.metrics.get("preflight_metric", -1.0) - 1.25
        ) < 1e-12
        downloaded_dir = artifacts / "downloaded"
        downloaded = Path(
            client.download_artifacts(main_run_id, "preflight_payload.json", str(downloaded_dir))
        )
        checks["artifact_retrieved"] = downloaded.is_file()
        checks["artifact_sha256_match"] = (
            downloaded.is_file() and _file_sha256(downloaded) == payload_sha256
        )

        # Reprise : retrouver l'expérience existante et ouvrir un second run.
        existing = client.get_experiment_by_name(experiment_name)
        mlflow.set_experiment(experiment_id=existing.experiment_id)
        with mlflow.start_run(run_name="preflight_resume") as resumed:
            mlflow.log_metric("resume_metric", 0.5)
            resume_run_id = resumed.info.run_id
        resumed_stored = client.get_run(resume_run_id)
        checks["experiment_resumed"] = (
            resumed_stored.info.experiment_id == experiment_id
            and resumed_stored.info.status == "FINISHED"
            and abs(resumed_stored.data.metrics.get("resume_metric", 0.0) - 0.5) < 1e-12
        )

        # Panne au démarrage : fallback local, aucun fichier perdu.
        from coenergy.training.publication import ResilientModelRun

        local_dir = artifacts / "resilience"
        local_dir.mkdir(parents=True, exist_ok=True)

        def _failing_start(*args: Any, **kwargs: Any):
            raise RuntimeError("panne simulée au démarrage MLflow")

        resilient = ResilientModelRun(
            "lstm", run_name="preflight_start_failure", start_fn=_failing_start
        )
        with resilient as fallback_run:
            fallback_id = fallback_run.info.run_id
            local_file = local_dir / "local_artifact.json"
            local_file.write_text('{"local": true}\n', encoding="utf-8")
            resilient.log_metrics({"local_metric": 1.0})
        checks["start_failure_isolated"] = (
            resilient.mlflow_succeeded is False
            and len(fallback_id) == 32
            and local_file.is_file()
            and bool(resilient.failures)
        )

        # Panne de fermeture : l'exception MLflow est isolée.
        class _ClosingFailure:
            def __init__(self) -> None:
                from types import SimpleNamespace

                self.info = SimpleNamespace(
                    run_id=uuid.uuid4().hex, experiment_id=experiment_id
                )

            def __enter__(self) -> Self:
                return self

            def __exit__(self, exc_type, exc, tb) -> bool:
                raise RuntimeError("panne simulée de clôture MLflow")

        closing = ResilientModelRun(
            "lstm",
            run_name="preflight_close_failure",
            start_fn=lambda *args, **kwargs: _ClosingFailure(),
        )
        with closing as run:
            closing_file = local_dir / "close_failure_artifact.txt"
            closing_file.write_text("kept\n", encoding="utf-8")
        checks["close_failure_isolated"] = (
            closing.mlflow_succeeded is False
            and closing_file.is_file()
            and any(item["stage"] == "mlflow_close" for item in closing.failures)
        )

        # État interrompu / repris : run marqué KILLED puis nouvel essai.
        killed = client.create_run(experiment_id, run_name="preflight_interrupted")
        killed_id = killed.info.run_id
        client.set_terminated(killed_id, status="KILLED")
        checks["interrupted_run_recorded"] = client.get_run(killed_id).info.status == "KILLED"

        failed = [name for name, passed in checks.items() if not passed]
        report["ok"] = not failed
        report["failed_checks"] = failed
        report["experiment_id"] = experiment_id
        report["main_run_id"] = main_run_id
        report["resume_run_id"] = resume_run_id
        report["payload_sha256"] = payload_sha256
        report["database_exists"] = database.is_file()
        report["database_sha256"] = _file_sha256(database) if database.is_file() else None
        if not report["ok"]:
            raise PreflightError(f"Vérifications MLflow SQLite échouées : {failed}")
        report["database_path"] = str(database.resolve())
        return report
    finally:
        if temporary is not None and not keep:
            temporary.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=None, help="Base SQLite dédiée.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Rapport JSON à écrire.")
    parser.add_argument("--keep", action="store_true", help="Ne pas nettoyer le temp.")
    args = parser.parse_args(argv)
    try:
        report = run_preflight(
            db_path=args.db, artifact_root=args.artifact_root, keep=args.keep
        )
    except Exception as exc:  # noqa: BLE001 - entrée CLI
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
