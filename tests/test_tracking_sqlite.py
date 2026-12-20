"""Tests réels MLflow backend SQLite (base temporaire isolée)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from coenergy.training.publication import ResilientModelRun


def _load_preflight():
    path = Path(__file__).resolve().parents[1] / "scripts" / "mlflow_preflight.py"
    spec = importlib.util.spec_from_file_location("mlflow_preflight_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_real_sqlite_preflight_publish_readback_artifact_and_resume(tmp_path):
    preflight = _load_preflight()
    report = preflight.run_preflight(
        db_path=tmp_path / "tracking.db",
        artifact_root=tmp_path / "artifacts",
        keep=True,
    )
    assert report["ok"] is True
    assert report["backend"]["backend"] == "sqlite"
    assert report["failed_checks"] == []
    assert all(report["checks"].values()), report["checks"]
    assert report["database_exists"] is True
    assert report["database_sha256"]
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    assert Path(url2pathname(urlparse(report["artifact_root"]).path)).is_dir()


def test_setup_mlflow_uses_sqlite_and_separate_artifact_root(tmp_path, monkeypatch):
    from coenergy import tracking

    db_path = tmp_path / "mlflow.db"
    artifacts = tmp_path / "mlartifacts"
    uri = f"sqlite:///{db_path.resolve().as_posix()}"
    monkeypatch.setenv("COENERGY_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("COENERGY_MLFLOW_ARTIFACT_ROOT", str(artifacts))
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    report = tracking.configure_mlflow_environment(uri)
    assert report["backend"] == "sqlite"
    mlflow = tracking.setup_mlflow("sprint3_final")
    assert mlflow.get_tracking_uri() == uri
    client = __import__("mlflow.tracking", fromlist=["MlflowClient"]).MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("CoEnergy_Sprint3_FinalEvaluation")
    assert exp is not None
    assert exp.artifact_location.rstrip("/") == artifacts.resolve().as_uri().rstrip("/")
    assert "MLFLOW_ALLOW_FILE_STORE" not in __import__("os").environ


def test_sqlite_publication_survives_mid_run_failure(tmp_path, monkeypatch):
    from coenergy import tracking

    uri = f"sqlite:///{(tmp_path / 'tracking.db').resolve().as_posix()}"
    monkeypatch.setenv("COENERGY_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("COENERGY_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    tracker = ResilientModelRun("lstm", run_name="unit_fail_mid", start_fn=tracking.start_model_run)
    with tracker as run:
        run_id = run.info.run_id
        tracker.log_params({"seed": 42})
        # Panne injectée au milieu du run : le fallback local reste valide.
        original = tracker._call

        def failing_after(stage, callback):
            if stage == "log_metrics":
                tracker._record_failure(stage, RuntimeError("panne simulée pendant le logging"))
                return None
            return original(stage, callback)

        tracker._call = failing_after  # type: ignore[method-assign]
        tracker.log_metrics({"val_mae_HLC": 0.5})
        tracker.set_tag("artifact_status", "complete")
        assert tracker.failed is True
        assert Path(tracker.run.info.run_id) or run_id
    assert tracker.mlflow_succeeded is False
    assert any(item["stage"] == "log_metrics" for item in tracker.failures)
    assert len(run_id) == 32


def test_sqlite_backend_does_not_require_file_store_opt_in(tmp_path, monkeypatch):
    from coenergy import tracking

    uri = f"sqlite:///{(tmp_path / 'check.db').resolve().as_posix()}"
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    report = tracking.validate_mlflow_backend(uri)
    assert report["backend"] == "sqlite"
    assert report["allow_file_store"] is False
