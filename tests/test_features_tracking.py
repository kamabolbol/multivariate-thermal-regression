"""Tests du run pipeline MLflow — store temporaire isolé, jamais ``mlruns/``."""

from __future__ import annotations

import dataclasses

import pytest

from coenergy import tracking as tracking_module
from coenergy.config import TrackingConfig, reload_project_config
from coenergy.tracking import start_pipeline_run


@pytest.fixture()
def isolated_tracking(tmp_path, monkeypatch):
    base = reload_project_config()
    tracking = TrackingConfig(
        tracking_uri=(tmp_path / "mlruns").absolute().as_uri(),
        experiments={
            "sprint2_features": "T_Features",
            "sprint1_baselines": "T_Baselines",
        },
    )
    patched = dataclasses.replace(base, tracking=tracking)
    monkeypatch.setattr(tracking_module, "load_project_config", lambda: patched)
    yield patched

    import mlflow

    mlflow.end_run()


def test_run_pipeline_enregistre_et_restitue(isolated_tracking, tmp_path):
    artifact = tmp_path / "schema.json"
    artifact.write_text('{"feature_count": 30}', encoding="utf-8")

    with start_pipeline_run(
        "sprint2_features",
        "unit_features",
        extra_tags={"pipeline": "feature_engineering"},
    ) as run:
        import mlflow

        mlflow.log_param("feature_version", "features_30_v002")
        mlflow.log_metric("n_rows", 1_700_000)
        mlflow.log_artifact(str(artifact))
        run_id = run.info.run_id

    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    stored = client.get_run(run_id)
    assert stored.data.params["feature_version"] == "features_30_v002"
    assert stored.data.metrics["n_rows"] == 1_700_000
    assert stored.data.tags["pipeline"] == "feature_engineering"
    assert "git_commit" in stored.data.tags
    assert client.get_experiment(stored.info.experiment_id).name == "T_Features"

    artifacts = client.list_artifacts(run_id)
    assert any(item.path == "schema.json" for item in artifacts)


def test_tag_protege_refuse(isolated_tracking):
    with (
        pytest.raises(ValueError, match="Tags protégés"),
        start_pipeline_run("sprint2_features", "x", extra_tags={"git_commit": "HACK"}),
    ):
        pass


def test_tag_mlflow_reserve_refuse(isolated_tracking):
    with (
        pytest.raises(ValueError, match="Tags réservés"),
        start_pipeline_run("sprint2_features", "x", extra_tags={"mlflow.runName": "HACK"}),
    ):
        pass


def test_experience_inconnue_refusee(isolated_tracking):
    from coenergy.config import ConfigError

    with (
        pytest.raises(ConfigError, match="Expérience inconnue"),
        start_pipeline_run("inconnue", "x"),
    ):
        pass
