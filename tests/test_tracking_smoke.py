"""Smoke tests MLflow — toujours dans un store temporaire isolé.

Ces tests ne touchent **jamais** ``mlruns/`` du projet : ils prouvent que
MLflow enregistre et restitue paramètres, métriques, tags et artefacts.
"""

from __future__ import annotations

import dataclasses

import pytest

from coenergy import tracking as tracking_module
from coenergy.config import TrackingConfig, reload_project_config
from coenergy.tracking import (
    get_model_tags,
    run_smoke_test,
    start_model_run,
)


@pytest.fixture()
def isolated_tracking(tmp_path, monkeypatch):
    """Redirige ``setup_mlflow`` vers un FileStore temporaire."""

    base = reload_project_config()
    tracking = TrackingConfig(
        tracking_uri=(tmp_path / "mlruns").absolute().as_uri(),
        experiments={
            "sprint1_baselines": "T_Baselines",
            "sprint1_mlp": "T_MLP",
        },
    )
    patched = dataclasses.replace(base, tracking=tracking)
    monkeypatch.setattr(tracking_module, "load_project_config", lambda: patched)
    yield patched

    import mlflow

    mlflow.end_run()


def test_smoke_test_mlflow_complet():
    result = run_smoke_test()
    assert result["run_id"]
    assert all(result["checks"].values()), result["checks"]
    assert set(result["checks"]) == {
        "experiment_created",
        "param_retrieved",
        "metric_retrieved",
        "tag_retrieved",
        "artifact_retrieved",
    }


def test_smoke_test_n_utilise_pas_le_store_du_projet():
    project_uri = reload_project_config().tracking.tracking_uri
    result = run_smoke_test()
    assert result["tracking_uri"] != project_uri
    assert "tmp" in result["tracking_uri"] or result["tracking_uri"].startswith("file:///")


def test_run_isole_avec_tags_du_registre(isolated_tracking):
    import mlflow
    from mlflow.tracking import MlflowClient

    with start_model_run("mlp", experiment_key="sprint1_mlp", run_name="unit_test") as run:
        mlflow.log_param("lr", 1e-3)
        mlflow.log_metric("val_mae", 1.0)
        run_id = run.info.run_id

    client = MlflowClient()
    stored = client.get_run(run_id)
    assert stored.data.params["lr"] == "0.001"
    assert stored.data.tags["model_id"] == "M1"
    assert stored.data.tags["model_name"] == "M1_MLP"
    assert "git_commit" in stored.data.tags

    experiment = client.get_experiment(stored.info.experiment_id)
    assert experiment.name == "T_MLP"


def test_separation_des_experiences(isolated_tracking):
    from mlflow.tracking import MlflowClient

    with start_model_run("mlp", experiment_key="sprint1_mlp", run_name="mlp_run"):
        pass
    with start_model_run("mean_baseline", experiment_key="sprint1_baselines", run_name="m0_run"):
        pass

    client = MlflowClient()
    mlp = client.get_experiment_by_name("T_MLP")
    baselines = client.get_experiment_by_name("T_Baselines")
    assert len(client.search_runs([mlp.experiment_id])) == 1
    assert len(client.search_runs([baselines.experiment_id])) == 1


def test_tag_protege_refuse(isolated_tracking):
    with (
        pytest.raises(ValueError, match="Tags protégés"),
        start_model_run("mlp", extra_tags={"model_id": "HACK"}),
    ):
        pass


def test_tag_mlflow_reserve_refuse(isolated_tracking):
    with (
        pytest.raises(ValueError, match="Tags réservés"),
        start_model_run("mlp", extra_tags={"mlflow.runName": "HACK"}),
    ):
        pass


def test_modele_inconnu_refuse(isolated_tracking):
    with (
        pytest.raises(ValueError, match="Modèle inconnu"),
        start_model_run("modele_inexistant"),
    ):
        pass


def test_registre_six_modeles():
    registry = tracking_module.load_model_registry()
    assert len(registry) == 6
    assert get_model_tags("cnn_gru")["model_id"] == "M4"
    assert get_model_tags("lstm")["model_id"] == "M5"
