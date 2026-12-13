"""Tests de l'inspecteur MLflow sur un store temporaire, sans toucher au vrai store."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from coenergy.quality.inspectors.mlflow import MlflowQualityInspector
from coenergy.quality.types import Status


def _result(report, rule_id):
    return next(result for result in report.results if result.spec.rule_id == rule_id)


@pytest.fixture()
def store(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    uri = tmp_path.as_uri()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    names = [
        "CoEnergy_Sprint1_Baselines",
        "CoEnergy_Sprint1_MLP",
        "CoEnergy_Sprint2_Features",
        "CoEnergy_Sprint2_DeepLearning",
        "CoEnergy_Sprint3_FinalEvaluation",
    ]
    for name in names:
        client.create_experiment(name)
    return uri, client, names[2]


def test_clean_run_satisfies_contract(store, tmp_path) -> None:
    uri, client, experiment_name = store
    experiment = client.get_experiment_by_name(experiment_name)
    artifact = tmp_path / "quality_report.md"
    artifact.write_text("ok\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow

        mlflow.set_tracking_uri(uri)
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="clean"):
            mlflow.log_params(
                {
                    "dataset_version": "v001",
                    "feature_version": "features_30_v002",
                    "seed": "42",
                    "dataset_manifest_sha256": "abc123",
                    "batch_ids": "1-34",
                }
            )
            mlflow.log_metric("n_rows", 1_700_000)
            mlflow.set_tags(
                {
                    "git_commit": "deadbeef",
                    "git_dirty": "False",
                    "python_version": "3.12.15",
                    "torch_version": "2.6.0",
                    "mlflow_version": mlflow.__version__,
                    "pipeline": "feature_engineering",
                }
            )
            mlflow.log_artifact(str(artifact))
    report = MlflowQualityInspector().inspect(
        tracking_uri=uri,
        experiment_keys=["sprint2_features"],
        verify_artifacts=True,
    )
    for rule_id in (
        "MF-001",
        "MF-002",
        "MF-003",
        "MF-004",
        "MF-005",
        "MF-006",
        "MF-007",
        "MF-008",
        "MF-010",
        "MF-011",
        "MF-012",
        "MF-013",
        "MF-016",
        "MF-017",
        "MF-018",
    ):
        assert _result(report, rule_id).status == Status.PASS, rule_id


def test_run_missing_contract_fields_fails(store) -> None:
    uri, client, experiment_name = store
    experiment = client.get_experiment_by_name(experiment_name)
    import mlflow

    mlflow.set_tracking_uri(uri)
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="incomplete"):
        mlflow.log_param("seed", "7")
    report = MlflowQualityInspector().inspect(
        tracking_uri=uri, experiment_keys=["sprint2_features"]
    )
    assert _result(report, "MF-003").status == Status.FAIL
    assert _result(report, "MF-004").status == Status.FAIL
    assert _result(report, "MF-010").status == Status.FAIL


def test_incomplete_run_is_reported(store) -> None:
    uri, client, experiment_name = store
    experiment = client.get_experiment_by_name(experiment_name)
    import mlflow

    mlflow.set_tracking_uri(uri)
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="running") as run:
        mlflow.log_param("seed", "42")
        report = MlflowQualityInspector().inspect(
            tracking_uri=uri, experiment_keys=["sprint2_features"]
        )
        # Le run est encore RUNNING au moment de l'inspection.
        assert _result(report, "MF-017").status in {Status.FAIL, Status.WARNING}
        assert run.info.run_id


def test_orphan_experiment_is_signalled(store) -> None:
    uri, client, _ = store
    client.create_experiment("orphan_experiment")
    report = MlflowQualityInspector().inspect(tracking_uri=uri)
    assert _result(report, "MF-002").status == Status.WARNING


def test_store_without_runs_skips_contract(store) -> None:
    uri, _, _ = store
    report = MlflowQualityInspector().inspect(tracking_uri=uri)
    assert _result(report, "MF-003").status == Status.SKIPPED
    assert _result(report, "MF-017").status == Status.PASS
