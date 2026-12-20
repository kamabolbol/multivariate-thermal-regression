"""Tests P15 — intégration Kaggle, bundle code, profils et garde-fous."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coenergy.data.schema import TEST_BATCHES, TRAIN_BATCHES, VAL_BATCHES
from coenergy.execution import (
    ExecutionResourceError,
    load_execution_profile,
)
from coenergy.kaggle_integration import (
    KaggleIntegrationError,
    KaggleSecurityError,
    audit_existing_kaggle_assets,
    collect_code_bundle,
    compatibility_report,
    package_code_bundle,
    validate_notebook,
    verify_dataset_layout,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_dataset_layout(root: Path) -> Path:
    (root / "train").mkdir(parents=True)
    (root / "validation").mkdir(parents=True)
    for batch_id in TRAIN_BATCHES:
        (root / "train" / f"batch_{batch_id}.pt").write_bytes(b"SYNTHETIC-NOT-DESERIALIZED")
    for batch_id in VAL_BATCHES:
        (root / "validation" / f"batch_{batch_id}.pt").write_bytes(b"SYNTHETIC-NOT-DESERIALIZED")
    return root


def test_audit_existing_assets_and_notebooks_are_safe():
    audit = audit_existing_kaggle_assets(PROJECT_ROOT)
    assert audit["test_batches_accessed"] is False
    assert audit["network_accessed"] is False
    assert "prepare_datasets.sh" in audit["existing_scripts"]
    assert audit["datasets_documented"][0]["id"] == "boulbebabouchelliga/coenergy-development"

    for name in ("coenergy_gru_kaggle.ipynb", "coenergy_cnn1d_gru_kaggle.ipynb"):
        report = validate_notebook(PROJECT_ROOT / "notebooks" / name)
        assert report["valid"] is True
        assert report["has_embedded_outputs"] is False
        assert report["test_batches_referenced"] is False
        assert report["execution_profile"] == "configs/execution/kaggle_v001.yaml"


def test_notebook_with_outputs_or_secret_is_refused(tmp_path: Path):
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [{"output_type": "stream", "name": "stdout", "text": "x"}],
                "source": ["print('x')"],
            }
        ],
    }
    path = tmp_path / "bad.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    with pytest.raises(KaggleIntegrationError, match="sorties"):
        validate_notebook(path)

    notebook["cells"][0]["outputs"] = []
    notebook["cells"][0]["execution_count"] = None
    notebook["cells"][0]["source"] = ["KAGGLE_KEY = 'secret'"]
    path.write_text(json.dumps(notebook), encoding="utf-8")
    with pytest.raises(KaggleSecurityError, match="secret"):
        validate_notebook(path)


def test_dataset_layout_refuses_test_batches(tmp_path: Path):
    root = _write_dataset_layout(tmp_path / "data")
    report = verify_dataset_layout(root)
    assert report["test_batches_accessed"] is False
    assert report["contents_deserialized"] is False
    assert report["n_train"] == len(TRAIN_BATCHES)
    assert report["n_validation"] == len(VAL_BATCHES)

    with pytest.raises(KaggleSecurityError, match="test"):
        verify_dataset_layout(root, train_batches=[1, *TEST_BATCHES])

    (root / "train" / "batch_1.pt").unlink()
    with pytest.raises(KaggleIntegrationError, match="manquants"):
        verify_dataset_layout(root)


def test_code_bundle_hashes_only_authorised_files(tmp_path: Path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "README.md").write_text("docs", encoding="utf-8")
    (project / "src" / "module.py").write_text("x = 1\n", encoding="utf-8")
    (project / "checkpoints").mkdir()
    (project / "checkpoints" / "model.pt").write_bytes(b"binary")

    manifest = collect_code_bundle(project, include=["README.md", "src"])
    assert set(manifest["files"]) == {"README.md", "src/module.py"}
    assert manifest["contains_datasets"] is False
    assert manifest["contains_checkpoints"] is False

    with pytest.raises(KaggleSecurityError, match="suffixe"):
        collect_code_bundle(project, include=["checkpoints"])

    destination = tmp_path / "bundle"
    plan = package_code_bundle(
        destination,
        project_root=project,
        include=["README.md", "src"],
        execute=True,
    )
    assert plan["written"] is True
    assert (destination / "kaggle_code_manifest.json").is_file()
    assert (destination / "coenergy_code" / "src" / "module.py").is_file()
    assert not (destination / "coenergy_code" / "checkpoints").exists()


def test_kaggle_profile_compatibility_does_not_change_parameters(tmp_path: Path):
    profile = load_execution_profile(PROJECT_ROOT / "configs/execution/kaggle_v001.yaml")
    data_root = _write_dataset_layout(tmp_path / "data")
    resources = {
        "cuda_available": True,
        "ram_total_bytes": 16 * 1024**3,
        "detected_environment": "local",
    }
    report = compatibility_report(profile, data_root=data_root, resources=resources)
    assert report["parameters_modified"] is False
    assert report["dataset_layout"]["test_batches_accessed"] is False
    assert report["resource_check"]["parameters_modified"] is False

    with pytest.raises(ExecutionResourceError):
        compatibility_report(
            profile,
            data_root=data_root,
            resources={"cuda_available": True, "ram_total_bytes": 1 * 1024**3},
        )


def test_sync_script_dry_run_is_offline(capsys):
    import importlib.util

    root = PROJECT_ROOT
    spec = importlib.util.spec_from_file_location(
        "sync_kaggle_under_test", root / "scripts/sync_kaggle_workspace.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert module.main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["network_accessed"] is False
    assert payload["test_batches_accessed"] is False
    assert all(item["valid"] for item in payload["notebooks"])


def test_train_series_dry_run_uses_kaggle_profile_without_changing_params(capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "train_series_kaggle_under_test", PROJECT_ROOT / "scripts/train_series.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert (
        module.main(
            [
                "--config",
                str(PROJECT_ROOT / "configs/models/m3_gru.yaml"),
                "--execution-config",
                str(PROJECT_ROOT / "configs/execution/kaggle_v001.yaml"),
                "--dry-run",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["execution_environment"] == "kaggle"
    assert plan["execution_profile"].endswith("configs/execution/kaggle_v001.yaml")
    assert plan["execution_profile_environment"] == "kaggle"
    assert plan["parameters_modified_by_environment"] is False
    assert plan["checkpoint_root"].startswith("/kaggle/working/")
    assert (
        plan["split_manifest_hash"]
        == json.loads((PROJECT_ROOT / "configs/splits/internal_v001.json").read_text())["hash"]
    )
    assert plan["seed"] == 42
    assert plan["test_used"] is False
    assert plan["execution_profile_requirements"]["check_only_no_parameter_change"] is True
    assert plan["resources_detected"]["detected_environment"] in {"local", "kaggle"}

    # Profil/environnement incohérents refusés.
    assert (
        module.main(
            [
                "--config",
                str(PROJECT_ROOT / "configs/models/m3_gru.yaml"),
                "--environment",
                "kaggle",
                "--execution-config",
                str(PROJECT_ROOT / "configs/execution/local_v001.yaml"),
                "--dry-run",
            ]
        )
        == 2
    )
    assert "ne correspond pas" in capsys.readouterr().err
