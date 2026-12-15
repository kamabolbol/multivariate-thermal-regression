"""Tests d'architecture : contrats, factory et frontières de packages.

Ces tests verrouillent les garanties structurelles du refactoring :

- un modèle déclaré sans implémentation échoue explicitement ;
- la sortie d'un modèle respecte formes, positivité et reconstruction HLC ;
- le cœur ``coenergy.quality`` n'importe aucun framework lourd à l'import ;
- ``coenergy.training.trainer`` ne dépend ni de MLflow ni des scripts.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from coenergy.models import build_model, model_metadata
from coenergy.models.base import ModelContractError, validate_model_output
from coenergy.models.factory import ModelNotImplementedError
from coenergy.models.registry import RegistryError, load_registry


def _mlp_kwargs() -> dict:
    return {
        "input_dim": 30,
        "hidden_dims": (64, 32),
        "hb_means": (10.0, 5.0),
        "cdt_means": (2.0, 3.0, 4.0),
    }


def test_registry_ids_and_names_are_unique():
    records = load_registry()
    assert {"mean_baseline", "mlp", "cnn1d", "gru", "cnn_gru"} <= set(records)
    assert len({record.model_id for record in records.values()}) == len(records)
    assert len({record.name for record in records.values()}) == len(records)


def test_declared_but_unimplemented_models_fail_explicitly():
    # M2 (cnn1d) est désormais implémenté ; gru/cnn_gru restent déclarés seuls.
    for key in ("gru", "cnn_gru"):
        with pytest.raises(ModelNotImplementedError, match="déclaré mais non implémenté"):
            build_model(key)


def test_factory_builds_cnn1d_and_validates_contract():
    model = build_model("cnn1d")
    output = model(torch.zeros(4, 2, 240))
    validate_model_output(output, batch_size=4)


def test_unknown_model_error_lists_available_models():
    with pytest.raises(RegistryError, match="Modèle inconnu"):
        build_model("does_not_exist")


def test_factory_builds_mlp_and_validates_contract():
    model = build_model("mlp", **_mlp_kwargs())
    output = model(torch.zeros(4, 30))
    validate_model_output(output, batch_size=4)


def test_factory_builds_mean_baseline_and_reconstructs_hlc():
    model = build_model(
        "mean_baseline",
        hlc_mit_mean=10.0,
        hlc_ext_mean=5.0,
        tau_b_mean=2.0,
        tau_n_mean=3.0,
        tau_inf_mean=4.0,
    )
    output = model(torch.zeros(3, 30))
    validate_model_output(output, batch_size=3)
    assert torch.allclose(output["HLC"], torch.full((3, 1), 15.0))


def test_contract_rejects_negative_outputs():
    outputs = {
        "HLC": torch.tensor([[1.0], [2.0]]),
        "Hb": torch.tensor([[1.0, 0.0], [2.0, -0.1]]),
        "CDT": torch.ones(2, 3),
    }
    with pytest.raises(ModelContractError, match="négatives"):
        validate_model_output(outputs, batch_size=2)


def test_contract_rejects_inconsistent_hlc():
    outputs = {
        "HLC": torch.tensor([[9.0], [9.0]]),
        "Hb": torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
        "CDT": torch.ones(2, 3),
    }
    with pytest.raises(ModelContractError, match="Reconstruction HLC invalide"):
        validate_model_output(outputs, batch_size=2)


def test_contract_rejects_wrong_shapes():
    outputs = {
        "HLC": torch.ones(2, 2),
        "Hb": torch.ones(2, 2),
        "CDT": torch.ones(2, 3),
    }
    with pytest.raises(ModelContractError, match="forme"):
        validate_model_output(outputs, batch_size=2)


def test_model_metadata_does_not_instantiate():
    metadata = model_metadata("cnn1d")
    assert metadata["implemented"] is True
    assert metadata["model_id"] == "M2"


def test_quality_core_import_does_not_pull_heavy_frameworks():
    """``import coenergy.quality`` doit rester utilisable sans MLflow/Airflow."""

    code = (
        "import sys, coenergy.quality;"
        "heavy = {'mlflow', 'airflow', 'streamlit'} & set(sys.modules);"
        "assert not heavy, heavy"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_trainer_module_has_no_tracking_dependency():
    """Le moteur d'entraînement ne doit pas dépendre du tracking."""

    code = (
        "import sys, coenergy.training.trainer;"
        "assert 'mlflow' not in sys.modules;"
        "assert 'coenergy.tracking' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
