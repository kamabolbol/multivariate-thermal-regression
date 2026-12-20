"""Tests de la configuration centralisée."""

from __future__ import annotations

import dataclasses

import pytest

from coenergy.config import (
    ConfigError,
    load_project_config,
    load_yaml,
    reload_project_config,
    validate_consistency,
)
from coenergy.data.schema import (
    DEFAULT_SEED,
    HB_LABELS,
    N_PER_BATCH,
    TARGET_LABELS,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
    T,
)


def test_configuration_complete_chargee():
    config = reload_project_config()
    assert config.data.project == "CoEnergy"
    assert config.data.dataset_version
    assert config.features.feature_count == 30
    assert config.model.input_dim == 30
    assert config.training.seed == DEFAULT_SEED
    assert config.tracking.tracking_uri.startswith("sqlite:///")
    assert config.tracking.artifact_root.startswith("file:///")


def test_splits_identiques_au_contrat():
    config = load_project_config()
    assert config.data.train_batch_ids == TRAIN_BATCHES
    assert config.data.val_batch_ids == VAL_BATCHES
    assert config.data.test_batch_ids == TEST_BATCHES
    assert config.data.test_used_in_sprint_1 is False


def test_dimensions_et_cibles_coherentes():
    config = load_project_config()
    assert config.data.n_per_batch == N_PER_BATCH
    assert config.data.sequence_length == T
    assert config.data.target_labels == TARGET_LABELS
    assert config.data.hb_labels == HB_LABELS
    assert config.model.output_order == TARGET_LABELS


def test_features_et_modele_alignes():
    config = load_project_config()
    features = config.features
    # Contrat Sprint 2 validé : A16 + B8 + C4 + D2 = 30.
    assert features.feature_count == sum(family.total for family in features.families)
    assert features.statistical.total == 16
    assert features.temporal.total == 8
    assert features.heating.total == 4
    assert features.physical.total == 2
    assert features.feature_count == len(features.feature_names)
    assert config.model.input_dim == features.feature_count


def test_uri_tracking_absolu_et_backend_sqlite():
    config = load_project_config()
    uri = config.tracking.tracking_uri
    assert uri.startswith("sqlite:////")
    assert uri != "file:./mlruns"
    assert config.tracking.artifact_root.startswith("file:///")
    assert not config.tracking.artifact_root.startswith("file:./")


def test_traduction_cle_experience():
    config = load_project_config()
    name = config.tracking.experiment_name("sprint1_mlp")
    assert name == "CoEnergy_Sprint1_MLP"
    assert config.tracking.key_for_name(name) == "sprint1_mlp"


def test_cle_experience_inconnue():
    config = load_project_config()
    with pytest.raises(ConfigError, match="Expérience inconnue"):
        config.tracking.experiment_name("inexistante")


def test_seed_unique():
    config = load_project_config()
    assert config.training.seed == DEFAULT_SEED


def test_yaml_absent(tmp_path):
    with pytest.raises(ConfigError, match="introuvable"):
        load_yaml(tmp_path / "absent.yaml")


def test_yaml_invalide(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML invalide"):
        load_yaml(path)


def test_yaml_racine_non_mapping(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_yaml(path)


def test_incoherence_detectee():
    """Une divergence de cible doit être refusée, pas silencieusement acceptée."""

    config = load_project_config()
    broken_data = dataclasses.replace(config.data, target_labels=["HLC"])
    with pytest.raises(ConfigError, match="target_labels"):
        validate_consistency(
            broken_data,
            config.features,
            config.model,
            config.training,
            config.experiment,
            config.tracking,
        )


def test_usage_du_test_interdit_en_sprint_1():
    config = load_project_config()
    broken_data = dataclasses.replace(config.data, test_used_in_sprint_1=True)
    with pytest.raises(ConfigError, match="test_used_in_sprint_1"):
        validate_consistency(
            broken_data,
            config.features,
            config.model,
            config.training,
            config.experiment,
            config.tracking,
        )
