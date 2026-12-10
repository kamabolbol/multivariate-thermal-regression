"""Tests du contrat et de l'extraction des 30 features (`features_30_v002`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from coenergy.features.extraction import FeatureExtractionError, extract_features
from coenergy.features.schema import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    FEATURE_SPECS,
    FEATURE_VERSION,
    feature_schema_dict,
    specs_by_family,
)


def test_contrat_30_features_stable():
    assert FEATURE_VERSION == "features_30_v002"
    assert FEATURE_COUNT == 30
    assert len(FEATURE_NAMES) == 30
    assert len(set(FEATURE_NAMES)) == 30
    assert tuple(spec.name for spec in FEATURE_SPECS) == FEATURE_NAMES
    assert {family: len(specs) for family, specs in specs_by_family().items()} == {
        "statistical": 16,
        "temporal": 8,
        "heating": 4,
        "physical": 2,
    }


def test_schema_serialisable():
    payload = feature_schema_dict()
    assert payload["feature_count"] == 30
    assert [item["name"] for item in payload["features"]] == list(FEATURE_NAMES)
    assert all(item["formula"] and item["edge_case"] for item in payload["features"])


def test_valeurs_connues_sur_rampe():
    temperature = torch.tensor([[20.0, 21.0, 22.0, 23.0]])
    power = torch.tensor([[0.0, 0.0, 4000.0, 4000.0]])
    features = extract_features(temperature, power)

    assert features["T_int__mean"].item() == pytest.approx(21.5)
    assert features["T_int__std"].item() == pytest.approx(np.sqrt(1.25))
    assert features["T_int__min"].item() == 20.0
    assert features["T_int__max"].item() == 23.0
    assert features["T_int__median"].item() == pytest.approx(21.5)
    assert features["T_int__q25"].item() == pytest.approx(20.75)
    assert features["T_int__q75"].item() == pytest.approx(22.25)
    assert features["T_int__iqr"].item() == pytest.approx(1.5)
    assert features["T_int__final"].item() == 23.0
    assert features["T_int__slope_per_hour"].item() == pytest.approx(30.0)
    assert features["T_int__diff_std_per_hour"].item() == pytest.approx(0.0)
    assert features["T_int__peak_position_hour"].item() == pytest.approx(0.1, abs=1e-6)

    assert features["U__activation_rate"].item() == pytest.approx(0.5)
    assert features["U__n_starts"].item() == pytest.approx(1.0)
    assert features["U__mean_on_duration"].item() == pytest.approx(2.0)
    assert features["U__max_off_duration_hour"].item() == pytest.approx(2 * 120 / 3600)

    expected_corr = np.corrcoef(temperature[0].numpy(), power[0].numpy())[0, 1]
    assert features["phys__corr_TU"].item() == pytest.approx(expected_corr, abs=1e-6)
    energy_kwh = 8000 * 120 / 3.6e6
    assert features["phys__temp_amp_per_kwh"].item() == pytest.approx(3.0 / energy_kwh, rel=1e-6)


def test_dimensions_et_types():
    temperature = torch.rand(64, 240) * 10 + 15
    power = (torch.rand(64, 240) > 0.5).float() * 5000
    features = extract_features(temperature, power)

    assert tuple(features) == FEATURE_NAMES
    for name, values in features.items():
        assert values.shape == (64,), name
        assert values.dtype == torch.float32, name
        assert torch.isfinite(values).all(), name


def test_temperature_constante_et_chauffage_nul():
    temperature = torch.full((3, 240), 19.5)
    power = torch.zeros((3, 240))
    features = extract_features(temperature, power)

    for name in (
        "T_int__std",
        "T_int__iqr",
        "T_int__slope_per_hour",
        "T_int__diff_std_per_hour",
        "T_int__peak_position_hour",
        "U__std",
        "U__iqr",
        "U__slope_per_hour",
        "U__diff_std_per_hour",
        "U__activation_rate",
        "U__n_starts",
        "U__mean_on_duration",
        "phys__corr_TU",
        "phys__temp_amp_per_kwh",
    ):
        assert torch.equal(features[name], torch.zeros(3)), name
    # Chauffage totalement éteint : la plus longue interruption couvre la fenêtre.
    assert torch.equal(features["U__max_off_duration_hour"], torch.full((3,), 8.0))


def test_chauffage_toujours_actif():
    temperature = torch.linspace(10, 20, 240).repeat(2, 1)
    power = torch.full((2, 240), 6000.0)
    features = extract_features(temperature, power)

    assert torch.allclose(features["U__activation_rate"], torch.ones(2))
    assert torch.allclose(features["U__n_starts"], torch.ones(2))
    assert torch.allclose(features["U__mean_on_duration"], torch.full((2,), 240.0))
    assert torch.equal(features["U__max_off_duration_hour"], torch.zeros(2))


def test_signaux_incomplets_rejetes():
    with pytest.raises(FeatureExtractionError):
        extract_features(torch.zeros(4, 1), torch.zeros(4, 1))
    with pytest.raises(FeatureExtractionError):
        extract_features(torch.zeros(4, 240), torch.zeros(4, 239))
    with pytest.raises(FeatureExtractionError):
        extract_features(torch.zeros(4, 240), torch.zeros(4))
    with pytest.raises(FeatureExtractionError):
        extract_features(torch.zeros(4, 240), torch.zeros(4, 240), dt_seconds=60.0)


def test_nan_et_infinis_rejetes():
    temperature = torch.zeros(2, 240)
    temperature[0, 10] = float("nan")
    with pytest.raises(FeatureExtractionError, match="non finies"):
        extract_features(temperature, torch.zeros(2, 240))

    power = torch.zeros(2, 240)
    power[1, 5] = float("inf")
    with pytest.raises(FeatureExtractionError, match="non finies"):
        extract_features(torch.zeros(2, 240), power)


def test_independance_par_bloc():
    torch.manual_seed(42)
    temperature = torch.rand(20, 240) * 5 + 18
    power = (torch.rand(20, 240) > 0.4).float() * 7000

    reference = extract_features(temperature, power)
    chunked = extract_features(temperature[5:12], power[5:12])
    for name in FEATURE_NAMES:
        assert torch.allclose(chunked[name], reference[name][5:12], atol=1e-6), name


def test_reproductibilite():
    torch.manual_seed(7)
    temperature = torch.rand(16, 240) * 8 + 15
    power = (torch.rand(16, 240) > 0.5).float() * 5000

    first = extract_features(temperature, power)
    second = extract_features(temperature.clone(), power.clone())
    for name in FEATURE_NAMES:
        assert torch.equal(first[name], second[name]), name
