"""Tests P8 — parité stricte du protocole et de l'échantillon P5/P8."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

from coenergy.explainability import ExplanationContractError, assert_protocol_parity

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "run_explainability_p8_parity", PROJECT_ROOT / "scripts/run_explainability.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_p8_plan_and_sample_are_strictly_identical_to_p5():
    from coenergy.explainability import load_campaign_config

    module = _load_script()
    p5_path = PROJECT_ROOT / "configs/explainability/p5_baselines_v001.yaml"
    p8_path = PROJECT_ROOT / "configs/explainability/p8_optimized_v001.yaml"
    p5_config = load_campaign_config(p5_path)
    p8_config = load_campaign_config(p8_path)
    plan5 = module.prepare_plan(p5_config)
    plan8 = module.prepare_plan(p8_config)

    assert plan5["plan"] == plan8["plan"]
    assert plan5["protocol"] == plan8["protocol"]
    assert plan5["split_manifest"] == plan8["split_manifest"]
    assert plan5["request"]["sample_keys"] == plan8["request"]["sample_keys"]
    assert len(plan5["plan"]["keys"]) == 200
    assert all(1 <= key["batch_id"] <= 28 for key in plan5["plan"]["keys"])
    assert {key["batch_id"] for key in plan5["plan"]["keys"]}.isdisjoint(
        {29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40}
    )

    for field in (
        "model_key",
        "method",
        "baseline",
        "params",
        "targets",
        "seed",
        "split_manifest_hash",
        "dataset_fingerprint",
        "normalization_hash",
        "split_version",
    ):
        assert plan5["request"][field] == plan8["request"][field]
    # Seuls run_id et emplacement du checkpoint diffèrent entre baseline et optimisé.
    assert plan5["request"]["run_id"] != plan8["request"]["run_id"]
    assert p5_config["checkpoint"] != p8_config["checkpoint"]
    assert p5_config["output_dir"] != p8_config["output_dir"]


def test_p8_protocol_parity_refuses_any_scientific_change():
    from coenergy.explainability import load_campaign_config

    p5 = load_campaign_config(PROJECT_ROOT / "configs/explainability/p5_baselines_v001.yaml")
    p8 = load_campaign_config(PROJECT_ROOT / "configs/explainability/p8_optimized_v001.yaml")
    assert (
        assert_protocol_parity(p5["protocol"], p8["protocol"])["fingerprint"]
        == p5["protocol_fingerprint"]
    )
    for mutation in (
        lambda p: p["params"]["integrated_gradients"].__setitem__("n_steps", 51),
        lambda p: p["params"]["occlusion"].__setitem__("window_size", 20),
        lambda p: p.__setitem__("sample_seed", 43),
        lambda p: p.__setitem__("sample_size", 100),
        lambda p: p["targets"].reverse(),
    ):
        altered = copy.deepcopy(p5["protocol"])
        mutation(altered)
        with pytest.raises(ExplanationContractError, match="Parité"):
            assert_protocol_parity(p5["protocol"], altered)
