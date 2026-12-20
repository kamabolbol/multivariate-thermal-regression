"""Tests P5/P8 — protocole de campagne, parité et reprise d'explications."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import yaml
from m2_helpers import make_batch, write_batches

from coenergy.data.internal_splits import build_internal_split
from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_normalization import fit_series_normalization
from coenergy.explainability import (
    ExplanationContractError,
    ExplanationStore,
    aggregate_channel,
    aggregate_windows,
    assert_protocol_parity,
    load_campaign_config,
    protocol_fingerprint,
    validate_protocol,
)
from coenergy.models.gru import ThermalGRU
from coenergy.training.checkpoint import save_checkpoint


def _config_paths():
    root = Path(__file__).resolve().parents[1]
    return (
        root / "configs/explainability/p5_baselines_v001.yaml",
        root / "configs/explainability/p8_optimized_v001.yaml",
    )


def test_p5_p8_protocol_parity_and_configs_validate():
    p5_path, p8_path = _config_paths()
    p5 = load_campaign_config(p5_path)
    p8 = load_campaign_config(p8_path)
    assert p5["protocol_fingerprint"] == p8["protocol_fingerprint"]
    parity = assert_protocol_parity(p5["protocol"], p8["protocol"])
    assert parity["fingerprint"] == p5["protocol_fingerprint"]
    assert parity["fields"]["sample_size"] == 200
    assert parity["fields"]["sample_seed"] == 42
    assert parity["fields"]["baseline"] == "zeros"
    assert set(parity["fields"]["targets"]) == set(TARGET_LABELS)
    assert p5["causal_claim"] is False and p8["causal_claim"] is False
    assert p5["model_key"] == p8["model_key"] == "gru"
    assert p5["run_id"] != p8["run_id"]


def test_protocol_parity_detects_any_change_and_refuses_limits():
    p5_path, _ = _config_paths()
    p5 = load_campaign_config(p5_path)
    altered = copy.deepcopy(p5["protocol"])
    altered["params"]["integrated_gradients"]["n_steps"] = 25
    with pytest.raises(ExplanationContractError, match="Parité"):
        assert_protocol_parity(p5["protocol"], altered)
    assert protocol_fingerprint(p5["protocol"]) != protocol_fingerprint(altered)

    bad = copy.deepcopy(p5["protocol"])
    bad["sample_size"] = 1001
    with pytest.raises(ExplanationContractError, match="1000"):
        validate_protocol(bad)

    bad = copy.deepcopy(p5["protocol"])
    bad["targets"] = ["HLC"]
    with pytest.raises(ExplanationContractError, match="six cibles"):
        validate_protocol(bad)

    bad = copy.deepcopy(p5["protocol"])
    bad["methods"] = ["shap_kernel"]
    bad["params"] = {"shap_kernel": {"background_size": 51}}
    with pytest.raises(ExplanationContractError, match="<= 50"):
        validate_protocol(bad)


def test_p5_p8_dry_run_sample_is_identical_and_writes_nothing(tmp_path, capsys):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "run_explainability_campaign_test", root / "scripts" / "run_explainability.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    p5_path, p8_path = _config_paths()
    p5 = load_campaign_config(p5_path)
    p8 = load_campaign_config(p8_path)
    plan5 = module.prepare_plan(p5)
    plan8 = module.prepare_plan(p8)
    assert plan5["request"]["sample_keys"] == plan8["request"]["sample_keys"]
    assert plan5["plan"]["keys"] == plan8["plan"]["keys"]
    assert len(plan5["request"]["sample_keys"]) == 200
    assert plan5["protocol"]["fingerprint"] == p8["protocol_fingerprint"]
    assert plan5["protocol"]["fingerprint"] == plan8["protocol"]["fingerprint"]
    for key in plan5["request"]["sample_keys"]:
        assert 1 <= key["batch_id"] <= 28
        assert key["row"] >= 0
    assert plan5["request"]["causal_claim"] is False
    assert plan5["request"]["target_derivation_notes"]["HLC"]
    # Le dry-run CLI n'écrit aucun dossier de sortie ni checkpoint.
    assert module.main(["--config", str(p5_path), "--dry-run"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["plan"]["keys"] == plan5["plan"]["keys"]
    assert not (root / "reports/explainability/p5_baselines/m3_gru").exists()
    with pytest.raises(SystemExit):
        module.main(["--config", str(p5_path), "--dry-run", "--execute"])


def test_campaign_explicit_keys_refuse_test_and_historical_validation(tmp_path):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "run_explainability_refusal_test", root / "scripts" / "run_explainability.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    p5_path, _ = _config_paths()
    base = load_campaign_config(p5_path)
    base["sample_size"] = 1
    for forbidden in (29, 35, 40):
        config = copy.deepcopy(base)
        config["sample_keys"] = [{"batch_id": forbidden, "row": 0}]
        with pytest.raises(ExplanationContractError):
            module.prepare_plan(config)


def test_campaign_execute_resume_metadata_and_aggregations(tmp_path):
    import importlib.util

    root_dir = Path(__file__).resolve().parents[1]
    data_dir = tmp_path / "data"
    batches = {1: make_batch(8, seed=3), 2: make_batch(8, seed=4)}
    write_batches(data_dir, batches)
    manifest = build_internal_split(
        [1, 2],
        strategy="row_random",
        seed=42,
        val_fraction=0.25,
        batch_lengths={1: 8, 2: 8},
        created_at="2026-01-01T00:00:00+00:00",
    )
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    norm = fit_series_normalization(
        data_dir,
        [1, 2],
        row_selection={1: [0, 1, 2, 3, 4, 5], 2: [0, 1, 2, 3, 4, 5]},
        split_manifest_hash=manifest["hash"],
    )
    model = ThermalGRU(
        hb_means=(norm["targets"]["HLC_mit"]["mean"], norm["targets"]["HLC_ext"]["mean"]),
        cdt_means=(
            norm["targets"]["tau_b"]["mean"],
            norm["targets"]["tau_n"]["mean"],
            norm["targets"]["tau_inf"]["mean"],
        ),
    )
    checkpoint = tmp_path / "best_model.pt"
    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        scheduler=None,
        epoch=1,
        config={"model": {"key": "gru"}},
        normalization=norm,
        feature_normalization=norm["targets"],
        seed=42,
        git_commit="0" * 40,
        best_val_loss=1.0,
    )
    spec = importlib.util.spec_from_file_location(
        "run_explainability_execute_test", root_dir / "scripts" / "run_explainability.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    config = {
        "run_id": "synthetic_p5",
        "model_key": "gru",
        "method": "input_gradients",
        "baseline": "zeros",
        "targets": list(TARGET_LABELS),
        "sample_size": 2,
        "seed": 42,
        "split_manifest": str(manifest_path),
        "data_dir": str(data_dir),
        "checkpoint": str(checkpoint),
        "output_dir": str(tmp_path / "explanations"),
        "causal_claim": False,
    }
    first = module.execute_plan(config, device="cpu")
    assert first["sample_size"] == 2
    assert first["computed"] == 12
    assert first["resumed"] == 0
    assert first["causal_claim"] is False
    assert first["hlc_note"]
    store = ExplanationStore(tmp_path / "explanations", run_id="synthetic_p5")
    records = store.load_records()
    assert len(records) == 12
    assert store.completed_keys() == {
        (index, target, "input_gradients")
        for index in range(2)
        for target in TARGET_LABELS
    }
    attribution = store.load_attribution(records[0])
    assert attribution.shape == (2, 240)
    assert torch.isfinite(torch.as_tensor(attribution)).all()
    channel = aggregate_channel(attribution)
    assert set(channel) == {"T_int_sum", "T_int_abs_sum", "U_sum", "U_abs_sum"}
    windows = aggregate_windows(attribution, window_size=60)
    assert len(windows) == 4
    assert windows[0]["start"] == 0 and windows[-1]["stop"] == 240
    manifest_saved = json.loads(
        (tmp_path / "explanations" / "synthetic_p5" / "manifest.json").read_text()
    )
    assert manifest_saved["request"]["split_manifest_hash"] == manifest["hash"]
    assert manifest_saved["request"]["target_derivation_notes"]["HLC"]
    assert manifest_saved["targets_metadata"]["HLC"]["derivation"]
    assert manifest_saved["causal_claim"] is False
    # Reprise : rien n'est recalculé, le résumé reste complet.
    second = module.execute_plan(config, device="cpu")
    assert second["computed"] == 0
    assert second["resumed"] == 12


def _synthetic_explainability_fixture(tmp_path: Path, *, model_key: str = "gru"):
    data_dir = tmp_path / "data"
    batches = {1: make_batch(8, seed=3), 2: make_batch(8, seed=4)}
    write_batches(data_dir, batches)
    manifest = build_internal_split(
        [1, 2],
        strategy="row_random",
        seed=42,
        val_fraction=0.25,
        batch_lengths={1: 8, 2: 8},
        created_at="2026-01-01T00:00:00+00:00",
    )
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    norm = fit_series_normalization(
        data_dir,
        [1, 2],
        row_selection={1: list(range(6)), 2: list(range(6))},
        split_manifest_hash=manifest["hash"],
    )
    model = ThermalGRU(
        hb_means=(norm["targets"]["HLC_mit"]["mean"], norm["targets"]["HLC_ext"]["mean"]),
        cdt_means=(
            norm["targets"]["tau_b"]["mean"],
            norm["targets"]["tau_n"]["mean"],
            norm["targets"]["tau_inf"]["mean"],
        ),
    )
    checkpoint = tmp_path / "best_model.pt"
    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        scheduler=None,
        epoch=1,
        config={"model": {"key": model_key}},
        normalization=norm,
        feature_normalization=norm["targets"],
        seed=42,
        git_commit="0" * 40,
        best_val_loss=1.0,
    )
    return data_dir, manifest, manifest_path, checkpoint


def test_permutation_is_batched_and_resumable(tmp_path):
    import importlib.util

    root_dir = Path(__file__).resolve().parents[1]
    data_dir, _manifest, manifest_path, checkpoint = _synthetic_explainability_fixture(tmp_path)
    spec = importlib.util.spec_from_file_location(
        "run_explainability_permutation_test", root_dir / "scripts" / "run_explainability.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    config = {
        "run_id": "synthetic_permutation",
        "model_key": "gru",
        "method": "permutation",
        "baseline": "zeros",
        "params": {"n_samples": 1, "seed": 0, "batch_size": 2},
        "targets": ["HLC_mit"],
        "sample_size": 2,
        "seed": 42,
        "split_manifest": str(manifest_path),
        "data_dir": str(data_dir),
        "checkpoint": str(checkpoint),
        "output_dir": str(tmp_path / "explanations"),
        "permutation_batch_size": 2,
        "causal_claim": False,
    }
    first = module.execute_plan(config, device="cpu")
    assert first["computed"] == 2
    assert first["resumed"] == 0
    store = ExplanationStore(tmp_path / "explanations", run_id="synthetic_permutation")
    records = store.load_records()
    assert len(records) == 2
    assert {item["extra"]["permutation_batch_size"] for item in records} == {2}
    for record in records:
        assert store.load_attribution(record).shape == (2, 240)
    second = module.execute_plan(config, device="cpu")
    assert second["computed"] == 0
    assert second["resumed"] == 2

    bad_batch = dict(config, run_id="bad_batch", permutation_batch_size=1)
    with pytest.raises(Exception, match="permutation_batch_size"):
        module.execute_plan(bad_batch, device="cpu")
    bad_single = dict(
        config,
        run_id="bad_single",
        sample_size=1,
        params={"n_samples": 1, "seed": 0, "batch_size": 2},
    )
    with pytest.raises(Exception, match="au moins deux"):
        module.execute_plan(bad_single, device="cpu")


def test_campaign_script_executes_synthetic_and_reports_failures(tmp_path):
    import importlib.util

    root_dir = Path(__file__).resolve().parents[1]
    data_dir, manifest, manifest_path, _checkpoint = _synthetic_explainability_fixture(tmp_path)
    checkpoints_root = tmp_path / "ckpts"
    (checkpoints_root / "Synthetic_GRU").mkdir(parents=True)
    checkpoint = checkpoints_root / "Synthetic_GRU" / "best_model.pt"
    checkpoint.write_bytes(_checkpoint.read_bytes())
    campaign_dir = tmp_path / "campaign"
    campaign_dir.mkdir()
    config_path = campaign_dir / "campaign.yaml"
    output_dir = tmp_path / "out"
    methods = [
        "input_gradients",
        "integrated_gradients",
        "occlusion",
        "feature_ablation",
        "permutation",
        "shap_gradient",
        "shap_permutation",
    ]
    config = {
        "schema_version": "coenergy_explainability_campaign_config_v1",
        "campaign_id": "synthetic_campaign",
        "split_manifest": str(manifest_path),
        "expected": {"split_manifest_hash": manifest["hash"]},
        "checkpoints_root": str(checkpoints_root),
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "sample_size": 2,
        "seed": 42,
        "window_size": 60,
        "device": "cpu",
        "timeout_seconds_per_method": 120,
        "targets": ["HLC_mit", "HLC"],
        "methods": {
            "input_gradients": {},
            "integrated_gradients": {"n_steps": 2},
            "occlusion": {"window_size": 60, "stride": 60},
            "feature_ablation": {},
            "permutation": {"n_samples": 1, "seed": 0, "batch_size": 2},
            "shap_gradient": {"nsamples": 4, "seed": 0},
            "shap_permutation": {"max_samples": 1, "max_evals": 961, "seed": 0},
        },
        "models": [
            {
                "label": "Synthetic_GRU",
                "model_key": "gru",
                "checkpoint_rel": "Synthetic_GRU/best_model.pt",
                "methods": methods,
            }
        ],
        "stability_checks": [
            {
                "label": "Synthetic_GRU",
                "model_key": "gru",
                "checkpoint_rel": "Synthetic_GRU/best_model.pt",
                "method": "input_gradients",
            }
        ],
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "run_explainability_campaign_test_module",
        root_dir / "scripts" / "run_explainability_campaign.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert module.main(["--config", str(config_path), "--execute"]) == 0
    report_path = output_dir / "reports" / "campaign_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["n_attempts"] == len(methods)
    assert report["n_succeeded"] == len(methods)
    assert report["n_failed"] == 0
    assert report["constraints"]["test_batches_accessed"] is False
    assert report["constraints"]["historical_29_34_used_for_selection"] is False
    assert report["constraints"]["causal_claim"] is False
    assert report["stability"][0]["compared"] is True
    assert report["stability"][0]["exact_equal"] is True
    assert report["models"][0]["checkpoint_sha256"]
    for relative, info in report["report_hashes"].items():
        assert (output_dir / relative).is_file()
        assert len(info["sha256"]) == 64
    assert (output_dir / "reports" / "captum_report.json").is_file()
    assert (output_dir / "reports" / "shap_report.json").is_file()
    assert (output_dir / "reports" / "attribution_summary.csv").is_file()
    assert list((output_dir / "plots").glob("*.png"))
