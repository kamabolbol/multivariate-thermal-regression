"""Tests P2 — infrastructure d'explicabilité indépendante des extras lourds."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from coenergy.data.schema import TARGET_LABELS
from coenergy.explainability import (
    ExplanationContractError,
    ExplanationRequest,
    ExplanationStore,
    ExplanationStoreError,
    OptionalDependencyError,
    SamplingError,
    aggregate_channel,
    aggregate_windows,
    build_context,
    canonicalize_attribution,
    compute_input_gradients,
    deterministic_sample,
    file_sha256,
    load_model_from_checkpoint,
    model_input_layout,
    prepare_model_input,
)
from coenergy.explainability.captum_adapter import explain_captum
from coenergy.explainability.shap_adapter import explain_shap
from coenergy.models.cnn1d import ThermalCNN1D
from coenergy.training.checkpoint import save_checkpoint


class _SyntheticNTC(nn.Module):
    """Modèle synthétique de layout NTC ``(B,240,2) -> contrat``."""

    def forward(self, series: torch.Tensor) -> dict[str, torch.Tensor]:
        if series.ndim != 3 or series.shape[1:] != (240, 2):
            raise ValueError(f"Attendu (B,240,2), reçu {tuple(series.shape)}.")
        mean = series.mean(dim=1)
        spread = series.std(dim=1)
        hb = F.softplus(mean + 0.5 * spread) + 0.1
        cdt = F.softplus(spread[:, :1] + mean[:, :1] * 0.0) + 0.2
        cdt = torch.cat([cdt, cdt * 1.1, cdt * 1.2], dim=1)
        return {"Hb": hb, "CDT": cdt, "HLC": hb.sum(dim=1, keepdim=True)}


class _SyntheticNCT(nn.Module):
    def forward(self, series: torch.Tensor) -> dict[str, torch.Tensor]:
        if series.ndim != 3 or series.shape[1:] != (2, 240):
            raise ValueError(f"Attendu (B,2,240), reçu {tuple(series.shape)}.")
        mean = series.mean(dim=2)
        spread = series.std(dim=2)
        hb = F.softplus(mean + 0.5 * spread) + 0.1
        cdt = F.softplus(spread[:, :1] + mean[:, :1] * 0.0) + 0.2
        cdt = torch.cat([cdt, cdt * 1.1, cdt * 1.2], dim=1)
        return {"Hb": hb, "CDT": cdt, "HLC": hb.sum(dim=1, keepdim=True)}


def test_core_import_does_not_pull_optional_explainability_extras():
    code = (
        "import sys, coenergy.explainability;"
        "forbidden = {'captum', 'shap', 'optuna'} & set(sys.modules);"
        "assert not forbidden, forbidden"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_layout_conversions_and_rejections():
    series = torch.arange(2 * 2 * 240, dtype=torch.float32).reshape(2, 2, 240)
    ntc = prepare_model_input(series, "NTC")
    assert ntc.shape == (2, 240, 2)
    assert torch.equal(ntc, series.transpose(1, 2))
    nct = prepare_model_input(series, "NCT")
    assert torch.equal(nct, series)
    assert model_input_layout("gru") == "NTC"
    assert model_input_layout("cnn1d") == "NCT"
    with pytest.raises(ExplanationContractError):
        prepare_model_input(series, "BTC")
    with pytest.raises(ExplanationContractError):
        prepare_model_input(torch.zeros(2, 240, 2), "NCT")
    with pytest.raises(ExplanationContractError):
        canonicalize_attribution(torch.zeros(2, 240, 2), "unknown")
    canonical = canonicalize_attribution(ntc, "NTC")
    assert torch.equal(canonical, series)


def test_request_metadata_and_key_refusals():
    keys = [{"batch_id": 1, "row": 0}, {"batch_id": 28, "row": 100}]
    request = ExplanationRequest(
        run_id="run-1",
        model_key="cnn1d",
        method="input_gradients",
        sample_keys=keys,
        sample_size=2,
        split_manifest_hash="a" * 64,
        dataset_fingerprint="b" * 64,
        normalization_hash="c" * 64,
        checkpoint_sha256="d" * 64,
        split_version="internal_v001",
        versions={"torch": "2.6.0"},
    )
    payload = request.validate()
    assert payload["sample_size"] == 2
    assert payload["causal_claim"] is False
    assert payload["targets"] == list(TARGET_LABELS)
    assert set(payload["target_derivation_notes"]) == set(TARGET_LABELS)
    assert "somme" in payload["target_derivation_notes"]["HLC"]
    for bad_key in ({"batch_id": 35, "row": 0}, {"batch_id": 29, "row": 0}):
        with pytest.raises(ExplanationContractError):
            ExplanationRequest(
                run_id="r", model_key="m", method="input_gradients",
                sample_keys=[bad_key], sample_size=1,
            ).validate()
    with pytest.raises(ExplanationContractError):
        ExplanationRequest(
            run_id="r", model_key="m", method="input_gradients",
            sample_keys=[keys[0], keys[0]], sample_size=2,
        ).validate()
    with pytest.raises(ExplanationContractError):
        ExplanationRequest(
            run_id="r", model_key="m", method="input_gradients",
            split_manifest_hash="xyz",
        ).validate()
    with pytest.raises(ExplanationContractError):
        ExplanationRequest(
            run_id="r", model_key="m", method="shap_kernel",
            params={"background_size": 51},
        ).validate()


def test_deterministic_sampling_and_refusals():
    keys = [(1, row) for row in range(20)] + [(2, row) for row in range(20)]
    first = deterministic_sample(keys, sample_size=5, seed=42)
    second = deterministic_sample(keys, sample_size=5, seed=42)
    assert first == second
    assert len({(item["batch_id"], item["row"]) for item in first}) == 5
    with pytest.raises(SamplingError):
        deterministic_sample([(35, 0)], sample_size=1)
    with pytest.raises(SamplingError):
        deterministic_sample([(29, 0)], sample_size=1)
    with pytest.raises(SamplingError):
        deterministic_sample(keys, sample_size=100)


def test_storage_resume_completeness_and_aggregations(tmp_path):
    store = ExplanationStore(tmp_path, run_id="run-x")
    store.initialize({"model_key": "cnn1d"})
    attr = np.arange(480, dtype=np.float32).reshape(2, 240)
    store.append_sample(
        sample_index=0,
        key={"batch_id": 1, "row": 0},
        target="HLC_mit",
        method="input_gradients",
        attribution=attr,
    )
    store.append_sample(
        sample_index=0,
        key={"batch_id": 1, "row": 0},
        target="tau_b",
        method="input_gradients",
        attribution=attr * 0.5,
    )
    completed = store.completed_keys()
    assert (0, "HLC_mit", "input_gradients") in completed
    assert (0, "tau_b", "input_gradients") in completed
    store.assert_complete([(0, "HLC_mit", "input_gradients")])
    with pytest.raises(ExplanationStoreError):
        store.assert_complete([(0, "HLC_ext", "input_gradients")])
    records = store.load_records()
    assert len(records) == 2
    loaded = store.load_attribution(records[0])
    assert loaded.shape == (2, 240)
    assert np.allclose(loaded, attr)
    # Reprise : réinitialiser le store et relire les clés déjà complètes.
    reopened = ExplanationStore(tmp_path, run_id="run-x")
    assert reopened.completed_keys() == completed
    summary = reopened.summary()
    assert summary["n_records"] == 2 and summary["manifest_present"] is True
    with pytest.raises(ExplanationStoreError):
        reopened.append_sample(
            sample_index=1,
            key={"batch_id": 35, "row": 0},
            target="HLC",
            method="input_gradients",
            attribution=attr,
        )
    with pytest.raises(ExplanationStoreError):
        reopened.append_sample(
            sample_index=1,
            key={"batch_id": 1, "row": 0},
            target="HLC",
            method="input_gradients",
            attribution=np.full((2, 240), np.nan, dtype=np.float32),
        )
    channel = aggregate_channel(attr)
    assert channel["T_int_sum"] == pytest.approx(float(attr[0].sum()))
    assert channel["U_abs_sum"] == pytest.approx(float(np.abs(attr[1]).sum()))
    windows = aggregate_windows(attr, window_size=100)
    assert [window["stop"] - window["start"] for window in windows] == [100, 100, 40]
    assert windows[0]["start"] == 0 and windows[-1]["stop"] == 240


def test_gradients_finite_for_all_six_targets_both_layouts():
    rng = torch.Generator().manual_seed(0)
    series = torch.randn(1, 2, 240, generator=rng)
    for model, layout in ((_SyntheticNCT(), "NCT"), (_SyntheticNTC(), "NTC")):
        for target in TARGET_LABELS:
            attribution = compute_input_gradients(model, series, target, layout=layout)
            assert attribution.shape == (1, 2, 240), (layout, target, attribution.shape)
            assert torch.isfinite(attribution).all()
            assert float(attribution.abs().sum()) > 0.0


def test_checkpoint_roundtrip_and_context_for_cnn1d(tmp_path):
    normalization = {
        "inputs": {
            "T_int": {"mean": 20.0, "std": 2.0},
            "U": {"mean": 1.0, "std": 0.5},
        },
        "targets": {
            "HLC": {"mean": 50.0, "std": 10.0},
            "HLC_mit": {"mean": 30.0, "std": 5.0},
            "HLC_ext": {"mean": 20.0, "std": 5.0},
            "tau_b": {"mean": 2.0, "std": 0.5},
            "tau_n": {"mean": 3.0, "std": 0.5},
            "tau_inf": {"mean": 4.0, "std": 0.5},
        },
        "metadata": {"hash": "f" * 64},
    }
    model = ThermalCNN1D(
        conv_channels=(4, 8), kernels=(3, 3), paddings=(1, 1), pool_sizes=(2, None),
        hb_means=(30.0, 20.0), cdt_means=(2.0, 3.0, 4.0),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checkpoint = tmp_path / "best_model.pt"
    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=1,
        config={"model": {"key": "cnn1d"}},
        normalization=normalization,
        feature_normalization=normalization["targets"],
        seed=42,
        git_commit="0" * 40,
        best_val_loss=1.0,
    )
    loaded, architecture, layout = load_model_from_checkpoint(
        checkpoint, model_key="cnn1d", device="cpu"
    )
    assert layout == "NCT"
    assert architecture["conv_channels"] == [4, 8]
    model.eval()
    loaded.eval()
    probe = torch.randn(3, 2, 240)
    with torch.no_grad():
        assert torch.allclose(model(probe)["Hb"], loaded(probe)["Hb"], atol=1e-6)
    key = file_sha256(checkpoint)
    request = ExplanationRequest(
        run_id="run-ckpt",
        model_key="cnn1d",
        method="input_gradients",
        sample_keys=[{"batch_id": 1, "row": 0}],
        sample_size=1,
        checkpoint_sha256=key,
    )
    context = build_context(request, checkpoint_path=checkpoint, normalization=normalization)
    assert context.layout == "NCT"
    assert context.checkpoint_sha256 == key
    metadata = context.metadata()
    assert metadata["causal_claim"] is False
    assert metadata["request"]["checkpoint_sha256"] == key
    assert metadata["targets_metadata"]["HLC"]["unit"] == "W/K"
    attribution = compute_input_gradients(
        context.model, torch.randn(1, 2, 240), "tau_inf", layout=context.layout
    )
    assert attribution.shape == (1, 2, 240)


def test_optional_extras_raise_lazy_errors(monkeypatch):
    model = _SyntheticNCT()
    series = torch.randn(1, 2, 240)
    for module_name in ("captum", "captum.attr"):
        monkeypatch.setitem(sys.modules, module_name, None)
    with pytest.raises(OptionalDependencyError, match="captum"):
        explain_captum(
            model, series, target="HLC_mit", method="integrated_gradients", layout="NCT"
        )
    for module_name in ("shap",):
        monkeypatch.setitem(sys.modules, module_name, None)
    with pytest.raises(OptionalDependencyError, match="shap"):
        explain_shap(
            model, series, target="HLC_mit", method="shap_gradient", layout="NCT"
        )


def test_dry_run_script_does_not_load_checkpoint_or_data(tmp_path):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "run_explainability_under_test", root / "scripts" / "run_explainability.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    # Manifeste minimal synthétique row_random sur 2 batches (longueurs connues).
    from coenergy.data.internal_splits import build_internal_split

    manifest = build_internal_split(
        [1, 2], strategy="row_random", seed=42, val_fraction=0.1,
        batch_lengths={1: 20, 2: 20}, created_at="2026-01-01T00:00:00+00:00",
    )
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config = {
        "run_id": "run-dry",
        "model_key": "cnn1d",
        "method": "input_gradients",
        "split_manifest": str(manifest_path),
        "data_dir": str(tmp_path / "missing_data"),
        "checkpoint": str(tmp_path / "missing_checkpoint.pt"),
        "sample_size": 2,
        "seed": 42,
        "output_dir": str(tmp_path / "out"),
        "dry_run": True,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    code = module.main(["--config", str(config_path), "--dry-run"])
    assert code == 0
    assert not (tmp_path / "out").exists()
    plan = module.prepare_plan(config)
    assert plan["plan"]["sample_size"] == 2
    assert plan["request"]["sample_keys"]
    assert all(key["batch_id"] in {1, 2} for key in plan["request"]["sample_keys"])
    # Refus explicite de clés de test 35–40 en configuration.
    bad = dict(config, sample_keys=[{"batch_id": 35, "row": 0}], sample_size=1)
    with pytest.raises(ExplanationContractError):
        module.prepare_plan(bad)
