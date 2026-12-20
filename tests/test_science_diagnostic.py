"""Tests P6 — hypothèses falsifiables, séparation fait/hypothèse, refus causal."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from coenergy.evaluation.science import (
    ScienceDiagnosticError,
    build_science_diagnostic,
    load_hypotheses,
    render_markdown,
    validate_hypotheses,
)


def test_protocol_config_validates_all_hypotheses_and_no_model_change():
    root = Path(__file__).resolve().parents[1]
    config = load_hypotheses(root / "configs/protocols/hypotheses_v001.yaml")
    report = build_science_diagnostic(config)
    assert report["model_change_in_this_phase"] is False
    assert report["test_batches_accessed"] is False
    ids = [item["id"] for item in report["hypotheses"]]
    assert "H1_capacity_optimization" in ids
    assert any(item["experiment"] == "none_no_model_change" for item in report["hypotheses"])
    assert all(item["causal_claim"] is False for item in report["hypotheses"])
    assert "Hypothèses falsifiables" in render_markdown(report)
    assert "distinction" in report and "measured_facts" in report["distinction"]


def test_unsupported_experiment_and_causal_language_rejected(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = load_hypotheses(root / "configs/protocols/hypotheses_v001.yaml")
    bad = copy.deepcopy(config["hypotheses"][0])
    bad["experiment"] = "change_architecture_without_protocol"
    with pytest.raises(ScienceDiagnosticError, match="non autorisée"):
        validate_hypotheses([bad])
    causal = copy.deepcopy(config["hypotheses"][0])
    causal["allowed_conclusion"] = "Cela démontre la causalité de la perte."
    with pytest.raises(ScienceDiagnosticError, match="causale"):
        validate_hypotheses([causal])
    missing = copy.deepcopy(config["hypotheses"][0])
    missing.pop("limits")
    with pytest.raises(ScienceDiagnosticError, match="manquants"):
        validate_hypotheses([missing])


def test_script_dry_run_writes_nothing_and_execute_writes_report(tmp_path, capsys):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("build_science_diagnostic_under_test", root / "scripts/build_science_diagnostic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    output = tmp_path / "diag.md"
    assert module.main(["--config", str(root / "configs/protocols/hypotheses_v001.yaml"), "--output", str(output), "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_change_in_this_phase"] is False
    assert not output.exists()
    assert module.main(["--config", str(root / "configs/protocols/hypotheses_v001.yaml"), "--output", str(output), "--execute"]) == 0
    assert output.is_file() and "P6" in output.read_text(encoding="utf-8")
    assert output.with_suffix(".json").is_file()
