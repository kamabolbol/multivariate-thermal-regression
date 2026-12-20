"""Tests P13 — comparaison multi-cibles, gel, anti-altération et refus test."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from coenergy.data.schema import TARGET_LABELS
from coenergy.evaluation.final_comparison import (
    FinalProtocolError,
    check_protocol_lock,
    compare_candidates,
    default_selection_rule,
    freeze_protocol,
    rank_candidates,
    validate_release_authorization,
    validate_selection_rule,
    write_protocol_lock,
)

ROOT = Path(__file__).resolve().parents[1]


def _metrics(mae: float, rmse: float, r2: float = 0.5, nmbe: float = 0.0) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for target in TARGET_LABELS:
        metrics[f"mae_{target}"] = mae
        metrics[f"rmse_{target}"] = rmse
        metrics[f"r2_{target}"] = r2
        metrics[f"nmbe_{target}"] = nmbe
        metrics[f"bias_{target}"] = 0.0
    metrics["hlc_consistency_ok"] = 1.0
    return metrics


def _candidate(cid: str, mae: float, *, batches=(1, 2), split="internal_validation_1_28", **extra):
    base = {
        "id": cid,
        "run_id": f"run_{cid}",
        "model": "M3",
        "split": split,
        "batches": list(batches),
        "metrics": _metrics(mae, mae * 1.2),
    }
    base.update(extra)
    return base


def _freeze_tmp(tmp_path: Path, *, selected=None, run_ids=()) -> tuple[Path, dict]:
    root = tmp_path / "project"
    (root / "docs" / "protocols").mkdir(parents=True)
    (root / "configs" / "splits").mkdir(parents=True)
    (root / "docs" / "protocols" / "coenergy_final_protocol.md").write_text("proto\n", encoding="utf-8")
    manifest = {
        "hash": "a" * 64,
        "split_version": "internal_v001",
        "strategy": "row_random",
        "source_batches": list(range(1, 29)),
        "test_batches_accessed": False,
        "normalization_hash": "b" * 64,
        "dataset_fingerprint": "c" * 64,
    }
    (root / "configs" / "splits" / "internal_v001.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    lock = freeze_protocol(
        protocol_dir=root,
        selection_rule=default_selection_rule(),
        locked_files=(
            "docs/protocols/coenergy_final_protocol.md",
            "configs/splits/internal_v001.json",
        ),
        selected_candidate=selected,
        candidate_run_ids=run_ids,
    )
    lock_path = root / "configs" / "final_protocol.lock.json"
    write_protocol_lock(lock, lock_path)
    return root, lock_path


def test_repository_lock_valid_and_no_test_access_authorized():
    report = check_protocol_lock(ROOT / "configs" / "final_protocol.lock.json")
    assert report["ok"] is True
    assert report["test_access_authorized"] is False
    assert report["mlflow_accessed"] is False
    assert report["split_manifest_hash"] == "c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5"
    assert report["normalization_hash"] and len(report["normalization_hash"]) == 64
    assert "docs/protocols/coenergy_final_protocol.md" in report["verified_files"]
    lock = json.loads((ROOT / "configs" / "final_protocol.lock.json").read_text())
    assert lock["selected_candidate"] is None
    assert lock["release_run_ids"] == []
    assert lock["test_batch_ids"] == [35, 36, 37, 38, 39, 40]


def test_lock_detects_payload_and_file_tampering(tmp_path):
    root, lock_path = _freeze_tmp(tmp_path)
    payload = json.loads(lock_path.read_text())
    tampered = copy.deepcopy(payload)
    tampered["test_access_authorized"] = True
    lock_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(FinalProtocolError, match="test_access_authorized"):
        check_protocol_lock(lock_path, protocol_dir=root)

    tampered = copy.deepcopy(payload)
    tampered["selected_candidate"] = "M3"
    lock_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(FinalProtocolError, match="Checksum"):
        check_protocol_lock(lock_path, protocol_dir=root)

    lock_path.write_text(json.dumps(payload), encoding="utf-8")
    assert check_protocol_lock(lock_path, protocol_dir=root)["ok"] is True
    (root / "docs" / "protocols" / "coenergy_final_protocol.md").write_text("altéré\n")
    with pytest.raises(FinalProtocolError, match="Hash altéré"):
        check_protocol_lock(lock_path, protocol_dir=root)


def test_selection_rule_rejects_global_r2_and_selects_per_target():
    rule = default_selection_rule()
    bad = copy.deepcopy(rule)
    bad["global_r2"] = True
    with pytest.raises(FinalProtocolError, match="score global"):
        validate_selection_rule(bad)
    bad2 = copy.deepcopy(rule)
    bad2["targets"]["HLC"]["primary"] = "r2"
    with pytest.raises(FinalProtocolError, match="R²"):
        validate_selection_rule(bad2)
    bad3 = copy.deepcopy(rule)
    bad3["forbid_single_global_score"] = False
    with pytest.raises(FinalProtocolError, match="forbid_single_global_score"):
        validate_selection_rule(bad3)

    candidates = [
        _candidate("good_mae", 1.0),
        _candidate("worse_mae", 2.0),
        _candidate("historical", 0.5, batches=(29, 30), split="historical_validation_29_34"),
    ]
    comparison = compare_candidates(candidates)
    assert "historical_29_34_used_for_selection" in comparison
    assert comparison["candidates"]["historical"]["eligible_for_selection"] is False
    assert "uses_historical_29_34_descriptive_only" in comparison["candidates"]["historical"]["ineligibility_reasons"]
    ranking = rank_candidates(candidates, rule)
    assert "historical" in ranking["excluded_candidates"]
    assert ranking["per_target_ranking"]["HLC"][:2] == ["good_mae", "worse_mae"]
    assert ranking["single_global_score_used"] is False
    assert ranking["historical_29_34_used_for_selection"] is False


def test_selection_refuses_test_candidates_and_test_used():
    rule = default_selection_rule()
    with pytest.raises(FinalProtocolError, match="35–40"):
        rank_candidates([_candidate("leak", 0.1, batches=(35,))], rule)
    with pytest.raises(FinalProtocolError, match="test_used"):
        rank_candidates([_candidate("leak2", 0.1, test_used=True)], rule)
    with pytest.raises(FinalProtocolError, match="test_used"):
        compare_candidates([_candidate("leak3", 0.1, tags={"test_used": "true"})])
    with pytest.raises(FinalProtocolError, match="test"):
        compare_candidates([_candidate("leak4", 0.1, split="test_35_40")])
    with pytest.raises(FinalProtocolError, match="R² global"):
        compare_candidates([_candidate("leak5", 0.1, has_global_only_r2=True)])


def test_release_m2plus_requires_valid_lock_and_allowed_run_id(tmp_path, monkeypatch):
    root, lock_path = _freeze_tmp(tmp_path, selected="M3", run_ids=("M3",))
    with pytest.raises(FinalProtocolError, match="release_run_ids"):
        validate_release_authorization("M3", "run_M3", lock_path, protocol_dir=root)
    missing = tmp_path / "absent.json"
    with pytest.raises(FinalProtocolError, match="introuvable"):
        validate_release_authorization("M2", "any", missing, protocol_dir=root)

    # verify_release refuse M2+ sans verrou, avant tout téléchargement d'artefact.
    loaded = importlib.util.spec_from_file_location("verify_release_under_test", ROOT / "scripts" / "verify_release.py")
    module = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(module)  # type: ignore[union-attr]
    run = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(
            tags={"test_used": "false", "artifact_status": "complete", "release_approved": "true"},
        ),
    )

    class _Client:
        def __init__(self, tracking_uri):
            self.tracking_uri = tracking_uri

        def get_run(self, run_id):
            return run

        def download_artifacts(self, *args, **kwargs):
            raise AssertionError("Aucun téléchargement ne doit précéder le contrôle du verrou.")

    monkeypatch.setattr(module, "MlflowClient", _Client)
    with pytest.raises(SystemExit) as excinfo:
        module.main(
            [
                "--run-id", "any_run",
                "--model", "M2",
                "--output-dir", str(tmp_path / "release"),
                "--tracking-uri", "file:///unused",
                "--protocol-lock", str(missing),
            ]
        )
    assert excinfo.value.code == 1
    assert not (tmp_path / "release").exists()


def test_freeze_and_comparison_scripts_dry_run_then_execute(tmp_path, capsys):
    root, lock_path = _freeze_tmp(tmp_path)
    spec = importlib.util.spec_from_file_location("check_final_protocol_under_test", ROOT / "scripts" / "check_final_protocol.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)  # type: ignore[union-attr]
    assert checker.main(["--lock", str(lock_path), "--protocol-dir", str(root)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True and report["mlflow_accessed"] is False

    candidates_path = tmp_path / "candidates.json"
    candidates_path.write_text(
        json.dumps([
            _candidate("M3_gru", 1.1),
            _candidate("M4_cnn_gru", 0.9),
            _candidate("M2_historical", 0.5, batches=(29, 30), split="historical_validation_29_34"),
        ]),
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("build_final_comparison_under_test", ROOT / "scripts" / "build_final_comparison.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)  # type: ignore[union-attr]
    output = tmp_path / "comparison"
    assert builder.main(["--candidates", str(candidates_path), "--output-dir", str(output), "--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["dry_run"] is True and not output.exists()
    assert dry["ranking"]["per_target_ranking"]["HLC"][0] == "M4_cnn_gru"
    assert builder.main(["--candidates", str(candidates_path), "--output-dir", str(output), "--execute"]) == 0
    assert (output / "final_comparison.json").is_file()
    markdown = (output / "final_comparison.md").read_text(encoding="utf-8")
    assert "aucun R² global unique" in markdown.lower() or "Aucun score global unique" in markdown
    assert "M2_historical" in markdown
