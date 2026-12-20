"""Tests du gel, de la vérification et du smoke test de release M4."""

from __future__ import annotations

from pathlib import Path

import pytest

from coenergy.evaluation.final_test_guard import (
    P14_ACCESS_IMPLEMENTED,
    FinalTestAccessError,
    require_test_access,
)
from coenergy.evaluation.release_m4 import (
    M4_CHECKPOINT_SHA256,
    M4_LOCK_SHA256,
    M4_PREDICTIONS_SHA256,
    M4_RELEASE_ID,
    ReleaseM4Error,
    candidate_definition_conflicts,
    load_m4_inference_bundle,
    predefined_evaluation_plan,
    predict_series_physical,
    recompute_metrics_from_predictions,
    run_dir,
    run_m4_smoke_test,
    sha256_file,
    verify_m4_artifacts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_verify_m4_artifacts_recomputes_internal_metrics() -> None:
    report = verify_m4_artifacts(PROJECT_ROOT, recompute_metrics=True)
    assert report["overall_status"] == "PASS"
    assert report["failures"] == []
    assert report["hashes"]["checkpoint_sha256"] == M4_CHECKPOINT_SHA256
    assert report["hashes"]["predictions_sha256"] == M4_PREDICTIONS_SHA256
    assert report["hashes"]["lock_sha256"] == M4_LOCK_SHA256
    assert report["recomputation"]["max_abs_metric_delta"] < 1e-6
    physical = report["recomputation"]["physical_checks"]
    assert physical["rows"] == 140_000
    assert physical["batches"] == list(range(1, 29))
    assert physical["duplicates"] == 0
    assert physical["non_finite"] == 0
    assert physical["positivity_ok"] is True
    assert physical["hlc_identity_ok"] is True


def test_candidate_definition_conflicts_are_explicit_and_blocking() -> None:
    conflicts = candidate_definition_conflicts()
    codes = {conflict["code"] for conflict in conflicts}
    assert codes == {"CANDIDATE_INPUT_MISMATCH", "CANDIDATE_OUTPUT_ORDER_MISMATCH"}
    assert all(conflict["blocking"] is True for conflict in conflicts)


def test_smoke_test_is_deterministic_and_never_accesses_test_batches() -> None:
    report = run_m4_smoke_test(PROJECT_ROOT, sample_size=3, seed=42)
    assert report["status"] == "PASS"
    assert report["failures"] == []
    assert report["checks"]["deterministic_inference"] is True
    assert report["checks"]["p14_guard_blocks_test"] is True
    assert report["checks"]["require_test_access_refuses_batch_35"] is True
    assert report["checks"]["hlc_identity"] is True
    assert report["p14"]["test_access_authorized"] is False


def test_inference_bundle_rejects_malformed_series() -> None:
    bundle = load_m4_inference_bundle(PROJECT_ROOT, device="cpu")
    with pytest.raises(ReleaseM4Error):
        predict_series_physical(bundle, [[0.0] * 240])
    with pytest.raises(ReleaseM4Error):
        predict_series_physical(bundle, [[[float("nan")] * 240]] * 2)


def test_guard_refuses_every_test_access_even_with_authorization_payload(
    tmp_path: Path,
) -> None:
    assert P14_ACCESS_IMPLEMENTED is False
    lock_path = PROJECT_ROOT / "configs" / "final_protocol.lock.json"
    with pytest.raises(FinalTestAccessError):
        require_test_access(lock_path=lock_path, target_batch_ids=[35])
    with pytest.raises(FinalTestAccessError):
        require_test_access(
            lock_path=lock_path,
            authorization={"human_approval": True},
            target_batch_ids=[40],
        )


def test_predefined_plan_is_frozen_and_separates_final_test() -> None:
    plan = predefined_evaluation_plan()
    assert plan["release_id"] == M4_RELEASE_ID
    assert plan["test_batches"] == [35, 36, 37, 38, 39, 40]
    assert plan["mission2"]["causal_claim"] is False
    assert "merging_internal_and_final_rows_for_single_metric" in plan["forbidden"]
    assert plan["outputs_expected"]["report"] == "docs/reports/release/final_test_report_m4.md"


def test_recompute_metrics_rejects_non_internal_batches(tmp_path: Path) -> None:
    source = run_dir(PROJECT_ROOT) / "validation_predictions.csv"
    header = source.read_text(encoding="utf-8").splitlines()[0]
    bad = tmp_path / "bad_predictions.csv"
    bad.write_text(header + "\n" + ",".join(["35", "0"] + ["1"] * 12) + "\n", encoding="utf-8")
    with pytest.raises(ReleaseM4Error):
        recompute_metrics_from_predictions(bad)


def test_manifest_hash_helper_is_stable() -> None:
    checkpoint = run_dir(PROJECT_ROOT) / "best_model.pt"
    assert sha256_file(checkpoint) == M4_CHECKPOINT_SHA256
