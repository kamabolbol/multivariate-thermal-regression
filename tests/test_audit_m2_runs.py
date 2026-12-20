"""Tests P0 — audit en lecture seule des runs M2 30E / 100E (données synthétiques)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from m2_helpers import make_batch, write_batches

from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_normalization import fit_series_normalization
from coenergy.evaluation.metrics import evaluate_all

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_audit_module():
    path = PROJECT_ROOT / "scripts" / "audit_m2_runs.py"
    spec = importlib.util.spec_from_file_location("audit_m2_runs_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _predictions(n: int = 12):
    rng = np.random.default_rng(7)
    hb = rng.uniform(1.0, 5.0, (n, 2))
    cdt = rng.uniform(0.5, 8.0, (n, 3))
    truths = {
        "HLC": hb.sum(axis=1),
        "HLC_mit": hb[:, 0],
        "HLC_ext": hb[:, 1],
        "tau_b": cdt[:, 0],
        "tau_n": cdt[:, 1],
        "tau_inf": cdt[:, 2],
    }
    preds = {
        "HLC_mit": hb[:, 0] + 0.1,
        "HLC_ext": hb[:, 1] - 0.05,
        "tau_b": cdt[:, 0] + 0.1,
        "tau_n": cdt[:, 1] - 0.1,
        "tau_inf": cdt[:, 2] + 0.05,
    }
    preds["HLC"] = preds["HLC_mit"] + preds["HLC_ext"]
    return truths, preds


def _write_local_run(run_dir: Path, *, test_used: bool = False) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    truths, preds = _predictions()
    metrics = evaluate_all(truths, preds)
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    data_root = run_dir / "synthetic_data"
    write_batches(data_root, {1: make_batch(4, seed=1), 2: make_batch(4, seed=2)})
    normalization = fit_series_normalization(data_root, [1, 2])
    (run_dir / "normalization.json").write_text(json.dumps(normalization), encoding="utf-8")

    (run_dir / "lineage.json").write_text(
        json.dumps({"commit": "a" * 40, "parent_commit": "b" * 40, "branch": "test"}),
        encoding="utf-8",
    )
    from coenergy.evaluation.residuals import write_predictions_csv, write_residuals_csv

    write_predictions_csv(preds, truths, run_dir / "validation_predictions.csv")
    write_residuals_csv(preds, truths, run_dir / "validation_residuals.csv")

    n = len(truths["HLC"])
    summary = {
        "test_used": test_used,
        "evaluation_ok": True,
        "nan_metrics": [],
        "hlc_consistency": {"ok": True, "max_abs_error": 0.0, "tolerance": 1e-3},
        "n_rows": n,
        "n_metrics": 66,
    }
    (run_dir / "evaluation_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    for name in ("config.yaml", "environment.json"):
        (run_dir / name).write_text("{}\n", encoding="utf-8")
    (run_dir / "best_model.pt").write_bytes(b"not-a-sentinel-batch")
    (run_dir / "training_history.csv").write_text("epoch,train_loss\n1,0.1\n", encoding="utf-8")


class _FakeRun:
    def __init__(self, *, status: str = "FINISHED", tags: dict | None = None, metrics=None):
        self.info = SimpleNamespace(status=status)
        self.data = SimpleNamespace(
            tags=tags if tags is not None else {
                "model_id": "M2",
                "test_used": "false",
                "artifact_status": "complete",
                "mlflow.runName": "M2_test",
            },
            params={"model_id": "M2"},
            metrics=metrics if metrics is not None else {},
        )


class _ReadOnlyClient:
    """Client MLflow simulé : seules les lectures sont définies."""

    def __init__(self, run, metrics=None):
        self.run = run
        self.calls: list[tuple[str, str]] = []
        self._metrics = metrics

    def get_run(self, run_id: str):
        self.calls.append(("get_run", run_id))
        return self.run

    def list_artifacts(self, run_id: str, path: str | None = None):
        self.calls.append(("list_artifacts", run_id))
        return [SimpleNamespace(path="reports/metrics.json")]

    def __getattr__(self, name: str):
        raise AssertionError(f"Méthode MLflow d'écriture interdite appelée : {name}")


def test_audit_local_run_passes_and_recomputes_fine_diagnostics(tmp_path):
    audit = _load_audit_module()
    run_dir = tmp_path / "run"
    _write_local_run(run_dir)
    # Sentinelle 35 jamais lue : le script n'ouvre aucun batch du dataset.
    record = audit.audit_run("run-30e", run_dir=run_dir)
    assert record["ok"], record["failed"]
    assert record["test_used"] == "false"
    assert record["evaluation_summary"]["test_used"] is False
    report = audit.audit_runs(
        None,
        ["run-30e", "run-100e"],
        run_dirs={"run-30e": run_dir, "run-100e": run_dir},
        write_report=False,
    )
    assert report["read_only"] is True
    assert report["mlflow_writes"] is False
    assert report["test_batches_accessed"] is False
    diagnostics = report["m2_100e_diagnostics"]
    assert set(TARGET_LABELS) <= set(diagnostics)
    assert diagnostics["HLC"]["hlc_mit_accounting"]["identity_max_abs"] == pytest.approx(0.0, abs=1e-3)
    assert len(diagnostics["HLC"]["deciles"]) == 10
    assert diagnostics["HLC_mit"]["tails"]["0.01"]["squared_error_share"] > 0
    assert report["comparison"]["n_common"] > 0


def test_audit_detects_missing_artifact_and_test_used(tmp_path):
    audit = _load_audit_module()
    run_dir = tmp_path / "run"
    _write_local_run(run_dir, test_used=True)
    missing = audit.audit_run("bad-test", run_dir=run_dir)
    assert not missing["ok"]
    failed_names = {item["check"] for item in missing["failed"]}
    assert "summary_test_used_false" in failed_names

    (run_dir / "metrics.json").unlink()
    record = audit.audit_run("missing", run_dir=run_dir)
    assert not record["ok"]
    assert "local_artifacts_present" in {
        item["check"] for item in record["failed"]
    }


def test_audit_mlflow_client_is_read_only_and_checks_tags_metrics(tmp_path):
    audit = _load_audit_module()
    truths, preds = _predictions()
    metrics = evaluate_all(truths, preds)
    client = _ReadOnlyClient(_FakeRun(metrics=metrics))
    run_dir = tmp_path / "run"
    _write_local_run(run_dir)
    record = audit.audit_run("run-id", client=client, run_dir=run_dir)
    assert record["ok"], record["failed"]
    assert client.calls == [("get_run", "run-id"), ("list_artifacts", "run-id")]
    assert "mlflow_status_finished" in {item["check"] for item in record["checks"]}

    bad = _ReadOnlyClient(
        _FakeRun(
            status="FAILED",
            tags={
                "model_id": "M2",
                "test_used": "true",
                "artifact_status": "incomplete",
                "release_approved": "true",
            },
        )
    )
    failed = audit.audit_run("bad", client=bad)
    failed_names = {item["check"] for item in failed["failed"]}
    assert "mlflow_status_finished" in failed_names
    assert "mlflow_test_used_false" in failed_names
    assert "mlflow_artifact_status_complete" in failed_names
    assert "mlflow_m2_not_prematurely_release_approved" in failed_names


def test_audit_historical_summary_and_compare_runs(tmp_path):
    audit = _load_audit_module()
    summary = {
        "audit": {
            "n_checks": 44,
            "n_failed": 0,
            "residual_convention": "r = pred - true (validation_residuals.csv)",
            "file_sha256": {"metrics.json": "c" * 64},
        },
        "identity": {
            "run_id": "4c078872c82a4a88bf669e44cb1bb0d0",
            "commit": "ab14dcc51427ed6374972b1a311636c158f40479",
        },
        "per_target": {
            target: {"mae": float(i + 1), "r2": 0.5} for i, target in enumerate(TARGET_LABELS)
        },
    }
    record = audit.audit_run(
        "4c078872c82a4a88bf669e44cb1bb0d0", historical_summary=summary
    )
    assert record["ok"], record["failed"]
    assert record["source"] == "historical_analysis_summary"
    comparison = audit.compare_runs(
        {"metrics": {"a": 1.0, "b": 2.0}},
        {"metrics": {"a": 1.5, "b": 2.0, "c": 3.0}},
    )
    assert comparison["n_common"] == 2
    assert comparison["max_abs_diff_key"] == "a"
    assert comparison["max_abs_diff"] == pytest.approx(0.5)
    assert comparison["only_right"] == ["c"]

    output_dir = tmp_path / "audit_out"
    report = audit.audit_runs(
        None,
        ["4c078872c82a4a88bf669e44cb1bb0d0"],
        output_dir=output_dir,
        historical_summaries={"4c078872c82a4a88bf669e44cb1bb0d0": summary},
    )
    assert (output_dir / "m2_30e_100e_audit.json").is_file()
    markdown = (output_dir / "m2_30e_100e_audit.md").read_text(encoding="utf-8")
    assert "lecture seule" in markdown or "Audit" in markdown
    assert report["runs"]["4c078872c82a4a88bf669e44cb1bb0d0"]["ok"]
