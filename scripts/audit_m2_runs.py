#!/usr/bin/env python
"""Audit en lecture seule des runs historiques M2 (30E et 100E).

Le script ne crée, ne modifie et ne supprime **aucun** run MLflow : il ne
consomme que ``get_run`` / ``list_artifacts`` lorsqu'un client est fourni et
travaille sinon sur des répertoires d'artefacts locaux fournis explicitement.
Aucun batch ``batch_*.pt`` n'est ouvert, en particulier les batches de test
35–40 qui restent strictement interdits.

Interfaces publiques :
    - :func:`audit_run`
    - :func:`audit_runs`
    - :func:`compare_runs`

Usage :
    python scripts/audit_m2_runs.py \
        --run-id 4c078872c82a4a88bf669e44cb1bb0d0 \
        --run-id 022435c8b8564a3bb0b87a97a19da6d4 \
        --output-dir reports/audits/m2_30e_100e
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_normalization import (
    normalization_hash,
    validate_series_normalization_payload,
)
from coenergy.evaluation.metrics import METRIC_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_METRICS = len(METRIC_NAMES) * len(TARGET_LABELS)
REQUIRED_LOCAL_ARTIFACTS = (
    "config.yaml",
    "metrics.json",
    "normalization.json",
    "environment.json",
    "lineage.json",
    "training_history.csv",
    "validation_predictions.csv",
    "validation_residuals.csv",
    "best_model.pt",
    "evaluation_summary.json",
)
RESIDUAL_ROUNDING_TOLERANCE = 2e-3


class AuditError(RuntimeError):
    """Erreur d'audit (jamais utilisée pour écrire dans MLflow)."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(
        float(value)
    )


def _result(check: str, passed: bool, detail: Any = None) -> dict[str, Any]:
    return {"check": check, "passed": bool(passed), "detail": detail}


def _required_metrics(metrics: Mapping[str, Any]) -> tuple[int, list[str], list[str]]:
    required = [f"{name}_{target}" for name in METRIC_NAMES for target in TARGET_LABELS]
    present = [key for key in required if key in metrics]
    invalid = [key for key in present if not _finite_number(metrics[key])]
    return len(present), invalid, [key for key in required if key not in metrics]


def compare_runs(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """Compare deux dictionnaires de métriques (différences numériques)."""

    l_metrics = left.get("metrics", left)
    r_metrics = right.get("metrics", right)
    if not isinstance(l_metrics, Mapping) or not isinstance(r_metrics, Mapping):
        raise AuditError("Les métriques à comparer doivent être des mappings.")
    common = sorted(set(l_metrics) & set(r_metrics))
    diffs: dict[str, dict[str, float | None]] = {}
    differences: list[tuple[float, str]] = []
    for key in common:
        l_value, r_value = l_metrics[key], r_metrics[key]
        if not (_finite_number(l_value) and _finite_number(r_value)):
            diffs[key] = {"left": l_value, "right": r_value, "abs_diff": None}
            continue
        lf, rf = float(l_value), float(r_value)
        diff = rf - lf
        diffs[key] = {"left": lf, "right": rf, "abs_diff": abs(diff)}
        differences.append((abs(diff), key))
    max_key = max(differences, key=lambda item: item[0])[1] if differences else None
    return {
        "n_left": len(l_metrics),
        "n_right": len(r_metrics),
        "n_common": len(common),
        "only_left": sorted(set(l_metrics) - set(r_metrics)),
        "only_right": sorted(set(r_metrics) - set(l_metrics)),
        "max_abs_diff": differences and max(item[0] for item in differences) or 0.0,
        "max_abs_diff_key": max_key,
        "diffs": diffs,
    }


def _audit_local_artifacts(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    info: dict[str, Any] = {"run_dir": str(run_dir)}
    missing = [name for name in REQUIRED_LOCAL_ARTIFACTS if not (run_dir / name).is_file()]
    checks.append(_result("local_artifacts_present", not missing, {"missing": missing}))
    if not (run_dir / "metrics.json").is_file():
        return checks, info

    hashes = {
        path.name: sha256_file(path)
        for path in sorted(run_dir.iterdir())
        if path.is_file() and path.suffix in {".json", ".yaml", ".csv", ".pt", ".png", ".txt"}
    }
    info["file_sha256"] = hashes

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    info["metrics"] = metrics
    n_present, invalid, absent = _required_metrics(metrics)
    checks.append(
        _result(
            "required_66_metrics_finite",
            n_present == EXPECTED_METRICS and not invalid and not absent,
            {"present": n_present, "invalid": invalid, "missing": absent},
        )
    )

    norm_path = run_dir / "normalization.json"
    if norm_path.is_file():
        try:
            payload = json.loads(norm_path.read_text(encoding="utf-8"))
            validate_series_normalization_payload(payload, require_hash=True, validate_hash=True)
            checks.append(
                _result(
                    "normalization_payload_and_hash",
                    payload.get("hash") == normalization_hash(payload)
                    and payload.get("metadata", {}).get("fit_on") == "train_only",
                    {"hash": payload.get("hash"), "n_rows_fit": payload.get("metadata", {}).get("n_rows_fit")},
                )
            )
        except Exception as exc:  # noqa: BLE001 - rapport d'audit explicite
            checks.append(_result("normalization_payload_and_hash", False, str(exc)))

    lineage_path = run_dir / "lineage.json"
    if lineage_path.is_file():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        info["lineage"] = lineage
        checks.append(
            _result(
                "lineage_commit_sha40",
                isinstance(lineage.get("commit"), str) and len(lineage["commit"]) == 40,
                lineage.get("commit"),
            )
        )

    summary_path = run_dir / "evaluation_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        info["evaluation_summary"] = summary
        info["test_used"] = str(bool(summary.get("test_used"))).lower()
        checks.append(_result("summary_test_used_false", summary.get("test_used") is False, summary.get("test_used")))
        consistency = summary.get("hlc_consistency")
        checks.append(
            _result(
                "summary_hlc_consistency_ok",
                isinstance(consistency, dict) and consistency.get("ok") is True,
                consistency,
            )
        )
        checks.append(
            _result(
                "summary_evaluation_ok",
                summary.get("evaluation_ok") is True and summary.get("nan_metrics") == [],
                {"evaluation_ok": summary.get("evaluation_ok"), "nan_metrics": summary.get("nan_metrics")},
            )
        )

    predictions_path = run_dir / "validation_predictions.csv"
    residuals_path = run_dir / "validation_residuals.csv"
    if predictions_path.is_file() and residuals_path.is_file():
        try:
            pred_rows = np.loadtxt(predictions_path, delimiter=",", skiprows=1)
            res_rows = np.loadtxt(residuals_path, delimiter=",", skiprows=1)
            if pred_rows.ndim == 1:
                pred_rows = pred_rows.reshape(1, -1)
            if res_rows.ndim == 1:
                res_rows = res_rows.reshape(1, -1)
            # Colonnes : row, true_x, pred_x ... (13 colonnes) ; résidus : row + 6.
            true_cols = np.array([1 + 2 * i for i in range(len(TARGET_LABELS))])
            pred_cols = true_cols + 1
            true = pred_rows[:, true_cols]
            pred = pred_rows[:, pred_cols]
            computed = pred - true
            stored = res_rows[:, 1 : 1 + len(TARGET_LABELS)]
            sign_ok = bool(
                np.allclose(computed, stored, atol=RESIDUAL_ROUNDING_TOLERANCE, rtol=1e-4)
            )
            checks.append(
                _result(
                    "residual_convention_pred_minus_true",
                    sign_ok,
                    {
                        "max_abs_diff": float(np.max(np.abs(computed - stored))),
                        "n_rows": int(pred.shape[0]),
                    },
                )
            )
            checks.append(
                _result(
                    "predictions_positive",
                    bool(np.all(pred >= 0.0) and np.isfinite(pred).all()),
                    {"n_rows": int(pred.shape[0])},
                )
            )
            hlc_idx = TARGET_LABELS.index("HLC")
            mit_idx = TARGET_LABELS.index("HLC_mit")
            ext_idx = TARGET_LABELS.index("HLC_ext")
            hlc_err = np.max(
                np.abs(pred[:, hlc_idx] - pred[:, mit_idx] - pred[:, ext_idx])
            )
            checks.append(
                _result(
                    "hlc_reconstruction_csv",
                    bool(hlc_err < 1e-2),
                    {"max_abs_error": float(hlc_err)},
                )
            )
            info["n_rows_csv"] = int(pred.shape[0])
        except Exception as exc:  # noqa: BLE001
            checks.append(_result("csv_diagnostics", False, str(exc)))

    return checks, info


def _audit_historical_summary(payload: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    info: dict[str, Any] = {"source": "historical_analysis_summary"}
    audit = payload.get("audit", {})
    identity = payload.get("identity", {})
    per_target = payload.get("per_target", {})
    metrics: dict[str, float] = {}
    for target in TARGET_LABELS:
        values = per_target.get(target, {})
        for metric_name in METRIC_NAMES:
            key = metric_name.replace("_abs_error", "_abs_error")
            if key in values and _finite_number(values[key]):
                metrics[f"{metric_name}_{target}"] = float(values[key])
    # Le résumé F1 utilise quelques noms abrégés : mae/rmse/r2/cv_rmse etc.
    info["metrics"] = metrics
    info["identity"] = identity
    info["audit"] = audit
    checks.append(
        _result(
            "reference_audit_no_failed_checks",
            audit.get("n_failed") == 0,
            {"n_checks": audit.get("n_checks"), "n_failed": audit.get("n_failed")},
        )
    )
    checks.append(
        _result(
            "reference_identity_run_id",
            identity.get("run_id") == "4c078872c82a4a88bf669e44cb1bb0d0",
            identity.get("run_id"),
        )
    )
    checks.append(
        _result(
            "reference_lineage_commit_sha40",
            isinstance(identity.get("commit"), str) and len(identity["commit"]) == 40,
            identity.get("commit"),
        )
    )
    checks.append(
        _result(
            "reference_residual_convention_documented",
            "pred - true" in str(audit.get("residual_convention", "")),
            audit.get("residual_convention"),
        )
    )
    info["file_sha256"] = dict(audit.get("file_sha256", {}))
    return checks, info


def audit_run(
    run_id: str,
    *,
    client: Any | None = None,
    run_dir: str | Path | None = None,
    historical_summary: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Audite un run sans aucune écriture MLflow.

    Les contrôles MLflow (si ``client`` est fourni) sont strictement en lecture :
    ``get_run`` et ``list_artifacts`` uniquement.
    """

    checks: list[dict[str, Any]] = []
    info: dict[str, Any] = {"run_id": str(run_id)}
    tags: dict[str, Any] = {}
    if client is not None:
        run = client.get_run(run_id)
        tags = dict(getattr(run.data, "tags", {}) or {})
        info["status"] = str(run.info.status)
        info["run_name"] = tags.get("mlflow.runName")
        info["tags"] = tags
        if hasattr(run.data, "params"):
            info["params"] = dict(run.data.params)
        if hasattr(run.data, "metrics"):
            info["mlflow_metrics"] = dict(run.data.metrics)
        if "test_used" in tags and "test_used" not in info:
            info["test_used"] = str(tags.get("test_used")).lower()
        checks.append(_result("mlflow_status_finished", run.info.status == "FINISHED", run.info.status))
        checks.append(
            _result("mlflow_test_used_false", tags.get("test_used") == "false", tags.get("test_used"))
        )
        checks.append(
            _result(
                "mlflow_artifact_status_complete",
                tags.get("artifact_status") == "complete",
                tags.get("artifact_status"),
            )
        )
        model_id = tags.get("model_id", info.get("params", {}).get("model_id"))
        if str(model_id) == "M2":
            checks.append(
                _result(
                    "mlflow_m2_not_prematurely_release_approved",
                    tags.get("release_approved") not in {"true", True},
                    tags.get("release_approved"),
                )
            )
        if hasattr(run.data, "metrics") and run.data.metrics:
            n_present, invalid, absent = _required_metrics(run.data.metrics)
            checks.append(
                _result(
                    "mlflow_required_66_metrics_finite",
                    n_present == EXPECTED_METRICS and not invalid and not absent,
                    {"present": n_present, "invalid": invalid, "missing": absent},
                )
            )
        try:
            artifacts = [item.path for item in client.list_artifacts(run_id)]
            info["artifacts"] = sorted(artifacts)
        except Exception as exc:  # noqa: BLE001
            checks.append(_result("mlflow_artifacts_listable", False, str(exc)))

    if run_dir is not None:
        local_checks, local_info = _audit_local_artifacts(Path(run_dir))
        checks.extend(local_checks)
        info.update(local_info)

    if historical_summary is not None:
        if isinstance(historical_summary, Mapping):
            summary = dict(historical_summary)
        else:
            summary = json.loads(Path(historical_summary).read_text(encoding="utf-8"))
        summary_checks, summary_info = _audit_historical_summary(summary)
        checks.extend(summary_checks)
        info.update({key: value for key, value in summary_info.items() if key not in info or key in {"metrics", "file_sha256"}})

    failed = [item for item in checks if not item["passed"]]
    return {
        "run_id": str(run_id),
        "ok": not failed,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "checks": checks,
        "failed": failed,
        **info,
    }


def _render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Audit lecture seule — runs M2 30E / 100E",
        "",
        f"- Généré le : {report['generated_at']}",
        (
            "- Convention résidu : `r = pred - true` ; `bias = mean(pred - true)` ; "
            "`NMBE = 100·sum(true - pred)/sum(true)`."
        ),
        "- Aucune écriture MLflow, aucun accès aux batches 35–40.",
        "",
        "| Run | Checks | Échecs | Statut | Source |",
        "|---|---:|---:|---|---|",
    ]
    for run_id, audit in report["runs"].items():
        source = "local_artifacts" if audit.get("run_dir") else (
            "historical_summary" if audit.get("source") else "mlflow_read_only"
        )
        lines.append(
            f"| `{run_id}` | {audit['n_checks']} | {audit['n_failed']} | "
            f"{'PASS' if audit['ok'] else 'FAIL'} | {source} |"
        )
    lines.append("")
    for run_id, audit in report["runs"].items():
        lines.append(f"## `{run_id}`")
        lines.append("")
        if audit.get("run_name"):
            lines.append(f"- Nom : `{audit['run_name']}`")
        if audit.get("lineage", {}).get("commit"):
            lines.append(f"- Commit : `{audit['lineage']['commit']}`")
        if audit.get("identity", {}).get("commit"):
            lines.append(f"- Commit (résumé F1) : `{audit['identity']['commit']}`")
        if audit.get("n_rows_csv"):
            lines.append(f"- Lignes CSV auditées : {audit['n_rows_csv']}")
        if audit.get("source") == "historical_analysis_summary":
            lines.append(
                "- **Provenance** : statistiques F1 auditées depuis le résumé d'analyse "
                "historique `reports/m2_scientific_analysis/tables/analysis_summary.json` ; "
                "les artefacts directs de ce run ne sont pas présents localement et n'ont "
                "pas été inventés."
            )
        if run_id == "022435c8b8564a3bb0b87a97a19da6d4":
            lines.append(
                "- **Provenance** : artefacts locaux validés en lecture seule et "
                "diagnostics fins recalculés en P0 (distincts de M2-30E/F1)."
            )
        lines.append("")
        for check in audit["checks"]:
            mark = "PASS" if check["passed"] else "FAIL"
            lines.append(f"- [{mark}] `{check['check']}`")
        lines.append("")

    comparison = report.get("comparison")
    if comparison:
        lines.extend(
            [
                "## Comparaison des métriques (M2-30E -> M2-100E)",
                "",
                f"- Métriques communes : {comparison['n_common']}",
                (
                    f"- Écart absolu maximal : {comparison['max_abs_diff']:.6g} "
                    f"(`{comparison['max_abs_diff_key']}`)"
                ),
                "",
                (
                    "Cette comparaison est **descriptive et mono-seed** ; elle ne constitue "
                    "pas une preuve de supériorité ni une validation indépendante."
                ),
                "",
            ]
        )

    diagnostics = report.get("m2_100e_diagnostics")
    if diagnostics:
        lines.extend(["## Statistiques fines recalculées M2-100E", ""])
        lines.append("| Cible | R² | MAE | Pente OLS | Var prédite/réelle |")
        lines.append("|---|---:|---:|---:|---:|")
        for target, values in diagnostics.items():
            if target.startswith("_"):
                continue
            lines.append(
                f"| {target} | {values['r2']:.6g} | {values['mae']:.6g} | "
                f"{values['ols_slope']:.6g} | {values['variance_ratio']:.6g} |"
            )
        lines.append("")
        lines.append(
            "Source : `validation_predictions.csv` de M2-100E (validation 29–34, "
            "**descriptive historique**), convention `r = pred - true`."
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def _diagnostics_from_local_run(run_dir: Path) -> dict[str, Any] | None:
    predictions_path = run_dir / "validation_predictions.csv"
    if not predictions_path.is_file():
        return None
    data = np.loadtxt(predictions_path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    from coenergy.evaluation.diagnostics import (
        calibration_stats,
        decile_error_table,
        hlc_mit_accounting,
        tail_error_share,
    )

    truths: dict[str, np.ndarray] = {}
    preds: dict[str, np.ndarray] = {}
    for index, target in enumerate(TARGET_LABELS):
        truths[target] = data[:, 1 + 2 * index].astype(np.float64)
        preds[target] = data[:, 2 + 2 * index].astype(np.float64)
    output: dict[str, Any] = {}
    for target in TARGET_LABELS:
        stats = calibration_stats(truths[target], preds[target])
        output[target] = {
            **stats,
            "deciles": decile_error_table(truths[target], preds[target], n_deciles=10),
            "tails": tail_error_share(truths[target], preds[target], tails=(0.01, 0.05)),
        }
    output["HLC"]["hlc_mit_accounting"] = hlc_mit_accounting(preds, truths)
    output["_provenance"] = {
        "source": str(predictions_path),
        "n_rows": int(next(iter(truths.values())).size),
        "split": "validation_historical_29_34",
        "sign_convention": "r = pred - true",
    }
    return output


def audit_runs(
    client: Any | None,
    run_ids: Sequence[str],
    output_dir: str | Path | None = None,
    *,
    run_dirs: Mapping[str, str | Path] | None = None,
    historical_summaries: Mapping[str, str | Path] | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """Audite plusieurs runs, compare les deux premiers et écrit le rapport."""

    ids = [str(run_id) for run_id in run_ids]
    if not ids:
        raise AuditError("Au moins un run_id est requis.")
    if len(set(ids)) != len(ids):
        raise AuditError("run_ids contient des doublons.")
    run_dirs = {str(k): Path(v) for k, v in (run_dirs or {}).items()}
    historical_summaries = dict(historical_summaries or {})
    runs: dict[str, Any] = {}
    for run_id in ids:
        runs[run_id] = audit_run(
            run_id,
            client=client,
            run_dir=run_dirs.get(run_id),
            historical_summary=historical_summaries.get(run_id),
        )
    comparison = None
    if len(ids) >= 2:
        left_metrics = runs[ids[0]].get("metrics") or runs[ids[0]].get("mlflow_metrics") or {}
        right_metrics = runs[ids[1]].get("metrics") or runs[ids[1]].get("mlflow_metrics") or {}
        comparison = compare_runs({"metrics": left_metrics}, {"metrics": right_metrics})
        # Comparaison des 66 métriques de référence seulement pour éviter le bruit.
        reference_keys = [
            f"{metric}_{target}" for metric in METRIC_NAMES for target in TARGET_LABELS
        ]
        filtered_left = {key: left_metrics[key] for key in reference_keys if key in left_metrics}
        filtered_right = {key: right_metrics[key] for key in reference_keys if key in right_metrics}
        if filtered_left and filtered_right:
            comparison = compare_runs(
                {"metrics": filtered_left}, {"metrics": filtered_right}
            )
    diagnostics = None
    for run_id, path in run_dirs.items():
        if run_id in runs:
            diagnostics = _diagnostics_from_local_run(path)
            if diagnostics is not None:
                runs[run_id]["diagnostics"] = diagnostics
                break
    report = {
        "schema_version": "coenergy_m2_audit_v1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "read_only": True,
        "mlflow_writes": False,
        "test_batches_accessed": False,
        "runs": runs,
        "comparison": comparison,
        "m2_100e_diagnostics": diagnostics,
    }
    if output_dir is not None and write_report:
        destination = Path(output_dir)
        if destination.suffix.lower() == ".json":
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        else:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "m2_30e_100e_audit.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            (destination / "m2_30e_100e_audit.md").write_text(
                _render_markdown(report), encoding="utf-8"
            )
    return report


def _parse_mapping(values: Sequence[str] | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in values or []:
        if "=" not in item:
            raise AuditError(f"Argument attendu KEY=PATH, reçu {item!r}.")
        key, value = item.split("=", 1)
        if not key or not value:
            raise AuditError(f"Argument incomplet : {item!r}.")
        mapping[key] = value
    return mapping


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", required=True, dest="run_ids")
    parser.add_argument("--run-dir", action="append", default=[], help="RUN_ID=CHEMIN_ARTEFACTS")
    parser.add_argument(
        "--historical-summary",
        action="append",
        default=[],
        help="RUN_ID=CHEMIN_SUMMARY_JSON (lecture seule, sans artefacts locaux)",
    )
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    run_dirs = _parse_mapping(args.run_dir)
    historical = _parse_mapping(args.historical_summary)
    client = None
    if args.tracking_uri:
        os_environ_default = __import__("os").environ.setdefault(
            "MLFLOW_ALLOW_FILE_STORE", "true"
        )
        del os_environ_default
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=args.tracking_uri)
    report = audit_runs(
        client,
        args.run_ids,
        args.output_dir,
        run_dirs=run_dirs,
        historical_summaries=historical,
        write_report=not args.no_write,
    )
    for run_id, audit in report["runs"].items():
        print(f"{run_id}: {'PASS' if audit['ok'] else 'FAIL'} ({audit['n_checks']} checks)")
    return 0 if all(audit["ok"] for audit in report["runs"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
