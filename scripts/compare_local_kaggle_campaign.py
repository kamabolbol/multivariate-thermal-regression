#!/usr/bin/env python
"""Compare les résultats locaux de référence et les résultats Kaggle H6.

Le script ne modifie jamais les rapports d'entrée. Il produit un rapport JSON
et Markdown séparé documentant les écarts éventuels sans chercher à les
masquer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODELS = ("M0", "M1", "M2", "M3", "M4", "M5")
TARGETS = ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf")
KEY_METRICS = ("mae", "rmse", "r2", "bias", "p95_abs_error", "max_abs_error")
PHYSICAL_KEYS = (
    "rows",
    "batches",
    "duplicates_batch_row",
    "non_finite_count",
    "positivity_ok",
    "hlc_identity_max_abs",
    "hlc_identity_violation_rate",
    "hlc_identity_ok",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_numeric_maps(
    local_map: dict[str, Any],
    kaggle_map: dict[str, Any],
) -> dict[str, Any]:
    max_abs_delta = 0.0
    max_rel_delta = 0.0
    compared = 0
    mismatches: list[dict[str, Any]] = []

    def walk(local_node: Any, kaggle_node: Any, path: tuple[str, ...]) -> None:
        nonlocal compared, max_abs_delta, max_rel_delta
        if isinstance(local_node, dict) and isinstance(kaggle_node, dict):
            for key in sorted(set(local_node) | set(kaggle_node)):
                if key not in local_node or key not in kaggle_node:
                    mismatches.append(
                        {
                            "path": ".".join((*path, str(key))),
                            "local": local_node.get(key),
                            "kaggle": kaggle_node.get(key),
                        }
                    )
                    continue
                walk(local_node[key], kaggle_node[key], (*path, str(key)))
            return
        if local_node is None or kaggle_node is None:
            if local_node != kaggle_node:
                mismatches.append(
                    {"path": ".".join(path), "local": local_node, "kaggle": kaggle_node}
                )
            return
        if isinstance(local_node, bool) or isinstance(kaggle_node, bool):
            if bool(local_node) != bool(kaggle_node):
                mismatches.append(
                    {"path": ".".join(path), "local": local_node, "kaggle": kaggle_node}
                )
            return
        if isinstance(local_node, (int, float)) and isinstance(kaggle_node, (int, float)):
            local_float = float(local_node)
            kaggle_float = float(kaggle_node)
            if math.isnan(local_float) and math.isnan(kaggle_float):
                return
            if math.isnan(local_float) or math.isnan(kaggle_float):
                mismatches.append(
                    {"path": ".".join(path), "local": local_node, "kaggle": kaggle_node}
                )
                return
            compared += 1
            delta = abs(local_float - kaggle_float)
            scale = max(abs(local_float), abs(kaggle_float), 1e-12)
            relative = delta / scale
            max_abs_delta = max(max_abs_delta, delta)
            max_rel_delta = max(max_rel_delta, relative)
            if not math.isclose(local_float, kaggle_float, rel_tol=1e-6, abs_tol=1e-9):
                mismatches.append(
                    {
                        "path": ".".join(path),
                        "local": local_node,
                        "kaggle": kaggle_node,
                        "abs_delta": delta,
                        "relative_delta": relative,
                    }
                )
            return
        if local_node != kaggle_node:
            mismatches.append(
                {"path": ".".join(path), "local": local_node, "kaggle": kaggle_node}
            )

    walk(local_map, kaggle_map, ())
    return {
        "compared_values": compared,
        "max_abs_delta": max_abs_delta,
        "max_relative_delta": max_rel_delta,
        "mismatches_count": len(mismatches),
        "mismatches_sample": mismatches[:50],
        "status": "PASS" if not mismatches else "DIFFERENCES_DETECTED",
    }

def compare_physical(local_physical: dict[str, Any], kaggle_physical: dict[str, Any]) -> dict[str, Any]:
    rows = []
    mismatches = []
    for model_id in MODELS:
        local_entry = local_physical[model_id]
        kaggle_entry = kaggle_physical[model_id]
        values = {}
        for key in PHYSICAL_KEYS:
            local_value = local_entry.get(key)
            kaggle_value = kaggle_entry.get(key)
            values[key] = {"local": local_value, "kaggle": kaggle_value}
            if key in {"positivity_ok", "hlc_identity_ok", "batches", "rows"}:
                equal = local_value == kaggle_value
            elif key == "hlc_identity_max_abs":
                equal = math.isclose(
                    float(local_value), float(kaggle_value), rel_tol=1e-6, abs_tol=1e-9
                )
            else:
                equal = local_value == kaggle_value
            if not equal:
                mismatches.append({"model": model_id, "key": key, "local": local_value, "kaggle": kaggle_value})
        rows.append({"model": model_id, **values})
    return {
        "status": "PASS" if not mismatches else "DIFFERENCES_DETECTED",
        "details": rows,
        "mismatches": mismatches,
    }


def compare_predictions_dirs(
    local_dir: Path,
    kaggle_dir: Path,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    differences: list[dict[str, Any]] = []
    for model_id in MODELS:
        local_path = local_dir / f"{model_id}_predictions.parquet"
        kaggle_path = kaggle_dir / f"{model_id}_predictions.parquet"
        if not local_path.is_file() or not kaggle_path.is_file():
            results[model_id] = {
                "status": "MISSING_PREDICTIONS",
                "local_exists": local_path.is_file(),
                "kaggle_exists": kaggle_path.is_file(),
            }
            differences.append({"model": model_id, "status": "MISSING_PREDICTIONS"})
            continue
        local_frame = pd.read_parquet(local_path)
        kaggle_frame = pd.read_parquet(kaggle_path)
        columns_match = list(local_frame.columns) == list(kaggle_frame.columns)
        rows_match = len(local_frame) == len(kaggle_frame)
        key_columns = ["batch_id", "row"]
        keys_match = bool(
            rows_match
            and local_frame[key_columns].equals(kaggle_frame[key_columns])
        )
        per_column: dict[str, float] = {}
        max_abs_diff = 0.0
        if columns_match and rows_match:
            for column in local_frame.columns:
                if column in key_columns:
                    continue
                local_values = local_frame[column].to_numpy(dtype=np.float64)
                kaggle_values = kaggle_frame[column].to_numpy(dtype=np.float64)
                delta = np.abs(local_values - kaggle_values)
                column_max = float(np.nanmax(delta)) if delta.size else 0.0
                per_column[column] = column_max
                max_abs_diff = max(max_abs_diff, column_max)
        status = "IDENTICAL" if max_abs_diff == 0.0 else "NUMERICAL_DIFFERENCES_DOCUMENTED"
        if not columns_match or not rows_match or not keys_match:
            status = "STRUCTURAL_MISMATCH"
            differences.append(
                {
                    "model": model_id,
                    "columns_match": columns_match,
                    "rows_match": rows_match,
                    "keys_match": keys_match,
                }
            )
        results[model_id] = {
            "status": status,
            "columns_match": columns_match,
            "rows_match": rows_match,
            "keys_match": keys_match,
            "max_abs_difference_all_columns": max_abs_diff,
            "per_column_max_abs_difference": per_column,
            "local_sha256": sha256_file(local_path),
            "kaggle_sha256": sha256_file(kaggle_path),
        }
    overall = "PASS"
    if any(item.get("status") == "STRUCTURAL_MISMATCH" or item.get("status") == "MISSING_PREDICTIONS" for item in results.values()):
        overall = "DIFFERENCES_REQUIRE_REVIEW"
    elif any(item.get("status") == "NUMERICAL_DIFFERENCES_DOCUMENTED" for item in results.values()):
        overall = "PASS_WITH_DOCUMENTED_NUMERICAL_DIFFERENCES"
    return {"status": overall, "models": results, "structural_differences": differences}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--kaggle-report", type=Path, required=True)
    parser.add_argument("--local-predictions-dir", type=Path, default=None)
    parser.add_argument("--kaggle-predictions-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    local_report = json.loads(args.local_report.read_text(encoding="utf-8"))
    kaggle_report = json.loads(args.kaggle_report.read_text(encoding="utf-8"))
    global_cmp = compare_numeric_maps(local_report["metrics"], kaggle_report["metrics"])
    per_batch_cmp = compare_numeric_maps(
        local_report["metrics_per_batch"], kaggle_report["metrics_per_batch"]
    )
    physical_cmp = compare_physical(
        local_report["physical_checks"], kaggle_report["physical_checks"]
    )
    predictions_cmp = None
    if args.local_predictions_dir is not None and args.kaggle_predictions_dir is not None:
        predictions_cmp = compare_predictions_dirs(
            args.local_predictions_dir, args.kaggle_predictions_dir
        )
    # Focus table MAE/RMSE/R2 per model/target.
    key_rows = []
    for model_id in MODELS:
        for target in TARGETS:
            row = {"model": model_id, "target": target}
            for metric in KEY_METRICS:
                local_value = local_report["metrics"][model_id][target].get(metric)
                kaggle_value = kaggle_report["metrics"][model_id][target].get(metric)
                row[f"{metric}_local"] = local_value
                row[f"{metric}_kaggle"] = kaggle_value
                if (
                    local_value is not None
                    and kaggle_value is not None
                    and not (isinstance(local_value, bool) or isinstance(kaggle_value, bool))
                ):
                    row[f"{metric}_abs_delta"] = abs(float(local_value) - float(kaggle_value))
            key_rows.append(row)
    overall_status = "PASS"
    if global_cmp["status"] != "PASS" or per_batch_cmp["status"] != "PASS" or physical_cmp["status"] != "PASS":
        overall_status = "DIFFERENCES_DETECTED"
    if predictions_cmp is not None and predictions_cmp["status"] == "DIFFERENCES_REQUIRE_REVIEW":
        overall_status = "DIFFERENCES_REQUIRE_REVIEW"
    payload = {
        "schema_version": "coenergy_h6_local_kaggle_comparison_v1",
        "status": overall_status,
        "local_report": {"path": str(args.local_report), "sha256": sha256_file(args.local_report)},
        "kaggle_report": {"path": str(args.kaggle_report), "sha256": sha256_file(args.kaggle_report)},
        "global_metrics_comparison": global_cmp,
        "per_batch_metrics_comparison": per_batch_cmp,
        "physical_checks_comparison": physical_cmp,
        "predictions_comparison": predictions_cmp,
        "key_metrics_by_model_target": key_rows,
        "note": (
            "Les écarts sont documentés sans modification des résultats. "
            "Aucun gagnant ni sélection n'est déduit de cette comparaison."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "local_kaggle_comparison.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Comparaison résultats locaux de référence / résultats Kaggle H6",
        "",
        f"- **Statut global** : `{overall_status}`",
        f"- **Rapport local** : `{args.local_report}` (SHA-256 `{payload['local_report']['sha256']}`)",
        f"- **Rapport Kaggle** : `{args.kaggle_report}` (SHA-256 `{payload['kaggle_report']['sha256']}`)",
        "",
        "## Métriques globales",
        "",
        f"- Valeurs comparées : {global_cmp['compared_values']}",
        f"- Écart absolu max : `{global_cmp['max_abs_delta']}`",
        f"- Écart relatif max : `{global_cmp['max_relative_delta']}`",
        f"- Écarts au-delà tolérance : {global_cmp['mismatches_count']}",
        "",
        "| Modèle | Cible | MAE local | MAE Kaggle | Δ MAE | RMSE local | RMSE Kaggle | Δ RMSE | R² local | R² Kaggle | Δ R² |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in key_rows:
        lines.append(
            "| {model} | {target} | {mae_local:.6g} | {mae_kaggle:.6g} | {mae_abs_delta:.3g} | "
            "{rmse_local:.6g} | {rmse_kaggle:.6g} | {rmse_abs_delta:.3g} | "
            "{r2_local:.6g} | {r2_kaggle:.6g} | {r2_abs_delta:.3g} |".format(**row)
        )
    lines += [
        "",
        "## Métriques par batch",
        "",
        (
            f"- Statut : `{per_batch_cmp['status']}` — valeurs comparées `{per_batch_cmp['compared_values']}`, "
            f"écart absolu max `{per_batch_cmp['max_abs_delta']}`, écarts `{per_batch_cmp['mismatches_count']}`."
        ),
        "",
        "## Contrôles physiques",
        "",
        f"- Statut : `{physical_cmp['status']}` — écarts : `{physical_cmp['mismatches']}`.",
        "",
        "## Cohérence des prédictions",
        "",
    ]
    if predictions_cmp is None:
        lines.append("- Prédictions non comparées (répertoires non fournis).")
    else:
        for model_id, entry in predictions_cmp["models"].items():
            lines.append(
                f"- {model_id} : `{entry.get('status')}` — écart max toutes colonnes "
                f"`{entry.get('max_abs_difference_all_columns')}`."
            )
    lines += [
        "",
        "Aucun résultat n'a été modifié pour forcer la correspondance ; toute différence doit être analysée dans son contexte (précision GPU/CPU, ordre des opérations).",
    ]
    md_path = args.output_dir / "local_kaggle_comparison.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": overall_status, "json": str(json_path), "md": str(md_path)}, ensure_ascii=False))
    return 0 if overall_status in {"PASS", "PASS_WITH_DOCUMENTED_NUMERICAL_DIFFERENCES"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
