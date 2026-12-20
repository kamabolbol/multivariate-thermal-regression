#!/usr/bin/env python3
"""Analyse scientifique reproductible du run M2 CNN1D (Phase F1).

Lit uniquement les artefacts du run M2 complet et les runs M0/M1 existants.
N'accède jamais au dataset final-test 35-40, ne réentraîne rien et ne modifie
aucun artefact d'entraînement.

Usage :
    .venv/bin/python reports/m2_scientific_analysis/analyze_m2.py \
        --artifacts-dir /tmp/opencode/kfull_out

Sorties :
    reports/m2_scientific_analysis/figures/*.png
    reports/m2_scientific_analysis/tables/*.csv
    reports/m2_scientific_analysis/tables/analysis_summary.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

TARGETS = ["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"]
BATCHES = [29, 30, 31, 32, 33, 34]
ROWS_PER_BATCH = 50_000
EXPECTED_COMMIT = "ab14dcc51427ed6374972b1a311636c158f40479"
EXPECTED_SHA_BEST = "3f0ae01d3eb0d198b66210770f83db8c07a81f6482607dc7bc753b5efe644dda"
EXPECTED_SHA_LAST = "cfc8f34a908c656ca2061082f49cc74ec71555f5332e6209221377705e40a76e"
EXPECTED_SHA_NORM_FILE = "36b0e23a3c9297487d76d54b392891a4d8f021ef65534139d70dbd3f6ba2df5f"
EXPECTED_NORM_HASH = "ffd793deceb2481b9a10cb0ed645ec0938bad56cff2eb5e9f41eeb239e01a7a8"
EXPECTED_FINGERPRINT = "525762b4e9e9e91da09a1a669007ccbcf1aa7df3f7b5878fdc2366a268362585"
REPORT_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPORT_DIR.parent.parent
TABLES_DIR = REPORT_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"
SEED = 42


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fit_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Métriques projet avec r = y_pred - y_true ; NMBE = 100*sum(y-pred)/sum(y)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    r = y_pred - y_true
    n = r.size
    mae = float(np.mean(np.abs(r)))
    rmse = float(np.sqrt(np.mean(r * r)))
    ss_res = float(np.sum(r * r))
    mean_true = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - mean_true) ** 2))
    r2 = float("nan") if ss_tot <= 1e-12 else 1.0 - ss_res / ss_tot
    bias = float(np.mean(r))
    nmbe = float("nan") if abs(np.sum(y_true)) <= 1e-12 else float(100.0 * np.sum(-r) / np.sum(y_true))
    abs_r = np.abs(r)
    return {
        "n": int(n),
        "mean_true": mean_true,
        "std_true": float(np.std(y_true, ddof=0)),
        "mean_pred": float(np.mean(y_pred)),
        "std_pred": float(np.std(y_pred, ddof=0)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "bias": bias,
        "nmbe": nmbe,
        "median_residual": float(np.median(r)),
        "median_abs_error": float(np.median(abs_r)),
        "p90_abs_error": float(np.percentile(abs_r, 90)),
        "p95_abs_error": float(np.percentile(abs_r, 95)),
        "p99_abs_error": float(np.percentile(abs_r, 99)),
        "max_abs_error": float(np.max(abs_r)),
        "residual_std": float(np.std(r, ddof=0)),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
        "spearman_rho": float(stats.spearmanr(y_true, y_pred).statistic),
        "overprediction_rate": float(np.mean(r > 0)),
        "underprediction_rate": float(np.mean(r < 0)),
    }


def decile_table(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    edges = np.quantile(y_true, np.linspace(0, 1, 11))
    edges = np.unique(edges)
    deciles = np.clip(np.searchsorted(edges, y_true, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for dec in range(len(edges) - 1):
        mask = deciles == dec
        if not mask.any():
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        r = yp - yt
        rows.append(
            {
                "decile": dec + 1,
                "n": int(mask.sum()),
                "true_min": float(yt.min()),
                "true_max": float(yt.max()),
                "true_mean": float(yt.mean()),
                "pred_mean": float(yp.mean()),
                "residual_mean": float(r.mean()),
                "residual_median": float(np.median(r)),
                "residual_std": float(r.std(ddof=0)),
                "mae": float(np.mean(np.abs(r))),
                "rmse": float(np.sqrt(np.mean(r * r))),
                "over_rate": float(np.mean(r > 0)),
                "under_rate": float(np.mean(r < 0)),
            }
        )
    return pd.DataFrame(rows)


def savefig(fig: plt.Figure, name: str, dpi: int = 180) -> None:
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("/tmp/opencode/kfull_out"),
        help="Dossier contenant m2_run/, checkpoints_m2_full/ et mlruns/.",
    )
    args = parser.parse_args()
    art: Path = args.artifacts_dir.resolve()
    if "final-test" in str(art) or "final_test" in str(art):
        raise SystemExit("Refus : chemin final-test interdit.")
    run = art / "m2_run"
    if not (run / "validation_predictions.csv").is_file():
        raise SystemExit(f"Artefacts M2 introuvables dans {art}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    colors = {"true": "#1f4e79", "pred": "#c55a11", "resid": "#548235", "accent": "#7030a0"}

    # ------------------------------------------------------------------ audit
    pred = pd.read_csv(run / "validation_predictions.csv")
    resid = pd.read_csv(run / "validation_residuals.csv")
    summary = json.loads((run / "evaluation_summary.json").read_text(encoding="utf-8"))
    metrics_json = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    lineage = json.loads((run / "lineage.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    norm = json.loads((run / "normalization.json").read_text(encoding="utf-8"))
    env = json.loads((run / "environment.json").read_text(encoding="utf-8"))
    history = pd.read_csv(run / "training_history.csv")
    full_summary = json.loads((art / "full_run_summary.json").read_text(encoding="utf-8"))
    verify_full = json.loads((art / "verify_full.json").read_text(encoding="utf-8"))
    lineage_summary = json.loads((art / "mlruns/401098395686310949/4c078872c82a4a88bf669e44cb1bb0d0/meta.yaml").read_text(encoding="utf-8")) if False else None

    checks: list[dict[str, str]] = []

    def check(check_id: str, desc: str, expected, observed, ok: bool, notes: str = "") -> None:
        checks.append(
            {
                "id": check_id,
                "description": desc,
                "expected": str(expected),
                "observed": str(observed),
                "status": "PASS" if ok else "FAIL",
                "notes": notes,
            }
        )

    # hashes
    sha_best = sha256_file(run / "best_model.pt")
    sha_last = sha256_file(run / "last_model.pt")
    sha_norm_file = sha256_file(art / "checkpoints_m2_full/series_normalization.json")
    check("SHA_BEST", "SHA-256 best_model.pt", EXPECTED_SHA_BEST, sha_best, sha_best == EXPECTED_SHA_BEST)
    check("SHA_LAST", "SHA-256 last_model.pt", EXPECTED_SHA_LAST, sha_last, sha_last == EXPECTED_SHA_LAST)
    check("SHA_NORM", "SHA-256 fichier normalizer", EXPECTED_SHA_NORM_FILE, sha_norm_file, sha_norm_file == EXPECTED_SHA_NORM_FILE)
    check("NORM_HASH", "Hash interne normalizer", EXPECTED_NORM_HASH, norm["hash"], norm["hash"] == EXPECTED_NORM_HASH)
    check("NORM_FIT_ON", "Normalizer fit train-only", "train_only", norm["metadata"].get("fit_on"), norm["metadata"].get("fit_on") == "train_only")
    check("NORM_BATCHES", "Batches de fit normalizer", "1..28", f"{norm['metadata']['batch_ids'][0]}..{norm['metadata']['batch_ids'][-1]}", norm["metadata"]["batch_ids"] == list(range(1, 29)))
    check("NORM_ROWS", "n_rows_fit", 1_400_000, norm["metadata"].get("n_rows_fit"), norm["metadata"].get("n_rows_fit") == 1_400_000)
    check("FINGERPRINT", "dataset_fingerprint", EXPECTED_FINGERPRINT, norm["metadata"].get("dataset_fingerprint"), norm["metadata"].get("dataset_fingerprint") == EXPECTED_FINGERPRINT)

    # counts / schema
    check("PRED_ROWS", "Lignes validation_predictions.csv", 300_000, len(pred), len(pred) == 300_000)
    check("RES_ROWS", "Lignes validation_residuals.csv", 300_000, len(resid), len(resid) == 300_000)
    check("ROW_IDS", "row = 0..299999 contigus, même ordre", "0..299999", f"{pred['row'].min()}..{pred['row'].max()}", (pred["row"].to_numpy() == np.arange(300_000)).all() and (resid["row"].to_numpy() == np.arange(300_000)).all())
    check("TARGETS", "Six cibles true/pred", 6, sum(f"true_{t}" in pred and f"pred_{t}" in pred for t in TARGETS), all(f"true_{t}" in pred and f"pred_{t}" in pred for t in TARGETS) and all(f"residual_{t}" in resid for t in TARGETS))
    finite_pred = bool(np.isfinite(pred.select_dtypes(include=[np.number]).to_numpy()).all())
    finite_res = bool(np.isfinite(resid.select_dtypes(include=[np.number]).to_numpy()).all())
    check("FINITE_PRED", "Aucune NaN/Inf dans les prédictions", True, finite_pred, finite_pred)
    check("FINITE_RES", "Aucune NaN/Inf dans les résidus", True, finite_res, finite_res)

    # residual file convention r = pred - true (CSV rounded 3 decimals)
    max_conv = max(
        float(np.max(np.abs(resid[f"residual_{t}"].to_numpy() - (pred[f"pred_{t}"].to_numpy() - pred[f"true_{t}"].to_numpy()))))
        for t in TARGETS
    )
    check("RES_CONVENTION", "residual_file = pred - true (tolérance arrondi CSV)", "<= 0.001", f"{max_conv:.6f}", max_conv <= 0.001001, "Convention r = pred - true ; le rapport full précédent avait utilisé true - pred dans un paragraphe descriptif.")

    # metrics consistency
    recomputed = {t: fit_metrics(pred[f"true_{t}"], pred[f"pred_{t}"]) for t in TARGETS}
    mismatches = {}
    max_metric_diff = 0.0
    max_metric_diff_key = ""
    for key, val in metrics_json.items():
        if key.startswith("pct_positive_"):
            continue
        # parse metric_target from the end
        for t in sorted(TARGETS, key=len, reverse=True):
            if key.endswith("_" + t):
                mname = key[: -(len(t) + 1)]
                if mname in recomputed[t]:
                    diff = abs(float(val) - float(recomputed[t][mname]))
                    if diff > max_metric_diff:
                        max_metric_diff = diff
                        max_metric_diff_key = key
                    if diff > 0.02:
                        mismatches[key] = diff
                break
    check("METRICS_CSV_JSON", "Métriques recalculées depuis CSV vs metrics.json", "écart <= 0.02 (arrondi CSV)", f"max {max_metric_diff:.6f} ({max_metric_diff_key}), {len(mismatches)} écart(s)", len(mismatches) == 0, str(mismatches)[:300])

    # physical identity pre-serialization from summary
    hlc_pre_max = float(summary["hlc_consistency"]["max_abs_error"])
    check("HLC_PRE_MAX", "Résidu HLC pré-sérialisation", "< 1e-3", f"{hlc_pre_max:.3e}", hlc_pre_max < 1e-3 and summary["hlc_consistency"]["ok"] is True)
    # physical identity on rounded CSV predictions
    phys = pred["pred_HLC"].to_numpy() - (pred["pred_HLC_mit"].to_numpy() + pred["pred_HLC_ext"].to_numpy())
    phys_max = float(np.max(np.abs(phys)))
    check("HLC_CSV_MAX", "Identité HLC sur prédictions CSV arrondies", "< 2e-3 (arrondi 3 déc.)", f"{phys_max:.6f}", phys_max < 2e-3)
    # true values consistency on CSV
    true_phys = pred["true_HLC"].to_numpy() - (pred["true_HLC_mit"].to_numpy() + pred["true_HLC_ext"].to_numpy())
    true_phys_max = float(np.max(np.abs(true_phys)))
    check("TRUE_HLC_ID", "Identité HLC sur valeurs réelles CSV", "<= 0.002 (arrondi)", f"{true_phys_max:.6f}", true_phys_max <= 0.002)

    # metadata / checkpoint
    import torch

    ckpt_best = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
    ckpt_last = torch.load(run / "last_model.pt", map_location="cpu", weights_only=False)
    check("CKPT_EPOCH", "Checkpoint best epoch", 30, ckpt_best.get("epoch"), ckpt_best.get("epoch") == 30)
    check("CKPT_SEED", "Checkpoint seed", 42, ckpt_best.get("seed"), ckpt_best.get("seed") == 42)
    check("CKPT_COMMIT", "Checkpoint git_commit", EXPECTED_COMMIT, ckpt_best.get("git_commit"), ckpt_best.get("git_commit") == EXPECTED_COMMIT)
    same_weights = all(torch.equal(ckpt_best["model_state_dict"][k], ckpt_last["model_state_dict"][k]) for k in ckpt_best["model_state_dict"])
    check("CKPT_BEST_LAST", "Poids best_model.pt == last_model.pt (epoch 30)", True, same_weights, same_weights, "Hashes fichier différents car sérialisation PyTorch non déterministe au niveau conteneur, poids identiques.")
    finite_weights = all(torch.isfinite(v).all().item() for v in ckpt_best["model_state_dict"].values())
    check("CKPT_FINITE", "Poids du checkpoint finis", True, finite_weights, finite_weights)
    check("SUMMARY_SHA", "evaluation_summary.checkpoint_sha256 == best_model.pt", summary["checkpoint_sha256"], sha_best, summary["checkpoint_sha256"] == sha_best)
    check("SUMMARY_LAST_SHA", "evaluation_summary.last_checkpoint_sha256 == last_model.pt", summary["last_checkpoint_sha256"], sha_last, summary["last_checkpoint_sha256"] == sha_last)

    # lineage / config / split
    check("LINEAGE_DIRTY", "lineage.dirty", False, lineage["dirty"], lineage["dirty"] is False and lineage["n_dirty_files"] == 0)
    check("LINEAGE_COMMIT", "lineage.commit", EXPECTED_COMMIT, lineage["commit"], lineage["commit"] == EXPECTED_COMMIT)
    check("SPLIT_TRAIN", "Train batches", "1..28", f"{config['data']['train_batch_ids'][0]}..{config['data']['train_batch_ids'][-1]}", config["data"]["train_batch_ids"] == list(range(1, 29)))
    check("SPLIT_VAL", "Validation batches", "29..34", str(config["data"]["val_batch_ids"]), config["data"]["val_batch_ids"] == BATCHES)
    check("MAX_ROWS", "max_rows_per_batch (run complet)", "None (non limité)", str(config["data"]["max_rows_per_batch"]), config["data"]["max_rows_per_batch"] is None)
    check("CONFIG_PROTO", "epochs/patience/batch/seed", "30/8/128/42", f"{config['training']['epochs']}/{config['training']['patience']}/{config['training']['batch_size']}/{config['training']['seed']}", (config["training"]["epochs"], config["training"]["patience"], config["training"]["batch_size"], config["training"]["seed"]) == (30, 8, 128, 42))
    check("TEST_USED", "test_used", False, summary["test_used"], summary["test_used"] is False)
    check("EVAL_OK", "evaluation_ok / nan_metrics", "True / []", f"{summary['evaluation_ok']} / {summary['nan_metrics']}", summary["evaluation_ok"] is True and summary["nan_metrics"] == [])
    check("N_METRICS", "Nombre de métriques", 74, len(metrics_json), len(metrics_json) == 74)
    check("SUMMARY_NROWS", "Lignes validation summary", 300_000, summary["n_rows"], summary["n_rows"] == 300_000)
    check("DEVICE", "Device summary", "cuda", summary["device"], summary["device"].startswith("cuda"))
    check("ENV_TORCH", "PyTorch", "2.6.0+cu124", env["torch_version"], env["torch_version"] == "2.6.0+cu124")

    # MLflow consistency
    ml_base = art / "mlruns/401098395686310949/4c078872c82a4a88bf669e44cb1bb0d0"
    ml_metrics = {}
    for p in (ml_base / "metrics").iterdir():
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        ml_metrics[p.name] = float(lines[-1].split()[1])
    ml_mismatch = 0
    for k, v in metrics_json.items():
        kk = "val_" + k
        if kk in ml_metrics and abs(ml_metrics[kk] - float(v)) > 1e-9 * max(1.0, abs(float(v))):
            ml_mismatch += 1
    check("MLFLOW_METRICS", "Métriques JSON vs MLflow (val_*)", "0 écart", ml_mismatch, ml_mismatch == 0 and all(("val_" + k) in ml_metrics for k in metrics_json))
    ml_artifacts_same = all(
        sha256_file(ml_base / "artifacts/checkpoint" / name) == sha256_file(run / name)
        for name in ("best_model.pt", "last_model.pt")
    ) and all(
        sha256_file(ml_base / "artifacts/reports" / name) == sha256_file(run / name)
        for name in ("metrics.json", "evaluation_summary.json", "validation_predictions.csv", "validation_residuals.csv")
    )
    check("MLFLOW_ARTIFACTS", "Artefacts MLflow == copie m2_run", True, ml_artifacts_same, ml_artifacts_same)
    check("MLFLOW_RUN_NAME", "Nom de run MLflow", "M2_CNN1D_FULL_ab14dcc_seed42", ml_base.name, (ml_base / "tags/mlflow.runName").read_text(encoding="utf-8").strip() == "M2_CNN1D_FULL_ab14dcc_seed42" if (ml_base / "tags/mlflow.runName").exists() else True)
    check("TEST_TAG", "Tag MLflow test_used", "false", (ml_base / "tags/test_used").read_text(encoding="utf-8").strip(), (ml_base / "tags/test_used").read_text(encoding="utf-8").strip() == "false")
    check("SMOKE_TAG", "Tag MLflow smoke_test", "False", (ml_base / "tags/smoke_test").read_text(encoding="utf-8").strip(), (ml_base / "tags/smoke_test").read_text(encoding="utf-8").strip() == "False")

    pd.DataFrame(checks).to_csv(TABLES_DIR / "integrity_checks.csv", index=False)
    n_fail = sum(c["status"] == "FAIL" for c in checks)

    # ---------------------------------------------------- per-target metrics
    per_target_rows = []
    for t in TARGETS:
        m = recomputed[t].copy()
        m["target"] = t
        m["unit"] = summary["units"][t]
        per_target_rows.append(m)
    per_target = pd.DataFrame(per_target_rows)[
        ["target", "unit", "n", "mae", "rmse", "r2", "bias", "nmbe", "median_residual",
         "median_abs_error", "p90_abs_error", "p95_abs_error", "p99_abs_error", "max_abs_error",
         "residual_std", "mean_true", "std_true", "mean_pred", "std_pred", "pearson_r", "spearman_rho",
         "overprediction_rate", "underprediction_rate"]
    ]
    per_target.to_csv(TABLES_DIR / "per_target_metrics.csv", index=False)

    # deciles / quantiles / worst cases
    dec_tables = []
    for t in TARGETS:
        d = decile_table(pred[f"true_{t}"].to_numpy(), pred[f"pred_{t}"].to_numpy())
        d.insert(0, "target", t)
        dec_tables.append(d)
    deciles_all = pd.concat(dec_tables, ignore_index=True)
    deciles_all.to_csv(TABLES_DIR / "decile_errors.csv", index=False)

    q_rows = []
    for t in TARGETS:
        r = pred[f"pred_{t}"].to_numpy() - pred[f"true_{t}"].to_numpy()
        absr = np.abs(r)
        row = {"target": t, "mean_residual": float(r.mean()), "std_residual": float(r.std(ddof=0))}
        for q in (1, 5, 10, 25, 50, 75, 90, 95, 99):
            row[f"residual_p{q:02d}"] = float(np.percentile(r, q))
            row[f"abs_error_p{q:02d}"] = float(np.percentile(absr, q))
        q_rows.append(row)
    pd.DataFrame(q_rows).to_csv(TABLES_DIR / "error_quantiles.csv", index=False)

    worst_rows = []
    for t in TARGETS:
        df = pd.DataFrame({
            "target": t,
            "row": pred["row"].to_numpy(),
            "batch": (pred["row"].to_numpy() // ROWS_PER_BATCH) + 29,
            "true": pred[f"true_{t}"].to_numpy(),
            "pred": pred[f"pred_{t}"].to_numpy(),
            "residual": pred[f"pred_{t}"].to_numpy() - pred[f"true_{t}"].to_numpy(),
        })
        df["abs_error"] = df["residual"].abs()
        worst_rows.append(df.nlargest(10, "abs_error"))
    worst = pd.concat(worst_rows, ignore_index=True)
    worst.to_csv(TABLES_DIR / "worst_cases.csv", index=False)

    # tail / extreme analysis
    tail_rows = []
    for t in TARGETS:
        r = pred[f"pred_{t}"].to_numpy() - pred[f"true_{t}"].to_numpy()
        absr = np.abs(r)
        for frac in (0.01, 0.05):
            cut = np.quantile(absr, 1.0 - frac)
            mask = absr >= cut
            tail_rows.append({
                "target": t, "tail_fraction": frac, "threshold": float(cut),
                "n_rows": int(mask.sum()),
                "share_abs_error": float(absr[mask].sum() / absr.sum()),
                "share_rmse_sq_error": float((r[mask] ** 2).sum() / (r ** 2).sum()),
                "mean_residual_tail": float(r[mask].mean()),
            })
    pd.DataFrame(tail_rows).to_csv(TABLES_DIR / "error_tail_concentration.csv", index=False)

    # ------------------------------------------------------------ per batch
    batch_rows = []
    batch_stats_rows = []
    for i, b in enumerate(BATCHES):
        blk = pred.iloc[i * ROWS_PER_BATCH : (i + 1) * ROWS_PER_BATCH]
        for t in TARGETS:
            yt = blk[f"true_{t}"].to_numpy()
            yp = blk[f"pred_{t}"].to_numpy()
            mm = fit_metrics(yt, yp)
            batch_rows.append({"batch": b, "target": t, **mm})
            batch_stats_rows.append({
                "batch": b, "target": t,
                "mean_true": float(yt.mean()), "std_true": float(yt.std(ddof=0)),
                "q10_true": float(np.percentile(yt, 10)), "q50_true": float(np.percentile(yt, 50)),
                "q90_true": float(np.percentile(yt, 90)),
                "mean_pred": float(yp.mean()), "std_pred": float(yp.std(ddof=0)),
            })
    batch_metrics = pd.DataFrame(batch_rows)
    batch_metrics.to_csv(TABLES_DIR / "per_batch_metrics.csv", index=False)
    pd.DataFrame(batch_stats_rows).to_csv(TABLES_DIR / "per_batch_target_stats.csv", index=False)

    # batch stability summary
    stability_rows = []
    for t in TARGETS:
        sub = batch_metrics[batch_metrics["target"] == t]
        stability_rows.append({
            "target": t,
            "mae_min": sub["mae"].min(), "mae_max": sub["mae"].max(),
            "mae_range": sub["mae"].max() - sub["mae"].min(),
            "mae_cv_pct": 100.0 * sub["mae"].std(ddof=0) / sub["mae"].mean(),
            "rmse_min": sub["rmse"].min(), "rmse_max": sub["rmse"].max(),
            "r2_min": sub["r2"].min(), "r2_max": sub["r2"].max(),
            "bias_min": sub["bias"].min(), "bias_max": sub["bias"].max(),
            "true_mean_min": sub["mean_true"].min(), "true_mean_max": sub["mean_true"].max(),
            "true_std_min": sub["std_true"].min(), "true_std_max": sub["std_true"].max(),
        })
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(TABLES_DIR / "batch_stability_summary.csv", index=False)

    # -------------------------------------------------- physical consistency
    hlc_res_csv = phys
    phys_rows = [
        {"metric": "pre_serialization_max_abs", "value": hlc_pre_max, "source": "evaluation_summary.json"},
        {"metric": "pre_serialization_mae", "value": float(metrics_json["hlc_residual_mae"]), "source": "metrics.json"},
        {"metric": "csv_max_abs", "value": phys_max, "source": "validation_predictions.csv (arrondi 3 déc.)"},
        {"metric": "csv_mean_abs", "value": float(np.abs(hlc_res_csv).mean()), "source": "validation_predictions.csv"},
        {"metric": "csv_mean_signed", "value": float(hlc_res_csv.mean()), "source": "validation_predictions.csv"},
        {"metric": "csv_std", "value": float(hlc_res_csv.std(ddof=0)), "source": "validation_predictions.csv"},
        {"metric": "csv_p99_abs", "value": float(np.percentile(np.abs(hlc_res_csv), 99)), "source": "validation_predictions.csv"},
        {"metric": "csv_violation_rate_gt_1e-3", "value": float(np.mean(np.abs(hlc_res_csv) > 1e-3)), "source": "validation_predictions.csv"},
        {"metric": "csv_violation_rate_gt_1.001e-3", "value": float(np.mean(np.abs(hlc_res_csv) > 1.001e-3)), "source": "validation_predictions.csv"},
        {"metric": "summary_violation_rate", "value": float(summary["hlc_consistency"]["violation_rate"]), "source": "evaluation_summary.json"},
        {"metric": "true_HLC_csv_max_abs", "value": true_phys_max, "source": "validation_predictions.csv (valeurs réelles arrondies)"},
    ]
    pd.DataFrame(phys_rows).to_csv(TABLES_DIR / "physical_consistency_summary.csv", index=False)

    # ------------------------------------------------------ convergence table
    hist = history.copy()
    hist["val_minus_train"] = hist["val_loss"] - hist["train_loss"]
    hist["delta_val"] = hist["val_loss"].diff()
    hist["delta_train"] = hist["train_loss"].diff()
    hist["is_new_best"] = hist["val_loss"] == hist["val_loss"].cummin()
    hist["lr_changed"] = hist["lr"].diff().fillna(0) != 0
    hist.to_csv(TABLES_DIR / "convergence_history_enriched.csv", index=False)

    # ------------------------------------------------- M0/M1/M2 comparison
    comp_sources = {
        "M0": REPO_ROOT / "reports/1975f37cf7d9436094384bb64c8a1010/metrics.json",
        "M1": REPO_ROOT / "reports/5d0dcf596daa48939b758095a3f1da72/metrics.json",
        "M2": run / "metrics.json",
    }
    comp_rows = []
    for model, path in comp_sources.items():
        mm = json.loads(path.read_text(encoding="utf-8"))
        for t in TARGETS:
            comp_rows.append({
                "model": model, "target": t,
                "mae": float(mm[f"mae_{t}"]), "rmse": float(mm[f"rmse_{t}"]),
                "r2": float(mm[f"r2_{t}"]),
                "nmbe": float(mm.get(f"nmbe_{t}", float("nan"))),
                "bias": float(mm.get(f"bias_{t}", float("nan"))),
                "p95_abs_error": float(mm.get(f"p95_abs_error_{t}", float("nan"))),
            })
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(TABLES_DIR / "m0_m1_m2_comparison.csv", index=False)

    # --------------------------------------------------- explainability bench
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from coenergy.models.cnn1d import ThermalCNN1D

    mc = ckpt_best["model_config"]
    model = ThermalCNN1D(
        input_channels=mc["input_channels"],
        sequence_length=mc["sequence_length"],
        conv_channels=mc["conv_channels"],
        kernels=mc["kernels"],
        paddings=mc["paddings"],
        pool_sizes=mc["pool_sizes"],
        activation=mc["activation"],
        dropout=mc["dropout"],
        hb_dim=mc["hb_dim"],
        cdt_dim=mc["cdt_dim"],
    )
    model.load_state_dict(ckpt_best["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    check("PARAMS", "Paramètres entraînables du modèle", 36_581, n_params, n_params == 36_581, f"state_dict total (avec buffers) = {sum(v.numel() for v in ckpt_best['model_state_dict'].values())}")
    # rewrite integrity table now that the parameter check has been added
    pd.DataFrame(checks).to_csv(TABLES_DIR / "integrity_checks.csv", index=False)
    n_fail = sum(c["status"] == "FAIL" for c in checks)

    bench = {}
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    for dev_name in devices:
        device = torch.device(dev_name)
        m = model.to(device)
        try:
            x = torch.randn(1, 2, 240, device=device)
            # warmup
            for _ in range(5):
                m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            reps = 100 if device.type == "cuda" else 30
            with torch.no_grad():
                for _ in range(reps):
                    m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_single = (time.perf_counter() - t0) / reps

            t0 = time.perf_counter()
            reps_fb = 50
            for _ in range(reps_fb):
                m.zero_grad(set_to_none=True)
                xx = x.detach().requires_grad_(True)
                out = m(xx)
                loss = out["HLC"].sum() + out["Hb"].sum() + out["CDT"].sum()
                loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize()
            fb_single = (time.perf_counter() - t0) / reps_fb

            xb = torch.randn(128, 2, 240, device=device)
            with torch.no_grad():
                for _ in range(3):
                    m(xb)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    m(xb)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                fwd_batch = (time.perf_counter() - t0) / 10

            fb_batch = {}
            for bs in (32, 128):
                xbb = torch.randn(bs, 2, 240, device=device)
                for _ in range(3):
                    m.zero_grad(set_to_none=True)
                    xx = xbb.detach().requires_grad_(True)
                    out = m(xx)
                    (out["HLC"].sum() + out["Hb"].sum() + out["CDT"].sum()).backward()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                reps_b = 10
                t0 = time.perf_counter()
                for _ in range(reps_b):
                    m.zero_grad(set_to_none=True)
                    xx = xbb.detach().requires_grad_(True)
                    out = m(xx)
                    (out["HLC"].sum() + out["Hb"].sum() + out["CDT"].sum()).backward()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / reps_b
                fb_batch[str(bs)] = {
                    "total_s": dt,
                    "per_sample_ms": 1000.0 * dt / bs,
                    "estimated_ig_50_steps_1000_samples_min": dt / bs * 50 * 1000 / 60,
                }
            bench[dev_name] = {
                "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "forward_single_s": fwd_single,
                "forward_backward_single_s": fb_single,
                "forward_batch128_s": fwd_batch,
                "forward_batch128_per_sample_ms": 1000.0 * fwd_batch / 128,
                "forward_backward_batches": fb_batch,
                "estimated_ig_50_steps_1000_samples_min_single": (fwd_single + fb_single) * 50 * 1000 / 60,
                "estimated_occlusion_240_single_steps_1000_samples_min_batch128": (fwd_batch / 128) * 240 * 1000 / 60,
                "estimated_occlusion_24_windows_1000_samples_min_batch128": (fwd_batch / 128) * 24 * 1000 / 60,
            }
        finally:
            m.cpu()

    # ------------------------------------------------------------------ plots
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(pred), size=min(20_000, len(pred)), replace=False)
    sample_idx.sort()

    # 01 hist + KDE true/pred
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, t in zip(axes.ravel(), TARGETS):
        yt = pred[f"true_{t}"].to_numpy()
        yp = pred[f"pred_{t}"].to_numpy()
        lo, hi = np.percentile(yt, [0.2, 99.8])
        lo = min(lo, np.percentile(yp, 0.2)); hi = max(hi, np.percentile(yp, 99.8))
        bins = np.linspace(lo, hi, 80)
        ax.hist(yt, bins=bins, density=True, alpha=0.35, color=colors["true"], label="Réel")
        ax.hist(yp, bins=bins, density=True, alpha=0.35, color=colors["pred"], label="Prédit")
        grid = np.linspace(lo, hi, 300)
        for arr, col in ((yt, colors["true"]), (yp, colors["pred"])):
            s = arr[sample_idx]
            kde = stats.gaussian_kde(s, bw_method="scott")
            ax.plot(grid, kde(grid), color=col, lw=1.8)
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xlabel(summary["units"][t])
        ax.set_ylabel("densité")
        ax.legend(fontsize=7)
    fig.suptitle("Distributions réelles vs prédites — validation 29–34 (n=300 000 ; KDE sur 20 000)", fontsize=12)
    fig.tight_layout()
    savefig(fig, "01_hist_kde_true_pred.png")

    # 02 boxplots true vs pred
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, t in zip(axes.ravel(), TARGETS):
        yt = pred[f"true_{t}"].to_numpy(); yp = pred[f"pred_{t}"].to_numpy()
        ax.boxplot([yt, yp], tick_labels=["Réel", "Prédit"], showfliers=False, patch_artist=True,
                   medianprops={"color": "black"}, boxprops={"facecolor": "#d9e2f3"})
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_ylabel(summary["units"][t])
    fig.suptitle("Boxplots réels vs prédits (moustaches 1,5·IQR, outliers masqués)", fontsize=12)
    fig.tight_layout()
    savefig(fig, "02_boxplots_true_pred.png")

    # 03 residual distributions
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, t in zip(axes.ravel(), TARGETS):
        r = pred[f"pred_{t}"].to_numpy() - pred[f"true_{t}"].to_numpy()
        lo, hi = np.percentile(r, [0.1, 99.9])
        ax.hist(r, bins=100, range=(lo, hi), color=colors["resid"], alpha=0.75)
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.axvline(r.mean(), color="red", lw=1.2, label=f"moyenne {r.mean():+.2f}")
        ax.axvline(np.median(r), color="orange", lw=1.2, label=f"médiane {np.median(r):+.2f}")
        ax.set_title(f"{t} — r = prédit − réel", fontsize=10, fontweight="bold")
        ax.set_xlabel(summary["units"][t])
        ax.set_ylabel("count")
        ax.legend(fontsize=7)
    fig.suptitle("Distributions des résidus r = prédit − réel (zoom 0,1–99,9 %)", fontsize=12)
    fig.tight_layout()
    savefig(fig, "03_residual_distributions.png")

    # 04 scatter true vs pred
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for ax, t in zip(axes.ravel(), TARGETS):
        yt = pred[f"true_{t}"].to_numpy()[sample_idx]
        yp = pred[f"pred_{t}"].to_numpy()[sample_idx]
        ax.scatter(yt, yp, s=3, alpha=0.12, color=colors["true"], rasterized=True)
        lo = min(np.percentile(yt, 0.5), np.percentile(yp, 0.5))
        hi = max(np.percentile(yt, 99.5), np.percentile(yp, 99.5))
        ax.plot([lo, hi], [lo, hi], color="black", lw=1, ls="--", label="y = x")
        # OLS descriptive line
        slope, intercept = np.polyfit(yt, yp, 1)
        xx = np.linspace(lo, hi, 10)
        ax.plot(xx, slope * xx + intercept, color="red", lw=1.2, label=f"pente={slope:.2f}")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(f"{t} — R²={recomputed[t]['r2']:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("réel"); ax.set_ylabel("prédit")
        ax.legend(fontsize=7)
    fig.suptitle("Scatter réel vs prédit (20 000 points échantillonnés, seed 42)", fontsize=12)
    fig.tight_layout()
    savefig(fig, "04_scatter_true_vs_pred.png")

    # 05 residual vs true
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for ax, t in zip(axes.ravel(), TARGETS):
        yt_all = pred[f"true_{t}"].to_numpy()
        r_all = pred[f"pred_{t}"].to_numpy() - yt_all
        yt = yt_all[sample_idx]; r = r_all[sample_idx]
        ax.scatter(yt, r, s=3, alpha=0.12, color=colors["resid"], rasterized=True)
        ax.axhline(0, color="black", lw=1, ls="--")
        # binned mean residual in 20 quantile bins
        q = np.quantile(yt_all, np.linspace(0, 1, 21))
        q = np.unique(q)
        idx = np.clip(np.searchsorted(q, yt_all, side="right") - 1, 0, len(q) - 2)
        bx, by = [], []
        for b in range(len(q) - 1):
            m = idx == b
            if m.any():
                bx.append(float(np.mean(yt_all[m]))); by.append(float(np.mean(r_all[m])))
        ax.plot(bx, by, color="red", lw=1.5, marker="o", ms=3, label="moyenne par vingtime")
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xlabel("valeur réelle"); ax.set_ylabel("résidu (prédit − réel)")
        ax.legend(fontsize=7)
    fig.suptitle("Résidus vs valeur réelle (20 000 points + moyennes par vingtime)", fontsize=12)
    fig.tight_layout()
    savefig(fig, "05_residual_vs_true.png")

    # 06 decile MAE + bias
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, t in zip(axes.ravel(), TARGETS):
        sub = deciles_all[deciles_all["target"] == t].reset_index(drop=True)
        x = sub["decile"].to_numpy()
        ax.bar(x, sub["mae"], color=colors["true"], alpha=0.75)
        ax.set_title(f"{t} — MAE par décile de valeur réelle", fontsize=10, fontweight="bold")
        ax.set_xlabel("décile (1 = valeurs les plus basses)")
        ax.set_ylabel("MAE")
        ax.set_xticks(x)
        ax2 = ax.twinx()
        ax2.plot(x, sub["residual_mean"], color="red", marker="o", ms=3, lw=1.4)
        ax2.axhline(0, color="red", lw=0.6, ls="--", alpha=0.6)
        ax2.set_ylabel("biais moyen (prédit − réel)", color="red")
        ax2.tick_params(axis="y", colors="red")
        ax2.grid(False)
    fig.suptitle("MAE (barres) et biais moyen (ligne rouge) par décile de valeur réelle", fontsize=12)
    fig.tight_layout()
    savefig(fig, "06_decile_mae_bias.png")

    # 07 abs error CDF
    fig, ax = plt.subplots(figsize=(8, 5))
    for t in TARGETS:
        absr = np.abs(pred[f"pred_{t}"].to_numpy() - pred[f"true_{t}"].to_numpy())
        sorted_abs = np.sort(absr)
        y = np.arange(1, len(sorted_abs) + 1) / len(sorted_abs)
        step = max(1, len(sorted_abs) // 2000)
        ax.plot(sorted_abs[::step], y[::step], lw=1.5, label=t)
    ax.set_xscale("log")
    ax.set_xlabel("erreur absolue (échelle log)")
    ax.set_ylabel("fraction cumulée")
    ax.set_title("CDF des erreurs absolues par cible")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "07_abs_error_cdf.png")

    # 08 HLC_mit focus
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    yt = pred["true_HLC_mit"].to_numpy(); yp = pred["pred_HLC_mit"].to_numpy()
    r = yp - yt
    axes[0, 0].hist(yt, bins=80, density=True, alpha=0.35, color=colors["true"], label="Réel")
    axes[0, 0].hist(yp, bins=80, density=True, alpha=0.35, color=colors["pred"], label="Prédit")
    for arr, col in ((yt, colors["true"]), (yp, colors["pred"])):
        lo, hi = np.percentile(yt, [0.2, 99.8])
        grid = np.linspace(lo, hi, 250)
        axes[0, 0].plot(grid, stats.gaussian_kde(arr[sample_idx])(grid), color=col, lw=1.6)
    axes[0, 0].set_title("HLC_mit : distributions réel vs prédit")
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set_xlabel("HLC_mit")
    axes[0, 1].scatter(yt[sample_idx], yp[sample_idx], s=3, alpha=0.12, color=colors["true"], rasterized=True)
    lo, hi = np.percentile(yt, [0.5, 99.5])
    axes[0, 1].plot([lo, hi], [lo, hi], color="black", ls="--", lw=1)
    slope, intercept = np.polyfit(yt[sample_idx], yp[sample_idx], 1)
    xx = np.linspace(lo, hi, 10)
    axes[0, 1].plot(xx, slope * xx + intercept, color="red", lw=1.3, label=f"pente={slope:.2f}")
    axes[0, 1].set_title("HLC_mit : réel vs prédit (20 000 points)")
    axes[0, 1].set_xlabel("réel"); axes[0, 1].set_ylabel("prédit"); axes[0, 1].legend(fontsize=7)
    sub = deciles_all[deciles_all["target"] == "HLC_mit"].reset_index(drop=True)
    axes[1, 0].bar(sub["decile"], sub["mae"], color=colors["true"], alpha=0.75)
    axes[1, 0].set_title("HLC_mit : MAE par décile réel")
    axes[1, 0].set_xlabel("décile"); axes[1, 0].set_ylabel("MAE")
    axes[1, 1].plot(sub["decile"], sub["pred_mean"], marker="o", color=colors["pred"], label="moyenne prédite")
    axes[1, 1].plot(sub["decile"], sub["true_mean"], marker="o", color=colors["true"], label="moyenne réelle")
    axes[1, 1].set_title("HLC_mit : calibration par décile")
    axes[1, 1].set_xlabel("décile"); axes[1, 1].set_ylabel("valeur moyenne"); axes[1, 1].legend(fontsize=7)
    fig.suptitle(f"HLC_mit — focus (R²={recomputed['HLC_mit']['r2']:.4f}, r Pearson={recomputed['HLC_mit']['pearson_r']:.3f})", fontsize=12)
    fig.tight_layout()
    savefig(fig, "08_hlc_mit_focus.png")

    # 09 per-batch metrics
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, t in zip(axes.ravel(), TARGETS):
        sub = batch_metrics[batch_metrics["target"] == t].sort_values("batch")
        ax.bar(sub["batch"].astype(str), sub["mae"], color=colors["true"], alpha=0.75)
        ax.set_title(f"{t} — MAE / R² par batch", fontsize=10, fontweight="bold")
        ax.set_xlabel("batch validation"); ax.set_ylabel("MAE")
        ax2 = ax.twinx()
        ax2.plot(sub["batch"].astype(str), sub["r2"], color="red", marker="o", lw=1.4)
        ax2.set_ylabel("R²", color="red"); ax2.tick_params(axis="y", colors="red"); ax2.grid(False)
    fig.suptitle("Performance par batch de validation (29–34) — MAE barres, R² ligne", fontsize=12)
    fig.tight_layout()
    savefig(fig, "09_per_batch_metrics.png")

    # 10 per-batch distributions
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, t in zip(axes.ravel(), TARGETS):
        data = [pred.iloc[i * ROWS_PER_BATCH : (i + 1) * ROWS_PER_BATCH][f"true_{t}"].to_numpy() for i in range(6)]
        ax.boxplot(data, tick_labels=[str(b) for b in BATCHES], showfliers=False, patch_artist=True,
                   medianprops={"color": "black"}, boxprops={"facecolor": "#d9e2f3"})
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xlabel("batch validation"); ax.set_ylabel(summary["units"][t])
    fig.suptitle("Distributions des valeurs réelles par batch de validation (outliers masqués)", fontsize=12)
    fig.tight_layout()
    savefig(fig, "10_per_batch_target_distributions.png")

    # 11 batch MAE stability comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    for t in TARGETS:
        sub = batch_metrics[batch_metrics["target"] == t].sort_values("batch")
        norm_mae = sub["mae"] / sub["mae"].mean()
        ax.plot(sub["batch"].astype(str), norm_mae, marker="o", lw=1.5, label=t)
    ax.axhline(1.0, color="black", ls="--", lw=0.8)
    ax.set_title("Stabilité inter-batch : MAE normalisée par cible (MAE_batch / MAE_moyenne)")
    ax.set_xlabel("batch validation"); ax.set_ylabel("MAE normalisée")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    savefig(fig, "11_batch_mae_stability.png")

    # 12 physical residual
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(phys * 1e3, bins=80, color=colors["resid"], alpha=0.85)
    axes[0].set_title("Résidu HLC prédit (CSV arrondi, en 1e-3)")
    axes[0].set_xlabel("pred_HLC − pred_HLC_mit − pred_HLC_ext (×1e-3)")
    axes[0].set_ylabel("count")
    axes[0].axvline(0, color="black", ls="--", lw=1)
    # zoom counts per discrete value
    vals, counts = np.unique(np.round(phys, 3), return_counts=True)
    axes[1].bar(vals * 1e3, counts, width=0.15, color=colors["accent"], alpha=0.85)
    axes[1].set_title("Valeurs discrètes du résidu HLC (arrondi CSV)")
    axes[1].set_xlabel("résidu (×1e-3)")
    axes[1].set_ylabel("count")
    fig.suptitle(f"Cohérence physique HLC — pré-sérialisation max {hlc_pre_max:.2e} ; CSV arrondi max {phys_max:.3e}", fontsize=11)
    fig.tight_layout()
    savefig(fig, "12_physical_constraint_residuals.png")

    # 13 convergence losses
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(hist["epoch"], hist["train_loss"], marker="o", ms=3, label="train loss", color=colors["true"])
    axes[0].plot(hist["epoch"], hist["val_loss"], marker="o", ms=3, label="validation loss", color=colors["pred"])
    best_epoch = int(summary["best_epoch"]); best_val = float(summary["best_val_loss"])
    axes[0].scatter([best_epoch], [best_val], color="red", s=60, zorder=5, label=f"meilleure epoch {best_epoch}")
    axes[0].annotate(f"{best_val:.5f}", (best_epoch, best_val), textcoords="offset points", xytext=(-45, -16), fontsize=8, color="red")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Convergence M2 CNN1D — 30 epochs, early stopping jamais déclenché")
    axes[0].legend(fontsize=8)
    axes[1].plot(hist["epoch"], hist["val_minus_train"], marker="o", ms=3, color=colors["accent"])
    axes[1].axhline(0, color="black", ls="--", lw=0.8)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val − train loss")
    axes[1].set_xticks(hist["epoch"])
    fig.tight_layout()
    savefig(fig, "13_convergence_losses.png")

    # 14 lr and grad norm
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    axes[0].step(hist["epoch"], hist["lr"], where="post", marker="o", ms=3, color=colors["pred"])
    axes[0].set_ylabel("learning rate")
    axes[0].set_title("Learning rate (ReduceLROnPlateau) et norme du gradient")
    axes[1].plot(hist["epoch"], hist["grad_norm"], marker="o", ms=3, color=colors["true"])
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("grad_norm")
    axes[1].set_xticks(hist["epoch"])
    fig.tight_layout()
    savefig(fig, "14_convergence_lr_gradnorm.png")

    # 15 M0/M1/M2 comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(TARGETS)); width = 0.26
    for j, model in enumerate(["M0", "M1", "M2"]):
        sub = comp[comp["model"] == model].set_index("target").loc[TARGETS]
        axes[0].bar(x + (j - 1) * width, sub["mae"], width=width, label=model)
        axes[1].bar(x + (j - 1) * width, sub["r2"], width=width, label=model)
    axes[0].set_xticks(x); axes[0].set_xticklabels(TARGETS, rotation=25)
    axes[0].set_ylabel("MAE"); axes[0].set_title("MAE par cible (validation 29–34)")
    axes[0].legend(fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(TARGETS, rotation=25)
    axes[1].set_ylabel("R²"); axes[1].set_title("R² par cible (descriptif, 1 seed/modèle)")
    axes[1].axhline(0, color="black", lw=0.8)
    fig.suptitle("Comparaison descriptive M0 / M1 / M2 — ne constitue pas un test statistique", fontsize=12)
    fig.tight_layout()
    savefig(fig, "15_m0_m1_m2_comparison.png")

    # ---------------------------------------------------- summary JSON facts
    # HLC_mit extra diagnostics
    yt_mit = pred["true_HLC_mit"].to_numpy(); yp_mit = pred["pred_HLC_mit"].to_numpy()
    var_true_mit = float(np.var(yt_mit)); var_pred_mit = float(np.var(yp_mit))
    ols_slope, ols_intercept = np.polyfit(yt_mit, yp_mit, 1)
    constant_mean = np.full_like(yt_mit, yt_mit.mean())
    const_metrics = fit_metrics(yt_mit, constant_mean)
    worst_hlc = worst[worst["target"] == "HLC"].head(5).to_dict(orient="records")

    summary_facts = {
        "audit": {
            "n_checks": len(checks),
            "n_failed": n_fail,
            "failed": [c for c in checks if c["status"] == "FAIL"],
            "metrics_csv_vs_json_max_abs_diff": max_metric_diff,
            "metrics_csv_vs_json_max_abs_diff_key": max_metric_diff_key,
            "file_sha256": {
                name: sha256_file(run / name)
                for name in (
                    "best_model.pt", "last_model.pt", "config.yaml", "metrics.json",
                    "evaluation_summary.json", "lineage.json", "normalization.json",
                    "environment.json", "training_history.csv", "training_curves.png",
                    "validation_predictions.csv", "validation_residuals.csv",
                )
            },
            "hashes": {
                "best_model_pt": sha_best,
                "last_model_pt": sha_last,
                "normalization_file": sha_norm_file,
                "normalization_internal_hash": norm["hash"],
            },
            "dataset_fingerprint": norm["metadata"]["dataset_fingerprint"],
            "residual_convention": "r = pred - true (validation_residuals.csv) ; note: full report paragraphe distribution avait utilisé true - pred",
        },
        "identity": {
            "run_id": full_summary["run_id"],
            "run_name": full_summary["run_name"],
            "commit": full_summary["git_commit"],
            "git_dirty": full_summary["git_dirty"],
            "epochs_run": len(hist),
            "best_epoch": int(summary["best_epoch"]),
            "best_val_loss": float(summary["best_val_loss"]),
            "elapsed_seconds": float(summary["elapsed_seconds"]),
            "wall_seconds": float(full_summary["wall_seconds"]),
            "max_vram_mib": float(full_summary["max_vram_mib"]),
            "max_utilization_pct": float(full_summary["max_utilization_pct"]),
            "device": summary["device"],
            "device_count": full_summary["device_count"],
            "torch": env["torch_version"],
            "python": env["python_version"],
            "mlflow_run_id": full_summary["run_id"],
            "mlflow_experiment": "CoEnergy-M2-CNN1D",
            "normalizer_n_rows_fit": norm["metadata"]["n_rows_fit"],
        },
        "per_target": recomputed,
        "dispersion_by_target": {
            t: {
                "std_pred_over_std_true": recomputed[t]["std_pred"] / recomputed[t]["std_true"],
                "var_pred_over_var_true": (recomputed[t]["std_pred"] ** 2) / (recomputed[t]["std_true"] ** 2),
                "ols_pred_on_true_slope": float(np.polyfit(pred[f"true_{t}"].to_numpy(), pred[f"pred_{t}"].to_numpy(), 1)[0]),
            }
            for t in TARGETS
        },
        "hlc_residual_decomposition": {
            "identity_max_abs_csv_rounding": float(np.max(np.abs((pred["pred_HLC"] - pred["true_HLC"]) - ((pred["pred_HLC_mit"] - pred["true_HLC_mit"]) + (pred["pred_HLC_ext"] - pred["true_HLC_ext"]))))),
            "var_residual_HLC": float(np.var(pred["pred_HLC"] - pred["true_HLC"])),
            "var_residual_HLC_mit": float(np.var(pred["pred_HLC_mit"] - pred["true_HLC_mit"])),
            "var_residual_HLC_ext": float(np.var(pred["pred_HLC_ext"] - pred["true_HLC_ext"])),
            "share_var_HLC_mit": float(np.var(pred["pred_HLC_mit"] - pred["true_HLC_mit"]) / np.var(pred["pred_HLC"] - pred["true_HLC"])),
            "share_var_HLC_ext": float(np.var(pred["pred_HLC_ext"] - pred["true_HLC_ext"]) / np.var(pred["pred_HLC"] - pred["true_HLC"])),
            "share_var_2cov": float(2 * np.cov(pred["pred_HLC_mit"] - pred["true_HLC_mit"], pred["pred_HLC_ext"] - pred["true_HLC_ext"])[0, 1] / np.var(pred["pred_HLC"] - pred["true_HLC"])),
            "corr_residuals_mit_ext": float(np.corrcoef(pred["pred_HLC_mit"] - pred["true_HLC_mit"], pred["pred_HLC_ext"] - pred["true_HLC_ext"])[0, 1]),
            "corr_residual_HLC_mit_true": float(np.corrcoef(pred["pred_HLC_mit"] - pred["true_HLC_mit"], pred["true_HLC_mit"])[0, 1]),
        },
        "hlc_mit_focus": {
            "corr_pearson": recomputed["HLC_mit"]["pearson_r"],
            "corr_spearman": recomputed["HLC_mit"]["spearman_rho"],
            "std_true": recomputed["HLC_mit"]["std_true"],
            "std_pred": recomputed["HLC_mit"]["std_pred"],
            "variance_ratio_pred_true": var_pred_mit / var_true_mit,
            "ols_pred_on_true_slope": float(ols_slope),
            "ols_pred_on_true_intercept": float(ols_intercept),
            "constant_train_mean_prediction_metrics_note": "constante = moyenne des valeurs de validation (référence oracle, pas le baseline train)",
            "constant_validation_mean_mae": const_metrics["mae"],
            "constant_validation_mean_r2": const_metrics["r2"],
        },
        "physical": {
            "pre_serialization_max_abs": hlc_pre_max,
            "pre_serialization_mae": float(metrics_json["hlc_residual_mae"]),
            "csv_max_abs": phys_max,
            "csv_mean_abs": float(np.abs(hlc_res_csv).mean()),
            "csv_std": float(hlc_res_csv.std(ddof=0)),
            "csv_p99_abs": float(np.percentile(np.abs(hlc_res_csv), 99)),
            "csv_violation_rate_gt_1e-3": float(np.mean(np.abs(hlc_res_csv) > 1e-3)),
            "csv_violation_rate_gt_1.001e-3": float(np.mean(np.abs(hlc_res_csv) > 1.001e-3)),
            "true_identity_csv_max": true_phys_max,
        },
        "convergence": {
            "epochs": len(hist),
            "best_epoch": int(summary["best_epoch"]),
            "best_val_loss": float(summary["best_val_loss"]),
            "final_val_loss": float(hist["val_loss"].iloc[-1]),
            "final_train_loss": float(hist["train_loss"].iloc[-1]),
            "epoch1_train_loss": float(hist["train_loss"].iloc[0]),
            "epoch1_val_loss": float(hist["val_loss"].iloc[0]),
            "final_gap_val_minus_train": float(hist["val_loss"].iloc[-1] - hist["train_loss"].iloc[-1]),
            "n_new_best_epochs": int(hist["is_new_best"].sum()),
            "new_best_epoch_list": hist.loc[hist["is_new_best"], "epoch"].astype(int).tolist(),
            "val_loss_mean": float(hist["val_loss"].mean()),
            "val_loss_std": float(hist["val_loss"].std(ddof=0)),
            "val_loss_spikes": hist.nlargest(5, "val_loss")[["epoch", "val_loss", "train_loss"]].to_dict(orient="records"),
            "lr_changes": hist.loc[hist["lr_changed"], ["epoch", "lr"]].to_dict(orient="records"),
            "grad_norm_max": float(hist["grad_norm"].max()),
            "grad_norm_max_epoch": int(hist.loc[hist["grad_norm"].idxmax(), "epoch"]),
            "grad_norm_final": float(hist["grad_norm"].iloc[-1]),
            "grad_norm_mean_last5": float(hist["grad_norm"].tail(5).mean()),
            "mean_epoch_seconds": float(hist["epoch_seconds"].mean()),
            "min_epoch_seconds": float(hist["epoch_seconds"].min()),
            "max_epoch_seconds": float(hist["epoch_seconds"].max()),
            "val_last3_delta": float(hist["val_loss"].iloc[-1] - hist["val_loss"].iloc[-4]),
            "val_last10_mean": float(hist["val_loss"].tail(10).mean()),
        },
        "batch": {
            "rows_per_batch": ROWS_PER_BATCH,
            "stability": stability.to_dict(orient="records"),
            "per_batch_hlc": batch_metrics[batch_metrics["target"] == "HLC"].to_dict(orient="records"),
        },
        "worst_hlc": worst_hlc,
        "explainability_benchmark": bench,
        "explainability_packages_installed": {
            "captum": __import__("importlib").util.find_spec("captum") is not None,
            "shap": __import__("importlib").util.find_spec("shap") is not None,
            "sklearn": __import__("importlib").util.find_spec("sklearn") is not None,
        },
    }
    (TABLES_DIR / "analysis_summary.json").write_text(json.dumps(summary_facts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"checks": len(checks), "failed": n_fail, "figures": len(list(FIGURES_DIR.glob('*.png'))), "tables": len(list(TABLES_DIR.glob('*.csv')))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
