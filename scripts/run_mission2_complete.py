#!/usr/bin/env python
"""Mission 2 complète — analyses A–J et audit de provenance (lecture seule).

Le script consomme la table analytique interne ``140000 × 44`` du run
**M3 GRU** (``6a1a98273fd647479506680ffdc408e9``), produit les analyses A–J,
les tableaux CSV, les figures PNG, l'audit de provenance et les rapports
Markdown/JSON dans un **nouveau** dossier de sortie.

Modes
-----
- Par défaut (``--dry-run``) : vérifie les préconditions et imprime le plan,
  sans aucune écriture.
- ``--execute`` : exécute les analyses réelles et écrit les sorties.

Garde-fous
----------
- Aucun batch 29–34, 35–40 ou test final n'est lu : seules la table analytique
  interne (batches 1–28) et les métadonnées/artefacts de provenance sont lus.
- Refus d'écraser des fichiers existants sauf ``--overwrite`` explicite.
- Aucun réentraînement, aucune sélection de modèle, ``causal_claim=false``.

Codes de sortie : 0 succès, 2 erreur de précondition/validation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from coenergy.evaluation.mission2 import Mission2Error
from coenergy.evaluation.mission2_complete import (
    EXPECTED_PROVENANCE,
    FEATURE_NAMES,
    TARGETS,
    audit_mission2_provenance,
    compact_metrics_json,
    render_complete_report,
    render_provenance_markdown,
    render_recommendations_markdown,
    run_analyses,
    sha256_file,
)


class Mission2CompleteCLIError(RuntimeError):
    """Erreur de précondition ou d'exécution du CLI Mission 2 complète."""


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Objet non sérialisable JSON : {type(value)!r}")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analytic-table",
        type=Path,
        default=PROJECT_ROOT
        / "reports/kaggle/raw/p23_mission2_v6/output/mission2/mission2_analytic_table.parquet",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=PROJECT_ROOT
        / "reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/reports"
        / "6a1a98273fd647479506680ffdc408e9/validation_predictions.csv",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/reports"
        / "6a1a98273fd647479506680ffdc408e9",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/splits/internal_v001.json",
    )
    parser.add_argument(
        "--mission2-readme",
        type=Path,
        default=PROJECT_ROOT / "reports/mission2/README.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001",
    )
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Autorise l'écriture dans un dossier de sortie existant (désactivé par défaut).",
    )
    return parser


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    analytic_table = _resolve(args.analytic_table)
    predictions = _resolve(args.predictions)
    run_dir = _resolve(args.run_dir)
    split_manifest = _resolve(args.split_manifest)
    output_dir = _resolve(args.output_dir)
    for label, path in (
        ("table analytique", analytic_table),
        ("prédictions", predictions),
        ("répertoire du run", run_dir),
        ("manifeste de split", split_manifest),
    ):
        if not path.exists():
            raise Mission2CompleteCLIError(f"{label} introuvable : {path}")
    if args.ridge_alpha <= 0:
        raise Mission2CompleteCLIError("--ridge-alpha doit être strictement positif.")
    existing = []
    if output_dir.exists():
        existing = sorted(
            str(p.relative_to(output_dir))
            for p in output_dir.rglob("*")
            if p.is_file()
        )
        if existing and not args.overwrite:
            raise Mission2CompleteCLIError(
                f"Le dossier de sortie contient déjà {len(existing)} fichier(s) ; "
                "refus d'écraser sans --overwrite : "
                f"{output_dir}"
            )
        if not output_dir.is_dir():
            raise Mission2CompleteCLIError(f"Chemin de sortie non répertoire : {output_dir}")
    return {
        "schema_version": "coenergy_mission2_complete_plan_v1",
        "dry_run": True,
        "analytic_table": str(analytic_table),
        "predictions": str(predictions),
        "run_dir": str(run_dir),
        "split_manifest": str(split_manifest),
        "mission2_readme": str(_resolve(args.mission2_readme)),
        "output_dir": str(output_dir),
        "new_output_directory": not output_dir.exists(),
        "existing_output_files": existing,
        "ridge_alpha": float(args.ridge_alpha),
        "analyses": "A–J",
        "expected_run_id": EXPECTED_PROVENANCE["run_id"],
        "expected_model": EXPECTED_PROVENANCE["model_name"],
        "test_batches_accessed": False,
        "historical_29_34_used_for_selection": False,
        "causal_claim": False,
    }


def _save_figures(analyses: dict[str, Any], figures_dir: Path) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    def _save(fig: plt.Figure, filename: str) -> None:
        path = figures_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        created.append(filename)

    correlations: pd.DataFrame = analyses["correlations"]
    subset = correlations.loc[
        (correlations["response_type"] == "abs_error")
        & (correlations["method"] == "spearman")
    ]
    pivot = subset.pivot(index="feature", columns="target", values="correlation")
    pivot = pivot.reindex(index=list(FEATURE_NAMES), columns=TARGETS)
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    limit = float(np.nanmax(np.abs(pivot.to_numpy(dtype=np.float64)))) or 0.1
    image = ax.imshow(pivot.to_numpy(dtype=np.float64), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(TARGETS)), TARGETS, rotation=35, ha="right")
    ax.set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = float(pivot.iloc[i, j])
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    ax.set_title("Mission 2 — Spearman(feature, abs_error) par cible (n=140000)")
    _save(fig, "fig_01_correlations_abs_error_spearman.png")

    matrices = analyses["error_matrices"]["matrices"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    for axis, key, title in (
        (axes[0], "signed_residual_pearson", "Résidus signés — Pearson"),
        (axes[1], "abs_error_spearman", "Erreurs absolues — Spearman"),
    ):
        matrix = matrices[key].reindex(index=TARGETS, columns=TARGETS)
        values = matrix.to_numpy(dtype=np.float64)
        image = axis.imshow(values, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        axis.set_xticks(range(len(TARGETS)), TARGETS, rotation=40, ha="right")
        axis.set_yticks(range(len(TARGETS)), TARGETS)
        for i in range(len(TARGETS)):
            for j in range(len(TARGETS)):
                axis.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
        axis.set_title(title)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    fig.suptitle("Mission 2 — matrices d'erreurs 6×6 (M3 GRU, interne 1–28)")
    _save(fig, "fig_02_error_matrices_6x6.png")

    quintiles: pd.DataFrame = analyses["quintiles"]
    t_int = quintiles.loc[quintiles["feature"] == "T_int_mean"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    label_order = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    for axis, targets, title in (
        (axes[0], ["HLC", "HLC_mit", "HLC_ext"], "Famille HLC (W/K)"),
        (axes[1], ["tau_b", "tau_n", "tau_inf"], "Famille CDT (h)"),
    ):
        for target in targets:
            series = t_int.loc[t_int["target"] == target].set_index("quintile").reindex(label_order)
            axis.plot(label_order, series["mae"].to_numpy(dtype=np.float64), marker="o", label=target)
        axis.set_title(f"MAE par quintile de T_int_mean — {title}")
        axis.set_xlabel("Quintile de T_int_mean")
        axis.set_ylabel("MAE")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("Mission 2 — erreurs par quintiles de T_int_mean (n=28000/quintile)")
    _save(fig, "fig_03_quintiles_T_int_mean.png")

    batch_metrics: pd.DataFrame = analyses["batch_metrics"]
    pivot_batch = batch_metrics.pivot(index="batch_id", columns="target", values="rel_mae_to_global")
    fig, ax = plt.subplots(figsize=(11.8, 5.0))
    for target in TARGETS:
        ax.plot(
            pivot_batch.index.to_numpy(dtype=np.int64),
            pivot_batch[target].to_numpy(dtype=np.float64),
            marker="o",
            markersize=3,
            label=target,
        )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Batch interne (1–28)")
    ax.set_ylabel("MAE batch / MAE globale")
    ax.set_title("Mission 2 — robustesse inter-batches de la MAE relative")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    _save(fig, "fig_04_batch_relative_mae.png")

    batches: pd.DataFrame = analyses["pareto"]["batches"]
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    non_front = batches.loc[~batches["pareto_front"]]
    front = batches.loc[batches["pareto_front"]]
    ax.scatter(
        non_front["compromise_mean_norm_mae"],
        non_front["worst_norm_mae"],
        color="#7f8c8d",
        label="dominés",
    )
    ax.scatter(
        front["compromise_mean_norm_mae"],
        front["worst_norm_mae"],
        color="#c0392b",
        label="front de Pareto",
        zorder=3,
    )
    for _, row in batches.iterrows():
        ax.annotate(
            str(int(row["batch_id"])),
            (float(row["compromise_mean_norm_mae"]), float(row["worst_norm_mae"])),
            fontsize=7,
            xytext=(2, 2),
            textcoords="offset points",
        )
    ax.set_xlabel("Compromis moyen (moyenne des 6 MAE normalisées)")
    ax.set_ylabel("Pire MAE normalisée parmi les 6 cibles")
    ax.set_title("Mission 2 — compromis multiobjectifs par batch interne")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "fig_05_pareto_batches.png")

    ident = analyses["identifiability"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    x_pos = np.arange(len(TARGETS))
    axes[0].bar(x_pos, ident["r2_prediction"].to_numpy(dtype=np.float64), color="#2980b9")
    axes[0].set_xticks(x_pos, TARGETS, rotation=35, ha="right")
    axes[0].set_ylim(min(0.0, float(ident["r2_prediction"].min()) - 0.05), 1.0)
    axes[0].set_ylabel("R² prédiction (validation interne)")
    axes[0].set_title("Qualité de prédiction M3")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(
        x_pos,
        ident["ridge_linear_predictability_r2_eval"].to_numpy(dtype=np.float64),
        color="#27ae60",
    )
    axes[1].set_xticks(x_pos, TARGETS, rotation=35, ha="right")
    axes[1].set_ylabel("R² Ridge (fit 1–22, eval 23–28)")
    axes[1].set_title("Prédictibilité linéaire des cibles (descriptive)")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Mission 2 — identifiabilité descriptive (aucune inférence causale)")
    _save(fig, "fig_06_identifiability_summary.png")
    return created


def execute(args: argparse.Namespace, plan: dict[str, Any]) -> dict[str, Any]:
    analytic_table_path = Path(plan["analytic_table"])
    predictions_path = Path(plan["predictions"])
    run_dir = Path(plan["run_dir"])
    split_manifest_path = Path(plan["split_manifest"])
    mission2_readme = Path(plan["mission2_readme"])
    output_dir = Path(plan["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"

    table = pd.read_parquet(analytic_table_path)
    analyses = run_analyses(table, seed_alpha=float(args.ridge_alpha))
    metrics = compact_metrics_json(analyses)
    provenance = audit_mission2_provenance(
        analytic_table_path=analytic_table_path,
        predictions_path=predictions_path,
        run_dir=run_dir,
        split_manifest_path=split_manifest_path,
        mission2_readme_path=mission2_readme,
    )
    if provenance["overall_status"] == "FAIL":
        failures = [f["name"] for f in provenance.get("failures", [])]
        raise Mission2CompleteCLIError(
            f"Audit de provenance en échec ({len(failures)} contrôle(s)) : {failures}"
        )

    outputs: dict[str, Path] = {}

    def _save_csv(name: str, frame: pd.DataFrame, *, index: bool = False) -> None:
        path = output_dir / name
        frame.to_csv(path, index=index, encoding="utf-8")
        outputs[name] = path

    _save_csv("analysis_A_correlations.csv", analyses["correlations"])
    _save_csv("analysis_B_nonlinear.csv", analyses["nonlinear"])
    _save_csv("analysis_C_error_matrix_long.csv", analyses["error_matrices"]["long"])
    matrices = analyses["error_matrices"]["matrices"]
    for key, filename in (
        ("signed_residual_pearson", "analysis_C_residual_pearson.csv"),
        ("signed_residual_spearman", "analysis_C_residual_spearman.csv"),
        ("abs_error_pearson", "analysis_C_abs_error_pearson.csv"),
        ("abs_error_spearman", "analysis_C_abs_error_spearman.csv"),
    ):
        _save_csv(filename, matrices[key].reindex(index=TARGETS, columns=TARGETS), index=True)
    _save_csv(
        "analysis_C_true_target_pearson.csv",
        analyses["error_matrices"]["true_target_pearson"].reindex(index=TARGETS, columns=TARGETS),
        index=True,
    )
    _save_csv("analysis_D_intertarget_tradeoffs.csv", analyses["tradeoffs"])
    _save_csv("analysis_E_quintiles.csv", analyses["quintiles"])
    _save_csv("analysis_E_quintile_contrasts.csv", analyses["quintile_contrasts"])
    _save_csv("analysis_F_families_per_target.csv", analyses["families"])
    _save_csv("analysis_F_family_summary.csv", analyses["family_summary"])
    _save_csv("analysis_G_pareto_batches.csv", analyses["pareto"]["batches"])
    _save_csv("analysis_G_pareto_cells.csv", analyses["pareto"]["cells"])
    _save_csv("analysis_H_batch_target_metrics.csv", analyses["batch_metrics"])
    _save_csv("analysis_H_batch_summary.csv", analyses["batch_summary"])
    _save_csv("analysis_I_identifiability.csv", analyses["identifiability"])
    _write_json(output_dir / "analysis_J_recommendations.json", analyses["recommendations"])
    (output_dir / "analysis_J_recommendations.md").write_text(
        render_recommendations_markdown(analyses["recommendations"]), encoding="utf-8"
    )

    _write_json(output_dir / "mission2_complete_metrics.json", metrics)
    _write_json(output_dir / "mission2_provenance_audit.json", provenance)
    (output_dir / "mission2_provenance_audit.md").write_text(
        render_provenance_markdown(provenance), encoding="utf-8"
    )
    (output_dir / "mission2_complete_report.md").write_text(
        render_complete_report(metrics, provenance), encoding="utf-8"
    )
    figures = _save_figures(analyses, figures_dir)

    manifest_files = []
    for path in sorted(p for p in output_dir.rglob("*") if p.is_file()):
        if path.name == "mission2_complete_manifest.json":
            continue
        manifest_files.append({
            "path": path.relative_to(output_dir).as_posix(),
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        })
    manifest = {
        "schema_version": "coenergy_mission2_complete_manifest_v1",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "n_rows": len(table),
        "n_files": len(manifest_files),
        "figures": figures,
        "files": manifest_files,
        "constraints": {
            "causal_claim": False,
            "test_batches_accessed": False,
            "historical_29_34_used_for_selection": False,
            "no_retraining": True,
            "existing_files_overwritten": bool(plan["existing_output_files"]),
        },
        "note": (
            "Le manifeste exclut son propre fichier ; les sorties historiques "
            "p23 v6 et p15 v4 ne sont pas modifiées."
        ),
    }
    manifest_path = output_dir / "mission2_complete_manifest.json"
    _write_json(manifest_path, manifest)
    return {
        "execution_status": "EXECUTED_REAL_INTERNAL_SPLIT",
        "n_rows": len(table),
        "n_output_files": len(manifest_files) + 1,
        "provenance_status": provenance["overall_status"],
        "provenance_counts": provenance["counts"],
        "output_dir": str(output_dir),
        "output_manifest": str(manifest_path),
        "output_manifest_sha256": sha256_file(manifest_path),
        "figures": figures,
        "constraints": manifest["constraints"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        plan = build_plan(args)
        if not args.execute:
            print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        result = execute(args, plan)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        PermissionError,
        Mission2Error,
        Mission2CompleteCLIError,
    ) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
