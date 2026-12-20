#!/usr/bin/env python
"""Génère les visualisations scientifiques internes pour le notebook Kaggle final.

Sources strictement autorisées :
- artefacts internes vérifiés (prédictions/résidus M0–M5, métriques, historiques,
  rapports Mission 2, archives p29 v2) ;
- dataset de développement ``batch_1`` (batches 1–28) chargé via
  ``coenergy.data.loader.load_batch(1)`` avec ``allow_test=False`` ;
- features matérialisées de développement ``part-batch_01.parquet``.

Aucun accès aux batches 35–40, aucun entraînement, aucune nouvelle campagne
SHAP/Captum, aucune modification des historiques. Les figures sont écrites sous
``reports/kaggle/figures/`` avec catalogues JSON et SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.colors import TwoSlopeNorm

from coenergy.data.loader import load_batch
from coenergy.data.schema import (
    CONSTRAINT_TOLERANCE,
    DT_SECONDS,
    INPUT_LABELS,
    TARGET_LABELS,
    TARGET_UNITS,
    TRAIN_BATCHES,
    T,
)
from coenergy.evaluation.metrics import mae

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_ROOT = PROJECT_ROOT / "reports/kaggle/figures"
SUBDIRS = (
    "01_data_exploration",
    "02_temporal_analysis",
    "03_features",
    "04_training",
    "05_model_comparison",
    "06_predictions_residuals",
    "07_physical_consistency",
    "08_mission2",
    "09_explainability",
    "10_global_dashboard",
)

PROOFS = {
    "M0": (PROJECT_ROOT / "reports/kaggle/raw/p25_m0_v2", "5e5bfd62a8b4432eaba8b047656ee783"),
    "M1": (PROJECT_ROOT / "reports/kaggle/raw/p28_m1_v2", "39d01d12caed4b8f98d56cd0841e1875"),
    "M2": (PROJECT_ROOT / "reports/kaggle/raw/p27_m2_cnn1d_v1", "229e22fcdfa246c2b6e0b52cab2a1cca"),
    "M3": (PROJECT_ROOT / "reports/kaggle/raw/p15_m3_v4_complete", "6a1a98273fd647479506680ffdc408e9"),
    "M4": (PROJECT_ROOT / "reports/kaggle/raw/p16_m4_cnngru_v1", "381c3194a2ab4888a0fabe1de1938e45"),
    "M5": (PROJECT_ROOT / "reports/kaggle/raw/p17_m5_lstm_v1", "d3cb2752452940199829214975909c57"),
}
MODEL_COLORS = {
    "M0": "#7f7f7f",
    "M1": "#1f77b4",
    "M2": "#2ca02c",
    "M3": "#ff7f0e",
    "M4": "#d62728",
    "M5": "#9467bd",
}
MODEL_NAMES = {
    "M0": "M0 MeanBaseline",
    "M1": "M1 MLP",
    "M2": "M2 CNN1D",
    "M3": "M3 GRU",
    "M4": "M4 CNNGru",
    "M5": "M5 LSTM",
}
PARAMETERS = {"M0": 0, "M1": 4229, "M2": 36581, "M3": 13381, "M4": 19557, "M5": 17733}

CATALOG: list[dict] = []
MANIFEST_FILES: list[dict] = []
ERRORS: list[dict] = []


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def proof_dir(model: str) -> Path:
    base, run_id = PROOFS[model]
    return base / "output/coenergy_runs/reports" / run_id


def add_figure(
    *,
    figure_id: str,
    path: Path,
    title: str,
    question: str,
    source: str,
    model: str,
    target: str,
    protocol: str,
    status: str,
    interpretation: str,
    limits: str,
    pdf_path: Path | None = None,
) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    entry = {
        "id": figure_id,
        "title": title,
        "question": question,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "pdf_path": str(pdf_path.relative_to(PROJECT_ROOT)) if pdf_path and pdf_path.exists() else None,
        "format": path.suffix.lstrip("."),
        "source": source,
        "model": model,
        "target": target,
        "protocol": protocol,
        "status": status,
        "interpretation": interpretation,
        "limits": limits,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }
    CATALOG.append(entry)
    MANIFEST_FILES.append(
        {
            "path": entry["path"],
            "sha256": entry["sha256"],
            "size_bytes": entry["size_bytes"],
            "format": entry["format"],
            "role": "figure",
            "status": status,
            "figure_id": figure_id,
        }
    )
    if pdf_path and pdf_path.exists():
        MANIFEST_FILES.append(
            {
                "path": str(pdf_path.relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(pdf_path),
                "size_bytes": pdf_path.stat().st_size,
                "format": "pdf",
                "role": "figure_pdf",
                "status": status,
                "figure_id": figure_id,
            }
        )


def save_fig(fig: plt.Figure, rel: str, *, dpi: int = 180, pdf: bool = False) -> tuple[Path, Path | None]:
    png = FIGURES_ROOT / rel
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    pdf_path = None
    if pdf:
        pdf_path = png.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, pdf_path


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def read_predictions(model: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = proof_dir(model) / "validation_predictions.csv"
    return pd.read_csv(path, usecols=columns)


def build_01_exploration() -> None:
    pred = read_predictions("M4")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, target in zip(axes.flat, TARGET_LABELS):
        ax.hist(pred[f"true_{target}"], bins=60, density=True, alpha=0.65, color="#4c72b0")
        style_axes(ax)
        ax.set_title(f"{target} — {TARGET_UNITS[target]}")
        ax.set_xlabel(TARGET_UNITS[target])
        ax.set_ylabel("Densité")
    fig.suptitle(
        "Distributions des six cibles — validation interne 1–28 (n=140 000)",
        fontsize=14,
    )
    fig.tight_layout()
    png, pdf = save_fig(fig, "01_data_exploration/fig_01_target_distributions_internal.png", pdf=True)
    add_figure(
        figure_id="EXPL-01",
        path=png,
        pdf_path=pdf,
        title="Distributions des six cibles (validation interne 1–28)",
        question="Quelles sont les distributions et échelles des six paramètres thermiques cibles ?",
        source="reports/kaggle/raw/p16_m4_cnngru_v1/.../validation_predictions.csv (vérités terrain internes)",
        model="M4 (vérités terrain)",
        target="HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf",
        protocol="Validation interne 1–28, split internal_v001, 140 000 lignes ; aucun accès 35–40",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="Les cibles couvrent plusieurs ordres de grandeur ; HLC est la somme des composantes, tau_n est la plus concentrée.",
        limits="Distribution interne uniquement ; ne préjuge pas de la distribution du test indépendant verrouillé.",
    )

    # Boxplots par batch pour HLC et tau_n (lisibilité) + panel complet par cible en moyenne
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    batches = sorted(pred["batch_id"].unique())
    for ax, target in zip(axes.flat, TARGET_LABELS):
        data = [pred.loc[pred["batch_id"] == b, f"true_{target}"].to_numpy() for b in batches]
        ax.boxplot(data, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#8da0cb", "alpha": 0.65},
                   medianprops={"color": "#d62728"})
        ax.set_title(f"{target} ({TARGET_UNITS[target]})")
        ax.set_xlabel("Batch (1–28)")
        ax.set_ylabel(TARGET_UNITS[target])
        ax.tick_params(axis="x", labelsize=6)
        style_axes(ax)
    fig.suptitle("Distribution des cibles par batch — validation interne 1–28", fontsize=14)
    fig.tight_layout()
    png, _ = save_fig(fig, "01_data_exploration/fig_02_target_boxplots_by_batch.png")
    add_figure(
        figure_id="EXPL-02",
        path=png,
        title="Boxplots des cibles par batch (interne 1–28)",
        question="La distribution des cibles varie-t-elle entre les batches de validation interne ?",
        source="validation_predictions.csv M4 (140 000 lignes, batch_id 1–28)",
        model="M4 (vérités terrain)",
        target="6 cibles",
        protocol="Validation interne 1–28",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="Les médianes inter-batch sont proches ; les dispersions restent bornées sur le split interne.",
        limits="Aucun batch 29–34 ni 35–40 ; les boîtes masquent les outliers pour la lisibilité.",
    )


def build_02_temporal() -> None:
    if 1 not in TRAIN_BATCHES:
        raise RuntimeError("Batch 1 n'est pas un batch de développement autorisé.")
    batch = load_batch(1, allow_test=False)
    t_int = batch.indoor_temperature.detach().cpu().numpy()
    u = batch.indoor_U.detach().cpu().numpy()
    sol = batch.solicitation.detach().cpu().numpy()
    time_h = np.arange(t_int.shape[1]) * DT_SECONDS / 3600.0
    n_examples = min(3, t_int.shape[0])
    fig, axes = plt.subplots(n_examples, 2, figsize=(14, 3.2 * n_examples), sharex=True, squeeze=False)
    for i in range(n_examples):
        ax0, ax1 = axes[i]
        ax0.plot(time_h, t_int[i], color="#1f77b4", lw=1.2)
        ax0.set_ylabel("T_int (°C)")
        ax0.set_title(f"Simulation {i} — température intérieure")
        style_axes(ax0)
        ax1.plot(time_h, u[i], color="#d62728", lw=1.2)
        ax1.set_ylabel("U (W)")
        ax1.set_title(f"Simulation {i} — puissance de chauffage")
        style_axes(ax1)
    axes[-1, 0].set_xlabel("Temps (h, fenêtre 8 h ; dt=120 s)")
    axes[-1, 1].set_xlabel("Temps (h)")
    fig.suptitle("Séries temporelles de développement — batch 1 (autorisé, 1–28)", fontsize=14)
    fig.tight_layout()
    png, pdf = save_fig(fig, "02_temporal_analysis/fig_01_temporal_t_int_u_batch1.png", pdf=True)
    add_figure(
        figure_id="TEMP-01",
        path=png,
        pdf_path=pdf,
        title="Séries T_int et U — exemples du batch de développement 1",
        question="À quoi ressemblent les séries temporelles d'entrée sur une fenêtre de 8 h ?",
        source="Batchs/batch_1.pt via coenergy.data.loader.load_batch(1, allow_test=False) — batch 1 uniquement (1–28)",
        model="Données de développement",
        target="T_int (°C), U (W)",
        protocol="Batch de développement 1 (1–28) ; aucun batch 29–34/35–40 chargé",
        status="GENERATED_DEV_SOURCE",
        interpretation="Les profils montrent des séries de 240 pas (8 h) avec des transitoires thermiques et des sollicitations de chauffage.",
        limits="Exemples illustratifs du batch 1 uniquement ; ne constituent pas une preuve de généralisation.",
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for ax, idx, label in [
        (axes.flat[0], 0, "max_power_wat"),
        (axes.flat[1], 8, "prbs_min_duration_hours"),
        (axes.flat[2], 9, "prbs_max_duration_hours"),
        (axes.flat[3], 10, "prbs_probability_on"),
    ]:
        if idx < sol.shape[1]:
            ax.hist(sol[:, idx], bins=40, color="#55a868", alpha=0.75)
        ax.set_title(label)
        ax.set_xlabel("Valeur")
        ax.set_ylabel("Nombre de simulations")
        style_axes(ax)
    fig.suptitle("Paramètres de sollicitation du batch 1 (développement, 1–28)", fontsize=14)
    fig.tight_layout()
    png, _ = save_fig(fig, "02_temporal_analysis/fig_02_solicitation_prbs_parameters_batch1.png")
    add_figure(
        figure_id="TEMP-02",
        path=png,
        title="Distribution des paramètres de sollicitation PRBS — batch 1",
        question="Comment varient les paramètres actifs de sollicitation (puissance max, durées PRBS, probabilité) ?",
        source="Batchs/batch_1.pt via load_batch(1) ; colonnes solicitation de développement",
        model="Données de développement",
        target="Paramètres de sollicitation",
        protocol="Batch 1 (1–28) ; aucun accès test",
        status="GENERATED_DEV_SOURCE",
        interpretation="Les paramètres PRBS et de puissance balaient plusieurs régimes de sollicitation dans le batch de développement.",
        limits="Descriptif sur un seul batch de développement ; pas de comparaison avec 29–34 ici.",
    )

    # Profils de chauffage : 4 exemples U avec seuil actif
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for ax, i in zip(axes.flat, range(min(4, u.shape[0]))):
        ax.plot(time_h, u[i], color="#d62728", lw=1.0)
        ax.fill_between(time_h, 0, u[i], where=u[i] > 0, color="#ff9896", alpha=0.35)
        ax.set_title(f"Simulation {i} — profil de chauffage (U>0 coloré)")
        ax.set_xlabel("Temps (h)")
        ax.set_ylabel("U (W)")
        style_axes(ax)
    fig.suptitle("Profils de chauffage / séquences de sollicitation — batch 1", fontsize=14)
    fig.tight_layout()
    png, _ = save_fig(fig, "02_temporal_analysis/fig_03_heating_profiles_batch1.png")
    add_figure(
        figure_id="TEMP-03",
        path=png,
        title="Profils de chauffage et séquences de sollicitation — batch 1",
        question="Comment se structurent les phases de chauffage dans les séquences de développement ?",
        source="Batchs/batch_1.pt via load_batch(1), canal indoor_U",
        model="Données de développement",
        target="U (W)",
        protocol="Batch 1 (1–28)",
        status="GENERATED_DEV_SOURCE",
        interpretation="Les séquences alternent phases actives et arrêts, cohérentes avec une sollicitation de type PRBS.",
        limits="Quatre exemples illustratifs ; pas d'inférence statistique sur l'ensemble des scénarios.",
    )


def build_03_features() -> None:
    feature_path = PROJECT_ROOT / "data/processed/features/features_30_v002/raw/part-batch_01.parquet"
    schema = json.loads((PROJECT_ROOT / "reports/sprint2/feature_schema.json").read_text(encoding="utf-8"))
    names = [item["name"] for item in schema["features"]]
    columns = pq.ParquetFile(feature_path).schema_arrow.names
    target_cols = [c for c in TARGET_LABELS if c in columns]
    use_cols = [c for c in names if c in columns] + target_cols
    df = pd.read_parquet(feature_path, columns=use_cols)
    norm = json.loads((PROJECT_ROOT / "data/processed/normalization.json").read_text(encoding="utf-8"))
    norm_cols = norm["features"]["columns"]
    means = dict(zip(norm_cols, norm["features"]["mean"]))
    scales = dict(zip(norm_cols, norm["features"]["scale"]))
    # Distribution standardisée des 30 features
    fig, axes = plt.subplots(5, 6, figsize=(18, 12))
    for ax, name in zip(axes.flat, names):
        vals = (df[name].to_numpy() - means[name]) / (scales[name] if scales[name] else 1.0)
        ax.hist(vals, bins=40, color="#4c72b0", alpha=0.7, density=True)
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=6)
        style_axes(ax)
    fig.suptitle("Distributions des 30 features standardisées — batch 1 (développement, 1–28)", fontsize=14)
    fig.tight_layout()
    png, _ = save_fig(fig, "03_features/fig_01_feature_distributions_standardized.png")
    add_figure(
        figure_id="FEAT-01",
        path=png,
        title="Distributions standardisées des 30 features — batch 1",
        question="Les 30 features features_30_v002 ont-elles des distributions exploitables après normalisation train-only ?",
        source="data/processed/features/features_30_v002/raw/part-batch_01.parquet + data/processed/normalization.json",
        model="Features tabulaires M1",
        target="30 features",
        protocol="Batch de développement 1 (1–28) ; normalisation train-only 1–28",
        status="GENERATED_DEV_SOURCE",
        interpretation="Les features standardisées sont centrées/réduites ; certaines distributions sont asymétriques ou discrètes (n_starts, activation_rate).",
        limits="Un seul batch de développement ; ne pas interpréter comme distribution de test.",
    )

    corr = df[names].corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.set_title("Matrice de corrélation des 30 features — batch 1 (développement 1–28)", fontsize=13)
    fig.colorbar(im, ax=ax, label="Corrélation de Pearson")
    fig.tight_layout()
    png, pdf = save_fig(fig, "03_features/fig_02_feature_correlation_heatmap.png", pdf=True, dpi=170)
    add_figure(
        figure_id="FEAT-02",
        path=png,
        pdf_path=pdf,
        title="Heatmap de corrélation des 30 features — batch 1",
        question="Quelles features sont colinéaires ou redondantes ?",
        source="features_30_v002 batch 1 parquet (50 000 lignes)",
        model="Features tabulaires M1",
        target="30 features",
        protocol="Batch 1 (1–28), corrélation descriptive",
        status="GENERATED_DEV_SOURCE",
        interpretation="Des blocs de features très corrélés apparaissent (statistiques de U, durées PRBS), cohérents avec la colinéarité déjà documentée (rang 14/18 sur les features de sollicitation).",
        limits="Corrélation linéaire descriptive sur un batch ; ne démontre pas de non-identifiabilité causale.",
    )

    if target_cols:
        merged = df[names].copy()
        for t in target_cols:
            merged[t] = df[t]
        ft = merged.corr().loc[names, target_cols]
        fig, ax = plt.subplots(figsize=(8, 12))
        im = ax.imshow(ft.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(target_cols)), target_cols, rotation=30, fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=6)
        ax.set_title("Corrélations features × cibles — batch 1", fontsize=13)
        fig.colorbar(im, ax=ax, label="Corrélation de Pearson")
        fig.tight_layout()
        png, _ = save_fig(fig, "03_features/fig_03_feature_target_correlations.png", dpi=170)
        add_figure(
            figure_id="FEAT-03",
            path=png,
            title="Corrélations features × cibles — batch 1",
            question="Quelles features sont linéairement associées aux cibles thermiques sur le développement ?",
            source="features_30_v002 batch 1 parquet",
            model="Features tabulaires M1",
            target="6 cibles",
            protocol="Batch 1 (1–28), descriptif",
            status="GENERATED_DEV_SOURCE",
            interpretation="Les corrélations linéaires sont globalement faibles à modérées, cohérentes avec la difficulté d'identification de HLC_mit.",
            limits="Descriptif, non causal ; un batch ne résume pas toute la population.",
        )


def build_04_training() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flat
    ax_m0 = next(axes_flat)
    ax_m0.axis("off")
    ax_m0.text(
        0.5,
        0.5,
        "M0 MeanBaseline\nHistorique indisponible\n(aucun training_history.csv ;\n66 métriques finales step=0)",
        ha="center",
        va="center",
        fontsize=11,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f0f0f0", "edgecolor": "#888"},
    )
    best_epochs = {"M1": 100, "M2": 83, "M3": 98, "M4": 95, "M5": 98}
    for ax, model in zip([a for a in axes.flat if a is not ax_m0], ["M1", "M2", "M3", "M4", "M5"]):
        hist = pd.read_csv(proof_dir(model) / "training_history.csv")
        ax.plot(hist["epoch"], hist["train_loss"], label="train_loss", color=MODEL_COLORS[model], lw=1.4)
        ax.plot(hist["epoch"], hist["val_loss"], label="val_loss", color="black", lw=1.2, ls="--")
        ax.axvline(best_epochs[model], color="#d62728", ls=":", lw=1, label=f"best epoch={best_epochs[model]}")
        ax.set_title(MODEL_NAMES[model])
        ax.set_xlabel("Époque")
        ax.set_ylabel("SmoothL1 loss")
        ax.legend(fontsize=7)
        style_axes(ax)
    fig.suptitle("Courbes d'entraînement authentiques M1–M5 ; M0 : historique indisponible", fontsize=14)
    fig.tight_layout()
    png, pdf = save_fig(fig, "04_training/fig_01_training_loss_m1_m5.png", pdf=True)
    add_figure(
        figure_id="TRAIN-01",
        path=png,
        pdf_path=pdf,
        title="Courbes train/val loss M1–M5 (M0 indisponible)",
        question="Comment les modèles M1–M5 convergent-ils sur le split interne 1–28 ?",
        source="training_history.csv des runs internes vérifiés (M1–M5) ; M0 sans historique",
        model="M1–M5 (M0 non tracé)",
        target="Loss multi-sorties",
        protocol="Validation interne 1–28 ; M0 : aucune courbe reconstruite",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="Les pertes diminuent puis se stabilisent ; les meilleures époques sont 100, 83, 98, 95 et 98 pour M1–M5.",
        limits="M0 n'a pas d'historique par époque : aucune courbe M0 n'est produite ; échelles de loss comparables mais protocoles/architectures différents.",
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    ax_m0 = axes.flat[0]
    ax_m0.axis("off")
    ax_m0.text(0.5, 0.5, "M0\nHistorique indisponible", ha="center", va="center", fontsize=11,
               bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f0f0f0", "edgecolor": "#888"})
    for ax, model in zip(list(axes.flat)[1:], ["M1", "M2", "M3", "M4", "M5"]):
        hist = pd.read_csv(proof_dir(model) / "training_history.csv")
        ax.plot(hist["epoch"], hist["mae_HLC"], color=MODEL_COLORS[model], lw=1.4)
        ax.set_title(MODEL_NAMES[model])
        ax.set_xlabel("Époque")
        ax.set_ylabel("MAE HLC (W/K)")
        style_axes(ax)
    fig.suptitle("MAE HLC de validation par époque — M1–M5 (M0 indisponible)", fontsize=14)
    fig.tight_layout()
    png, _ = save_fig(fig, "04_training/fig_02_validation_mae_hlc_history_m1_m5.png")
    add_figure(
        figure_id="TRAIN-02",
        path=png,
        title="Historique de MAE HLC de validation par époque (M1–M5)",
        question="L'amélioration de la loss se traduit-elle par une baisse de la MAE HLC ?",
        source="training_history.csv M1–M5",
        model="M1–M5",
        target="HLC",
        protocol="Validation interne 1–28",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="La MAE HLC décroît globalement avec l'entraînement mais avec des fluctuations inter-époques.",
        limits="M0 indisponible ; une seule seed 42 ; pas de test indépendant.",
    )


def load_comparison() -> dict:
    return json.loads((PROJECT_ROOT / "reports/final_comparison/final_comparison.json").read_text(encoding="utf-8"))


def build_05_comparison() -> None:
    comp = load_comparison()["comparison"]["candidates"]
    models = ["M0", "M1", "M2", "M3", "M4", "M5"]
    targets = TARGET_LABELS
    for metric, cid, title, cmap, fmt in [
        ("mae", "COMP-01", "MAE par modèle et cible", "viridis_r", ".2f"),
        ("rmse", "COMP-02", "RMSE par modèle et cible", "viridis_r", ".2f"),
        ("r2", "COMP-03", "R² par modèle et cible", "coolwarm", ".3f"),
    ]:
        mat = np.array([[comp[m]["per_target"][t][metric] for t in targets] for m in models], dtype=float)
        fig, ax = plt.subplots(figsize=(10, 5.5))
        if metric == "r2":
            vmax = max(0.05, float(np.nanmax(np.abs(mat))))
            im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        else:
            im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(targets)), targets)
        ax.set_yticks(range(len(models)), [MODEL_NAMES[m] for m in models])
        for i in range(len(models)):
            for j in range(len(targets)):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if metric != "r2" and mat[i, j] > np.nanmedian(mat) else "black")
        ax.set_title(title + " — validation interne 1–28 (descriptif, aucune sélection)", fontsize=13)
        fig.colorbar(im, ax=ax, label={"mae": "MAE (W/K ou h)", "rmse": "RMSE (W/K ou h)", "r2": "R²"}[metric])
        fig.tight_layout()
        png, pdf = save_fig(fig, f"05_model_comparison/fig_0{int(cid[-1])}_{metric}_heatmap.png", pdf=True)
        add_figure(
            figure_id=cid,
            path=png,
            pdf_path=pdf,
            title=title + " (M0–M5)",
            question=f"Comment les six modèles se comparent-ils sur {metric.upper()} par cible en validation interne ?",
            source="reports/final_comparison/final_comparison.json (6/6 runs vérifiés)",
            model="M0–M5",
            target="6 cibles",
            protocol="Validation interne 1–28, descriptif, tous candidats eligible_for_selection=false",
            status="GENERATED_VALIDATED_SOURCE",
            interpretation="M4 présente les meilleures valeurs descriptives internes sur les 6 cibles ; aucune sélection officielle n'est prononcée.",
            limits="Comparaison interne descriptive uniquement ; test 35–40 non exécuté et verrouillé.",
        )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = [PARAMETERS[m] for m in models]
    ax.bar([MODEL_NAMES[m] for m in models], vals, color=[MODEL_COLORS[m] for m in models])
    ax.set_ylabel("Nombre de paramètres entraînables")
    ax.set_title("Complexité des architectures M0–M5 (paramètres)", fontsize=13)
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    style_axes(ax)
    fig.tight_layout()
    png, _ = save_fig(fig, "05_model_comparison/fig_04_parameter_count.png")
    add_figure(
        figure_id="COMP-04",
        path=png,
        title="Nombre de paramètres des architectures M0–M5",
        question="Quelle est la complexité paramétrique relative des six modèles ?",
        source="audit d'architecture (model_summary.txt / architecture_config) — valeurs vérifiées",
        model="M0–M5",
        target="n/a",
        protocol="Architecture déclarée et vérifiée",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="M0 a 0 paramètre ; M1 4 229 ; M2 36 581 ; M3 13 381 ; M4 19 557 ; M5 17 733 ; M2 est le plus lourd, M4 hybride compact.",
        limits="Nombre de paramètres ≠ qualité prédictive ni coût d'inférence complet.",
    )

    durations = {
        "M0": 100.22,
        "M1": 1029.16,
        "M2": 7720.98,
        "M3": 9500.52,
        "M4": 10794.85,
        "M5": 9673.44,
    }
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([MODEL_NAMES[m] for m in models], [durations[m] for m in models], color=[MODEL_COLORS[m] for m in models])
    ax.set_ylabel("Durée rapportée (s)")
    ax.set_title("Durée d'exécution rapportée par modèle (archives)", fontsize=13)
    ax.tick_params(axis="x", rotation=25)
    style_axes(ax)
    fig.tight_layout()
    png, _ = save_fig(fig, "05_model_comparison/fig_05_training_duration_reported.png")
    add_figure(
        figure_id="COMP-05",
        path=png,
        title="Durée d'exécution rapportée M0–M5",
        question="Quels sont les temps d'exécution archivés par modèle ?",
        source="exécutions archivées : execution_seconds M0/M1 ; train_seconds M2–M5",
        model="M0–M5",
        target="n/a",
        protocol="Archives Kaggle/CPU-GPU ; unités et environnements différents à considérer avec prudence",
        status="GENERATED_ARCHIVE_SOURCE",
        interpretation="M0/M1 CPU sont plus rapides ; M2–M5 GPU Tesla T4 prennent ~2,1–3,0 h ; les champs sources diffèrent (execution vs train).",
        limits="Comparaison indicative : environnements et champs temporels hétérogènes (M0/M1 Kaggle CPU vs M2–M5 GPU).",
    )


def build_06_predictions() -> None:
    pred = read_predictions("M4")
    rng = np.random.default_rng(42)
    if len(pred) > 5000:
        idx = rng.choice(len(pred), size=5000, replace=False)
        sample = pred.iloc[np.sort(idx)]
    else:
        sample = pred
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, target in zip(axes.flat, TARGET_LABELS):
        x = sample[f"true_{target}"].to_numpy()
        y = sample[f"pred_{target}"].to_numpy()
        ax.scatter(x, y, s=4, alpha=0.25, color="#4c72b0", rasterized=True)
        lims = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lims, lims, color="#d62728", lw=1)
        ax.set_title(f"{target} ({TARGET_UNITS[target]})")
        ax.set_xlabel("Vérité")
        ax.set_ylabel("Prédiction")
        style_axes(ax)
    fig.suptitle("Réel vs prédit — M4 sur validation interne 1–28 (échantillon 5 000)", fontsize=14)
    fig.tight_layout()
    png, pdf = save_fig(fig, "06_predictions_residuals/fig_01_true_vs_pred_m4.png", pdf=True)
    add_figure(
        figure_id="PRED-01",
        path=png,
        pdf_path=pdf,
        title="Réel vs prédit — M4 (validation interne)",
        question="Les prédictions M4 suivent-elles les valeurs réelles des six cibles ?",
        source="validation_predictions.csv M4 (140 000 lignes ; échantillon déterministe 5 000)",
        model="M4",
        target="6 cibles",
        protocol="Validation interne 1–28",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="Les nuages suivent la diagonale mais avec dispersion, notamment pour HLC_mit et les constantes de temps.",
        limits="Échantillon 5 000 ; M4 seul ; pas de test indépendant.",
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, target in zip(axes.flat, TARGET_LABELS):
        res = pred[f"pred_{target}"] - pred[f"true_{target}"]
        ax.hist(res, bins=60, density=True, alpha=0.7, color="#55a868")
        ax.axvline(0, color="#d62728", lw=1)
        ax.set_title(f"Résidus {target} ({TARGET_UNITS[target]})")
        ax.set_xlabel("Prédit − Réel")
        ax.set_ylabel("Densité")
        style_axes(ax)
    fig.suptitle("Distribution des résidus — M4 validation interne 1–28 (n=140 000)", fontsize=14)
    fig.tight_layout()
    png, _ = save_fig(fig, "06_predictions_residuals/fig_02_residual_distributions_m4.png")
    add_figure(
        figure_id="PRED-02",
        path=png,
        title="Distribution des résidus par cible — M4",
        question="Les résidus M4 sont-ils centrés et quelle est leur dispersion par cible ?",
        source="validation_predictions.csv M4 (140 000 lignes)",
        model="M4",
        target="6 cibles",
        protocol="Validation interne 1–28 ; résidu = prédit − réel",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="Les distributions sont approximativement centrées avec des queues et des biais modestes selon les cibles.",
        limits="Validation interne uniquement ; normalité non garantie.",
    )

    # Per-batch HLC MAE heatmap all models
    models = ["M0", "M1", "M2", "M3", "M4", "M5"]
    batch_ids = list(range(1, 29))
    mat = np.zeros((len(models), len(batch_ids)))
    for i, m in enumerate(models):
        df = read_predictions(m, columns=["batch_id", "true_HLC", "pred_HLC"])
        for j, b in enumerate(batch_ids):
            sub = df[df["batch_id"] == b]
            mat[i, j] = mae(sub["true_HLC"].to_numpy(), sub["pred_HLC"].to_numpy())
    fig, ax = plt.subplots(figsize=(15, 4.8))
    im = ax.imshow(mat, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(batch_ids)), batch_ids, fontsize=7)
    ax.set_yticks(range(len(models)), [MODEL_NAMES[m] for m in models])
    ax.set_xlabel("Batch de validation interne (1–28)")
    ax.set_title("MAE HLC par batch et par modèle — validation interne 1–28", fontsize=13)
    fig.colorbar(im, ax=ax, label="MAE HLC (W/K)")
    fig.tight_layout()
    png, _ = save_fig(fig, "06_predictions_residuals/fig_03_batch_mae_hlc_all_models.png", pdf=True)
    add_figure(
        figure_id="PRED-03",
        path=png,
        pdf_path=png.with_suffix(".pdf"),
        title="MAE HLC par batch et par modèle",
        question="La performance HLC est-elle stable entre les batches de validation interne ?",
        source="validation_predictions.csv M0–M5 (140 000 lignes chacun)",
        model="M0–M5",
        target="HLC",
        protocol="Validation interne 1–28 ; MAE recalculée par batch",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="Les écarts inter-batchs restent limités sur le split interne ; M4/M3 dominent M0/M1 de manière cohérente.",
        limits="Moyenne globale ≠ moyenne des MAE par batch ; pas de test indépendant.",
    )

    comp = load_comparison()["comparison"]["candidates"]
    bias_mat = np.array([[comp[m]["per_target"][t]["bias"] for t in TARGET_LABELS] for m in models], dtype=float)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    norm = TwoSlopeNorm(vmin=float(np.min(bias_mat)), vcenter=0.0, vmax=float(np.max(bias_mat)))
    im = ax.imshow(bias_mat, cmap="coolwarm", norm=norm, aspect="auto")
    ax.set_xticks(range(len(TARGET_LABELS)), TARGET_LABELS)
    ax.set_yticks(range(len(models)), [MODEL_NAMES[m] for m in models])
    for i in range(len(models)):
        for j in range(len(TARGET_LABELS)):
            ax.text(j, i, f"{bias_mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Biais moyen (prédit − réel) par modèle et cible — validation interne", fontsize=13)
    fig.colorbar(im, ax=ax, label="Biais (W/K ou h)")
    fig.tight_layout()
    png, _ = save_fig(fig, "06_predictions_residuals/fig_04_bias_by_target_and_model.png")
    add_figure(
        figure_id="PRED-04",
        path=png,
        title="Biais moyen par modèle et cible",
        question="Quels modèles présentent un biais systématique par cible ?",
        source="reports/final_comparison/final_comparison.json",
        model="M0–M5",
        target="6 cibles",
        protocol="Validation interne 1–28, descriptif",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="M0 a un biais quasi nul ; M1–M5 montrent des biais variables selon les cibles.",
        limits="Biais moyen global masque hétérogénéité et queues ; pas de test final.",
    )


def build_07_physics() -> None:
    pred = read_predictions("M4")
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pred), size=min(5000, len(pred)), replace=False) if len(pred) > 5000 else np.arange(len(pred))
    sample = pred.iloc[np.sort(idx)]
    sum_pred = (sample["pred_HLC_mit"] + sample["pred_HLC_ext"]).to_numpy()
    hlc_pred = sample["pred_HLC"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(sum_pred, hlc_pred, s=5, alpha=0.25, color="#1f77b4", rasterized=True)
    lims = [min(sum_pred.min(), hlc_pred.min()), max(sum_pred.max(), hlc_pred.max())]
    ax.plot(lims, lims, color="#d62728", lw=1)
    ax.set_xlabel("HLC_mit_pred + HLC_ext_pred (W/K)")
    ax.set_ylabel("HLC_pred (W/K)")
    ax.set_title("Identité HLC — M4 validation interne (échantillon 5 000)", fontsize=13)
    style_axes(ax)
    fig.tight_layout()
    png, _ = save_fig(fig, "07_physical_consistency/fig_01_hlc_identity_scatter_m4.png")
    add_figure(
        figure_id="PHYS-01",
        path=png,
        title="Identité HLC = HLC_mit + HLC_ext — M4",
        question="L'identité physique HLC est-elle satisfaite par construction sur les prédictions M4 ?",
        source="validation_predictions.csv M4",
        model="M4",
        target="HLC, HLC_mit, HLC_ext",
        protocol="Validation interne 1–28",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="Les points sont alignés sur la diagonale ; l'identité est structurelle et vérifiée à la tolérance du contrat.",
        limits="Contrôle numérique sur prédictions internes ; ne garantit pas la qualité prédictive.",
    )

    all_pred = read_predictions("M4")
    err = np.abs(all_pred["pred_HLC"] - (all_pred["pred_HLC_mit"] + all_pred["pred_HLC_ext"])).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(err, bins=80, color="#9467bd", alpha=0.8)
    ax.axvline(CONSTRAINT_TOLERANCE, color="#d62728", ls="--", label=f"tolérance {CONSTRAINT_TOLERANCE:g}")
    ax.set_yscale("log")
    ax.set_xlabel("|HLC_pred − (HLC_mit_pred + HLC_ext_pred)| (W/K)")
    ax.set_ylabel("Nombre de lignes (log)")
    ax.set_title("Distribution des écarts d'identité HLC — M4 (n=140 000)", fontsize=13)
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    png, _ = save_fig(fig, "07_physical_consistency/fig_02_hlc_identity_error_distribution_m4.png")
    add_figure(
        figure_id="PHYS-02",
        path=png,
        title="Distribution des écarts d'identité HLC — M4",
        question="Quelle est l'amplitude des écarts numériques à l'identité HLC ?",
        source="validation_predictions.csv M4 (140 000 lignes)",
        model="M4",
        target="HLC, HLC_mit, HLC_ext",
        protocol="Validation interne 1–28 ; tolérance contrat 1e-3 W/K",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="Les écarts restent très inférieurs à la tolérance du contrat (écart maximal rapporté ~1.53e-05 W/K).",
        limits="Précision numérique liée au float32 ; ne mesure pas l'erreur de prédiction.",
    )

    models = ["M0", "M1", "M2", "M3", "M4", "M5"]
    rates = np.zeros((len(models), len(TARGET_LABELS)))
    for i, m in enumerate(models):
        df = read_predictions(m)
        for j, t in enumerate(TARGET_LABELS):
            rates[i, j] = 100.0 * float((df[f"pred_{t}"] >= 0).mean())
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(rates, cmap="Greens", vmin=90, vmax=100, aspect="auto")
    ax.set_xticks(range(len(TARGET_LABELS)), TARGET_LABELS)
    ax.set_yticks(range(len(models)), [MODEL_NAMES[m] for m in models])
    for i in range(len(models)):
        for j in range(len(TARGET_LABELS)):
            ax.text(j, i, f"{rates[i, j]:.2f}%", ha="center", va="center", fontsize=8)
    ax.set_title("Taux de prédictions positives (%) — validation interne 1–28", fontsize=13)
    fig.colorbar(im, ax=ax, label="% positifs")
    fig.tight_layout()
    png, _ = save_fig(fig, "07_physical_consistency/fig_03_positivity_rates_all_models.png")
    add_figure(
        figure_id="PHYS-03",
        path=png,
        title="Taux de prédictions positives par modèle et cible",
        question="Les contraintes de positivité des six cibles sont-elles respectées ?",
        source="validation_predictions.csv M0–M5 (140 000 lignes chacun)",
        model="M0–M5",
        target="6 cibles",
        protocol="Validation interne 1–28",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="100 % des prédictions sont positives pour tous les modèles et cibles sur la validation interne.",
        limits="Constat interne ; ne garantit pas la positivité sur des données hors distribution.",
    )


def build_08_mission2() -> None:
    sources = [
        ("M4", PROJECT_ROOT / "reports/kaggle/raw/p23_mission2_m4_v001/figures", "m4"),
        ("M3v6", PROJECT_ROOT / "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures", "m3v6"),
    ]
    for model_label, src_dir, prefix in sources:
        for src in sorted(src_dir.glob("*.png")):
            dst = FIGURES_ROOT / "08_mission2" / f"{prefix}_{src.name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            add_figure(
                figure_id=f"M2-{prefix.upper()}-{src.stem.split('_')[1]}",
                path=dst,
                title=f"Mission 2 ({model_label}) — {src.stem}",
                question="Quelles relations entre features de sollicitation, erreurs et identifiabilité sont observées en Mission 2 ?",
                source=f"{src.relative_to(PROJECT_ROOT)} (figure validée par manifeste Mission 2, copie sans modification)",
                model=model_label,
                target="6 cibles",
                protocol="Mission 2 interne split 1–28, descriptif, causal_claim=false",
                status="REUSED_VALIDATED",
                interpretation="Analyse descriptive des erreurs et de l'identifiabilité ; ne constitue pas une relation causale.",
                limits="Descriptif ; 3 échecs SHAP Deep séparés ; aucun test final 35–40.",
            )


def norm_temporal_abs(store_root: Path, model_label: str, method: str, target: str) -> np.ndarray | None:
    folder = store_root / f"p5_real_models_m3_m4_m5_v001__{model_label}__{method}" / "chunks"
    if not folder.is_dir():
        return None
    files = sorted(folder.glob(f"*_{method}_{target}.npz"))
    if not files:
        return None
    acc = None
    count = 0
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            arr = np.abs(z["attribution"].astype(np.float32))
        acc = arr if acc is None else acc + arr
        count += 1
    if acc is None or count == 0:
        return None
    return acc / count


def build_09_explainability() -> None:
    p29 = PROJECT_ROOT / "reports/kaggle/raw/p29_explainability_v2/output/explainability"
    summary = pd.read_csv(p29 / "reports/attribution_summary.csv")
    models = ["M3_GRU", "M4_CNNGru", "M5_LSTM"]
    methods = ["input_gradients", "integrated_gradients", "occlusion", "feature_ablation", "permutation",
               "shap_gradient", "shap_permutation", "shap_kernel"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
    for ax, model in zip(axes, models):
        sub = summary[summary["model_label"] == model]
        pivot = sub.pivot_table(index="method", columns="target", values="mean_abs", aggfunc="mean")
        pivot = pivot.reindex(index=[m for m in methods if m in pivot.index], columns=TARGET_LABELS)
        im = ax.imshow(pivot.to_numpy(), cmap="magma", aspect="auto")
        ax.set_xticks(range(len(TARGET_LABELS)), TARGET_LABELS, rotation=45, fontsize=8)
        ax.set_yticks(range(len(pivot.index)), pivot.index, fontsize=7)
        ax.set_title(model, fontsize=11)
    fig.colorbar(im, ax=axes.ravel().tolist(), label="mean_abs moyen (agrégé, unité attribution)", shrink=0.85)
    fig.suptitle("Importance globale moyenne par méthode et cible — archives p29 v2 (8 échantillons)", fontsize=14)
    png, _ = save_fig(fig, "09_explainability/fig_01_global_importance_method_target.png", dpi=170)
    add_figure(
        figure_id="EXPLAI-01",
        path=png,
        title="Importance globale moyenne par méthode et cible — p29 v2",
        question="Quelles méthodes d'attribution produisent les plus fortes amplitudes moyennes par modèle et cible ?",
        source="reports/kaggle/raw/p29_explainability_v2/.../reports/attribution_summary.csv (1 152 lignes)",
        model="M3, M4, M5",
        target="6 cibles",
        protocol="Campagne p29 v2 archivée, device=cpu, sample_size=8, seed=42 ; aucune nouvelle inférence",
        status="GENERATED_ARCHIVE_SOURCE",
        interpretation="Les amplitudes varient fortement selon méthode/cible ; `shap_deep` est absent car 3 échecs (background requis).",
        limits="Agrégats sur 8 échantillons ; échelles entre méthodes non directement comparables ; attribution HLC dérivée ; pas de causalité.",
    )

    # Temporal IG profiles for HLC_mit across 3 models
    store_root = p29 / "stores"
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    time_h = np.arange(T) * DT_SECONDS / 3600.0
    for i, model in enumerate(models):
        prof = norm_temporal_abs(store_root, model, "integrated_gradients", "HLC_mit")
        if prof is None:
            for j in range(2):
                axes[i, j].axis("off")
                axes[i, j].text(0.5, 0.5, "Attribution indisponible", ha="center", va="center")
            continue
        for ch, channel in enumerate(INPUT_LABELS):
            ax = axes[i, ch]
            ax.plot(time_h, prof[ch], color=MODEL_COLORS[{"M3_GRU": "M3", "M4_CNNGru": "M4", "M5_LSTM": "M5"}[model]], lw=1.1)
            ax.set_title(f"{model} — {channel} — cible HLC_mit")
            ax.set_ylabel("|attribution| moyen")
            style_axes(ax)
    axes[-1, 0].set_xlabel("Temps (h)")
    axes[-1, 1].set_xlabel("Temps (h)")
    fig.suptitle("Profils temporels d'attribution Integrated Gradients — archives p29 v2", fontsize=14)
    fig.tight_layout()
    png, _ = save_fig(fig, "09_explainability/fig_02_integrated_gradients_temporal_profiles.png", dpi=170)
    add_figure(
        figure_id="EXPLAI-02",
        path=png,
        title="Profils temporels Integrated Gradients (HLC_mit)",
        question="Où les attributions Integrated Gradients se concentrent-elles dans la fenêtre temporelle pour HLC_mit ?",
        source="stores/**/*.npz p29 v2 (attribution (2,240) float32, agrégation |·| sur 8 échantillons)",
        model="M3, M4, M5",
        target="HLC_mit",
        protocol="p29 v2 archivé, device=cpu, seed=42 ; agrégation illustrative",
        status="GENERATED_ARCHIVE_SOURCE",
        interpretation="Les profils montrent la localisation temporelle des attributions ; les amplitudes restent dépendantes de l'échelle et de l'échantillon.",
        limits="8 échantillons, device CPU, une seule méthode ; HLC dérivée de composantes ; ne pas interpréter causalement.",
    )

    report = json.loads((p29 / "reports/campaign_report.json").read_text(encoding="utf-8"))
    attempts = report.get("attempts", [])
    by_method: dict[str, dict[str, int]] = {}
    for a in attempts:
        if not isinstance(a, dict):
            continue
        m = a.get("method", "?")
        st = a.get("status", "?")
        by_method.setdefault(m, {"SUCCEEDED": 0, "FAILED": 0})
        if st in ("FAILED", "ERROR") or a.get("error"):
            by_method[m]["FAILED"] += 1
        else:
            by_method[m]["SUCCEEDED"] += 1
    methods_present = list(by_method)
    succ = [by_method[m]["SUCCEEDED"] for m in methods_present]
    fail = [by_method[m]["FAILED"] for m in methods_present]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(methods_present))
    ax.bar(x, succ, color="#2ca02c", label="succès")
    ax.bar(x, fail, bottom=succ, color="#d62728", label="échecs")
    ax.set_xticks(x, methods_present, rotation=30, ha="right")
    ax.set_ylabel("Nombre de tentatives")
    ax.set_title("Couverture des méthodes d'explicabilité — campagne p29 v2 archivée", fontsize=13)
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    png, _ = save_fig(fig, "09_explainability/fig_03_campaign_method_coverage_status.png")
    add_figure(
        figure_id="EXPLAI-03",
        path=png,
        title="Couverture des méthodes d'explicabilité — p29 v2",
        question="Quelles méthodes ont réellement réussi lors de la campagne p29 v2 archivée ?",
        source="reports/kaggle/raw/p29_explainability_v2/.../reports/campaign_report.json",
        model="M3, M4, M5",
        target="6 cibles",
        protocol="Campagne archivée : 27 tentatives, 24 succès, 3 échecs shap_deep",
        status="GENERATED_ARCHIVE_SOURCE",
        interpretation="Toutes les méthodes réussissent sauf `shap_deep` (3 échecs M3/M4/M5 dus à l'absence de background).",
        limits="Ne masque pas les échecs ; aucune nouvelle exécution SHAP/Captum effectuée.",
    )


def build_10_dashboard() -> None:
    comp = load_comparison()["comparison"]["candidates"]
    models = ["M0", "M1", "M2", "M3", "M4", "M5"]
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.35, wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])
    vals = [comp[m]["per_target"]["HLC"]["mae"] for m in models]
    ax1.bar([MODEL_NAMES[m] for m in models], vals, color=[MODEL_COLORS[m] for m in models])
    ax1.set_title("MAE HLC — validation interne 1–28 (W/K)")
    ax1.set_ylabel("MAE HLC (W/K)")
    ax1.tick_params(axis="x", rotation=25)
    for i, v in enumerate(vals):
        ax1.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    style_axes(ax1)

    ax2 = fig.add_subplot(gs[0, 1])
    r2_vals = [comp[m]["per_target"]["HLC"]["r2"] for m in models]
    ax2.bar([MODEL_NAMES[m] for m in models], r2_vals, color=[MODEL_COLORS[m] for m in models])
    ax2.set_title("R² HLC — validation interne 1–28 (descriptif)")
    ax2.set_ylabel("R²")
    ax2.tick_params(axis="x", rotation=25)
    for i, v in enumerate(r2_vals):
        ax2.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    style_axes(ax2)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.axis("off")
    status_lines = [
        "Synthèse interne CoEnergy — non validée indépendamment",
        "",
        "• 6 modèles entraînés et vérifiés (6/6 VERIFIED)",
        "• 6 évaluations internes 1–28, 140 000 lignes",
        "• Aucun candidat éligible à la sélection officielle",
        "• Mission 2 : analyses descriptives A–J, causal_claim=false",
        "• Explicabilité p29 v2 : 24/27 succès, 3 échecs shap_deep",
        "• Optuna : BLOCKED_GPU_QUOTA_AND_BUDGET / ABANDONED_OUT_OF_SCOPE",
        "• Test indépendant 35–40 : NOT_EXECUTED_BLOCKED",
        "• Release M4 : BLOCKED (G05 warning, G07 FAIL, G10 BLOCKED, G15 NOT_EXECUTED)",
        "• G05 : identité historique M4 confirmée avec avertissements",
        "• Unités : HLC en W/K, tau en h (contrat dépôt)",
    ]
    ax3.text(0.01, 0.98, "\n".join(status_lines), va="top", fontsize=9.5, family="monospace")

    ax4 = fig.add_subplot(gs[1, 1])
    complexity = [PARAMETERS[m] for m in models]
    ax4.bar([MODEL_NAMES[m] for m in models], complexity, color=[MODEL_COLORS[m] for m in models])
    ax4.set_title("Paramètres par architecture (complexité)")
    ax4.set_ylabel("Nombre de paramètres")
    ax4.tick_params(axis="x", rotation=25)
    for i, v in enumerate(complexity):
        ax4.text(i, v, str(v), ha="center", va="bottom", fontsize=7)
    style_axes(ax4)

    fig.suptitle("Dashboard scientifique interne CoEnergy — résultats vérifiés, test final bloqué", fontsize=15, y=0.98)
    png, pdf = save_fig(fig, "10_global_dashboard/fig_01_global_dashboard_internal.png", dpi=170, pdf=True)
    add_figure(
        figure_id="DASH-01",
        path=png,
        pdf_path=pdf,
        title="Dashboard global interne CoEnergy",
        question="Quel est l'état synthétique vérifié des modèles, de la physique, de la Mission 2 et des limites ?",
        source="final_comparison.json, final_validation_report.json, archives p29 v2, rapports Mission 2/limites",
        model="M0–M5",
        target="6 cibles",
        protocol="Validation interne 1–28 uniquement ; aucun test final 35–40",
        status="GENERATED_VALIDATED_SOURCE",
        interpretation="M4 est le meilleur descriptif interne (MAE HLC 20.87 W/K, R² 0.632) sans sélection officielle ; la validation indépendante reste bloquée.",
        limits="Synthèse interne ; ne remplace pas le rapport détaillé ni le test final ; Optuna/SHAP Deep/final absents.",
    )



def build_notebook_summary_tables() -> dict:
    """Tables compactes vérifiées pour exécution locale/Kaggle du notebook."""
    pred = read_predictions("M4")
    res = pd.read_csv(proof_dir("M4") / "validation_residuals.csv")
    target_stats = []
    for target in TARGET_LABELS:
        series = pred[f"true_{target}"]
        target_stats.append({
            "cible": target,
            "unite": TARGET_UNITS[target],
            "moyenne": round(float(series.mean()), 4),
            "ecart_type": round(float(series.std()), 4),
            "min": round(float(series.min()), 4),
            "mediane": round(float(series.median()), 4),
            "max": round(float(series.max()), 4),
        })
    residual_stats = []
    for target in TARGET_LABELS:
        series = res[f"residual_{target}"]
        residual_stats.append({
            "cible": target,
            "moyenne": round(float(series.mean()), 4),
            "mediane": round(float(series.median()), 4),
            "ecart_type": round(float(series.std()), 4),
            "p05": round(float(series.quantile(0.05)), 4),
            "p95": round(float(series.quantile(0.95)), 4),
            "max_abs": round(float(series.abs().max()), 4),
        })
    positivity = {}
    for model in ["M0", "M1", "M2", "M3", "M4", "M5"]:
        df = read_predictions(model)
        positivity[model] = {
            target: round(100.0 * float((df[f"pred_{target}"] >= 0).mean()), 4)
            for target in TARGET_LABELS
        }
    histories = {}
    best_epochs = {"M1": 100, "M2": 83, "M3": 98, "M4": 95, "M5": 98}
    for model in ["M0", "M1", "M2", "M3", "M4", "M5"]:
        rd = proof_dir(model)
        hist_path = rd / "training_history.csv"
        summary = json.loads((rd / "evaluation_summary.json").read_text(encoding="utf-8"))
        if hist_path.exists():
            hist = pd.read_csv(hist_path)
            best_epoch = summary.get("best_epoch")
            best_val = summary.get("best_val_loss")
            histories[model] = {
                "historique": "disponible",
                "source": str(hist_path.relative_to(PROJECT_ROOT)),
                "epochs_executees": len(hist),
                "best_epoch": int(best_epoch) if best_epoch is not None else best_epochs.get(model),
                "best_val_loss": round(float(best_val), 6) if best_val is not None else round(float(hist["val_loss"].min()), 6),
                "train_loss_final": round(float(hist["train_loss"].iloc[-1]), 6),
                "val_loss_finale": round(float(hist["val_loss"].iloc[-1]), 6),
            }
        else:
            histories[model] = {
                "historique": "Historique indisponible (M0 : métriques finales uniquement ; aucun training_history.csv)",
                "source": None,
                "epochs_executees": None,
                "best_epoch": None,
                "best_val_loss": None,
                "train_loss_final": None,
                "val_loss_finale": None,
            }
    comp = load_comparison()["comparison"]["candidates"]
    m4_eval = json.loads((proof_dir("M4") / "evaluation_summary.json").read_text(encoding="utf-8"))
    payload = {
        "schema_version": "coenergy_kaggle_notebook_summary_tables_v1",
        "generated_at": utc_now(),
        "sources": {
            "target_stats_residuals_positivity": "validation_predictions.csv / validation_residuals.csv M0–M5 (140 000 lignes internes, batches 1–28)",
            "histories": "training_history.csv M1–M5 ; M0 sans historique",
            "comparison": "reports/final_comparison/final_comparison.json",
        },
        "target_stats_m4": target_stats,
        "residual_stats_m4": residual_stats,
        "positivity_rates_pct": positivity,
        "histories": histories,
        "m4_per_target_metrics": comp["M4"]["per_target"],
        "m4_hlc_consistency": m4_eval.get("hlc_consistency"),
    }
    path = FIGURES_ROOT / "notebook_summary_tables.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload

def main() -> None:
    for sub in SUBDIRS:
        (FIGURES_ROOT / sub).mkdir(parents=True, exist_ok=True)
    steps = [
        ("01_exploration", build_01_exploration),
        ("02_temporal", build_02_temporal),
        ("03_features", build_03_features),
        ("04_training", build_04_training),
        ("05_comparison", build_05_comparison),
        ("06_predictions", build_06_predictions),
        ("07_physics", build_07_physics),
        ("08_mission2", build_08_mission2),
        ("09_explainability", build_09_explainability),
        ("10_dashboard", build_10_dashboard),
    ]
    for name, fn in steps:
        try:
            fn()
        except Exception as exc:
            ERRORS.append({"step": name, "error": f"{type(exc).__name__}: {exc}"})
            raise
    generated_at = utc_now()
    catalog = {
        "schema_version": "coenergy_kaggle_figure_catalog_v1",
        "generated_at": generated_at,
        "scope": "Figures internes générées pour le notebook Kaggle final CoEnergy ; aucune figure de test 35–40, aucune courbe M0, aucune figure Optuna.",
        "figures": CATALOG,
        "counts": {
            "total": len(CATALOG),
            "by_status": {s: sum(1 for c in CATALOG if c["status"] == s) for s in sorted({c["status"] for c in CATALOG})},
            "by_domain": {d: sum(1 for c in CATALOG if c["path"].startswith(f"reports/kaggle/figures/{d}/")) for d in SUBDIRS},
        },
    }
    (FIGURES_ROOT / "figure_catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "schema_version": "coenergy_kaggle_visualization_execution_report_v1",
        "generated_at": generated_at,
        "script": "scripts/build_kaggle_visualizations.py",
        "python": __import__("sys").version.split()[0],
        "n_figures": len(CATALOG),
        "n_errors": len(ERRORS),
        "errors": ERRORS,
        "output_root": "reports/kaggle/figures",
        "subdirs": list(SUBDIRS),
        "sources_verified_only": True,
        "batch_data_accessed": "batch_1 development only via coenergy.data.loader.load_batch(1, allow_test=False)",
        "test_batches_35_40_accessed": False,
        "training_performed": False,
        "explainability_campaign_rerun": False,
        "reused_mission2_validated_figures": [c["id"] for c in CATALOG if c["status"] == "REUSED_VALIDATED"],
        "not_generated": [
            {"id": "MISSING-M0-LOSS", "reason": "Historique M0 indisponible (aucun training_history.csv ; métriques finales step=0)."},
            {"id": "BLOCKED-SHAP-DEEP", "reason": "3 échecs shap_deep archivés (background requis) ; aucun résultat fabriqué."},
            {"id": "NOT_EXECUTED-OPTUNA", "reason": "Aucune étude Optuna réelle ; BLOCKED_GPU_QUOTA_AND_BUDGET / ABANDONED_OUT_OF_SCOPE."},
            {"id": "BLOCKED-FINAL-TEST", "reason": "Batches 35–40 non ouverts ; campagne finale bloquée par les gates."},
            {"id": "NOT_EXECUTED-M2-29-34-MERGE", "reason": "Les figures m2_scientific_analysis 29–34 ne sont pas fusionnées avec le split interne 1–28."},
        ],
    }
    (FIGURES_ROOT / "visualization_execution_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_notebook_summary_tables()
    manifest_files = list(MANIFEST_FILES)
    for name in ("figure_catalog.json", "visualization_execution_report.json", "notebook_summary_tables.json"):
        p = FIGURES_ROOT / name
        manifest_files.append({"path": str(p.relative_to(PROJECT_ROOT)), "sha256": sha256_file(p), "size_bytes": p.stat().st_size, "format": "json", "role": name, "status": "GENERATED"})
    manifest = {
        "schema_version": "coenergy_kaggle_visualization_manifest_v1",
        "generated_at": generated_at,
        "root": "reports/kaggle/figures",
        "n_files": len(manifest_files),
        "files": manifest_files,
    }
    (FIGURES_ROOT / "visualization_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(CATALOG)} figures in {FIGURES_ROOT} ; errors={len(ERRORS)}")


if __name__ == "__main__":
    main()
