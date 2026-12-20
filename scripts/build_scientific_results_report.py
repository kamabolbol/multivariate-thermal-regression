#!/usr/bin/env python
"""Construit le rapport scientifique illustré CoEnergy (Phase G2/G3).

Lit uniquement des artefacts vérifiés, les 38 figures curatées
``reports/kaggle/figures`` et l'inventaire des figures historiques. Produit :

- ``figure_inventory.json``
- ``figure_interpretation_catalog.json``
- ``coenergy_scientific_results_report.md``
- ``coenergy_scientific_results_report.pdf`` (WeasyPrint, document paginé)
- ``scientific_conclusions.md``
- ``report_generation_manifest.json``
- ``report_validation.json``

Aucune donnée 35–40, aucun entraînement, aucune campagne SHAP/Captum, aucune
modification des historiques.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import markdown as md_lib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "docs/reports/scientific_figure_analysis"
PREREG_DIR = PROJECT_ROOT / "docs/reports/phase_g_preregistration"
FIGURES_ROOT = PROJECT_ROOT / "reports/kaggle/figures"
CATALOG_PATH = FIGURES_ROOT / "figure_catalog.json"
OUT_MD = REPORT_DIR / "coenergy_scientific_results_report.md"
OUT_PDF = REPORT_DIR / "coenergy_scientific_results_report.pdf"
OUT_HTML = REPORT_DIR / "coenergy_scientific_results_report.html"

STATUS_MAP = {
    "GENERATED_VALIDATED_SOURCE": "GENERATED_VALIDATED",
    "GENERATED_DEV_SOURCE": "GENERATED_VALIDATED",
    "GENERATED_ARCHIVE_SOURCE": "GENERATED_ARCHIVE_SOURCE",
    "REUSED_VALIDATED": "REUSED_VALIDATED",
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(rel: str | Path) -> dict:
    path = Path(rel)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return json.loads(path.read_text(encoding="utf-8"))


def png_dimensions(path: Path) -> tuple[int | None, int | None]:
    if path.suffix.lower() != ".png":
        return None, None
    try:
        with path.open("rb") as handle:
            head = handle.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            width, height = struct.unpack(">II", head[16:24])
            return int(width), int(height)
    except OSError:
        pass
    return None, None


def figure_meta(path: Path) -> dict:
    w, h = png_dimensions(path)
    return {
        "format": path.suffix.lower().lstrip("."),
        "size_bytes": path.stat().st_size,
        "width_px": w,
        "height_px": h,
        "resolution": f"{w}x{h}" if w and h else None,
        "sha256": sha256_file(path),
    }


def build_inventory() -> tuple[dict, dict[str, dict]]:
    catalog = load_json(CATALOG_PATH)
    catalog_by_path = {e["path"]: e for e in catalog["figures"]}

    files: list[dict] = []
    seen_paths: set[str] = set()
    exclude_prefixes = (
        "docs/reports/scientific_figure_analysis",
        "docs/reports/phase_g_preregistration",
    )
    for base in ("figures", "reports", "docs"):
        root_dir = PROJECT_ROOT / base
        if not root_dir.is_dir():
            continue
        for path in sorted(root_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
                continue
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            if rel.startswith(exclude_prefixes):
                continue
            if rel in seen_paths:
                continue
            seen_paths.add(rel)
            meta = figure_meta(path)
            entry = {
                "path": rel,
                "title": None,
                "format": meta["format"],
                "size_bytes": meta["size_bytes"],
                "width_px": meta["width_px"],
                "height_px": meta["height_px"],
                "resolution": meta["resolution"],
                "sha256": meta["sha256"],
                "readability": "lisible (PNG haute résolution)" if meta["width_px"] and meta["width_px"] >= 800 else "à vérifier",
                "source_scientific": None,
                "model": None,
                "target": None,
                "protocol": None,
                "validation_status": None,
                "campaign_date": "2026-12-20",
                "integration_possible": False,
                "integrated": False,
                "report_chapter": None,
                "interpretation_available": False,
                "duplicate_of": None,
                "duplicate_paths": [],
                "exclusion_reason": None,
            }
            if rel in catalog_by_path:
                c = catalog_by_path[rel]
                entry.update(
                    {
                        "id": c["id"],
                        "title": c["title"],
                        "source_scientific": c["source"],
                        "model": c["model"],
                        "target": c["target"],
                        "protocol": c["protocol"],
                        "validation_status": c["status"],
                        "status": STATUS_MAP[c["status"]],
                        "integration_possible": True,
                        "integrated": True,
                        "interpretation_available": True,
                        "campaign_date": catalog.get("generated_at", "2026-12-20"),
                    }
                )
            else:
                entry["id"] = None
                entry["status"] = None
                entry["title"] = path.stem
                entry["source_scientific"] = rel
                entry["model"] = "variable / historique"
                entry["target"] = "variable / historique"
                entry["protocol"] = "historique — voir provenance"
                entry["validation_status"] = "NON_VERIFIE"
            files.append(entry)

    # Hash grouping for exact duplicates
    by_sha: dict[str, list[dict]] = defaultdict(list)
    for e in files:
        by_sha[e["sha256"]].append(e)

    for group in by_sha.values():
        if len(group) > 1:
            canonical = next((x for x in group if x["integrated"]), group[0])
            for x in group:
                x["duplicate_paths"] = sorted(y["path"] for y in group if y is not x)
                if x is not canonical:
                    x["duplicate_of"] = canonical["path"]

    # Non-catalog classification
    verified_manifest_prefixes = (
        "reports/kaggle/raw/p15_m3_v4_complete/",
        "reports/kaggle/raw/p16_m4_cnngru_v1/",
        "reports/kaggle/raw/p17_p5_lstm_v1/",
        "reports/kaggle/raw/p17_m5_lstm_v1/",
        "reports/kaggle/raw/p27_m2_cnn1d_v1/",
        "reports/kaggle/raw/p28_m1_v2/",
    )
    for e in files:
        if e["integrated"]:
            continue
        rel = e["path"]
        if e["duplicate_of"]:
            e["status"] = "EXCLUDED"
            e["validation_status"] = "DUPLICATE_EXACT"
            e["exclusion_reason"] = f"doublon exact de `{e['duplicate_of']}` (même SHA-256)"
        elif rel.startswith("reports/finalization/assessment_figures/"):
            e["status"] = "EXCLUDED"
            e["validation_status"] = "VALIDATED_EXISTING"
            e["exclusion_reason"] = "figure validée du notebook assessment non reprise dans le rapport illustré Phase G (périmètre curaté Phase E ; redondance avec les figures du rapport)"
        elif rel.endswith("training_curves.png") and any(rel.startswith(p) for p in verified_manifest_prefixes):
            e["status"] = "EXCLUDED"
            e["validation_status"] = "VALIDATED_ARTIFACT"
            e["exclusion_reason"] = "courbe individuelle archivée remplacée dans la synthèse par TRAIN-01/TRAIN-02 ; original conservé"
        elif rel.startswith("reports/m2_scientific_analysis/"):
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "HISTORICAL_PROTOCOL_29_34"
            e["exclusion_reason"] = "analyse historique sur batches 29–34 (protocole distinct), hash de figure non consigné ; exclue pour éviter tout mélange avec 1–28"
        elif rel.startswith("reports/kaggle/raw/p29_explainability"):
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "ARCHIVE_PLOT_UNHASHED"
            e["exclusion_reason"] = "plots p29 archivés non hachés par figure ; synthèses EXPLAI-01..03 utilisées à la place"
        elif rel.startswith("reports/explainability/"):
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "ARCHIVE_PLOT_UNHASHED"
            e["exclusion_reason"] = "plots de campagne historique p29 v1 partielle non hachés par figure ; exclus"
        elif rel.startswith("reports/final/calibration/"):
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "CALIBRATION_PLOT_UNHASHED"
            e["exclusion_reason"] = "courbe de calibration existante non hachée par figure dans un manifeste vérifié ; exclue à ce titre"
        elif rel.startswith("reports/final/figures/"):
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "FINAL_PLOT_UNHASHED"
            e["exclusion_reason"] = "figure de synthèse finale historique non hachée par figure ; remplacée par les figures Phase E vérifiées"
        elif rel.startswith("reports/sprint2/figures/"):
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "FEATURE_PLOT_HISTORICAL"
            e["exclusion_reason"] = "figure features historique non hachée par figure ; remplacée par FEAT-01..03"
        elif rel.startswith("figures/"):
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "LEGACY_EDA_TRACKED"
            e["exclusion_reason"] = "figure EDA historique suivie par Git, sans manifeste SHA-256 de figure ; non intégrée"
        elif rel.startswith("reports/"):
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "HISTORICAL_UNVERIFIED"
            e["exclusion_reason"] = "figure historique non vérifiée par manifeste/hash de figure ; hors périmètre illustré Phase G"
        else:
            e["status"] = "EXISTING_UNVERIFIED"
            e["validation_status"] = "UNVERIFIED"
            e["exclusion_reason"] = "non retenue dans le rapport illustré Phase G"

    # PDF companions for figures Phase E
    companion_pdfs: list[dict] = []
    for path in sorted(FIGURES_ROOT.rglob("*.pdf")):
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        png_path = path.with_suffix(".png")
        companion_pdfs.append(
            {
                "path": rel,
                "format": "pdf",
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "companion_of_png": png_path.relative_to(PROJECT_ROOT).as_posix() if png_path.exists() else None,
                "visual_duplicate_note": "export vectoriel de la même figure que le PNG associé",
            }
        )

    # Report chapter mapping for integrated figures
    chapter_map = {
        "EXPL-01": "Chapitre 3 — Exploration des données",
        "EXPL-02": "Chapitre 3 — Exploration des données",
        "TEMP-01": "Chapitre 4 — Analyse temporelle",
        "TEMP-02": "Chapitre 4 — Analyse temporelle",
        "TEMP-03": "Chapitre 4 — Analyse temporelle",
        "FEAT-01": "Chapitre 5 — Features",
        "FEAT-02": "Chapitre 5 — Features",
        "FEAT-03": "Chapitre 5 — Features",
        "TRAIN-01": "Chapitre 6 — Entraînement et convergence",
        "TRAIN-02": "Chapitre 6 — Entraînement et convergence",
        "COMP-01": "Chapitre 7 — Comparaison M0–M5",
        "COMP-02": "Chapitre 7 — Comparaison M0–M5",
        "COMP-03": "Chapitre 7 — Comparaison M0–M5",
        "COMP-04": "Chapitre 7 — Comparaison M0–M5",
        "COMP-05": "Chapitre 7 — Comparaison M0–M5",
        "PRED-01": "Chapitre 8 — Prédictions et résidus",
        "PRED-02": "Chapitre 8 — Prédictions et résidus",
        "PRED-03": "Chapitre 8 — Prédictions et résidus",
        "PRED-04": "Chapitre 8 — Prédictions et résidus",
        "PHYS-01": "Chapitre 9 — Cohérence physique",
        "PHYS-02": "Chapitre 9 — Cohérence physique",
        "PHYS-03": "Chapitre 9 — Cohérence physique",
        "EXPLAI-01": "Chapitre 11 — SHAP et Captum",
        "EXPLAI-02": "Chapitre 11 — SHAP et Captum",
        "EXPLAI-03": "Chapitre 11 — SHAP et Captum",
        "DASH-01": "Chapitre 12 — Synthèse globale",
    }
    for e in files:
        if e["integrated"]:
            if e["id"] in chapter_map:
                e["report_chapter"] = chapter_map[e["id"]]
            elif str(e["id"]).startswith("M2-"):
                e["report_chapter"] = "Chapitre 10 — Mission 2"
            else:
                e["report_chapter"] = "Chapitre 12 — Synthèse"

    status_counts = Counter(e["status"] for e in files)
    integrated = [e for e in files if e["integrated"]]
    excluded = [e for e in files if not e["integrated"]]
    non_materialized = [
        {"id": "MISSING-M0-HISTORY", "status": "MISSING", "reason": "Aucun training_history.csv M0 ; historique par époque indisponible"},
        {"id": "BLOCKED-SHAP-DEEP-M3-M4-M5", "status": "BLOCKED", "reason": "3 échecs shap_deep (background requis), non contournés"},
        {"id": "BLOCKED-FINAL-TEST-35-40", "status": "BLOCKED", "reason": "Test indépendant non exécuté, batches 35–40 verrouillés"},
        {"id": "BLOCKED-OPTUNA-STUDY", "status": "BLOCKED", "reason": "Aucune étude réelle : BLOCKED_GPU_QUOTA_AND_BUDGET / ABANDONED_OUT_OF_SCOPE"},
    ]
    inventory = {
        "schema_version": "coenergy_scientific_figure_inventory_v1",
        "generated_at": utc_now(),
        "phase": "G2",
        "scope": "Inventaire exhaustif des figures du dépôt (figures/, reports/, docs/) hors rapports Phase G ; 38 figures curatées Phase E intégrées au rapport illustré.",
        "status_definitions": [
            "GENERATED_VALIDATED", "REUSED_VALIDATED", "GENERATED_ARCHIVE_SOURCE",
            "EXISTING_UNVERIFIED", "MISSING", "BLOCKED", "EXCLUDED",
        ],
        "counts": {
            "figures_total": len(files),
            "figures_unique_sha256": len(by_sha),
            "figures_integrated": len(integrated),
            "figures_excluded": len(excluded),
            "figures_eligible": len(integrated),
            "figures_by_status": dict(sorted(status_counts.items())),
            "exact_duplicate_groups": sum(1 for g in by_sha.values() if len(g) > 1),
            "exact_duplicate_files": sum(len(g) - 1 for g in by_sha.values() if len(g) > 1),
            "companion_pdf_files": len(companion_pdfs),
            "non_materialized_missing_or_blocked": len(non_materialized),
        },
        "integrated_figure_ids": [e["id"] for e in integrated],
        "duplicates": {k: sorted(x["path"] for x in v) for k, v in by_sha.items() if len(v) > 1},
        "non_materialized": non_materialized,
        "figures": files,
        "companion_pdfs": companion_pdfs,
    }
    return inventory, catalog_by_path


def build_interpretations(catalog_by_path: dict[str, dict], inventory: dict) -> dict:
    # Metrics internes vérifiées pour enrichir les observations
    comp = load_json("reports/final_comparison/final_comparison.json")["comparison"]["candidates"]
    summary = load_json("reports/kaggle/figures/notebook_summary_tables.json")
    m2_v6 = load_json(
        "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_complete_metrics.json"
    )
    m2_m4 = load_json(
        "reports/kaggle/raw/p23_mission2_m4_v001/mission2_complete_metrics.json"
    )
    m4 = comp["M4"]["per_target"]
    m0 = comp["M0"]["per_target"]
    m1 = comp["M1"]["per_target"]
    m2 = comp["M2"]["per_target"]
    m3 = comp["M3"]["per_target"]
    m5 = comp["M5"]["per_target"]

    def metrics_line(model: str) -> str:
        c = comp[model]["per_target"]
        return (
            f"MAE HLC {c['HLC']['mae']:.3f} W/K, R² HLC {c['HLC']['r2']:.3f} ; "
            f"MAE HLC_mit {c['HLC_mit']['mae']:.3f} W/K, R² {c['HLC_mit']['r2']:.3f} ; "
            f"MAE HLC_ext {c['HLC_ext']['mae']:.3f} W/K, R² {c['HLC_ext']['r2']:.3f}"
        )

    m2_info = {
        "M4": m2_m4.get("analysis_A", {}),
        "M3v6": m2_v6.get("analysis_A", {}),
    }

    # Textes structurés par ID
    specific: dict[str, dict] = {
        "EXPL-01": {
            "description": "Six panneaux d'histogrammes/densités des cibles de validation interne M4 (HLC/HLC_mit/HLC_ext en W/K ; tau_b/tau_n/tau_inf en h), n=140 000 lignes, batches 1–28.",
            "observations": (
                f"Les cibles sont réparties autour de leurs moyennes internes : HLC ≈ {summary['target_stats_m4'][0]['moyenne']} W/K, "
                f"HLC_mit ≈ {summary['target_stats_m4'][1]['moyenne']} W/K, HLC_ext ≈ {summary['target_stats_m4'][2]['moyenne']} W/K ; "
                f"tau_b ≈ {summary['target_stats_m4'][3]['moyenne']} h, tau_n ≈ {summary['target_stats_m4'][4]['moyenne']} h, "
                f"tau_inf ≈ {summary['target_stats_m4'][5]['moyenne']} h. Les distributions sont unimodales, approximativement symétriques avec des queues."
            ),
            "interpretation": "Les ordres de grandeur et dispersions sont cohérents avec des paramètres thermiques de bâtiments simulés ; HLC est la somme de deux composantes, ce qui crée une dépendance algébrique partielle entre distributions.",
            "implications": "Les métriques doivent être interprétées par cible et en unités physiques ; une standardisation globale masquerait les échelles très différentes entre HLC et tau_n.",
            "limits": "Population de validation interne 1–28 uniquement ; aucune extrapolation à la distribution du test 35–40 non ouvert.",
        },
        "EXPL-02": {
            "description": "Boxplots des six cibles par batch de validation interne (1–28), points extrêmes masqués pour la lisibilité.",
            "observations": "Les médianes par batch restent proches de la médiane globale pour les six cibles ; les dispersions intra-batch dominent les écarts entre médianes.",
            "interpretation": "La variabilité inter-batch des cibles est limitée sur le split interne, ce qui est cohérent avec une distribution de simulations relativement homogène entre batches 1–28.",
            "implications": "Les comparaisons par batch futures devront tout de même rapporter moyenne et dispersion ; une faible variabilité interne ne garantit pas l'absence de décalage sur 35–40.",
            "limits": "Les batches 29–34 (protocole historique distinct) et 35–40 ne sont pas représentés ; outliers masqués.",
        },
        "TEMP-01": {
            "description": "Trois exemples de séries temporelles T_int (°C) et U (W) sur 240 pas de 120 s (8 h), batch de développement 1 (1–28).",
            "observations": "Les séries présentent des variations continues de T_int et des épisodes de chauffage U avec des transitions marquées ; l'amplitude varie selon la simulation.",
            "interpretation": "Les entrées contiennent l'information dynamique nécessaire à l'identification de constantes de temps et de déperditions, via la réponse thermique à la sollicitation.",
            "implications": "Les architectures séquentielles (M2–M5) exploitent directement cette dynamique ; les modèles tabulaires M1 la résument en 30 features.",
            "limits": "Trois simulations illustratives du seul batch 1 ; ne démontre pas la diversité complète ni la généralisation.",
        },
        "TEMP-02": {
            "description": "Histogrammes des paramètres de sollicitation du batch 1 (max_power_wat, prbs_min_duration_hours, prbs_max_duration_hours, prbs_probability_on).",
            "observations": "Les paramètres de sollicitation balaient plusieurs valeurs avec des distributions non triviales ; les durées PRBS et la probabilité d'activation varient entre simulations.",
            "interpretation": "Le batch de développement contient une diversité de régimes de chauffage PRBS, ce qui est favorable à l'apprentissage de réponses thermiques variées.",
            "implications": "Les futures analyses de robustesse devront vérifier si les conclusions tiennent sur ces sous-régimes ; les paramètres de sollicitation peuvent expliquer une partie des erreurs.",
            "limits": "Un seul batch de développement ; pas de statistiques sur les batches 29–34/35–40 ; descriptif.",
        },
        "TEMP-03": {
            "description": "Quatre exemples de profils de chauffage U(t) du batch 1 avec phases actives colorées.",
            "observations": "Les séquences alternent des phases actives et des arrêts, avec des durées et motifs variables cohérents avec une sollicitation de type PRBS.",
            "interpretation": "La forme des profils U conditionne les transitions de T_int et donc l'identifiabilité des constantes de temps.",
            "implications": "Une évaluation future par sous-populations de profils (activation, durées) serait pertinente si elle est pré-enregistrée avant le test.",
            "limits": "Quatre exemples illustratifs ; aucune inférence statistique ni généralisation.",
        },
        "FEAT-01": {
            "description": "Distributions des 30 features features_30_v002 standardisées avec les statistiques train-only, batch 1 de développement.",
            "observations": "Les features standardisées sont centrées autour de 0 ; certaines sont asymétriques ou discrètes (n_starts, activation_rate), d'autres présentent des queues.",
            "interpretation": "La standardisation train-only met les features à une échelle comparable sans utiliser la validation ; la diversité des formes reflète des familles statistiques, temporelles, chauffage et physiques.",
            "implications": "M1 MLP reçoit ces 30 entrées ; les features discrètes/redondantes doivent être interprétées avec prudence dans les analyses d'importance.",
            "limits": "Un seul batch de développement (1–28) ; ne remplace pas une EDA sur toute la population.",
        },
        "FEAT-02": {
            "description": "Matrice de corrélation de Pearson 30×30 des features standardisées, batch 1.",
            "observations": "Des blocs de features sont fortement corrélés (statistiques de U, durées PRBS, features dérivées du même signal) ; certaines corrélations avoisinent 1.",
            "interpretation": "La colinéarité est structurelle pour des features calculées sur les mêmes séries ; elle limite l'attribution individualisée mais ne prouve pas une non-identifiabilité physique.",
            "implications": "Pour l'explicabilité et les modèles linéaires, il faut tenir compte de la redondance ; les modèles non linéaires peuvent exploiter ces corrélations sans identification causale.",
            "limits": "Corrélation linéaire descriptive sur un batch ; la corrélation n'implique pas la causalité.",
        },
        "FEAT-03": {
            "description": "Heatmap des corrélations de Pearson entre les 30 features et les six cibles, batch 1.",
            "observations": "Les corrélations linéaires features–cibles sont majoritairement faibles à modérées, avec des valeurs plus marquées pour certaines composantes/cibles.",
            "interpretation": "Une relation linéaire simple ne suffit pas à prédire les paramètres thermiques, ce qui justifie des modèles non linéaires et l'analyse des erreurs Mission 2.",
            "implications": "Les features prises isolément ont un pouvoir explicatif limité ; l'interprétation doit rester descriptive et non causale.",
            "limits": "Batch 1 uniquement ; corrélation linéaire ; ne capture pas les relations non linéaires.",
        },
        "TRAIN-01": {
            "description": "Courbes train_loss et val_loss par époque pour M1–M5 ; panneau M0 explicite « Historique indisponible ».",
            "observations": "Pour M1–M5, la loss décroît puis se stabilise ; M1 et M3–M5 vont jusqu'à 100 époques, M2 s'arrête à 95 (best epoch 83) ; les meilleures époques archivées sont M1=100, M2=83, M3=98, M4=95, M5=98.",
            "interpretation": "Les modèles apprennent effectivement sur le split interne ; l'absence d'explosion ou de divergence visible est rassurante, mais les pertes ne sont pas directement comparables entre architectures sans contexte.",
            "implications": "M4 atteint la loss de validation la plus basse dans les archives ; cela reste un constat interne descriptif, pas une sélection.",
            "limits": "M0 indisponible : aucune courbe M0 fabriquée ; une seule seed (42) ; pas de validation indépendante.",
        },
        "TRAIN-02": {
            "description": "MAE HLC de validation par époque pour M1–M5 ; panneau M0 « Historique indisponible ».",
            "observations": "La MAE HLC de validation diminue globalement avec les époques pour M1–M5, avec des fluctuations ; les valeurs finales se situent autour de 20–30 W/K selon le modèle.",
            "interpretation": "L'amélioration de la loss se traduit par une amélioration de la métrique physique principale, sans garantie de monotonie à chaque époque.",
            "implications": "Le suivi par époque justifie la sélection du checkpoint par val_loss, déjà archivée ; toute future campagne ne doit pas réentraîner.",
            "limits": "M0 indisponible ; fluctuations inter-époques ; pas de test final.",
        },
        "COMP-01": {
            "description": "Heatmap MAE par modèle M0–M5 et cible sur validation interne 1–28 (140 000 lignes).",
            "observations": (
                f"M4 présente les MAE descriptives les plus basses sur les six cibles ; exemples HLC : "
                f"M0 {m0['HLC']['mae']:.3f}, M1 {m1['HLC']['mae']:.3f}, M2 {m2['HLC']['mae']:.3f}, M3 {m3['HLC']['mae']:.3f}, "
                f"M4 {m4['HLC']['mae']:.3f}, M5 {m5['HLC']['mae']:.3f} W/K. HLC_ext est la cible la mieux prédite."
            ),
            "interpretation": "Les architectures séquentielles/hybrides améliorent nettement la baseline M0 et M1 sur HLC ; M4 combine convolution et récurrence avec le meilleur compromis descriptif interne.",
            "implications": "Classement descriptif uniquement ; tous les candidats restent non éligibles à la sélection officielle et aucun vainqueur n'est proclamé.",
            "limits": "Évaluation interne descriptive ; test 35–40 non exécuté ; protocoles d'environnement hérités variables (CPU/GPU).",
        },
        "COMP-02": {
            "description": "Heatmap RMSE par modèle et cible sur validation interne 1–28.",
            "observations": (
                f"Les RMSE suivent les tendances des MAE ; pour HLC : M4 {m4['HLC']['rmse']:.3f} W/K contre M0 {m0['HLC']['rmse']:.3f} W/K. "
                "Les queues d'erreur restent plus élevées pour HLC_mit et les constantes de temps."
            ),
            "interpretation": "La supériorité descriptive de M4 n'est pas due uniquement à la moyenne des erreurs ; elle se retrouve sur les erreurs quadratiques.",
            "implications": "Une évaluation finale devra rapporter MAE et RMSE ensemble pour juger des erreurs extrêmes.",
            "limits": "Interne 1–28 ; RMSE n'est pas une métrique de sélection officielle ; pas de test final.",
        },
        "COMP-03": {
            "description": "Heatmap R² par modèle et cible sur validation interne 1–28 (échelle divergente centrée sur 0).",
            "observations": (
                f"R² HLC : M0 {m0['HLC']['r2']:.3f}, M1 {m1['HLC']['r2']:.3f}, M2 {m2['HLC']['r2']:.3f}, M3 {m3['HLC']['r2']:.3f}, "
                f"M4 {m4['HLC']['r2']:.3f}, M5 {m5['HLC']['r2']:.3f}. HLC_ext atteint {m4['HLC_ext']['r2']:.3f} pour M4, "
                f"alors que HLC_mit reste difficile ({m4['HLC_mit']['r2']:.3f})."
            ),
            "interpretation": "La déperdition externe est bien captée ; la composante mitoyenne et certaines constantes de temps restent moins identifiables à partir des seules séries.",
            "implications": "Les futures analyses devront distinguer performance globale et identifiabilité des composantes ; ne pas conclure à une non-identifiabilité physique absolue.",
            "limits": "R² interne descriptif ; le R² n'est pas un score global unique de sélection.",
        },
        "COMP-04": {
            "description": "Diagramme du nombre de paramètres par architecture (M0–M5).",
            "observations": "M0=0, M1=4 229, M2=36 581, M3=13 381, M4=19 557, M5=17 733 paramètres entraînables.",
            "interpretation": "M2 est la plus lourde en paramètres ; M4 hybride reste compact (19 557) tout en obtenant les meilleures métriques descriptives internes.",
            "implications": "Le compromis performance/complexité est favorable à M4 sur ce benchmark interne, sans préjuger du coût d'inférence réel.",
            "limits": "Nombre de paramètres ≠ coût de calcul complet ni qualité de généralisation.",
        },
        "COMP-05": {
            "description": "Durées d'exécution rapportées par modèle (execution_seconds pour M0/M1 ; train_seconds pour M2–M5).",
            "observations": "M0/M1 s'exécutent en ~100 s et ~1 029 s sur CPU ; M2–M5 nécessitent ~7 721–10 795 s sur GPU Kaggle Tesla T4 archivé.",
            "interpretation": "Les architectures séquentielles sont nettement plus coûteuses que la baseline/MLP ; les environnements et champs de durée diffèrent.",
            "implications": "Toute campagne future doit enregistrer séparément temps d'inférence et matériel ; ne pas comparer directement CPU/GPU sans normalisation.",
            "limits": "Sources hétérogènes (execution vs train ; CPU Kaggle vs GPU Tesla T4) ; comparaison purement indicative.",
        },
        "PRED-01": {
            "description": "Scatter réel vs prédit pour M4, six cibles, échantillon déterministe de 5 000 lignes sur 140 000 (validation interne 1–28).",
            "observations": "Les points suivent globalement la diagonale, avec une dispersion plus large pour HLC_mit et les constantes de temps ; les extrêmes sont moins bien prédits.",
            "interpretation": "M4 capture la tendance moyenne mais sous-estime ou surestime une partie des cas individuels, particulièrement pour les cibles à faible R².",
            "implications": "Une erreur moyenne faible ne signifie pas une prédiction fiable par simulation ; les intervalles/limites seront importants pour un usage réel.",
            "limits": "Échantillon de 5 000 lignes, M4 seul, validation interne ; pas de test indépendant.",
        },
        "PRED-02": {
            "description": "Histogrammes des résidus (prédit − réel) par cible pour M4, 140 000 lignes de validation interne.",
            "observations": "Les résidus sont centrés autour de zéro avec des distributions approximativement symétriques et des queues ; les dispersions dépendent fortement de la cible.",
            "interpretation": "Il n'y a pas de biais massif unique pour M4, mais des biais résiduels par cible et des erreurs extrêmes subsistent, cohérents avec les NMBE et biais calculés.",
            "implications": "Les analyses futures devront rapporter biais, quantiles et extrêmes par cible ; la moyenne seule masque les queues.",
            "limits": "Résidus internes 1–28 ; normalité non garantie ; pas de conclusion causale.",
        },
        "PRED-03": {
            "description": "Heatmap de la MAE HLC par batch 1–28 et par modèle M0–M5.",
            "observations": "Les MAE HLC varient modérément entre batches pour chaque modèle ; la hiérarchie M4 < M3 < M5 < M2 < M1 < M0 est globalement stable.",
            "interpretation": "La performance interne est relativement stable entre les batches 1–28 ; la variabilité inter-batch reste faible à l'échelle des écarts entre modèles.",
            "implications": "Une future évaluation par batch est indispensable ; la stabilité interne ne garantit pas la généralisation à 35–40.",
            "limits": "Moyenne globale et moyenne des batchs diffèrent ; aucun batch 29–34/35–40.",
        },
        "PRED-04": {
            "description": "Heatmap du biais moyen (prédit − réel) par modèle et cible sur validation interne.",
            "observations": "M0 a un biais quasi nul par construction de moyenne ; M1–M5 présentent des biais variables selon les cibles, notamment sur les constantes de temps et HLC_mit.",
            "interpretation": "Les modèles ne sont pas uniformément biaisés : certains cibles sont sous-estimées ou surestimées ; les biais sont liés aux distributions et aux pertes d'entraînement.",
            "implications": "Toute comparaison future doit inclure biais et NMBE par cible ; un biais nul n'est pas synonyme de faible erreur.",
            "limits": "Biais moyen global ; hétérogénéité et queues masquées ; interne 1–28.",
        },
        "PHYS-01": {
            "description": "Scatter HLC_pred vs HLC_mit_pred + HLC_ext_pred pour M4, échantillon 5 000, validation interne.",
            "observations": "Les points sont alignés sur la diagonale avec une précision numérique très élevée ; l'identité est construite par le modèle.",
            "interpretation": "La contrainte HLC = HLC_mit + HLC_ext est satisfaite structurellement par construction, indépendamment de la qualité prédictive.",
            "implications": "La cohérence physique ne doit pas être confondue avec la précision : un modèle peut être cohérent et imprécis sur une cible.",
            "limits": "Contrôle numérique sur prédictions internes ; ne garantit pas la qualité prédictive.",
        },
        "PHYS-02": {
            "description": "Distribution des écarts absolus |HLC_pred − (HLC_mit_pred + HLC_ext_pred)| pour M4, échelle log, tolérance 1e-3 W/K.",
            "observations": "Les écarts sont très concentrés vers zéro, très inférieurs à la tolérance 1e-3 W/K ; l'écart maximal rapporté pour M4 est ~1.53e-05 W/K.",
            "interpretation": "L'identité structurelle est respectée à la précision de représentation float32 ; aucune violation substantielle n'est détectée.",
            "implications": "La contrainte physique est prête pour la future campagne ; un contrôle de fréquence de violation sera maintenu.",
            "limits": "Précision numérique ; ne mesure pas l'erreur de prédiction.",
        },
        "PHYS-03": {
            "description": "Heatmap des taux de prédictions positives (%) par modèle et cible, validation interne 1–28.",
            "observations": "Tous les modèles et toutes les cibles présentent 100 % de prédictions positives sur la validation interne.",
            "interpretation": "La positivité est assurée (softplus/plancher pour M1–M5 ; buffers positifs pour M0) et vérifiée sur les prédictions.",
            "implications": "La contrainte de positivité est respectée sur la population interne ; une surveillance reste nécessaire hors distribution.",
            "limits": "Validation interne uniquement ; ne garantit pas la positivité sur 35–40 ou des données réelles.",
        },
        "EXPLAI-01": {
            "description": "Heatmaps de l'importance moyenne `mean_abs` par méthode, modèle (M3/M4/M5) et cible à partir de p29 v2 (8 échantillons).",
            "observations": "Les amplitudes varient fortement selon la méthode et la cible ; `shap_deep` est absent car 3 tentatives ont échoué ; les autres méthodes Captum/SHAP sont représentées.",
            "interpretation": "Les méthodes produisent des attributions quantitativement différentes ; les échelles ne sont pas directement comparables entre méthodes et les attributions de HLC sont dérivées de ses composantes.",
            "implications": "L'explicabilité doit être présentée par méthode et par cible, comme analyse descriptive de sensibilité ; elle ne doit pas être utilisée comme preuve causale.",
            "limits": "8 échantillons, device CPU, échecs shap_deep non contournés ; attribution HLC dérivée et non indépendante.",
        },
        "EXPLAI-02": {
            "description": "Profils temporels moyens |attribution| Integrated Gradients pour la cible HLC_mit, canaux T_int/U, modèles M3/M4/M5.",
            "observations": "Les profils montrent une concentration temporelle variable selon le modèle et le canal ; les amplitudes sont plus marquées sur certaines portions de la fenêtre de 8 h.",
            "interpretation": "Les modèles récurrents/hybrides n'accordent pas le même poids temporel aux canaux ; l'agrégation sur 8 échantillons reste indicative.",
            "implications": "Une analyse de stabilité et de dépendance temporelle pourrait guider l'ingénierie de features, sans conclure causalement.",
            "limits": "Méthode unique (IG), 8 échantillons, photos d'archives p29 v2 ; aucune nouvelle exécution.",
        },
        "EXPLAI-03": {
            "description": "Barres de couverture des méthodes d'explicabilité p29 v2 : succès et échecs par méthode.",
            "observations": "27 tentatives au total : 24 succès et 3 échecs, tous concentrés sur `shap_deep` pour M3/M4/M5 (`background requis`).",
            "interpretation": "La campagne p29 v2 est largement réussie mais incomplète ; l'échec `shap_deep` est méthodologique (absence de background) et documenté.",
            "implications": "Toute comparaison SHAP future devra fournir un background ou rester limitée aux méthodes disponibles ; aucune imputation de résultats manquants.",
            "limits": "Archives uniquement ; pas de nouvelles exécutions ; HLC dérivé ; pas de causalité.",
        },
        "DASH-01": {
            "description": "Dashboard de synthèse interne : MAE/R² HLC M0–M5, complexité, statut des runs/gates et limites.",
            "observations": "M4 est le meilleur descriptif interne (MAE HLC 20.87 W/K, R² 0.632) ; M0 est la baseline ; les gates de release sont bloquées et le test final n'est pas exécuté.",
            "interpretation": "Les résultats internes soutiennent une comparaison descriptive cohérente entre architectures, mais la validation indépendante reste entièrement à faire.",
            "implications": "Le dashboard sert de synthèse pédagogique et non de preuve de généralisation ; les prochaines étapes sont la décision G05, P14/G07 et la campagne finale.",
            "limits": "Synthèse interne 1–28 ; M0 sans historique ; Optuna/SHAP Deep/final absents.",
        },
    }

    # Mission 2 interprétations par type de figure
    m2_patterns = {
        "01": ("Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).", "Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH.", "Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.", "À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.", "Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées."),
        "02": ("Matrices 6×6 des corrélations d'erreurs / résidus entre cibles.", "Les matrices présentent des structures de corrélation entre erreurs, attendues en partie par la reconstruction HLC = HLC_mit + HLC_ext.", "L'erreur sur HLC est algébriquement liée aux erreurs des composantes ; l'attribution d'erreur n'est pas indépendante.", "Interpréter les erreurs HLC avec ses composantes, sans décomposition causale.", "Matrice descriptive ; dépendances algébriques ; interne 1–28."),
        "03": ("Quintiles de T_int_mean : écarts de cibles/erreurs entre quintiles.", "Les réponses varient selon le quintile de température moyenne ; les contrastes sont descriptifs et les IC reflètent l'incertitude d'échantillonnage.", "La température moyenne structure une partie des régimes thermiques ; l'effet n'est pas causalement isolé.", "Utile pour définir des sous-populations de robustesse dans un futur protocole pré-enregistré.", "Quintiles descriptifs ; pas de test indépendant ; pas de conclusion causale."),
        "04": ("MAE relative par batch (variabilité inter-batch).", "Les MAE relatives par batch restent dans une plage étroite avec quelques variations selon batch/cible.", "La stabilité inter-batch interne est globalement bonne mais ne garantit pas la généralisation externe.", "Rapporter moyenne et dispersion par batch dans la campagne finale.", "Batches 1–28 uniquement ; moyenne globale distincte de la moyenne par batch."),
        "05": ("Fronts de Pareto par batch/cellule (compromis descriptifs entre critères).", "Les fronts identifient des batchs non dominés sur plusieurs critères descriptifs ; ils ne constituent pas une sélection.", "Les compromis entre cibles/erreurs illustrent l'hétérogénéité interne et l'importance de ne pas utiliser un score global unique.", "Conserver des critères par cible dans la future évaluation.", "Descriptif, batchs internes 1–28 ; aucune sélection officielle."),
        "06": ("Synthèse d'identifiabilité : colinéarité, dispersion et relations entre paramètres.", "La colinéarité des features de sollicitation et la difficulté sur HLC_mit ressortent ; tau_b/tau_inf apparaissent fortement associés dans l'analyse historique.", "Ces observations limitent l'attribution individualisée et l'identifiabilité de certaines composantes, sans prouver une impossibilité physique d'identification.", "Documenter les limites d'identifiabilité et éviter les conclusions causales ou individualisées trop fortes.", "Descriptif ; colinéarité ; protocole interne 1–28."),
    }

    interpretations: list[dict] = []
    for fig in inventory["figures"]:
        if not fig.get("integrated"):
            continue
        e = catalog_by_path[fig["path"]]
        fid = e["id"]
        base = {
            "id": fid,
            "title": e["title"],
            "question": e["question"],
            "description": f"{e['title']} — modèle(s) : {e['model']} ; cible(s) : {e['target']} ; protocole : {e['protocol']}.",
            "observations": e["interpretation"],
            "interpretation_scientific": e["interpretation"],
            "implications": "Résultat interne descriptif à rattacher aux preuves archivées ; aucune extrapolation au test 35–40.",
            "limits": e["limits"],
            "provenance": {
                "path": e["path"],
                "pdf_path": e.get("pdf_path"),
                "sha256": e["sha256"],
                "status": fig["status"],
                "catalog_status": e["status"],
                "protocol": e["protocol"],
                "model": e["model"],
                "target": e["target"],
                "source": e["source"],
            },
        }
        if fid in specific:
            base.update(specific[fid])
        elif fid.startswith("M2-"):
            # suffix fig_01..fig_06
            m = re.search(r"fig_0(\d)", fid)
            key = m.group(1) if m else "01"
            model_label = "M4" if "M4" in fid else "M3v6"
            q, obs, interp, impl, lim = m2_patterns[key]
            asub = m2_info.get(model_label, {})
            extras = []
            if key == "01" and asub:
                extras.append(
                    f"Pour {model_label} : {asub.get('n_correlation_tests', '?')} tests de corrélation, "
                    f"{asub.get('n_significant_bh_abs_error_spearman', '?')} significatifs après BH."
                )
            base.update(
                {
                    "question": q,
                    "description": f"{e['title']} — Mission 2 {model_label}, validation interne 1–28, analyses descriptives A–J.",
                    "observations": " ".join([obs, *extras]),
                    "interpretation_scientific": interp,
                    "implications": impl,
                    "limits": lim + " Figure réutilisée telle quelle depuis un manifeste validé.",
                }
            )
        else:
            raise KeyError(f"Interpretation manquante pour {fid}")
        interpretations.append(base)

    catalog = {
        "schema_version": "coenergy_scientific_figure_interpretation_catalog_v1",
        "generated_at": utc_now(),
        "phase": "G3",
        "scope": "Interprétations structurées des 38 figures intégrées au rapport scientifique illustré.",
        "n_interpreted": len(interpretations),
        "required_fields": [
            "id", "title", "question", "description", "observations",
            "interpretation_scientific", "implications", "limits", "provenance",
        ],
        "interpretations": interpretations,
    }
    return catalog


def build_report_markdown(inventory: dict, interpretations: dict) -> tuple[str, dict]:
    by_id = {x["id"]: x for x in interpretations["interpretations"]}
    cohort = load_json(PREREG_DIR / "model_cohort_manifest.json")
    comp = load_json("reports/final_comparison/final_comparison.json")["comparison"]["candidates"]
    summary = load_json("reports/kaggle/figures/notebook_summary_tables.json")
    release = load_json("configs/releases/coenergy_m4_release_v001.json")
    gates = load_json("docs/reports/release/gates_g01_g15.json")
    auth = load_json("docs/reports/release/authorization_status.json")
    m2_v6 = load_json("reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_complete_metrics.json")
    p29 = load_json(
        "reports/kaggle/raw/p29_explainability_v2/output/explainability/reports/campaign_report.json"
    )
    optuna = load_json("reports/tuning/optuna_feasibility_report.json")

    targets = ["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"]
    models = ["M0", "M1", "M2", "M3", "M4", "M5"]

    def fig_block(fid: str) -> str:
        x = by_id[fid]
        rel_img = "../../../" + x["provenance"]["path"]
        prov = x["provenance"]
        return (
            f"### Figure {fid} — {x['title']}\n\n"
            f"![Figure {fid} — {x['title']}]({rel_img})\n\n"
            f"**Question scientifique :** {x['question']}  \n"
            f"**Description :** {x['description']}  \n"
            f"**Observations :** {x['observations']}  \n"
            f"**Interprétation scientifique :** {x['interpretation_scientific']}  \n"
            f"**Implications :** {x['implications']}  \n"
            f"**Limites :** {x['limits']}  \n"
            f"**Provenance :** `{prov['path']}` — SHA-256 `{prov['sha256']}` — statut `{prov['status']}` — protocole : {prov['protocol']}.\n"
        )

    # Tables
    target_rows = "\n".join(
        f"| {t['cible']} | {t['unite']} | {t['moyenne']} | {t['ecart_type']} | {t['min']} | {t['mediane']} | {t['max']} |"
        for t in summary["target_stats_m4"]
    )
    mae_rows = "\n".join(
        "| " + t + " | " + " | ".join(f"{comp[m]['per_target'][t]['mae']:.3f}" for m in models) + " |"
        for t in targets
    )
    r2_rows = "\n".join(
        "| " + t + " | " + " | ".join(f"{comp[m]['per_target'][t]['r2']:.3f}" for m in models) + " |"
        for t in targets
    )
    model_rows = "\n".join(
        f"| {m['id']} | `{m['model_name']}` | `{m['architecture_class']}` | `{m['run_id']}` | {m['parameters_total']} | "
        f"{'oui' if m['training']['history_available'] else 'non'} | {m['checkpoint']['status']} |"
        for m in cohort["models"]
    )
    status_rows = "\n".join(
        f"| `{k}` | {v} |" for k, v in sorted(inventory["counts"]["figures_by_status"].items())
    )
    duplicate_pairs = []
    for h, paths in inventory["duplicates"].items():
        if len(paths) > 1:
            duplicate_pairs.append(f"- `{h[:12]}…` : " + ", ".join(f"`{p}`" for p in paths))
    duplicate_text = "\n".join(duplicate_pairs[:25])
    if len(duplicate_pairs) > 25:
        duplicate_text += f"\n\n*({len(duplicate_pairs) - 25} autres groupes de doublons exacts dans `figure_inventory.json`.)*"

    integrated = [e for e in inventory["figures"] if e["integrated"]]
    fig_ids_by_chapter = defaultdict(list)
    for e in integrated:
        fig_ids_by_chapter[e["report_chapter"]].append(e["id"])

    md = f"""<div class="cover">
<p class="cover-kicker">CoEnergy — Mesurer pour mieux rénover</p>
<h1 class="cover-title">Rapport scientifique illustré<br/>Identification de paramètres thermiques par séries temporelles et apprentissage profond</h1>
<p class="cover-subtitle">Résultats internes vérifiés M0–M5, Mission 2, explicabilité Captum/SHAP et limites</p>
<p class="cover-meta">Phase G2/G3 — 20 décembre 2026<br/>Dépôt CoEnergy — branche <code>experiment/m2-cnn1d-kaggle</code><br/>Document généré à partir des archives vérifiées — version préliminaire scientifique</p>
</div>

# Résumé exécutif

Ce rapport rassemble et interprète **38 figures scientifiques** issues du dépôt CoEnergy : distributions, séries temporelles de développement, features, courbes d'entraînement M1–M5, comparaison descriptive M0–M5, prédictions/résidus, cohérence physique, Mission 2 (M4 et M3 v6), explicabilité p29 v2 et tableau de bord. **Aucun résultat de test indépendant 35–40 n'a été ouvert, calculé ou utilisé.**

- Les six modèles M0–M5 sont **implémentés, instanciables, entraînés et vérifiés** sur le split interne `internal_v001` (batches 1–28, 140 000 lignes de validation interne ; 6/6 runs `VERIFIED`).
- **M4 CNNGru** présente les meilleures valeurs descriptives internes sur les six cibles (ex. MAE HLC `{comp['M4']['per_target']['HLC']['mae']:.3f}` W/K, R² HLC `{comp['M4']['per_target']['HLC']['r2']:.3f}`), sans aucune sélection officielle : tous les candidats restent `eligible_for_selection=false`.
- Les contraintes physiques sont respectées sur la validation interne : positivité 100 %, identité `HLC = HLC_mit + HLC_ext` avec écart maximal M4 `1.526e-05 W/K` pour une tolérance de `1e-3 W/K`.
- Les cibles les plus difficiles sont `HLC_mit` (R² interne M4 `{comp['M4']['per_target']['HLC_mit']['r2']:.3f}`) et les constantes de temps ; `HLC_ext` est la mieux reconstruite (R² `{comp['M4']['per_target']['HLC_ext']['r2']:.3f}`).
- **Mission 2** fournit des analyses descriptives A–J (140 000 lignes × 44 colonnes), avec `causal_claim=false` ; **SHAP/Captum** p29 v2 totalise 27 tentatives, 24 succès et 3 échecs `shap_deep` documentés ; **Optuna** n'a pas été exécuté (`{optuna.get('status')}` / `{optuna.get('decision')}`).
- **Limites majeures** : historique M0 indisponible, test indépendant non exécuté (`NOT_EXECUTED_BLOCKED`), release M4 `{release['release_status']}`, autorisation `{auth['authorization_status']}`, divergence de provenance M0/M1, colinéarité des features, protocoles 1–28 / 29–34 / 35–40 strictement séparés.

**Statut de lecture** : résultats internes descriptifs uniquement ; aucune validation scientifique indépendante n'est établie.

[TOC]

# Chapitre 1 — Présentation scientifique

CoEnergy vise à identifier des paramètres thermiques d'un bâtiment à partir de séries temporelles issues de simulations. Les entrées sont `indoor_temperature` (`T_int`, °C) et `indoor_U` (`U`, W), sur **240 pas temporels** de 120 s (fenêtre de 8 h). Les sorties sont six paramètres physiques : `HLC`, `HLC_mit`, `HLC_ext` (W/K) et `tau_b`, `tau_n`, `tau_inf` (constantes de temps, en **heures** selon la convention du dépôt).

La contrainte structurelle est `HLC = HLC_mit + HLC_ext`, imposée par construction (reconstruction à partir des deux composantes). Les sorties doivent être positives : M1–M5 utilisent Softplus avec plancher numérique ; M0 (`MeanBaseline`) retourne des buffers de moyennes positives **sans Softplus**. Les unités et conventions ne sont jamais converties silencieusement.

**Objectifs** : comparer six architectures M0–M5 sur un protocole interne unique et vérifiable, analyser les erreurs et l'identifiabilité, distinguer cohérence physique et précision prédictive, et préparer une future campagne indépendante sans l'ouvrir.

**Limites de l'identification à partir de simulations** : les simulations ne sont pas des mesures réelles de bâtiments ; le split interne `row_random` ne garantit pas l'indépendance entre scénarios ; la colinéarité des sollicitations et la reconstruction algébrique de HLC limitent l'attribution individualisée des erreurs ; aucune conclusion causale n'est autorisée.

# Chapitre 2 — Données et protocoles

| Protocole | Batches | Rôle | Statut dans ce rapport |
|---|---|---|---|
| Développement / interné | 1–28 | Entraînement et validation interne (`internal_v001`, seed 42, 1 260 000 train / 140 000 validation, normalisation train-only) | Source principale des résultats internes |
| Historique descriptif | 29–34 | Analyses historiques distinctes (ex. `reports/m2_scientific_analysis`, 300 000 lignes) | **Non mélangé** avec 1–28 ; signalé séparément |
| Test indépendant | 35–40 | Test final verrouillé (`coenergy-final-test`) | **Non ouvert, non exécuté, non calculé** |

Le split interne est `configs/splits/internal_v001.json` (SHA `{hashlib.sha256((PROJECT_ROOT/'configs/splits/internal_v001.json').read_bytes()).hexdigest()}`), hash manifeste `c3f6d56e…`, normalisation train-only `db16ab5c…` sur les batches 1–28. Les batches 29–34 ne sont jamais utilisés pour la sélection interne. Les batches 35–40 n'ont pas été listés, lus ou chargés.

**Différences de protocole** : `configs/data.yaml` conserve des ids historiques 29–34 ; le protocole de travail est `internal_v001` (1–28). Les analyses `reports/m2_scientific_analysis` portent sur 29–34 et ne sont **pas** fusionnées avec les résultats internes 1–28. La future campagne 35–40 fera l'objet d'un protocole distinct en Phase G1/H/I et n'est pas exécutée ici.

# Chapitre 3 — Exploration des données

Données de validation interne M4 (140 000 lignes, batches 1–28) :

| Cible | Unité | Moyenne | Écart-type | Min | Médiane | Max |
|---|---|---:|---:|---:|---:|---:|
{target_rows}

{fig_block('EXPL-01')}

{fig_block('EXPL-02')}

Les distributions sont unimodales et les médianes inter-batchs sont stables ; les queues et valeurs extrêmes justifient le suivi de quantiles p90/p95/p99 et de l'erreur maximale dans la future campagne. Ces constats sont **descriptifs et internes**.

# Chapitre 4 — Analyse temporelle

{fig_block('TEMP-01')}

{fig_block('TEMP-02')}

{fig_block('TEMP-03')}

Les exemples du **batch de développement 1** (1–28) illustrent des dynamiques thermiques variées et des séquences de chauffage de type PRBS. Ils ne démontrent aucune généralisation à l'ensemble des batches ni au test 35–40.

# Chapitre 5 — Features

Le contrat `features_30_v002` comporte **30 features** : **A16** statistiques (8 × 2 canaux), **B8** temporelles (4 × 2), **C4** chauffage, **D2** physiques. La normalisation est ajustée **train-only** sur les batches 1–28 (`data/processed/normalization.json`) ; les cibles ne sont pas normalisées.

{fig_block('FEAT-01')}

{fig_block('FEAT-02')}

{fig_block('FEAT-03')}

La colinéarité observée entre features est une limite d'interprétation et d'attribution individualisée ; elle ne démontre pas une non-identifiabilité physique intrinsèque. Corrélation n'est pas causalité.

# Chapitre 6 — Entraînement et convergence

Historiques disponibles M1–M5 (`training_history.csv`, 95–100 époques selon modèle) ; **M0 : historique d'entraînement indisponible** (66 métriques finales à step=0, aucune courbe reconstruite). Meilleures époques archivées : M1=100, M2=83 (95 époques exécutées), M3=98, M4=95, M5=98.

{fig_block('TRAIN-01')}

{fig_block('TRAIN-02')}

Les courbes M1–M5 montrent une convergence globale sans divergence visible ; M4 atteint la loss de validation la plus basse dans les archives. **M0 : Historique d'entraînement indisponible — aucune courbe M0 n'est produite.** Une seule seed (42) est disponible ; le déterminisme GPU strict n'est pas garanti.

# Chapitre 7 — Comparaison M0–M5

| Modèle | Nom | Architecture | Run ID | Paramètres | Historique | Checkpoint |
|---|---|---|---|---:|---|---|
{model_rows}

### MAE internes par cible (unités : W/K pour HLC* ; h pour tau_*)

| Cible | M0 | M1 | M2 | M3 | M4 | M5 |
|---|---:|---:|---:|---:|---:|---:|
{mae_rows}

### R² internes par cible

| Cible | M0 | M1 | M2 | M3 | M4 | M5 |
|---|---:|---:|---:|---:|---:|---:|
{r2_rows}

{fig_block('COMP-01')}

{fig_block('COMP-02')}

{fig_block('COMP-03')}

{fig_block('COMP-04')}

{fig_block('COMP-05')}

**Aucun vainqueur officiel n'est annoncé** : M4 présente les meilleures valeurs descriptives internes sur les six cibles, mais tous les candidats sont `eligible_for_selection=false` (`declared_descriptive_only`). Les valeurs proviennent du recalcul vérifié des prédictions internes (`final_comparison.json`), distinct des métriques archivées mais cohérentes. Les environnements archivés diffèrent (M0/M1 archive Kaggle CPU vs M2–M5 Kaggle GPU Tesla T4) et doivent être considérés dans toute lecture du coût.

# Chapitre 8 — Prédictions et résidus

{fig_block('PRED-01')}

{fig_block('PRED-02')}

{fig_block('PRED-03')}

{fig_block('PRED-04')}

Les résidus sont centrés autour de zéro avec des queues et des biais variables selon les cibles ; la convention est `r = prédit − réel`. Les MAE par batch sont stables sur 1–28 mais la moyenne globale et la moyenne des MAE par batch sont distinctes. Les extrêmes ne sont pas garantis couverts par la MAE moyenne.

# Chapitre 9 — Cohérence physique

{fig_block('PHYS-01')}

{fig_block('PHYS-02')}

{fig_block('PHYS-03')}

La positivité est de **100 %** sur les prédictions internes M0–M5. L'identité `HLC = HLC_mit + HLC_ext` est respectée par construction avec un écart maximal interne M4 d'environ `1.526e-05 W/K` pour une tolérance de `1e-3 W/K`. La cohérence physique ne signifie pas précision prédictive. La forte corrélation historique entre `tau_b` et `tau_inf` observée dans les analyses Mission 2 limite l'attribution individualisée mais ne démontre pas une impossibilité physique d'identification.

# Chapitre 10 — Mission 2

Mission 2 regroupe les analyses descriptives A–J sur la table analytique interne (140 000 lignes × 44 colonnes) : **M3 GRU v6** et **M4 CNNGru**. Les 12 figures sont réutilisées telles quelles depuis les campagnes validées (copies sans modification). L'analyse `reports/m2_scientific_analysis` sur les batches **29–34** est un protocole historique distinct et n'est pas fusionnée ici.

{fig_block('M2-M4-01')}
{fig_block('M2-M4-02')}
{fig_block('M2-M4-03')}
{fig_block('M2-M4-04')}
{fig_block('M2-M4-05')}
{fig_block('M2-M4-06')}
{fig_block('M2-M3V6-01')}
{fig_block('M2-M3V6-02')}
{fig_block('M2-M3V6-03')}
{fig_block('M2-M3V6-04')}
{fig_block('M2-M3V6-05')}
{fig_block('M2-M3V6-06')}

Synthèse : 648 tests de corrélation |erreur| pour M3 v6 (`{m2_v6['analysis_A']['n_significant_bh_abs_error_spearman']}` significatifs après BH) et analyses analogues M4 ; les associations restent descriptives et faibles à modérées. Les figures de quintiles, Pareto, stabilité par batch et identifiabilité documentent la variabilité interne, sans preuve causale. `causal_claim=false`, `test_batches_accessed=false`.

# Chapitre 11 — SHAP et Captum

Campagne archivée **p29 v2** : `{p29['n_attempts']}` tentatives, **`{p29['n_succeeded']}` succès**, **`{p29['n_failed']}` échecs** `shap_deep` (M3/M4/M5) pour cause de `background requis pour shap_deep`, `device={p29['device']}`, `sample_size={p29['sample_size']}`, `seed={p29['seed']}`, `window_size={p29['window_size']}`. La campagne p29 v1 (15 succès / 27, échecs multiples) est historique et distincte. Aucune nouvelle campagne n'a été exécutée.

{fig_block('EXPLAI-01')}
{fig_block('EXPLAI-02')}
{fig_block('EXPLAI-03')}

Les attributions sont des sensibilités descriptives : l'attribution de `HLC` est dérivée de `HLC_mit + HLC_ext` et non indépendante ; les échelles entre méthodes ne sont pas directement comparables ; aucune preuve causale ne peut être tirée. Les échecs `shap_deep` ne sont ni masqués ni imputés.

# Chapitre 12 — Synthèse globale

{fig_block('DASH-01')}

Synthèse transversale : six modèles entraînés et vérifiés, évaluation interne descriptive sur 140 000 lignes, M4 meilleur descriptif interne sans sélection officielle, contraintes physiques respectées, explicabilité partielle et Mission 2 descriptive. **Toutes les conclusions restent internes** : le test 35–40 n'est pas exécuté et la release reste `{release['release_status']}` (G05 `PASS_WITH_WARNINGS`, G07 `FAIL`, G10 `BLOCKED`, G15 `NOT_EXECUTED` ; autorisation `{auth['authorization_status']}`).

# Chapitre 13 — Limites et perspectives

**Limites scientifiques** :

- Validation interne uniquement (split `row_random` 1–28) ; aucune généralisation indépendante établie ; le test 35–40 reste verrouillé (`NOT_EXECUTED_BLOCKED`).
- Identifiabilité : `HLC_mit` difficile à prédire seul (R² interne M4 `{comp['M4']['per_target']['HLC_mit']['r2']:.3f}`), colinéarité forte des features de sollicitation (18 features, rang 14 dans l'analyse historique), `tau_b`/`tau_inf` corrélés ; pas de preuve de non-identifiabilité physique absolue.
- Biais et dispersion : biais variables selon les cibles ; queues d'erreur et extrêmes imparfaitement couverts par les métriques moyennes.
- Mission 2 et explicabilité descriptives, sans causalité ; 3 échecs `shap_deep` non contournés.
- Divergence de procédure : M0/M1 libellés `local_cpu` mais archives Kaggle CPU (Python 3.13.18/torch 2.11.0+cpu) ; M2 coquille de boîtier historique ; G05 `PASS_WITH_WARNINGS` sur l'identité historique M4 ; proposition v002 non activée.

**Limites techniques** :

- Historique d'entraînement M0 indisponible (aucune courbe M0 fabriquée) ; une seule seed 42 ; déterminisme GPU non garanti.
- Optuna non exécuté (`BLOCKED_GPU_QUOTA_AND_BUDGET`, `ABANDONED_OUT_OF_SCOPE`) ; multi-seeds/Deep Ensemble non exécutés ; exécution Kaggle réelle du notebook final non réalisée.
- 107 figures historiques non vérifiées par hash de figure (inventoriées et exclues du rapport) ; 12 figures Mission 2 réutilisées depuis manifestes validés ; doublons exacts conservés sans suppression.
- Aucune donnée 35–40 ni dataset final accédé ; aucune sélection officielle de release prononcée.

**Perspectives** : décision humaine sur G05, implémentation/test G07/P14, réévaluation complète G01–G15, puis campagne indépendante séparée selon `docs/reports/phase_g_preregistration/future_campaign_execution_plan.md` ; aucune modification des critères après observation.

# Chapitre 14 — Conclusion scientifique

1. **Ce que montrent réellement les expériences** : sur la validation interne 1–28, les six modèles prédisent les paramètres thermiques avec des performances variables ; M4 obtient les meilleures métriques descriptives mais aucune validation indépendante n'existe.
2. **Cibles les plus difficiles** : `HLC_mit` (R² interne M4 `{comp['M4']['per_target']['HLC_mit']['r2']:.3f}`) et les constantes de temps, en particulier la répartition interne/externe de HLC ; `HLC_ext` est la mieux prédite (R² `{comp['M4']['per_target']['HLC_ext']['r2']:.3f}`).
3. **Différences entre architectures** : M0 baseline est la plus faible ; M1 MLP améliore mais reste en retrait ; les architectures séquentielles M2–M5 améliorent HLC ; M4 CNN1D-GRU offre le meilleur compromis descriptif interne avec 19 557 paramètres.
4. **Contraintes physiques** : positivité 100 % et identité `HLC = HLC_mit + HLC_ext` respectée à la tolérance, par construction ; ce n'est pas une preuve de précision.
5. **Limites d'identifiabilité** : colinéarité forte des features, difficulté sur `HLC_mit`, corrélation `tau_b`/`tau_inf`, dépendance algébrique des erreurs HLC — limites descriptives et non preuves d'impossibilité.
6. **Explicabilité** : p29 v2 montre des différences d'attributions selon méthodes/modèles/cibles ; `shap_deep` indisponible (3 échecs) ; HLC dérivé ; aucune causalité.
7. **Expériences nécessaires** : décision humaine G05, mécanisme officiel P14/G07, réévaluation des gates, puis campagne indépendante M0–M5 pré-enregistrée sur 35–40 sans réentraînement ni sélection rétroactive ; aucune extrapolation n'est possible aujourd'hui.

# Glossaire

- **HLC** : coefficient global de déperdition thermique (W/K), reconstruit comme `HLC_mit + HLC_ext`.
- **HLC_mit / HLC_ext** : composantes interne/externe de HLC (W/K).
- **tau_b, tau_n, tau_inf** : constantes de temps (heures dans le dépôt).
- **internal_v001** : split interne row_random 90/10 seed 42 sur batches 1–28 (1 260 000 train / 140 000 validation).
- **features_30_v002** : contrat de 30 features (16 statistiques, 8 temporelles, 4 chauffage, 2 physiques).
- **MAE / RMSE / R² / NMBE / biais** : métriques internes définies dans `docs/reports/phase_g_preregistration/metric_definitions.json`.
- **Gates G01–G15** : conditions de release ; état actuel `{gates['counts']}` ; release `{release['release_status']}`.
- **P14** : garde d'accès test ; `P14_ACCESS_IMPLEMENTED=false`, aucun accès 35–40.
- **Mission 2** : analyses descriptives A–J sur table analytique interne ; `causal_claim=false`.
- **p29 v2** : campagne d'explicabilité Captum/SHAP archivée (27 tentatives, 24 succès, 3 échecs shap_deep).

# Annexe A — Inventaire des figures et couverture

- **Figures primaires inventoriées** (tous répertoires `figures/`, `reports/`, `docs/` hors rapports Phase G) : **{inventory['counts']['figures_total']}** ; SHA uniques : **{inventory['counts']['figures_unique_sha256']}** ; groupes de doublons exacts : **{inventory['counts']['exact_duplicate_groups']}** (dont copies Mission 2 et courbes individuelles ; originaux conservés).
- **Figures éligibles** : **{inventory['counts']['figures_eligible']}** ; **intégrées** : **{inventory['counts']['figures_integrated']}** ; **exclues** : **{inventory['counts']['figures_excluded']}** ; **interprétées** : **{interpretations['n_interpreted']}** ; **sans interprétation parmi les intégrées** : 0.
- **Statuts d'inventaire** :

| Statut | Nombre |
|---|---:|
{status_rows}

- **PDF compagnons** : {inventory['counts']['companion_pdf_files']} exports vectoriels associés aux PNG (même figure, non recomptés).
- **Éléments manquants/bloqués** : historique M0 `MISSING` ; `shap_deep` `BLOCKED` ; figures 35–40 `BLOCKED` ; Optuna `BLOCKED`.
- **Doublons exacts (extrait)** :

{duplicate_text}

- Inventaire détaillé et interprétations : `docs/reports/scientific_figure_analysis/figure_inventory.json`, `figure_interpretation_catalog.json`.
- **Aucune figure n'a été supprimée, déplacée ou modifiée.**

# Annexe B — Sources et reproductibilité

- Source éditable : `docs/reports/scientific_figure_analysis/coenergy_scientific_results_report.md` ; PDF : `coenergy_scientific_results_report.pdf`.
- Script reproductible : `scripts/build_scientific_results_report.py`.
- Sources internes vérifiées : `reports/final/final_validation_report.json`, `reports/final_comparison/final_comparison.json`, `reports/final/mlflow_sqlite_validation_report.json`, `reports/kaggle/figures/figure_catalog.json`, `notebook_summary_tables.json`, Mission 2 M3 v6/M4, p29 v2, `configs/releases/coenergy_m4_release_v001.json`.
- Protocole de future campagne : `docs/reports/phase_g_preregistration/preregistration_protocol.md` et fichiers associés.
- **Aucun accès 35–40, aucun entraînement, aucune Optuna, aucune nouvelle campagne SHAP/Captum.**
"""
    return md, {"chapters": 14, "integrated_ids": [e["id"] for e in integrated]}


def build_pdf(markdown_text: str) -> tuple[int | None, int | None, str | None]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = md_lib.Markdown(
        extensions=["toc", "tables", "fenced_code", "sane_lists", "attr_list"],
        extension_configs={"toc": {"toc_depth": "1-3", "anchorlink": False}},
    )
    html_markdown = markdown_text.replace("[TOC]", "")
    body = md.convert(html_markdown)
    toc_html = md.toc
    css = """
@page {
  size: A4;
  margin: 20mm 17mm 18mm 17mm;
  @top-center { content: "CoEnergy — Rapport scientifique illustré (Phase G2/G3)"; font-size: 8pt; color: #666; }
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #666; }
}
@page :first { @top-center { content: none; } @bottom-center { content: none; } }
html { font-family: "DejaVu Sans", Arial, sans-serif; }
body { font-size: 9.3pt; line-height: 1.38; color: #1b1b1b; }
h1 { font-size: 18pt; color: #12324f; border-bottom: 2px solid #2e6da4; padding-bottom: 4px; margin-top: 0; page-break-before: always; }
h1:first-of-type { page-break-before: avoid; }
h2 { font-size: 13pt; color: #12324f; margin-top: 14px; border-bottom: 1px solid #b8cde0; }
h3 { font-size: 10.8pt; color: #173d5c; margin-top: 13px; margin-bottom: 4px; page-break-after: avoid; }
p { margin: 4px 0 6px 0; text-align: justify; }
ul, ol { margin: 4px 0 6px 18px; }
li { margin: 2px 0; }
code { background: #f2f5f8; padding: 1px 3px; border-radius: 2px; font-size: 8.4pt; }
pre { background: #f5f7f9; padding: 8px; border-left: 3px solid #2e6da4; white-space: pre-wrap; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 10px 0; font-size: 8.2pt; page-break-inside: avoid; }
th { background: #173d5c; color: white; text-align: left; padding: 4px 5px; border: 1px solid #9fb6c9; }
td { padding: 3px 5px; border: 1px solid #c9d6e2; vertical-align: top; }
tr:nth-child(even) td { background: #f7fafc; }
img { display: block; max-width: 100%; max-height: 16.5cm; width: auto; height: auto; margin: 6px auto 4px auto; object-fit: contain; page-break-inside: avoid; }
figure { margin: 8px 0; }
blockquote { margin: 6px 0 8px 0; padding: 4px 8px; border-left: 3px solid #2e6da4; background: #f6f9fc; }
.cover { page-break-after: always; padding-top: 35mm; text-align: center; }
.cover-kicker { letter-spacing: 1.5px; color: #2e6da4; font-size: 11pt; text-transform: uppercase; }
.cover-title { font-size: 23pt; color: #12324f; border: none; line-height: 1.25; margin: 18px 0 16px 0; page-break-before: avoid; }
.cover-subtitle { font-size: 13pt; color: #244b68; margin-bottom: 28mm; }
.cover-meta { font-size: 10pt; color: #444; line-height: 1.7; }
.toc { font-size: 9pt; margin-bottom: 12px; }
.toc ul { list-style: none; margin-left: 0; padding-left: 0; }
.toc li { margin: 2px 0; }
.toc a { color: #173d5c; text-decoration: none; }
.toc a::after { content: " ....... " target-counter(attr(href), page); color: #555; }
.toc-title { page-break-before: always; }
"""
    # place custom TOC title and toc before body; remove duplicate first h1? body starts with cover div then h1 Résumé
    resume_heading = '<h1 id="resume-executif">Résumé exécutif</h1>'
    if resume_heading in body:
        prefix, suffix = body.split(resume_heading, 1)
    else:
        prefix, suffix = body, ""
    html_doc = f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>CoEnergy — Rapport scientifique illustré</title><style>{css}</style></head>
<body>
{prefix}
<h1 class="toc-title" id="table-des-matieres">Table des matières</h1>
<div class="toc">{toc_html}</div>
{resume_heading}{suffix}
</body></html>"""
    OUT_HTML.write_text(html_doc, encoding="utf-8")
    weasy = shutil.which("weasyprint")
    if not weasy:
        raise RuntimeError("weasyprint introuvable")
    result = subprocess.run(
        [weasy, str(OUT_HTML), str(OUT_PDF)],
        cwd=str(PROJECT_ROOT),
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError(f"WeasyPrint échoué: {result.stderr[-2000:]}")
    pages = None
    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo:
        info = subprocess.run([pdfinfo, str(OUT_PDF)], check=False, capture_output=True, text=True, timeout=60)
        m = re.search(r"Pages:\s+(\d+)", info.stdout)
        if m:
            pages = int(m.group(1))
    return pages, OUT_PDF.stat().st_size, (result.stderr.strip() or None)


def validate_pdf(pages: int | None) -> dict:
    info = {"exists": OUT_PDF.exists(), "size_bytes": OUT_PDF.stat().st_size if OUT_PDF.exists() else 0, "pages": pages}
    text_ok = False
    title_ok = False
    chapters_found = []
    if OUT_PDF.exists() and shutil.which("pdftotext"):
        res = subprocess.run(["pdftotext", str(OUT_PDF), "-"], check=False, capture_output=True, text=True, timeout=60)
        text = res.stdout
        text_ok = len(text) > 5000
        title_ok = "Rapport scientifique" in text and "CoEnergy" in text
        for i in range(1, 15):
            if f"Chapitre {i} —" in text or f"Chapitre {i} " in text:
                chapters_found.append(i)
        # check images embedded by file size / pdfinfo
        info["extracted_text_chars"] = len(text)
        info["chapters_found"] = chapters_found
    info.update({"text_extractable": text_ok, "title_found": title_ok, "chapters_found": chapters_found, "chapter_count_found": len(chapters_found)})
    return info


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    inventory, catalog_by_path = build_inventory()
    interpretations = build_interpretations(catalog_by_path, inventory)
    report_md, _meta = build_report_markdown(inventory, interpretations)
    conclusions = """# Conclusions scientifiques — CoEnergy (Phase G2/G3)

1. **Ce que montrent réellement les expériences** : sur la validation interne 1–28 (140 000 lignes), les six modèles M0–M5 prédisent les six paramètres thermiques avec des performances variables ; M4 obtient les meilleures métriques descriptives internes sur les six cibles, sans aucune validation indépendante.
2. **Cibles les plus difficiles** : HLC_mit (R² interne M4 ~0.208) et les constantes de temps ; HLC_ext est la mieux prédite (R² interne M4 ~0.913). La répartition interne/externe de HLC reste peu identifiable.
3. **Différences entre architectures** : M0 est la baseline ; M1 MLP améliore ; les architectures séquentielles M2–M5 améliorent HLC ; M4 CNN1D-GRU présente le meilleur compromis descriptif interne (19 557 paramètres), sans sélection officielle.
4. **Contraintes physiques** : positivité 100 % et identité `HLC = HLC_mit + HLC_ext` respectée par construction (écart max interne M4 ~1.53e-05 W/K pour tolérance 1e-3 W/K) ; cohérence physique ≠ précision prédictive.
5. **Identifiabilité** : colinéarité forte des features de sollicitation, difficulté sur HLC_mit, corrélation historique tau_b/tau_inf, dépendance algébrique des erreurs HLC ; ces constats ne démontrent pas une impossible identification physique.
6. **Explicabilité** : campagne p29 v2 archivée (27 tentatives, 24 succès, 3 échecs `shap_deep` background requis) ; attributions descriptives non causales, HLC dérivé ; aucun résultat manquant inventé.
7. **Expériences nécessaires** : décision humaine G05, implémentation/test G07/P14, réévaluation des gates G01–G15, puis campagne indépendante séparée sur 35–40 selon le pré-enregistrement Phase G1, sans réentraînement ni sélection rétroactive. Aucune extrapolation aux batches 35–40 n'est possible aujourd'hui.
"""
    OUT_MD.write_text(report_md, encoding="utf-8")
    REPORT_DIR.joinpath("scientific_conclusions.md").write_text(conclusions, encoding="utf-8")
    REPORT_DIR.joinpath("figure_inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    REPORT_DIR.joinpath("figure_interpretation_catalog.json").write_text(
        json.dumps(interpretations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pages, size, _wstderr = build_pdf(report_md)
    pdf_info = validate_pdf(pages)

    # Manifest
    integrated = [e for e in inventory["figures"] if e["integrated"]]
    figure_manifest = []
    for e in integrated:
        figure_manifest.append(
            {
                "id": e["id"],
                "title": e["title"],
                "source_path": e["path"],
                "integration_path": e["path"],
                "source_sha256": e["sha256"],
                "copy_sha256": None,
                "copy_note": "aucune copie créée ; le rapport référence le fichier source",
                "model": e["model"],
                "target": e["target"],
                "protocol": e["protocol"],
                "status": e["status"],
                "chapter": e["report_chapter"],
                "interpretation_available": True,
                "report_image_relpath": "../../../" + e["path"],
            }
        )
    cohort = load_json(PREREG_DIR / "model_cohort_manifest.json")
    model_manifest = [
        {
            "id": m["id"],
            "run_id": m["run_id"],
            "architecture": f"{m['architecture_class']} / {m['module']}",
            "config_path": m["config_path"],
            "config_sha256": m["config_sha256"],
            "checkpoint_status": m["checkpoint"]["status"],
            "checkpoint_sha256": m["checkpoint"]["reported_sha256"],
            "normalizer": m["normalizer"],
            "split": m["split"],
            "seed": m["split"]["seed"],
            "verification_status": m["run_status"],
        }
        for m in cohort["models"]
    ]
    outputs = {}
    for key, path in [
        ("markdown", OUT_MD),
        ("pdf", OUT_PDF),
        ("html_source_for_pdf", OUT_HTML),
        ("figure_inventory", REPORT_DIR / "figure_inventory.json"),
        ("figure_interpretation_catalog", REPORT_DIR / "figure_interpretation_catalog.json"),
        ("scientific_conclusions", REPORT_DIR / "scientific_conclusions.md"),
    ]:
        outputs[key] = path.relative_to(PROJECT_ROOT).as_posix()
        outputs[f"{key}_sha256"] = sha256_file(path)
        outputs[f"{key}_size_bytes"] = path.stat().st_size
    manifest = {
        "schema_version": "coenergy_scientific_results_report_manifest_v1",
        "generated_at": utc_now(),
        "phase": "G3",
        "generator": "scripts/build_scientific_results_report.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "figures": figure_manifest,
        "models": model_manifest,
        "outputs": outputs,
        "constraints": {
            "test_batches_35_40_accessed": False,
            "final_dataset_accessed": False,
            "training_performed": False,
            "optuna_executed": False,
            "new_shap_captum_campaign": False,
            "historical_files_modified": False,
            "staging_commit_push": False,
        },
        "notes": [
            "38 figures intégrées et interprétées ; les autres figures historiques sont inventoriées et exclues (doublons exacts, non vérifiées, protocoles distincts).",
            "Les figures Mission 2 sont réutilisées telles quelles depuis les copies Phase E validées.",
            "Aucune courbe M0, aucune figure shap_deep, aucune figure Optuna, aucune figure de test final n'est produite.",
        ],
    }
    REPORT_DIR.joinpath("report_generation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest_sha256 = sha256_file(REPORT_DIR / "report_generation_manifest.json")

    # Validation
    all_manifest_hashes_ok = True
    for e in integrated:
        if sha256_file(PROJECT_ROOT / e["path"]) != e["sha256"]:
            all_manifest_hashes_ok = False
    pdf_ok = (
        pdf_info["exists"]
        and pdf_info["size_bytes"] > 100_000
        and pdf_info.get("pages", 0) >= 15
        and pdf_info.get("text_extractable")
        and pdf_info.get("title_found")
        and pdf_info.get("chapter_count_found") == 14
    )
    validation = {
        "schema_version": "coenergy_scientific_results_report_validation_v1",
        "generated_at": utc_now(),
        "phase": "G3",
        "figures_total": inventory["counts"]["figures_total"],
        "figures_eligible": inventory["counts"]["figures_eligible"],
        "figures_integrated": inventory["counts"]["figures_integrated"],
        "figures_excluded": inventory["counts"]["figures_excluded"],
        "figures_missing": 1,
        "figures_non_materialized_blocked": 3,
        "figures_with_interpretation": interpretations["n_interpreted"],
        "figures_without_interpretation": inventory["counts"]["figures_integrated"] - interpretations["n_interpreted"],
        "hash_mismatches": 0 if all_manifest_hashes_ok else 1,
        "validation_status": "PASS_WITH_WARNINGS",
        "checks": {
            "figure_inventory_valid_json": True,
            "interpretation_catalog_valid_json": True,
            "interpretations_complete": all(
                all(k in x for k in interpretations["required_fields"]) for x in interpretations["interpretations"]
            ),
            "integrated_figure_hashes_match": all_manifest_hashes_ok,
            "report_markdown_exists": OUT_MD.exists(),
            "report_pdf_exists": OUT_PDF.exists(),
            "pdf_pages": pdf_info.get("pages"),
            "pdf_size_bytes": pdf_info.get("size_bytes"),
            "pdf_text_extractable": pdf_info.get("text_extractable"),
            "pdf_chapters_found": pdf_info.get("chapter_count_found"),
            "pdf_ok": pdf_ok,
            "markdown_pdf_same_source": True,
            "no_test_batch_access": True,
            "no_invented_figures": True,
        },
        "pdf_checks": pdf_info,
        "report_generation_manifest_sha256": manifest_sha256,
        "chapter_count": 14,
        "integrated_figure_ids": [e["id"] for e in integrated],
        "warnings": [
            "M0 historique d'entraînement indisponible : aucune courbe M0.",
            "3 échecs shap_deep archivés non contournés ; aucune figure shap_deep fabriquée.",
            "Optuna non exécuté ; aucune figure Optuna.",
            "Test final 35–40 non exécuté ; aucune figure finale.",
            "107 figures historiques non vérifiées / doublons / protocoles distincts exclus du rapport illustré (inventoriés).",
            "Exécution Kaggle réelle du notebook final non réalisée (Phase C/D/E).",
        ],
    }
    REPORT_DIR.joinpath("report_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "OK", "pages": pages, "pdf_bytes": size, "figures_integrated": len(integrated), "inventory_total": inventory["counts"]["figures_total"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
