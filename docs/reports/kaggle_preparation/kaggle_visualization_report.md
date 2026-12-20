# Rapport de visualisations Kaggle — Phase E

- **Date** : 2026-12-20
- **Racine** : `reports/kaggle/figures/`
- **Statut** : `PASS_WITH_WARNINGS` — **38 figures** générées/réutilisées, **0 erreur** ; 5 catégories non générées documentées.
- **Script reproductible** : `scripts/build_kaggle_visualizations.py` (SHA `6730864e2e07b67cda5257170d27b45385a41f1d8104dc441248334f48659c0d`).

## 1. Synthèse par domaine et statut

| Domaine | Fichier dossier | Figures | Statuts |
|---|---|---:|---|
| Exploration statistique | `01_data_exploration/` | 2 | `GENERATED_VALIDATED_SOURCE` |
| Analyse temporelle | `02_temporal_analysis/` | 3 | `GENERATED_DEV_SOURCE` |
| Features | `03_features/` | 3 | `GENERATED_DEV_SOURCE` |
| Entraînement | `04_training/` | 2 | `GENERATED_VALIDATED_SOURCE` ; M0 non produit |
| Comparaison modèles | `05_model_comparison/` | 5 | 4 `GENERATED_VALIDATED_SOURCE`, 1 `GENERATED_ARCHIVE_SOURCE` |
| Prédictions / résidus | `06_predictions_residuals/` | 4 | `GENERATED_VALIDATED_SOURCE` |
| Cohérence physique | `07_physical_consistency/` | 3 | `GENERATED_VALIDATED_SOURCE` |
| Mission 2 | `08_mission2/` | 12 | `REUSED_VALIDATED` (6 M4 + 6 M3 v6, copies sans modification) |
| Explainability | `09_explainability/` | 3 | `GENERATED_ARCHIVE_SOURCE` (p29 v2, aucune nouvelle campagne) |
| Dashboard global | `10_global_dashboard/` | 1 | `GENERATED_VALIDATED_SOURCE` |

**Totaux** : `GENERATED_VALIDATED_SOURCE=16`, `GENERATED_DEV_SOURCE=6`, `GENERATED_ARCHIVE_SOURCE=4`, `REUSED_VALIDATED=12` ; total **38**. Manifeste : 51 fichiers (PNG/PDF/JSON), catalogues inclus.

## 2. Sources et garanties

- Chaque figure du catalogue contient : ID, titre, question, chemin, PDF éventuel, source, modèle, cible, protocole, statut, interprétation, limites, SHA-256.
- Mission 2 : réutilisation directe des figures validées par manifestes (M4 : 42 fichiers ; M3 v6 : 30/30 fichiers) sans recalcul.
- Explicabilité : agrégation depuis `attribution_summary.csv` (1 152 lignes) et les 1 248 fichiers `stores/**/*.npz` p29 v2 ; aucune nouvelle inférence SHAP/Captum.
- Sources développement : seul le batch 1 (1–28) est chargé par `load_batch(1, allow_test=False)` pour TEMP-01..03 ; features batch 1 pour FEAT-01..03 ; aucun batch 29–34/35–40 dans les figures.

## 3. Figures impossibles / non exécutées

| ID / manque | Raison |
|---|---|
| Courbe d'entraînement M0 | `MISSING_DATA` : aucun `training_history.csv` M0 ; métriques finales step=0 uniquement |
| SHAP Deep M3/M4/M5 | `BLOCKED` : 3 échecs archivés `background requis pour shap_deep` |
| Figures Optuna | `NOT_EXECUTED` : aucune étude réelle ; `BLOCKED_GPU_QUOTA_AND_BUDGET` / `ABANDONED_OUT_OF_SCOPE` |
| Figures test final 35–40 | `BLOCKED` : gates non satisfaites ; aucun accès |
| Fusion M2-scientific 29–34 | `NOT_EXECUTED` : protocole distinct, pas de mélange silencieux avec 1–28 |

## 4. Catalogues et manifestes

- `reports/kaggle/figures/figure_catalog.json` — catalogue détaillé des 38 figures.
- `reports/kaggle/figures/visualization_execution_report.json` — exécution, erreurs=0, sources, non-générées.
- `reports/kaggle/figures/visualization_manifest.json` — 51 fichiers avec SHA-256 et tailles ; inclut `notebook_summary_tables.json` pour le notebook.
