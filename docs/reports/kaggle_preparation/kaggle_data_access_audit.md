# Audit d'accès aux données — Phases C/D/E

- **Date** : 2026-12-20
- **Statut** : `PASS` pour la séparation des données internes/développement ; **aucun accès aux batches 35–40 ni au dataset final**.

## 1. Sources utilisées

| Source | Usage | Portée | Preuve / contrôle |
|---|---|---|---|
| `Batchs/batch_1.pt` via `coenergy.data.loader.load_batch(1, allow_test=False)` | Figures temporelles et paramètres de sollicitation (batch de développement 1 uniquement) | **Batches 1–28** | Guard `TEST_BATCHES` non franchi ; aucun listing de `Batchs/` ; aucun batch 29–34/35–40 chargé |
| `data/processed/features/features_30_v002/raw/part-batch_01.parquet` | Figures distributions/corrélations features (batch 1) | Développement batch 1 | Colonnes 30 features + 6 cibles ; pas de données brutes sérialisées |
| `data/processed/normalization.json` | Statistiques train-only et normalisation | Split interne 1–28 | Hash documenté ; inclus dans le bundle comme métadonnée |
| `configs/splits/internal_v001.json`, `configs/final_protocol.lock.json` | Contrôles de split et verrou | Split interne 1–28 ; test verrouillé | `test_access_authorized=false`, `selected_candidate=null`, `release_run_ids=[]` |
| `reports/kaggle/raw/p25..p28/.../validation_predictions.csv` et `validation_residuals.csv` | Figures EDA, prédictions, résidus, physique, tableaux résumés | 140 000 lignes internes par modèle, batches 1–28 | `6/6 VERIFIED` dans `final_validation_report` ; `test_used=false` |
| `reports/kaggle/raw/p28..p17/.../training_history.csv` | Courbes et tableau des historiques M1–M5 | 95–100 époques selon modèle | M0 sans historique : « Historique indisponible » |
| `reports/final_comparison/final_comparison.json` | Heatmaps MAE/RMSE/R²/biais et tableaux | Validation interne 1–28 | `descriptive_only=true`, `eligible_for_selection=false` |
| Mission 2 p23 v6 + M4 (`mission2_complete_*`, `figures/`) | Figures réutilisées + résumé metrics/provenance | Interne 1–28, `causal_claim=false` | Manifestes 30/30 et 42 fichiers SHA vérifiés ; 12 figures copiées |
| p29 v2 `campaign_report.json`, `attribution_summary.csv`, `stores/**/*.npz` | Synthèses SHAP/Captum à partir des archives | 27 tentatives, 24 succès, 3 échecs `shap_deep` ; 8 échantillons | Aucune nouvelle campagne ; plots et stores existants ; attribution HLC dérivée |
| `reports/tuning/optuna_feasibility_report.json` | État Optuna | Aucune étude réelle | `BLOCKED_GPU_QUOTA_AND_BUDGET` / `ABANDONED_OUT_OF_SCOPE` |
| `reports/m2_scientific_analysis/` | **Non utilisé** dans le notebook/figures finales | Analyse historique 29–34 (300 000 lignes) | Séparation stricte : pas de fusion silencieuse avec 1–28 |

## 2. Protections et contrôles

- `configs/final_protocol.lock.json` : `test_access_authorized=false` ; split interne `internal_v001` (1–28) ; aucun accès aux batches 35–40.
- Aucun dataset `coenergy-final-test` attaché ou référencé dans le code du notebook.
- Le notebook final contient `test_batch_reference_in_code=false`, `final_dataset_referenced_in_code=false`, `absolute_path_in_source_or_outputs=false`, `secrets_detected=false` (voir `kaggle_notebook_validation.json`).
- Le bundle Kaggle exclut `Batchs/`, `checkpoints/`, `mlruns/`, `reports/kaggle/raw` (sauf résumés JSON vérifiés strictement listés), bases MLflow, secrets, `.pt/.parquet/.db` ; `test_batches_included=false`.
- Les données de développement ne sont pas copiées dans le dépôt Git ni dans le bundle ; elles restent attachées comme dataset Kaggle séparé `boulbebabouchelliga/coenergy-development` (privé, non revérifié par réseau ici).

## 3. Limites

- Aucun accès réseau Kaggle en Phase C/D/E ; le dataset développement distant n'a pas été re-téléchargé/vérifié ; seule la documentation et l'audit local existants le décrivent.
- Le batch 1 local a été chargé uniquement pour les figures temporelles (source de développement autorisée), pas pour l'entraînement ni pour l'évaluation.
