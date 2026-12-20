# Registre des expériences et campagnes

Registre consolidé des exécutions réelles archivées dans le dépôt. Détail complet et preuves : `docs/reports/finalization/experiments_inventory.md`, `reports/final/final_validation_report.json`, `reports/final_comparison/final_comparison.json`, `reports/kaggle/raw/`.

**Règle commune** : aucun batch 35–40 n'a été listé, lu ou haché. Les batches 29–34 ne sont pas utilisés pour la sélection. Aucun nouvel entraînement, nouveau seed, campagne GPU, Optuna ou `pip install` n'a été lancé pendant la finalisation. Seule mise à jour d'environnement : ajout de la stack Jupyter requise au groupe `notebook` via `uv lock`/`uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning`, sans modifier le verrou de protocole, le split ou les historiques. Tous les résultats ci-dessous sont **internes** (validation 1–28) sauf mention contraire.

## 1. Runs M0–M5 vérifiés (validation interne `internal_v001`, n = 140 000)

| ID | Modèle | Run ID | Contexte / device | Config | Notebook | Statut |
|---|---|---|---|---|---|---:|
| M0 | `M0_MeanBaseline` | `5e5bfd62a8b4432eaba8b047656ee783` | local CPU | `configs/models/m0_mean_baseline_internal_v001.yaml` | `notebooks/coenergy_m0_baseline_kaggle.ipynb` | `VERIFIED` |
| M1 | `M1_MLP` | `39d01d12caed4b8f98d56cd0841e1875` | local CPU | `configs/models/m1_mlp_internal_v001.yaml` | `notebooks/coenergy_m1_mlp_kaggle.ipynb` | `VERIFIED` |
| M2 | `M2_CNN1D` | `229e22fcdfa246c2b6e0b52cab2a1cca` | Kaggle GPU Tesla T4 | `configs/models/m2_cnn1d_internal_v001.yaml` | `notebooks/coenergy_m2_cnn1d_kaggle.ipynb` | `VERIFIED` |
| M3 | `M3_GRU` | `6a1a98273fd647479506680ffdc408e9` | Kaggle GPU Tesla T4 | `configs/models/m3_gru.yaml` | `notebooks/coenergy_gru_kaggle.ipynb` | `VERIFIED` |
| M4 | `M4_CNNGru` | `381c3194a2ab4888a0fabe1de1938e45` | Kaggle GPU Tesla T4 | `configs/models/m4_cnn_gru.yaml` | `notebooks/coenergy_cnn1d_gru_kaggle.ipynb` | `VERIFIED` |
| M5 | `M5_LSTM` | `d3cb2752452940199829214975909c57` | Kaggle GPU Tesla T4 | `configs/models/m5_lstm.yaml` | `notebooks/coenergy_lstm_kaggle.ipynb` | `VERIFIED` |

- Validation indépendante : `6/6 VERIFIED`, écart max recalcul `< 8.3e-10`, cohérence HLC max `1.526e-05 W/K`, `test_used=false`.
- Dossiers de preuve : M0 `reports/kaggle/raw/p25_m0_v2`, M1 `p28_m1_v2`, M2 `p27_m2_cnn1d_v1`, M3 `p15_m3_v4_complete`, M4 `p16_m4_cnngru_v1`, M5 `p17_m5_lstm_v1`.
- Comparaison descriptive : tous `eligible_for_selection=false`, `selected_candidate=null`, aucun score global unique ; M4 obtient les meilleures MAE internes sur les 6 cibles mais **aucune sélection officielle**.

## 2. Campagnes Kaggle et analyses archivées

| Campagne | Kernel / version | Dossier preuve | Statut | Objet / preuve |
|---|---|---|---|---|
| p00 préflight | `coenergy-p00-kaggle-preflight` (v2) | `reports/kaggle/raw/p00_coenergy-p00-kaggle-preflight_final` | `EXECUTED_AND_VERIFIED` | préflight MLflow/environnement |
| p02 pipeline données | `coenergy-p02-kaggle-pipeline` (v4) | `reports/kaggle/raw/p02_coenergy-p02-kaggle-pipeline_final` | `EXECUTED_AND_VERIFIED` | empreinte dataset `577b8fa1…`, normalisation `db16ab5c…` |
| p23 Mission 2 M4 | interne | `reports/kaggle/raw/p23_mission2_m4_v001` | interne vérifié | analyses A–J M4, 42 fichiers, provenance 42/42 PASS, manifeste `6fee79a2…` |
| p23 Mission 2 v6 (M3) | `coenergy-mission2-error-analysis-v1` (v6) | `reports/kaggle/raw/p23_mission2_v6` | `EXECUTED_AND_VERIFIED` | table analytique `140000 × 44`, rapport historique |
| p29 v2 explicabilité | `coenergy-explainability-kaggle-v1` (v2) | `reports/kaggle/raw/p29_explainability_v2` | `EXECUTED_WITH_PARTIAL_FAILURES` | 27 tentatives : 24 succès, 3 échecs `shap_deep` documentés |
| p29 v1 explicabilité | `coenergy-explainability-kaggle-v1` (v1) | `reports/kaggle/raw/p29_explainability_v1` | `EXECUTED_WITH_PARTIAL_FAILURES` | 15 succès, 12 échecs, device CUDA ; archive historique |
| Notebook 13 | finalisation interne | `notebooks/kaggle_preparation/13_coenergy_final_comparison_report.ipynb` | `COMPLETED` | 16/16 cellules, rapport interne |

## 3. Release M4 et notebooks finaux

| Objet | Chemin | Statut |
|---|---|---|
| Manifeste de gel M4 | `configs/releases/coenergy_m4_release_v001.json` (SHA `337d2762…`) | `candidate_status=CANDIDATE_FROZEN`, `release_status=BLOCKED` |
| Vérification artefacts M4 | `src/coenergy/evaluation/release_m4.py` | 31/31 contrôles PASS, recalcul `1.51e-12` |
| Smoke test M4 autorisé | `reports/release/coenergy_m4_release_v001/smoke_test.json` | `PASS` (données synthétiques + artefacts internes, aucun batch 35–40) |
| Audit pré-release et gates | `docs/reports/release/pre_release_audit.md/.json`, `gates_g01_g15.md/.json` | 11 PASS, 1 PASS_WITH_WARNINGS (G05), 1 FAIL (G07), 1 BLOCKED (G10), 1 NOT_EXECUTED (G15) |
| Réconciliation identité M4 | `docs/reports/finalization/m4_identity_reconciliation.md/.json`, `configs/releases/coenergy_m4_release_v002_proposed.json` (NON ACTIVÉ) | `M4_IDENTITY_CONFIRMED_WITH_WARNINGS`, G05 `PASS_WITH_WARNINGS`, synthèse `WARNING` |
| Autorisation conditionnelle | `docs/reports/release/authorization_status.md/.json` | `NOT_GRANTED`, non déclenchée |
| Notebook assessment final | `notebooks/assessment_coenergy_final.ipynb` | exécuté réellement avec un véritable kernel Jupyter (`ipykernel`), **16 sections**, 16/16 cellules code, 0 erreur, 6 figures PNG, test final `BLOCKED` |
| Notebook release Kaggle | `notebooks/release/coenergy_m4_final_test_kaggle.ipynb` | exécuté avec kernel Jupyter en mode bloqué idempotent (6/6 cellules code), aucune inférence 35–40 |
| Statut bloqué idempotent | `reports/release/coenergy_m4_release_v001/kaggle_release_blocked_status.json` | `BLOCKED_PENDING_AUTHORIZATION` |

## 4. Expériences non exécutées ou abandonnées

| Élément | Statut | Motif |
|---|---|---|
| Optuna | `ABANDONED_OUT_OF_SCOPE` / bloqué | quota/budget GPU (`~1002 h` requises contre `29.68 h` restantes) |
| Multi-seeds 43/44 | non exécuté / bloqué | budget et sessions ; aucun nouvel entraînement |
| Deep Ensemble | non exécuté | dépend des multi-seeds |
| Réentraînement final | interdit | protocole de release et interdictions |
| Test indépendant 35–40 | `NOT_EXECUTED_BLOCKED` (G15) | G05 `PASS_WITH_WARNINGS` non PASS strict, G07 FAIL, autorisation non accordée |
| Mission 2 finale 35–40 | `NOT_EXECUTED` | dépend du test final |
| Commit / push / staging | non exécuté | validation humaine distincte requise |

## 5. Suivi des griefs et décisions

- Aucune sélection officielle : `selected_candidate=null`, `release_run_ids=[]`, verrou P13 SHA `7c4224b6…`.
- Toute nouvelle expérience devra être pré-enregistrée et respecter le verrou, les splits et l'interdiction d'accès 35–40. Aucun `FAIL`/`BLOCKED`/`NOT_EXECUTED` ne doit être requalifié en `PASS`.
