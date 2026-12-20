# Inventaire des expériences, runs et preuves réelles

**Périmètre** : inventaire au commit `5c13eaaa83340767e27a3540ea0ca04d2742a0e4`, branche `experiment/m2-cnn1d-kaggle`. **Aucun batch 35–40 n'a été listé, lu ou haché.** Les batches 29–34 ne sont jamais utilisés pour la sélection ; les références historiques 29–34 restent séparées et descriptives. Aucun nouvel entraînement n'a été lancé pendant la finalisation. Seule mise à jour d'outillage : stack Jupyter du groupe `notebook` provisionnée via `uv lock`/`uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning`, sans modifier le verrou de protocole ni les historiques.

## 1. Runs réels vérifiés M0–M5 (validation interne 1–28)

Six runs sont `VERIFIED` sur `internal_v001` (`140000` lignes de validation interne), avec `test_used=false`, `test_batches_used=false`, `historical_29_34_used_for_selection=false`. Aucun candidat n'est éligible à la sélection officielle (`eligible_for_selection=false`, raison `declared_descriptive_only`).

| Modèle | Nom | Run ID | Contexte / device | Kernel Kaggle | Best epoch / epochs | Durée train (s) | Statut |
|---|---|---|---|---|---|---:|---|
| M0 | `M0_MeanBaseline` | `5e5bfd62a8b4432eaba8b047656ee783` | `local_cpu` / `cpu` | `boulbebabouchelliga/coenergy-m0-mean-baseline-kaggle-v1` (v2) | n/a | 73.50 | VERIFIED |
| M1 | `M1_MLP` | `39d01d12caed4b8f98d56cd0841e1875` | `local_cpu` / `cpu` | `boulbebabouchelliga/coenergy-m1-mlp-kaggle-v1` (v2) | 100 / 100 | 883.41 | VERIFIED |
| M2 | `M2_CNN1D` | `229e22fcdfa246c2b6e0b52cab2a1cca` | `kaggle_gpu` / `cuda` | `boulbebabouchelliga/coenergy-m2-cnn1d-kaggle-v1` (v1) | 83 / 95 | 7604.02 | VERIFIED |
| M3 | `M3_GRU` | `6a1a98273fd647479506680ffdc408e9` | `kaggle_gpu` / `cuda` | `boulbebabouchelliga/coenergy-m3-gru-kaggle-v2` (v4) | 98 / 100 | 9395.94 | VERIFIED |
| M4 | `M4_CNNGru` | `381c3194a2ab4888a0fabe1de1938e45` | `kaggle_gpu` / `cuda` | `boulbebabouchelliga/coenergy-m4-cnngru-kaggle-v1` (v1) | 95 / 100 | 10665.23 | VERIFIED |
| M5 | `M5_LSTM` | `d3cb2752452940199829214975909c57` | `kaggle_gpu` / `cuda` | `boulbebabouchelliga/coenergy-m5-lstm-kaggle-v1` (v1) | 98 / 100 | 9544.11 | VERIFIED |

**Preuves archivées** (lecture seule, non modifiées) :

| Modèle | Dossier preuve | Notebook | Config | Synthèse / publication vérifiée |
|---|---|---|---|---|
| M0 | `reports/kaggle/raw/p25_m0_v2` | `notebooks/coenergy_m0_baseline_kaggle.ipynb` | `configs/models/m0_mean_baseline_internal_v001.yaml` | `evaluation_summary_sha256=1a94b102…`, `publication_report_sha256=bd80e9ef…` |
| M1 | `reports/kaggle/raw/p28_m1_v2` | `notebooks/coenergy_m1_mlp_kaggle.ipynb` | `configs/models/m1_mlp_internal_v001.yaml` | `evaluation_summary_sha256=6339e2a9…`, `publication_report_sha256=676dba64…` |
| M2 | `reports/kaggle/raw/p27_m2_cnn1d_v1` | `notebooks/coenergy_m2_cnn1d_kaggle.ipynb` | `configs/models/m2_cnn1d_internal_v001.yaml` | `evaluation_summary_sha256=5c418186…`, `publication_report_sha256=a0c83be7…` |
| M3 | `reports/kaggle/raw/p15_m3_v4_complete` | `notebooks/coenergy_gru_kaggle.ipynb` | `configs/models/m3_gru.yaml` | `evaluation_summary_sha256=1deac293…`, `publication_report_sha256=9fc03b0d…` ; checkpoint `c59f0cea…`; prédictions `276ddfd9…` |
| M4 | `reports/kaggle/raw/p16_m4_cnngru_v1` | `notebooks/coenergy_cnn1d_gru_kaggle.ipynb` | `configs/models/m4_cnn_gru.yaml` | `evaluation_summary_sha256=4b15a30a…`, `publication_report_sha256=812dbc86…` |
| M5 | `reports/kaggle/raw/p17_m5_lstm_v1` | `notebooks/coenergy_lstm_kaggle.ipynb` | `configs/models/m5_lstm.yaml` | `evaluation_summary_sha256=ed4c045c…`, `publication_report_sha256=1c7ba71f…` |

**Environnements** :

- M0/M1 : `local_cpu`, CPU uniquement ; aucun GPU Kaggle n'est imputé. Les preuves Kaggle archivées p25_m0_v2/p28_m1_v2 montrent des kernels CPU (`enable_gpu=false`, Python 3.13.18, torch 2.11.0+cpu) et les runs ont été exécutés localement avec Python 3.12.3 / torch 2.6.0+cu124 (`cuda_available=false`, device `cpu`).
- M2–M5 : exécutions réelles Kaggle GPU (`Tesla T4`, 15,6 GB VRAM), Python 3.12.3, torch 2.6.0+cu124, CUDA 12.4, numpy 1.26.4.
- Source synthèse : `reports/final/new_runs_inventory.json` (SHA final `e54e92c71cb2e7f8fb4a6c37dc1eb28fc9f4bbeed9fbb2b1b331c6c2f073db39`), `reports/final/final_validation_report.json` (SHA `eb167987d1f08f24464a24a4c208ad925071b07e0bd96321ab52ad6eda064857`), `reports/final/reproducibility_report.json` (SHA `60f99650…`).

## 2. Comparaison descriptive M0–M5 par cible (validation interne 1–28)

Aucun R² global unique n'est calculé. La règle officielle est par cible (`MAE ↑` primaire, départages `RMSE ↑`, `|NMBE| ↑`, `R² ↓`). **Tous les runs restent descriptifs et non éligibles** ; les « meilleures » valeurs ci-dessous ne constituent pas une sélection.

### MAE (unités : W/K pour HLC/HLC_mit/HLC_ext ; h pour tau_*)

| Cible | M0 | M1 | M2 | M3 | M4 | M5 | Meilleure MAE descriptive |
|---|---:|---:|---:|---:|---:|---:|---|
| `HLC` | 35.1984 | 29.8179 | 25.8389 | 21.6705 | **20.8689** | 21.2937 | M4 (20.8689) |
| `HLC_mit` | 22.3655 | 21.4361 | 21.2509 | 19.9969 | **19.5296** | 19.9457 | M4 (19.5296) |
| `HLC_ext` | 28.6299 | 19.0545 | 12.7945 | 8.8760 | **7.0629** | 8.0480 | M4 (7.0629) |
| `tau_b` | 27.9200 | 21.8959 | 19.9673 | 17.4798 | **17.0009** | 17.4135 | M4 (17.0009) |
| `tau_n` | 7.5048 | 5.9387 | 5.4375 | 4.9429 | **4.7690** | 4.8714 | M4 (4.7690) |
| `tau_inf` | 25.7581 | 20.1386 | 18.4430 | 16.2203 | **15.7840** | 16.1699 | M4 (15.7840) |

### R² descriptif

| Cible | M0 | M1 | M2 | M3 | M4 | M5 |
|---|---:|---:|---:|---:|---:|---:|
| `HLC` | 0.0000 | 0.2568 | 0.4405 | 0.6007 | **0.6319** | 0.6162 |
| `HLC_mit` | 0.0000 | 0.0660 | 0.0807 | 0.1750 | **0.2082** | 0.1787 |
| `HLC_ext` | 0.0000 | 0.4639 | 0.7372 | 0.8648 | **0.9130** | 0.8917 |
| `tau_b` | 0.0000 | 0.3546 | 0.4679 | 0.5828 | **0.6051** | 0.5871 |
| `tau_n` | 0.0000 | 0.3331 | 0.4500 | 0.5437 | **0.5751** | 0.5569 |
| `tau_inf` | 0.0000 | 0.3594 | 0.4680 | 0.5790 | **0.6012** | 0.5828 |

- M0 est une baseline moyenne (R² nul, biais quasi nul) ; M1–M5 progressent en R² descriptif. M4 obtient les meilleures MAE et R² sur les 6 cibles en validation interne, mais **aucune sélection officielle n'est prononcée** (`selected_candidate=null`, revue humaine requise).
- Physicalité : `100 %` de prédictions positives pour toutes les cibles et tous les runs M1–M5 ; cohérence HLC max `1.526e-05 W/K` sur M1–M5 ; M0 cohérence exacte `0.0`.
- Validation indépendante : `6/6 VERIFIED`, écart maximal recalcul des métriques `< 8.3e-10`, cohérence HLC max `1.526e-05`. Détail : `reports/final/final_validation_report.json`.
- Comparaison : `reports/final_comparison/final_comparison.json` (SHA `ffa9786d…`), `descriptive_only=true`, `test_used=false`, `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`.

## 3. Autres exécutions Kaggle réelles archivées

| Objet | Kernel / version | Dossier preuve | Statut | Détail |
|---|---|---|---|---|
| Préflight Kaggle p00 | `boulbebabouchelliga/coenergy-p00-kaggle-preflight` (v2) | `reports/kaggle/raw/p00_coenergy-p00-kaggle-preflight_final` | `EXECUTED_AND_VERIFIED` | Préflight MLflow/environnement, rapport SHA `4eb64893…` |
| Pipeline données p02 | `boulbebabouchelliga/coenergy-p02-kaggle-pipeline` (v4) | `reports/kaggle/raw/p02_coenergy-p02-kaggle-pipeline_final` | `EXECUTED_AND_VERIFIED` | Empreinte dataset `577b8fa1…`, normalisation `db16ab5c…` |
| Mission 2 p23 v6 | `boulbebabouchelliga/coenergy-mission2-error-analysis-v1` (v6) | `reports/kaggle/raw/p23_mission2_v6` | `EXECUTED_AND_VERIFIED` | Table analytique `140000 × 44` (SHA `82ee3bff…`) et rapport historique SHA `7157bc9c…` |
| Explicabilité p29 v1 | `boulbebabouchelliga/coenergy-explainability-kaggle-v1` (v1) | `reports/kaggle/raw/p29_explainability_v1` | `EXECUTED_WITH_PARTIAL_FAILURES` / `PARTIALLY_VERIFIED` | 27 tentatives : 15 succès, 12 échecs, device `cuda` ; stabilité IG M3/M5 `FAILED` ; environnement distinct Python 3.13.16/torch 2.11+cu130 |
| Explicabilité p29 v2 | `boulbebabouchelliga/coenergy-explainability-kaggle-v1` (v2) | `reports/kaggle/raw/p29_explainability_v2` | `EXECUTED_WITH_PARTIAL_FAILURES` / `PARTIALLY_VERIFIED` | 27 tentatives : **24 succès**, **3 échecs** `shap_deep`, `device=cpu`, `sample_size=8`, `seed=42`, `window_size=10` |

### Détail p29 v2 (archive de référence explicabilité)

- Échecs : `M3_GRU`, `M4_CNNGru`, `M5_LSTM` / méthode `shap_deep`, tous `status=FAILED`, `returncode=1`, erreur `ExplanationContractError: background requis pour shap_deep.` — non masqués, non contournés.
- Succès : `24` tentatives (9 méthodes × 3 modèles moins les 3 `shap_deep`), `1 152` lignes d'attribution dans `attribution_summary.csv` (1 153 lignes avec en-tête).
- Stabilité IG exacte : comparaisons M3_GRU et M5_LSTM `compared=true`, `exact_equal=true`, `max_abs_diff=0.0` sur toutes les cibles.
- `causal_claim=false`, `test_batches_accessed=false`, `historical_29_34_used_for_selection=false` ; note HLC dérivée non indépendante.
- SHA-256 des preuves p29 v2 : `attribution_summary.csv` `3e9e2debb24bd558b6dcaae7dd24324fc0662b7e94ea0ff7e12fe416b1beaf77` ; `campaign_report.json` `d8d8f3fb956d20d0341c86bf932c71f207d47d8b2cbdede3c17b5458b5c040b9` ; `campaign_report.md` `727538f3a6c6c4989bd26cf89a0438e20fd202e2092cf95ea9bd17ee7b1aab14` ; `captum_report.json` `4b1f94f630829f62099b10d1a79345deb04097810414467032a7e19ceb32d594` ; `shap_report.json` `20fde0446e3270840a05793336b598b92e53cb4da17639acce59017a1225378e`.

## 4. Tentatives historiques remplacées/échouées (préservées)

`reports/final/new_runs_inventory.json` recense `10` tentatives historiques remplacées ou échouées, conservées sans réécriture :

- p02 v1 : bundle code incomplet sans `configs/data.yaml`, corrigé en v4 ;
- M3 v2/v3 : configuration MLflow introuvable/erreur, corrigée en v4 ;
- Mission 2 p23 v1 (SyntaxError notebook), v2 (TypeError JSON `CompletedProcess`), v3–v5 (RuntimeError analyse), corrigées jusqu'à v6 ;
- M0 v1 : statut MLflow LOGGED FAILED (publication partiellement vérifiée), corrigé en v2 ;
- M1 v1 : artefacts obligatoires `data_manifest.json`/`feature_schema.json` absents, corrigé en v2.

Ces tentatives ne sont jamais utilisées comme résultats scientifiques.

## 5. Expériences non exécutées / bloquées

- **Optuna** : `BLOCKED_GPU_QUOTA_AND_BUDGET` (~1 002,15 h GPU requises contre 29,68 h restantes) ; **ABANDONED_OUT_OF_SCOPE** pour la finalisation.
- **Multi-seeds** : seeds 43/44 partiellement lancés/bloqués (limite sessions/budget), non exécutés dans cette finalisation ; aucun nouvel entraînement.
- **Deep Ensemble** : dépend des multi-seeds, non exécuté.
- **Réentraînement final et test indépendant** : bloqués par le verrou P13/P14 et le quota ; `test_access_authorized=false`, `selected_candidate=null`, `release_run_ids=[]`.
- **Phase N (audit Git, staging ciblé, commit)** : `NOT_EXECUTED` ; aucun staging ni commit effectué.

Statut global du rapport d'exécution expérimental archivé (`reports/final/global_experimental_execution_report.json`) : `PARTIALLY_VERIFIED_WITH_BLOCKED_PHASES` (`VERIFIED=10`, `BLOCKED=2`, `PARTIALLY_VERIFIED=1`, `NOT_EXECUTED=1`).
