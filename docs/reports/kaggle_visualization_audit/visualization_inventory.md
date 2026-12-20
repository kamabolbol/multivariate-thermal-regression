# Inventaire des visualisations existantes — Phase A

- **Date** : 2026-12-20
- **Périmètre** : lecture seule ; aucun accès `Batchs/` ni batches 35–40.
- **Figures existantes détectées** : **135** dans **33** répertoires.

## 1. Synthèse par statut

| Statut | Nombre |
|---|---:|
| `EXISTING_UNVERIFIED` | 107 |
| `EXISTING_VALIDATED` | 28 |

## 2. Répartition par répertoire

| Répertoire | Figures | Taille (Mo) | Statuts |
|---|---:|---:|---|
| `figures` | 6 | 2.11 | EXISTING_UNVERIFIED=6 |
| `reports/5d0dcf596daa48939b758095a3f1da72` | 1 | 0.08 | EXISTING_UNVERIFIED=1 |
| `reports/84ff412507cd4ec9836f2f520a1b647c` | 1 | 0.05 | EXISTING_UNVERIFIED=1 |
| `reports/a99872cca87944c090d661ce1650e31f` | 1 | 0.05 | EXISTING_UNVERIFIED=1 |
| `reports/ac2d5593d7b344c6a21a2081424ad625` | 1 | 0.08 | EXISTING_UNVERIFIED=1 |
| `reports/explainability/p5_real_models_m3_m4_m5_v001/plots` | 21 | 2.16 | EXISTING_UNVERIFIED=21 |
| `reports/final/calibration/M0` | 1 | 0.15 | EXISTING_UNVERIFIED=1 |
| `reports/final/calibration/M1` | 1 | 0.32 | EXISTING_UNVERIFIED=1 |
| `reports/final/calibration/M2` | 1 | 0.32 | EXISTING_UNVERIFIED=1 |
| `reports/final/calibration/M3` | 1 | 0.33 | EXISTING_UNVERIFIED=1 |
| `reports/final/calibration/M4` | 1 | 0.32 | EXISTING_UNVERIFIED=1 |
| `reports/final/calibration/M5` | 1 | 0.33 | EXISTING_UNVERIFIED=1 |
| `reports/final/figures` | 5 | 0.89 | EXISTING_UNVERIFIED=5 |
| `reports/finalization/assessment_figures` | 6 | 0.23 | EXISTING_VALIDATED=6 |
| `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/mlartifacts/6a1a98273fd647479506680ffdc408e9/artifacts/reports` | 1 | 0.07 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/reports/6a1a98273fd647479506680ffdc408e9` | 1 | 0.07 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/mlartifacts/381c3194a2ab4888a0fabe1de1938e45/artifacts/reports` | 1 | 0.07 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45` | 1 | 0.07 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p17_m5_lstm_v1/output/coenergy_runs/mlartifacts/d3cb2752452940199829214975909c57/artifacts/reports` | 1 | 0.07 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p17_m5_lstm_v1/output/coenergy_runs/reports/d3cb2752452940199829214975909c57` | 1 | 0.07 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p23_mission2_m4_v001/figures` | 6 | 0.76 | EXISTING_VALIDATED=6 |
| `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures` | 6 | 0.76 | EXISTING_VALIDATED=6 |
| `reports/kaggle/raw/p26_m1_v1/output/coenergy_runs/reports/b499a247619742ab94907e258d1f851b` | 1 | 0.08 | EXISTING_UNVERIFIED=1 |
| `reports/kaggle/raw/p27_m2_cnn1d_v1/output/coenergy_runs/mlartifacts/229e22fcdfa246c2b6e0b52cab2a1cca/artifacts/reports` | 1 | 0.08 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p27_m2_cnn1d_v1/output/coenergy_runs/reports/229e22fcdfa246c2b6e0b52cab2a1cca` | 1 | 0.08 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p28_m1_v2/output/coenergy_runs/mlartifacts/39d01d12caed4b8f98d56cd0841e1875/artifacts/reports` | 1 | 0.08 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p28_m1_v2/output/coenergy_runs/reports/39d01d12caed4b8f98d56cd0841e1875` | 1 | 0.08 | EXISTING_VALIDATED=1 |
| `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots` | 21 | 2.16 | EXISTING_UNVERIFIED=21 |
| `reports/kaggle/raw/p29_explainability_v2/output/explainability/plots` | 21 | 2.24 | EXISTING_UNVERIFIED=21 |
| `reports/kaggle/raw/p30_m3_seed43_v1/output/coenergy_runs/mlartifacts/43ec0e631baf488dab0b684094dc774b/artifacts/reports` | 1 | 0.07 | EXISTING_UNVERIFIED=1 |
| `reports/kaggle/raw/p30_m3_seed43_v1/output/coenergy_runs/reports/43ec0e631baf488dab0b684094dc774b` | 1 | 0.07 | EXISTING_UNVERIFIED=1 |
| `reports/m2_scientific_analysis/figures` | 15 | 6.07 | EXISTING_UNVERIFIED=15 |
| `reports/sprint2/figures` | 5 | 0.30 | EXISTING_UNVERIFIED=5 |

## 3. Figures validées (extrait)

| ID | Chemin | Domaine | Résolution | SHA-256 (12) | Validation |
|---|---|---|---|---|---|
| EX-082 | `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/reports/6a1a98273fd647479506680ffdc408e9/training_curves.png` | 04_training | 1680x630 | `2ff8ac6fc7f2` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-083 | `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/mlartifacts/6a1a98273fd647479506680ffdc408e9/artifacts/reports/training_curves.png` | 04_training | 1680x630 | `2ff8ac6fc7f2` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-084 | `reports/kaggle/raw/p27_m2_cnn1d_v1/output/coenergy_runs/reports/229e22fcdfa246c2b6e0b52cab2a1cca/training_curves.png` | 04_training | 1680x630 | `fe590b9ca6f4` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-085 | `reports/kaggle/raw/p27_m2_cnn1d_v1/output/coenergy_runs/mlartifacts/229e22fcdfa246c2b6e0b52cab2a1cca/artifacts/reports/training_curves.png` | 04_training | 1680x630 | `fe590b9ca6f4` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-086 | `reports/kaggle/raw/p23_mission2_m4_v001/figures/fig_01_correlations_abs_error_spearman.png` | 08_mission2 | 1355x975 | `043adc4e4ed5` | Référencée dans mission2_complete_manifest.json avec SHA-256 (42 fichiers vérifiés) |
| EX-087 | `reports/kaggle/raw/p23_mission2_m4_v001/figures/fig_02_error_matrices_6x6.png` | 08_mission2 | 1745x861 | `7bc7a5d74096` | Référencée dans mission2_complete_manifest.json avec SHA-256 (42 fichiers vérifiés) |
| EX-088 | `reports/kaggle/raw/p23_mission2_m4_v001/figures/fig_03_quintiles_T_int_mean.png` | 08_mission2 | 1514x721 | `c0ceb0ccf337` | Référencée dans mission2_complete_manifest.json avec SHA-256 (42 fichiers vérifiés) |
| EX-089 | `reports/kaggle/raw/p23_mission2_m4_v001/figures/fig_04_batch_relative_mae.png` | 08_mission2 | 1491x703 | `990c94102c7f` | Référencée dans mission2_complete_manifest.json avec SHA-256 (42 fichiers vérifiés) |
| EX-090 | `reports/kaggle/raw/p23_mission2_m4_v001/figures/fig_05_pareto_batches.png` | 08_mission2 | 1125x774 | `f9b42dca4b00` | Référencée dans mission2_complete_manifest.json avec SHA-256 (42 fichiers vérifiés) |
| EX-091 | `reports/kaggle/raw/p23_mission2_m4_v001/figures/fig_06_identifiability_summary.png` | 08_mission2 | 1502x712 | `6c622f0d02ae` | Référencée dans mission2_complete_manifest.json avec SHA-256 (42 fichiers vérifiés) |
| EX-092 | `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_01_correlations_abs_error_spearman.png` | 08_mission2 | 1355x975 | `8164b71ecad1` | Référencée dans mission2_complete_manifest.json avec SHA-256 (30/30 fichiers vérifiés) |
| EX-093 | `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_02_error_matrices_6x6.png` | 08_mission2 | 1745x861 | `5cc8efcae5d5` | Référencée dans mission2_complete_manifest.json avec SHA-256 (30/30 fichiers vérifiés) |
| EX-094 | `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_03_quintiles_T_int_mean.png` | 08_mission2 | 1514x721 | `ad3cdfaecaa8` | Référencée dans mission2_complete_manifest.json avec SHA-256 (30/30 fichiers vérifiés) |
| EX-095 | `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_04_batch_relative_mae.png` | 08_mission2 | 1491x703 | `3a204dfceebe` | Référencée dans mission2_complete_manifest.json avec SHA-256 (30/30 fichiers vérifiés) |
| EX-096 | `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_05_pareto_batches.png` | 08_mission2 | 1110x774 | `678eab5e847b` | Référencée dans mission2_complete_manifest.json avec SHA-256 (30/30 fichiers vérifiés) |
| EX-097 | `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_06_identifiability_summary.png` | 08_mission2 | 1502x712 | `0c44cc84a40a` | Référencée dans mission2_complete_manifest.json avec SHA-256 (30/30 fichiers vérifiés) |
| EX-098 | `reports/kaggle/raw/p17_m5_lstm_v1/output/coenergy_runs/reports/d3cb2752452940199829214975909c57/training_curves.png` | 04_training | 1680x630 | `6612045ed3ca` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-099 | `reports/kaggle/raw/p17_m5_lstm_v1/output/coenergy_runs/mlartifacts/d3cb2752452940199829214975909c57/artifacts/reports/training_curves.png` | 04_training | 1680x630 | `6612045ed3ca` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-124 | `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45/training_curves.png` | 04_training | 1680x630 | `b479877a3b83` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-125 | `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/mlartifacts/381c3194a2ab4888a0fabe1de1938e45/artifacts/reports/training_curves.png` | 04_training | 1680x630 | `b479877a3b83` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-126 | `reports/kaggle/raw/p28_m1_v2/output/coenergy_runs/reports/39d01d12caed4b8f98d56cd0841e1875/training_curves.png` | 04_training | 1680x630 | `35111123afae` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-127 | `reports/kaggle/raw/p28_m1_v2/output/coenergy_runs/mlartifacts/39d01d12caed4b8f98d56cd0841e1875/artifacts/reports/training_curves.png` | 04_training | 1680x630 | `35111123afae` | Présente dans artifact_manifest.json du run interne vérifié (training_curves.png mandatory=VERIFIED) |
| EX-130 | `reports/finalization/assessment_figures/fig_01_m4_internal_errors.png` | 10_global_dashboard/synthese | 1200x540 | `e2cab62725c5` | SHA-256 consigné dans assessment_notebook_verification.json (14/14 contrôles PASS) |
| EX-131 | `reports/finalization/assessment_figures/fig_02_model_mae_internal.png` | 10_global_dashboard/synthese | 1200x600 | `c641b3d27bcb` | SHA-256 consigné dans assessment_notebook_verification.json (14/14 contrôles PASS) |
| EX-132 | `reports/finalization/assessment_figures/fig_03_batch_robustness.png` | 10_global_dashboard/synthese | 1080x480 | `a5e08c71ceb6` | SHA-256 consigné dans assessment_notebook_verification.json (14/14 contrôles PASS) |
| EX-133 | `reports/finalization/assessment_figures/fig_04_family_error_shares.png` | 10_global_dashboard/synthese | 960x480 | `e8181252f364` | SHA-256 consigné dans assessment_notebook_verification.json (14/14 contrôles PASS) |
| EX-134 | `reports/finalization/assessment_figures/fig_05_feature_collinearity.png` | 10_global_dashboard/synthese | 1080x600 | `741ffee3f3e0` | SHA-256 consigné dans assessment_notebook_verification.json (14/14 contrôles PASS) |
| EX-135 | `reports/finalization/assessment_figures/fig_06_gates_status.png` | 10_global_dashboard/synthese | 840x480 | `d12d5dc26aad` | SHA-256 consigné dans assessment_notebook_verification.json (14/14 contrôles PASS) |

## 4. Figures existantes non vérifiées — points d’attention

- `figures/01…06` : EDA historique suivie par Git, sans manifeste SHA-256 de figure dédié.
- `reports/final/figures/` et `reports/final/calibration/M*/calibration_curves.png` : synthèses existantes ; les JSON associés sont référencés dans les rapports vérifiés mais les PNG ne sont pas hachés individuellement dans un manifeste vérifié.
- `reports/m2_scientific_analysis/figures/` : **analyse historique sur batches 29–34 (300 000 lignes)** ; ne pas présenter comme résultats internes 1–28 ni comme test indépendant.
- `reports/sprint2/figures/` : figures de qualité features historiques, hash de figure non consigné.
- `reports/kaggle/raw/p29_explainability_v2/.../plots/` (21 PNG) et p29 v1/p5 : listés dans `campaign_report.json` mais pas dans `report_hashes` par figure ; les stores `.npz` permettent de régénérer des synthèses.

## 5. Figures générables / indisponibles

| Domaine | Figure | Source | Statut |
|---|---|---|---|
| 01_data_exploration | Histogrammes / densités / boxplots des six cibles (validation interne 1–28) | validation_predictions.csv M0–M5 (140 000 lignes) + métriques internes vérifiées | `GENERATABLE` |
| 01_data_exploration | Statistiques descriptives et outliers par batch 1–28 | validation_predictions.csv / validation_residuals.csv (batch_id fourni) | `GENERATABLE` |
| 02_temporal_analysis | Séries indoor_temperature / indoor_U et profils PRBS | dataset développement Kaggle boulbebabouchelliga/coenergy-development (1–34) ; accès Batchs local interdit en Phase A | `GENERATABLE` |
| 03_features | Distributions des 30 features, heatmap de corrélation, avant/après normalisation | data/processed/features/features_30_v002/raw/part-batch_*.parquet (34 partitions 1–34) + normalization.json ; rapport reports/sprint2 ; contrôle de non-fuite requis | `GENERATABLE` |
| 04_training | Courbes train/val loss et métriques par époque M1–M5 | training_history.csv des 5 runs internes vérifiés (100/95 epochs) ; M0 : historique indisponible | `GENERATABLE` |
| 04_training | Courbe loss M0 | Aucun training_history.csv ni MLflow metric history par époque (M0 : 66 métriques finales step=0) | `MISSING_DATA` |
| 05_model_comparison | Heatmaps MAE/RMSE/R² modèles × cibles, nombre de paramètres, coût de calcul | reports/final_comparison/final_comparison.json + reports/final/final_validation_report.json + model_summary/summaries | `GENERATABLE` |
| 06_predictions_residuals | Réel vs prédit, distributions résidus, résidus vs prédit/réel, biais, erreurs extrêmes, MAE/RMSE par batch | validation_predictions.csv + validation_residuals.csv M0–M5 (140 000 lignes, batches 1–28) | `GENERATABLE` |
| 07_physical_consistency | Identité HLC, positivité, distribution des écarts, relations composantes/constantes | validation_predictions.csv + evaluation_summary.json + final_validation_report.json | `GENERATABLE` |
| 08_mission2 | Matrices features × erreurs, heatmaps, quintiles, Pareto, identifiabilité | Mission 2 M4/M3 complète : 6 figures PNG validées par manifestes + CSV/JSON des analyses A–J | `EXISTING_VALIDATED` |
| 09_explainability | SHAP summary / beeswarm / dependence / importance globale (par cible et méthode) | stores/ p29 v2 (1 248 fichiers .npz avec tenseurs attribution (2,240) par échantillon/cible/méthode) + reports/method_summaries ; 3 échecs shap_deep documentés | `GENERATABLE_WITH_WARNINGS` |
| 09_explainability | Captum Integrated Gradients / Occlusion / Feature Ablation / Permutation | stores/ p29 v2 et reports/captum_report.json + plots p29 v2 (plots existants non hachés par figure) | `GENERATABLE_WITH_WARNINGS` |
| 09_explainability | SHAP Deep (M3/M4/M5) | 3 tentatives échouées : ExplanationContractError background requis pour shap_deep | `BLOCKED` |
| 14_optuna | Historique d’optimisation Optuna / importance des hyperparamètres | Aucune étude réelle : faisabilité BLOCKED_GPU_QUOTA_AND_BUDGET, décision ABANDONED_OUT_OF_SCOPE ; dry-runs seulement | `NOT_EXECUTED` |
| 10_global_dashboard | Dashboard global M0–M5 (performances, complexité, physique, Mission 2, explainability, limites) | résultats internes vérifiés uniquement | `GENERATABLE` |

## 6. Limites

- Aucune figure n’est inventée ou simulée.
- La campagne finale 35–40 n’a pas été exécutée : aucune figure finale n’existe.
- Les figures M0–M5 de loss : M1–M5 disponibles (`training_history.csv` et `training_curves.png`), **M0 `MISSING_DATA`** (pas d’historique par époque).
- Détail exhaustif de chaque fichier existant : `visualization_inventory.json`.
