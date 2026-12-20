# Validation statique des notebooks — mission 2026-12-19 (Phase M)

- Généré le : `2026-12-19T08:21:21+00:00`
- Périmètre : 28 notebooks (`notebooks/**/*.ipynb` : 23 ; bundles de variantes `/tmp/opencode/kernel_*` : 5).
- Mode : lecture seule ; aucune cellule coûteuse exécutée ; aucun batch lu ; aucun accès réseau.
- Validateur : `coenergy.kaggle_integration.validate_notebook` + contrôle de syntaxe `ast.parse` de chaque cellule de code.

## Résumé

| Indicateur | Résultat |
|---|---|
| Notebooks contrôlés | 28 |
| Valides (`validate_notebook` + syntaxe) | 28 / 28 |
| Échecs | 0 |
| Cellules de code | 162 |
| Sorties embarquées | 0 |
| `execution_count` non nuls | 0 |
| Références littérales batches 35–40 | 0 |

| Notebook | Taille (o) | Cellules code | Valide | Syntaxe | SHA-256 (12 premiers) |
|---|---:|---:|---|---|---|
| `notebooks/coenergy_cnn1d_gru_kaggle.ipynb` | 22216 | 7 | VALID | OK | `c81bff22f29f` |
| `notebooks/coenergy_explainability_kaggle.ipynb` | 22623 | 6 | VALID | OK | `0d9a5af9b168` |
| `notebooks/coenergy_gru_kaggle.ipynb` | 25220 | 8 | VALID | OK | `cd13711928c1` |
| `notebooks/coenergy_lstm_kaggle.ipynb` | 22189 | 7 | VALID | OK | `738e94fa8b43` |
| `notebooks/coenergy_m0_baseline_kaggle.ipynb` | 18224 | 6 | VALID | OK | `fd59639c8c7f` |
| `notebooks/coenergy_m1_mlp_kaggle.ipynb` | 18234 | 6 | VALID | OK | `8df66f207499` |
| `notebooks/coenergy_m2_cnn1d_kaggle.ipynb` | 22248 | 7 | VALID | OK | `0c9b61a4f8a9` |
| `notebooks/kaggle_preparation/00_coenergy_kaggle_environment.ipynb` | 20815 | 6 | VALID | OK | `fca711b19713` |
| `notebooks/kaggle_preparation/01_coenergy_data_audit_eda.ipynb` | 13720 | 5 | VALID | OK | `4dba8dec5c17` |
| `notebooks/kaggle_preparation/02_coenergy_data_pipeline.ipynb` | 26233 | 8 | VALID | OK | `0d3f7b4ba0a9` |
| `notebooks/kaggle_preparation/03_coenergy_gru_experiment.ipynb` | 19268 | 6 | VALID | OK | `291de4d73ae4` |
| `notebooks/kaggle_preparation/04_coenergy_cnn1d_gru_experiment.ipynb` | 13549 | 5 | VALID | OK | `69476ea7a098` |
| `notebooks/kaggle_preparation/05_coenergy_model_evaluation.ipynb` | 13404 | 5 | VALID | OK | `2a05769509ba` |
| `notebooks/kaggle_preparation/06_coenergy_identifiability_analysis.ipynb` | 12215 | 5 | VALID | OK | `8b450bc020f6` |
| `notebooks/kaggle_preparation/07_coenergy_captum_explainability.ipynb` | 8742 | 5 | VALID | OK | `229b70344d48` |
| `notebooks/kaggle_preparation/08_coenergy_shap_explainability.ipynb` | 8210 | 5 | VALID | OK | `ba00823ca1bc` |
| `notebooks/kaggle_preparation/09_coenergy_optuna_optimization.ipynb` | 10525 | 5 | VALID | OK | `e2be769e69a4` |
| `notebooks/kaggle_preparation/10_coenergy_multiseed_robustness.ipynb` | 8689 | 4 | VALID | OK | `eef61eef5c01` |
| `notebooks/kaggle_preparation/11_coenergy_deep_ensembles_uncertainty.ipynb` | 7785 | 4 | VALID | OK | `38edb1e0c393` |
| `notebooks/kaggle_preparation/12_coenergy_calibration_residuals.ipynb` | 6471 | 3 | VALID | OK | `835b887378a3` |
| `notebooks/kaggle_preparation/13_coenergy_final_comparison_report.ipynb` | 11130 | 4 | VALID | OK | `7c922791620e` |
| `notebooks/kaggle_preparation/14_coenergy_reproducibility_submission.ipynb` | 12706 | 5 | VALID | OK | `5ea6b2e704e5` |
| `notebooks/kaggle_preparation/15_coenergy_mission2_error_analysis.ipynb` | 12839 | 4 | VALID | OK | `f148d3f01ae1` |
| `/tmp/opencode/kernel_explain_v2/coenergy-explainability-kaggle-v1.ipynb` | 22623 | 6 | VALID | OK | `0d9a5af9b168` |
| `/tmp/opencode/kernel_m3_seed43/coenergy-m3-gru-seed43-kaggle-v1.ipynb` | 25674 | 8 | VALID | OK | `0f92e0aabca6` |
| `/tmp/opencode/kernel_m3_seed44/coenergy-m3-gru-seed44-kaggle-v1.ipynb` | 25674 | 8 | VALID | OK | `e147e4c5c4a4` |
| `/tmp/opencode/kernel_m4_seed43/coenergy-m4-cnngru-seed43-kaggle-v1.ipynb` | 22673 | 7 | VALID | OK | `ae832f54b6db` |
| `/tmp/opencode/kernel_m4_seed44/coenergy-m4-cnngru-seed44-kaggle-v1.ipynb` | 22673 | 7 | VALID | OK | `6eeabd6d1eda` |

## Limites

- Validation statique seulement : elle ne prouve pas l’exécution Kaggle, qui est documentée dans `reports/kaggle/execution_inventory.json`.
- Le notebook exécuté (`__notebook__.ipynb` avec sorties) reste non exposé par l’API CLI Kaggle (`execution_count=null`).
