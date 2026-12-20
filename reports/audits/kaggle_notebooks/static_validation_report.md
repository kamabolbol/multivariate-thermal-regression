# Rapport de validation statique — notebooks Kaggle P0–P15

- **Date (UTC)** : 2026-12-17T17:55:58Z
- **Environnement** : Python 3.12.15 (`.venv/bin/python`)
- **Périmètre** : `notebooks/kaggle_preparation/` (15 notebooks, 00–14)
- **Mode** : validation statique sans entraînement ni accès aux données test
- **Manifeste** : `reports/audits/kaggle_notebooks/notebook_manifest.json`

## 1. Résumé

| Indicateur | Résultat |
|---|---|
| Notebooks attendus / présents | 15 / 15 |
| Notebooks validés (`validate_notebook`) | 15 / 15 |
| Cellules totales | 161 |
| Cellules de code | 70 |
| Erreurs JSON / nbformat | 0 |
| Erreurs de syntaxe Python | 0 |
| Sorties embarquées | 0 |
| Motifs dangereux détectés | 0 |
| Secrets détectés | 0 |
| Verrou P13 modifié | Non |
| Fichiers verrouillés non conformes | 0 |

## 2. Validation par notebook

| # | Fichier | Cellules (code) | Classes de cellules | Syntaxe | validate_notebook |
|---|---|---|---:|---|---|
| 00 | `00_coenergy_kaggle_environment.ipynb` | 12 (5) | SAFE_TO_RUN=5 | True | VALID |
| 01 | `01_coenergy_data_audit_eda.ipynb` | 12 (5) | SAFE_TO_RUN=3, REQUIRES_DATA_ARTIFACT=1, NOT_EXECUTED=1 | True | VALID |
| 02 | `02_coenergy_data_pipeline.ipynb` | 10 (4) | SAFE_TO_RUN=3, REQUIRES_DATA_ARTIFACT=1 | True | VALID |
| 03 | `03_coenergy_gru_experiment.ipynb` | 14 (6) | SAFE_TO_RUN=5, EXPENSIVE_EXECUTION=1 | True | VALID |
| 04 | `04_coenergy_cnn1d_gru_experiment.ipynb` | 12 (5) | SAFE_TO_RUN=4, EXPENSIVE_EXECUTION=1 | True | VALID |
| 05 | `05_coenergy_model_evaluation.ipynb` | 12 (5) | SAFE_TO_RUN=4, REQUIRES_MODEL_ARTIFACT=1 | True | VALID |
| 06 | `06_coenergy_identifiability_analysis.ipynb` | 11 (5) | SAFE_TO_RUN=3, REQUIRES_DATA_ARTIFACT=1, REQUIRES_MODEL_ARTIFACT=1 | True | VALID |
| 07 | `07_coenergy_captum_explainability.ipynb` | 11 (5) | SAFE_TO_RUN=4, EXPENSIVE_EXECUTION=1 | True | VALID |
| 08 | `08_coenergy_shap_explainability.ipynb` | 11 (5) | SAFE_TO_RUN=4, EXPENSIVE_EXECUTION=1 | True | VALID |
| 09 | `09_coenergy_optuna_optimization.ipynb` | 11 (5) | SAFE_TO_RUN=4, EXPENSIVE_EXECUTION=1 | True | VALID |
| 10 | `10_coenergy_multiseed_robustness.ipynb` | 9 (4) | SAFE_TO_RUN=4 | True | VALID |
| 11 | `11_coenergy_deep_ensembles_uncertainty.ipynb` | 9 (4) | SAFE_TO_RUN=3, EXPENSIVE_EXECUTION=1 | True | VALID |
| 12 | `12_coenergy_calibration_residuals.ipynb` | 7 (3) | SAFE_TO_RUN=3 | True | VALID |
| 13 | `13_coenergy_final_comparison_report.ipynb` | 9 (4) | SAFE_TO_RUN=4 | True | VALID |
| 14 | `14_coenergy_reproducibility_submission.ipynb` | 11 (5) | SAFE_TO_RUN=5 | True | VALID |

## 3. En-tête obligatoire

Champs contrôlés : Identifiant, Objectif, Statut, Dépendances, Entrées,
Sorties, Préconditions, Coût estimé, Restrictions, Date.

| # | Fichier | En-tête complet |
|---|---|---|
| 00 | `00_coenergy_kaggle_environment.ipynb` | OK |
| 01 | `01_coenergy_data_audit_eda.ipynb` | OK |
| 02 | `02_coenergy_data_pipeline.ipynb` | OK |
| 03 | `03_coenergy_gru_experiment.ipynb` | OK |
| 04 | `04_coenergy_cnn1d_gru_experiment.ipynb` | OK |
| 05 | `05_coenergy_model_evaluation.ipynb` | OK |
| 06 | `06_coenergy_identifiability_analysis.ipynb` | OK |
| 07 | `07_coenergy_captum_explainability.ipynb` | OK |
| 08 | `08_coenergy_shap_explainability.ipynb` | OK |
| 09 | `09_coenergy_optuna_optimization.ipynb` | OK |
| 10 | `10_coenergy_multiseed_robustness.ipynb` | OK |
| 11 | `11_coenergy_deep_ensembles_uncertainty.ipynb` | OK |
| 12 | `12_coenergy_calibration_residuals.ipynb` | OK |
| 13 | `13_coenergy_final_comparison_report.ipynb` | OK |
| 14 | `14_coenergy_reproducibility_submission.ipynb` | OK |

## 4. Classification des cellules de code

| Classe | Nombre |
|---|---:|
| `SAFE_TO_RUN` | 58 |
| `REQUIRES_MODEL_ARTIFACT` | 2 |
| `REQUIRES_DATA_ARTIFACT` | 3 |
| `EXPENSIVE_EXECUTION` | 6 |
| `NOT_EXECUTED` | 1 |
| `FORBIDDEN_TEST_ACCESS` | 0 |
| `MANUAL_CONFIGURATION` | 0 |

## 5. Scan statique des motifs dangereux

Recherche dans les cellules de code uniquement.

| Motif | Occurrences |
|---|---:|
| `fit_call` | 0 |
| `train_call` | 0 |
| `optuna_optimize` | 0 |
| `shap_values` | 0 |
| `attribute_call` | 0 |
| `torch_load` | 0 |
| `final_test_dataset` | 0 |
| `test_batch_literal` | 0 |
| `simple_run_flag` | 0 |

Aucune occurrence des motifs suivants : `.fit(`, `.train(`,
`study.optimize(`, `shap_values(`, `.attribute(`, `torch.load(`,
`coenergy-final-test`, accès littéral aux batches 35–40, drapeau
`RUN = True`. Aucun secret détecté.

## 6. Exécution contrôlée des cellules `SAFE_TO_RUN`

Les 58 cellules `SAFE_TO_RUN` ont été
exécutées dans un sous-processus encadré (seules ces cellules). Toutes se sont
terminées sans erreur. Aucune cellule `REQUIRES_*`, `EXPENSIVE_EXECUTION` ou
`NOT_EXECUTED` n'a été exécutée.

Points vérifiés à l'exécution :

- imports réels `coenergy.*` résolus ;
- lecture des configurations et profils sans modification ;
- manifeste de split interne validé ;
- verrou P13 lu en lecture seule ;
- commande canonique `--dry-run` affichée sans exécution.

## 7. Intégrité du verrou P13

- `test_access_authorized` = `False`
- `selected_candidate` = `None`
- `release_run_ids` = `[]`
- `historical_29_34_for_selection` = `False`
- `human_approval_required` = `True`
- checksum = `405a454c2b05e6b1dcf2d921854b09e9325eb6d3574d4c79497245d1cc3a5817`
- fichiers verrouillés non conformes : aucun
- SHA-256 du fichier verrou : `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`

## 8. Garanties et limites

Garanties :

- aucun entraînement, aucune étude Optuna, aucun calcul Captum/SHAP ;
- aucun accès aux batches 35–40 (ni lecture, ni listage, ni métadonnée) ;
- aucun chargement du dataset complet, aucun upload Kaggle ;
- run M3 GRU non perturbé.

Limites :

- `nbformat` n'est pas installé dans le venv ; la conformité est vérifiée par
  `json.load` et `coenergy.kaggle_integration.validate_notebook` ;
- les cellules verrouillées dépendent d'artefacts et d'autorisations humaines
  futures ;
- toute évolution de `src/coenergy/` impose de rejouer cet audit.
