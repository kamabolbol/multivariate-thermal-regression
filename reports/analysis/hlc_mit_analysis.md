# Diagnostic `HLC_mit` — P1

- Généré le : 2026-12-16T12:58:45+00:00
- Convention : `r = pred - true ; bias = mean(r) ; NMBE = 100*sum(true-pred)/sum(true)`
- Aucun batch 35–40 lu ; 29–34 = comparaison historique descriptive uniquement.

## Manifeste de split interne

- Version : `internal_v001`
- Stratégie : `row_random` (seed 42)
- Hash SHA-256 : `e7c6472529bc25bfb6adf3683c942632bbb611b61a2cce0a10b5d27888b553cc`
- Lignes train / validation interne : 1260000 / 140000
- Note : Le manifeste décrit le split interne 1–28 pour les nouveaux runs ; il ne transforme pas rétroactivement une validation historique 29–34 en validation indépendante.

## Provenance

- `run_dir` : /tmp/opencode/train100e_output/m2_100e_run/022435c8b8564a3bb0b87a97a19da6d4
- `historical_summary` : {'identity': {'run_id': '4c078872c82a4a88bf669e44cb1bb0d0', 'run_name': 'M2_CNN1D_FULL_ab14dcc_seed42', 'commit': 'ab14dcc51427ed6374972b1a311636c158f40479', 'git_dirty': False, 'epochs_run': 30, 'best_epoch': 30, 'best_val_loss': 1.0457907338778178, 'elapsed_seconds': 2563.918363509, 'wall_seconds': 2624.6493773469997, 'max_vram_mib': 499.0, 'max_utilization_pct': 88.0, 'device': 'cuda', 'device_count': 2, 'torch': '2.6.0+cu124', 'python': '3.12.3', 'mlflow_run_id': '4c078872c82a4a88bf669e44cb1bb0d0', 'mlflow_experiment': 'CoEnergy-M2-CNN1D', 'normalizer_n_rows_fit': 1400000}, 'audit': {'n_checks': 44, 'n_failed': 0, 'failed': [], 'metrics_csv_vs_json_max_abs_diff': 0.0007692749023462397, 'metrics_csv_vs_json_max_abs_diff_key': 'p90_abs_error_tau_b', 'file_sha256': {'best_model.pt': '3f0ae01d3eb0d198b66210770f83db8c07a81f6482607dc7bc753b5efe644dda', 'last_model.pt': 'cfc8f34a908c656ca2061082f49cc74ec71555f5332e6209221377705e40a76e', 'config.yaml': 'dc26ec587631b568b9d799659aab334763bd4d8d5d46771217ba671640899d9f', 'metrics.json': '07c59487c65def02678528b31f25f3edc62c1c45a7d17801e4592c4f2c7f283d', 'evaluation_summary.json': '2b6edaec55c55826d0f4e94d9eb73f2c6b59a6afeaf8fb12c2fd551a903ba50f', 'lineage.json': '486ebe09bd5b89152c969235748b1c38723269083314c909d69a0b8cb49f49fe', 'normalization.json': '36b0e23a3c9297487d76d54b392891a4d8f021ef65534139d70dbd3f6ba2df5f', 'environment.json': '131f4e86d0cb7265c32980b4f78f4e5bdf51bc7b1e319f3d386e43c01bc160bd', 'training_history.csv': '233fc3bccf002a514f6939801b266dc8cd774c8aca5f12cd2d0bc7948f56a50a', 'training_curves.png': 'f635ef2b5f279e72794d7386938eff52914fd86539e90e7a63e2a22167203e3a', 'validation_predictions.csv': 'bfce7064329a4d76cd620ecd03e4a2ac89ed225f90947c28f511e960f397057d', 'validation_residuals.csv': '9f9d7785d751dd5cf854c5986cb39870f5b9f970813d8150487bf82b735993a8'}, 'hashes': {'best_model_pt': '3f0ae01d3eb0d198b66210770f83db8c07a81f6482607dc7bc753b5efe644dda', 'last_model_pt': 'cfc8f34a908c656ca2061082f49cc74ec71555f5332e6209221377705e40a76e', 'normalization_file': '36b0e23a3c9297487d76d54b392891a4d8f021ef65534139d70dbd3f6ba2df5f', 'normalization_internal_hash': 'ffd793deceb2481b9a10cb0ed645ec0938bad56cff2eb5e9f41eeb239e01a7a8'}, 'dataset_fingerprint': '525762b4e9e9e91da09a1a669007ccbcf1aa7df3f7b5878fdc2366a268362585', 'residual_convention': 'r = pred - true (validation_residuals.csv) ; note: full report paragraphe distribution avait utilisé true - pred'}, 'path': 'reports/m2_scientific_analysis/tables/analysis_summary.json', 'note': 'Statistiques historiques F1 (M2-30E) importées sans recalcul.'}
- `observed_split` : {'description': 'split historique 29–34, comparaison descriptive uniquement', 'independent_validation': False}
- `correlations_note` : Aucune série d'entrée fournie (--inputs-npz) : corrélations non calculées, aucune valeur inventée.

## Faits mesurés par cible

| Cible | R² | MAE | RMSE | Biais | NMBE | Pente OLS | Var prédite/réelle |
|---|---:|---:|---:|---:|---:|---:|---:|
| HLC | 0.479007 | 24.9674 | 31.0409 | -0.951041 | 0.434899 | 0.460775 | 0.442054 |
| HLC_mit | 0.0877731 | 21.2235 | 26.0578 | -1.01234 | 0.955104 | 0.0865899 | 0.0840299 |
| HLC_ext | 0.78076 | 11.4304 | 15.5563 | 0.0612973 | -0.0543954 | 0.752239 | 0.723714 |
| tau_b | 0.491564 | 19.4629 | 25.4169 | -1.13639 | 0.791531 | 0.460941 | 0.429302 |
| tau_n | 0.465433 | 5.35415 | 6.9696 | -0.245852 | 0.579886 | 0.44276 | 0.419422 |
| tau_inf | 0.489684 | 18.0096 | 23.5126 | -1.03873 | 0.79854 | 0.460467 | 0.430253 |

## Décomposition descriptive de la variance résiduelle `HLC`

- Part `HLC_mit` : 0.704302
- Part `HLC_ext` : 0.251388
- Terme croisé : 0.0443101
- `corr(r_mit, r_ext)` : 0.0526527
- Écart identité HLC max : 0.001

Cette décomposition est descriptive : elle ne démontre ni causalité ni indépendance.

## Déciles `HLC_mit`

| Décile | n | MAE | Biais | Surestimation |
|---:|---:|---:|---:|---:|
| 1 | 30000 | 35.9548 | 35.953 | 0.999733 |
| 2 | 30000 | 25.7895 | 25.7715 | 0.9973 |
| 3 | 30000 | 18.5756 | 18.4567 | 0.984533 |
| 4 | 30000 | 12.2984 | 11.679 | 0.926333 |
| 5 | 30000 | 7.5313 | 4.97631 | 0.747433 |
| 6 | 30000 | 6.17827 | -1.95424 | 0.404567 |
| 7 | 30000 | 10.3615 | -9.53643 | 0.103367 |
| 8 | 30000 | 18.1478 | -18.0754 | 0.0106333 |
| 9 | 30000 | 29.0686 | -29.0643 | 0.000533333 |
| 10 | 30000 | 48.3295 | -48.3295 | 0 |

## Queues `HLC_mit`

| Queue | n | Part erreur absolue | Part erreur quadratique |
|---|---:|---:|---:|
| 0.01 | 3000 | 0.0335928 | 0.0753561 |
| 0.05 | 15000 | 0.138014 | 0.257212 |

## Corrélations entrées–cibles (descriptives)

| Cible | corr(T_int mean, cible) | corr(U mean, cible) |
|---|---:|---:|
| HLC | n.d. | n.d. |
| HLC_mit | n.d. | n.d. |
| HLC_ext | n.d. | n.d. |
| tau_b | n.d. | n.d. |
| tau_n | n.d. | n.d. |
| tau_inf | n.d. | n.d. |

## Référence historique F1 (M2-30E)

- Identité : `{'run_id': '4c078872c82a4a88bf669e44cb1bb0d0', 'run_name': 'M2_CNN1D_FULL_ab14dcc_seed42', 'commit': 'ab14dcc51427ed6374972b1a311636c158f40479', 'git_dirty': False, 'epochs_run': 30, 'best_epoch': 30, 'best_val_loss': 1.0457907338778178, 'elapsed_seconds': 2563.918363509, 'wall_seconds': 2624.6493773469997, 'max_vram_mib': 499.0, 'max_utilization_pct': 88.0, 'device': 'cuda', 'device_count': 2, 'torch': '2.6.0+cu124', 'python': '3.12.3', 'mlflow_run_id': '4c078872c82a4a88bf669e44cb1bb0d0', 'mlflow_experiment': 'CoEnergy-M2-CNN1D', 'normalizer_n_rows_fit': 1400000}`
- Statut : faits historiques F1 (M2-30E, validation 29–34 descriptive, mono-seed)
- Décomposition HLC : `{'identity_max_abs_csv_rounding': 0.002000000000066393, 'var_residual_HLC': 1078.7986266024939, 'var_residual_HLC_mit': 685.4617714020229, 'var_residual_HLC_ext': 325.4871199465487, 'share_var_HLC_mit': 0.6353936262977796, 'share_var_HLC_ext': 0.30171258279371294, 'share_var_2cov': 0.06289410279490498, 'corr_residuals_mit_ext': 0.07182247130818248, 'corr_residual_HLC_mit_true': -0.963846723583939}`
- Ces chiffres ne sont pas attribués au run M2-100E et ne constituent pas une preuve multi-seed.

## Hypothèses à tester (non démontrées)

- **Observation** : Régression marquée des prédictions de HLC_mit vers la moyenne et erreurs concentrées aux queues.
  - **Hypothèse** : Architecture, pondération de perte, normalisation ou budget d'entraînement limitent l'apprentissage de HLC_mit.
  - **Expérience proposée** : Ablations contrôlées sur split interne 1–28 (pondération, normalisation, architecture) sans toucher aux artefacts M2.
  - **Statut** : hypothèse non démontrée
- **Observation** : Décomposition descriptive de la variance résiduelle de HLC.
  - **Hypothèse** : Les erreurs de HLC reflètent en partie la répartition entre composantes.
  - **Expérience proposée** : Analyse multivariée des résidus et explicabilité P5/P8 sur la même clé d'échantillon.
  - **Statut** : hypothèse non démontrée

## Limites

- Statistiques descriptives sur un split historique déjà utilisé en développement : aucune validation indépendante et aucune sélection autorisée.
- Une corrélation ou attribution mesure une sensibilité du modèle, pas une causalité physique.
- Un faible R² de HLC_mit ne démontre pas une non-identifiabilité intrinsèque.
- Les données 35–40 n'ont pas été lues et ne sont pas représentées.
