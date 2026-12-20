# Phase F1 — Audit d'intégrité des artefacts M2 CNN1D

> Run : `M2_CNN1D_FULL_ab14dcc_seed42` / `4c078872c82a4a88bf669e44cb1bb0d0`
> Commit : `ab14dcc51427ed6374972b1a311636c158f40479`
> Validation : batches 29–34, 300 000 lignes — **jeu de validation, pas un test indépendant**
> Test final 35–40 : **non attaché, non chargé, non inspecté**
> Recalcul reproductible : `.venv/bin/python reports/m2_scientific_analysis/analyze_m2.py --artifacts-dir /tmp/opencode/kfull_out`

## 1. Périmètre et méthode

L'audit porte uniquement sur les artefacts téléchargés du run M2 déjà terminé, conservés hors dépôt dans `/tmp/opencode/kfull_out/` :

- `m2_run/` : `evaluation_summary.json`, `metrics.json`, `training_history.csv`,
  `validation_predictions.csv`, `validation_residuals.csv`, `best_model.pt`,
  `last_model.pt`, `normalization.json`, `config.yaml`, `lineage.json`,
  `environment.json`, `model_summary.txt`, `training_curves.png` ;
- `checkpoints_m2_full/` : copie des checkpoints et `series_normalization.json` ;
- `mlruns/401098395686310949/4c078872c82a4a88bf669e44cb1bb0d0/` : métriques, tags,
  artefacts et modèle MLflow ;
- `full_run_summary.json`, `verify_full.json`, logs du kernel.

Le script `analyze_m2.py` exécute **44 contrôles** et écrit
`tables/integrity_checks.csv`. Résultat : **44 PASS, 0 FAIL**.

Aucun réentraînement, aucune modification de checkpoint, aucune lecture des
batches 35–40.

## 2. Empreintes SHA-256

### Fichiers clés (recalculés localement)

| Fichier | SHA-256 |
|---|---|
| `best_model.pt` | `3f0ae01d3eb0d198b66210770f83db8c07a81f6482607dc7bc753b5efe644dda` |
| `last_model.pt` | `cfc8f34a908c656ca2061082f49cc74ec71555f5332e6209221377705e40a76e` |
| `series_normalization.json` | `36b0e23a3c9297487d76d54b392891a4d8f021ef65534139d70dbd3f6ba2df5f` |
| `normalization.json` | `36b0e23a3c9297487d76d54b392891a4d8f021ef65534139d70dbd3f6ba2df5f` |
| `metrics.json` | `07c59487c65def02678528b31f25f3edc62c1c45a7d17801e4592c4f2c7f283d` |
| `evaluation_summary.json` | `2b6edaec55c55826d0f4e94d9eb73f2c6b59a6afeaf8fb12c2fd551a903ba50f` |
| `training_history.csv` | `233fc3bccf002a514f6939801b266dc8cd774c8aca5f12cd2d0bc7948f56a50a` |
| `validation_predictions.csv` | `bfce7064329a4d76cd620ecd03e4a2ac89ed225f90947c28f511e960f397057d` |
| `validation_residuals.csv` | `9f9d7785d751dd5cf854c5986cb39870f5b9f970813d8150487bf82b735993a8` |
| `config.yaml` | `dc26ec587631b568b9d799659aab334763bd4d8d5d46771217ba671640899d9f` |
| `lineage.json` | `486ebe09bd5b89152c969235748b1c38723269083314c909d69a0b8cb49f49fe` |
| `environment.json` | `131f4e86d0cb7265c32980b4f78f4e5bdf51bc7b1e319f3d386e43c01bc160bd` |

- `best_model.pt` et `last_model.pt` correspondent aux valeurs de
  `evaluation_summary.json` (`checkpoint_sha256`, `last_checkpoint_sha256`).
- Le hash interne du normalizer (`ffd793deceb2481b9a10cb0ed645ec0938bad56cff2eb5e9f41eeb239e01a7a8`)
  est valide (`normalization_hash(payload) == stored`) et correspond au tag MLflow
  `normalizer_hash`. Le SHA-256 du fichier est distinct (`36b0e23a…`) : ne pas
  confondre les deux.
- Les copies MLflow des checkpoints et des principaux artefacts sont
  **bit-à-bit identiques** aux fichiers de `m2_run/`.

## 3. Volume, schéma et cohérence des données

| Contrôle | Résultat |
|---|---|
| Lignes `validation_predictions.csv` | 300 000 |
| Lignes `validation_residuals.csv` | 300 000 |
| Identifiants `row` | 0..299 999 contigus, même ordre dans les deux fichiers |
| Six cibles | `HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf` |
| NaN / Inf prédictions | 0 / 0 |
| NaN / Inf résidus | 0 / 0 |
| Correspondance `row` prédictions/résidus | exacte |

### Convention de signe des résidus — point documentaire important

`validation_residuals.csv` utilise la convention **r = prédit − réel**
(`pred - true`), cohérente avec `bias = mean(r)` et `NMBE = 100·sum(true − pred)/sum(true)`.
La vérification donne un écart maximal de `0,001` entre `residual_file` et
`pred - true`, uniquement dû à l'arrondi CSV à 3 décimales.

**Incohérence documentaire relevée :** le paragraphe « Distribution des résidus
HLC » du rapport précédent `reports/m2_pipeline/m2_full_training_report.md`
avait utilisé `true - pred` (signe opposé) pour décrire la distribution, alors
que le fichier et les métriques utilisent `pred - true`. Les erreurs absolues,
MAE, RMSE, R² ne sont pas affectées, mais la moyenne/le signe du biais doivent
être lus avec la convention `r = pred - true` dans toute analyse ultérieure.
Ce rapport-ci utilise `r = pred - true`.

### Cohérence métriques CSV ↔ JSON ↔ MLflow

- Métriques recalculées directement depuis les 300 000 lignes CSV et comparées
  aux 74 clés de `metrics.json` : **0 écart > 0,02** ; écart maximal observé
  `0,000769` (`p90_abs_error_tau_b`), entièrement expliqué par l'arrondi CSV à
  3 décimales.
- Les 74 métriques `val_*` de MLflow sont **égales** aux valeurs de
  `metrics.json` (0 écart au-delà de la tolérance flottante).
- MLflow contient 86 fichiers de métriques : les 74 métriques de validation,
  plus `val_loss`, `train_loss`, `lr`, `grad_norm`, `epoch_seconds`
  (30 valeurs chacun) et les métadonnées d'entraînement
  (`best_epoch`, `best_val_loss`, `elapsed_seconds`, `mean_epoch_seconds`,
  `final_train_loss`, `final_val_loss`, `n_parameters`).

## 4. Checkpoints, normalizer, lineage

- `best_model.pt` : `epoch = 30`, `seed = 42`,
  `git_commit = ab14dcc51427ed6374972b1a311636c158f40479`, poids tous finis.
- Poids de `best_model.pt` et `last_model.pt` **identiques** (même epoch 30) ;
  les hashes de fichiers diffèrent car la sérialisation PyTorch du conteneur
  n'est pas déterministe au bit près, sans impact sur les tenseurs.
- Normalizer : `fit_on = train_only`, `batch_ids = 1..28`,
  `n_rows_fit = 1 400 000`, `max_rows_per_batch = None` (non limité),
  `dataset_fingerprint = 525762b4e9e9e91da09a1a669007ccbcf1aa7df3f7b5878fdc2366a268362585`
  (identique à la valeur approuvée), rechargement valide.
- Lineage : `commit = ab14dcc…`, `branch = experiment/m2-cnn1d-kaggle`,
  `dirty = false`, `n_dirty_files = 0`.
- Configuration : `train_batch_ids = 1..28`, `val_batch_ids = 29..34`,
  `epochs = 30`, `patience = 8`, `batch_size = 128`, `seed = 42`,
  `device = cuda`.
- `test_used = false` dans `evaluation_summary.json` et tag MLflow `test_used = false`.
- Tag MLflow `smoke_test = False`.
- Environnement : Python `3.12.3`, PyTorch `2.6.0+cu124`, CUDA `12.4`,
  device `cuda`, 2 GPU visibles, modèle mono-GPU.
- Modèle : **36 581 paramètres entraînables**.

## 5. Limite de vérification

La correspondance entre les prédictions et le checkpoint `best_model.pt` est
établie par la chaîne documentaire et cryptographique (hash du checkpoint dans
`evaluation_summary.json`, copie MLflow identique, configuration/seed/commit,
cohérence des métriques recalculées et des sorties). **La ré-inférence du
checkpoint sur les données de développement n'a pas été relancée dans cette
mission** : sans charger les batches 1–34, il n'est pas possible de recalculer
indépendamment les prédictions à partir des poids. Ce point n'est pas un
artefact manquant (statut `BLOCKED_BY_MISSING_ARTIFACTS` non applicable) mais
une vérification de niveau supérieur à prévoir si une ré-inférence est jugée
nécessaire.

## 6. Conclusion

**Intégrité : conforme.** Les 44 contrôles passent, les hashes critiques sont
conformes au rapport, les volumes et cibles sont exacts, aucune valeur non
finie n'est présente, et les métriques CSV/JSON/MLflow sont cohérentes. Le
seul écart notable est une convention de signe descriptive dans le rapport
précédent, sans effet sur les métriques ni sur les artefacts.

Tables associées : [integrity_checks.csv](tables/integrity_checks.csv),
[analysis_summary.json](tables/analysis_summary.json).
