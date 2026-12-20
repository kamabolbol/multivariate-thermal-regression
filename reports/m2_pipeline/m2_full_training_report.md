# Rapport d'entraînement complet M2 CNN1D — Kaggle GPU

> Run : `M2_CNN1D_FULL_ab14dcc_seed42` / `4c078872c82a4a88bf669e44cb1bb0d0`
> Commit : `ab14dcc51427ed6374972b1a311636c158f40479` (branche `experiment/m2-cnn1d-kaggle`, dirty `False`)
> Dataset : `boulbebabouchelliga/coenergy-development` — train 1–28, validation 29–34
> Test final 35–40 : **non attaché, non chargé, UNTOUCHED**

## 1. Résumé de l'expérience

| Élément | Valeur |
|---|---|
| Run MLflow / répertoire | `4c078872c82a4a88bf669e44cb1bb0d0` |
| Nom de run | `M2_CNN1D_FULL_ab14dcc_seed42` |
| Commit / branche | `ab14dcc51427ed6374972b1a311636c158f40479` / `experiment/m2-cnn1d-kaggle` |
| Git dirty | `False` (`n_dirty_files = 0`) |
| Device | `cuda` (mono-GPU ; 2 GPU visibles : Tesla T4, Tesla T4) |
| PyTorch / CUDA | `2.6.0+cu124` / `12.4` |
| Python | `3.12.3` |
| Dataset fingerprint | `525762b4e9e9e91da09a1a669007ccbcf1aa7df3f7b5878fdc2366a268362585` |
| Batch size / epochs max / patience / seed | 128 / 30 / 8 / 42 |
| Optimiseur / lr / weight decay | AdamW / 0.001 / 0.0001 |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 3) |
| Epochs exécutés | **30** (early stopping : non) |
| Durée d'entraînement (`elapsed_seconds`) | `2563.9 s` (42.7 min) |
| Durée totale du kernel (training subprocess) | `2624.6 s` (43.7 min) |
| Epoch moyen | `85.31 s` (min `84.44`, max `86.65`) |
| VRAM pic | `499 MiB`, utilisation GPU max `88 %` |
| Lignes validation | `300,000` |
| Budget consommé | `0,728 h` sur GPU (`2624.6 s`) pour un budget prévu de `0,888 h` avec marge — quota restant après run : `28,93 h` |
| Avertissements | uniquement des avertissements MLflow bénins (sérialisation pickle, label `+cu124`, version pip) ; aucune exception |

## 2. Convergence

Meilleure epoch : **30**, `val_loss = 1.045791`. Early stopping : **non** (30/30 epochs).

| Epoch | train_loss | val_loss | lr | grad_norm | epoch_seconds |
|---|---|---|---|---|---|
| 1 | 1.568162 | 1.558396 | 1.00e-03 | 6.6484 | 85.04 |
| 2 | 1.519809 | 1.543426 | 1.00e-03 | 9.6782 | 84.78 |
| 3 | 1.477115 | 1.510378 | 1.00e-03 | 17.9535 | 84.74 |
| 4 | 1.418361 | 1.481180 | 1.00e-03 | 26.8160 | 85.37 |
| 5 | 1.342541 | 1.348146 | 1.00e-03 | 27.7710 | 85.12 |
| 6 | 1.288033 | 1.408304 | 1.00e-03 | 28.7004 | 85.44 |
| 7 | 1.256374 | 1.480882 | 1.00e-03 | 27.3441 | 85.41 |
| 8 | 1.234345 | 1.203760 | 1.00e-03 | 24.9566 | 85.63 |
| 9 | 1.218163 | 1.625634 | 1.00e-03 | 23.6221 | 84.96 |
| 10 | 1.202571 | 1.700245 | 1.00e-03 | 22.0374 | 85.63 |
| 11 | 1.189912 | 1.230083 | 1.00e-03 | 20.8011 | 84.97 |
| 12 | 1.177182 | 1.166686 | 1.00e-03 | 19.8703 | 84.86 |
| 13 | 1.168225 | 2.864461 | 1.00e-03 | 19.8101 | 85.17 |
| 14 | 1.158548 | 1.300287 | 1.00e-03 | 19.4167 | 84.44 |
| 15 | 1.150486 | 1.168370 | 1.00e-03 | 19.1403 | 84.62 |
| 16 | 1.142585 | 1.160053 | 1.00e-03 | 18.8845 | 85.37 |
| 17 | 1.136269 | 1.523065 | 1.00e-03 | 18.9438 | 85.42 |
| 18 | 1.130218 | 2.126908 | 1.00e-03 | 18.6198 | 85.20 |
| 19 | 1.125408 | 1.164893 | 1.00e-03 | 18.5880 | 85.19 |
| 20 | 1.119298 | 1.788225 | 5.00e-04 | 18.1601 | 85.49 |
| 21 | 1.091456 | 1.092201 | 5.00e-04 | 14.9899 | 85.57 |
| 22 | 1.087397 | 1.103020 | 5.00e-04 | 15.7728 | 85.50 |
| 23 | 1.083106 | 1.117579 | 5.00e-04 | 16.1055 | 85.61 |
| 24 | 1.080277 | 1.191383 | 5.00e-04 | 16.8562 | 86.65 |
| 25 | 1.076925 | 1.147468 | 2.50e-04 | 16.8359 | 85.68 |
| 26 | 1.061270 | 1.072211 | 2.50e-04 | 15.1680 | 86.22 |
| 27 | 1.058689 | 1.057470 | 2.50e-04 | 16.1344 | 85.64 |
| 28 | 1.056071 | 1.186696 | 2.50e-04 | 16.2877 | 85.60 |
| 29 | 1.053751 | 1.056125 | 2.50e-04 | 16.6654 | 84.99 |
| 30 | 1.051261 | 1.045791 | 2.50e-04 | 16.6188 | 84.87 |

Première epoch : `train = 1.568162`, `val = 1.558396`.
Dernière epoch : `train = 1.051261`, `val = 1.045791` (écart val − train = `-0.005470`).

**Lecture de la convergence :**

- la meilleure epoch est la **dernière (30/30)** et l'early stopping (patience 8) n'a **pas** été déclenché : la perte de validation diminue encore à la fin du budget d'epochs ;
- le budget de 30 epochs est donc **saturé** et le modèle n'a pas nécessairement atteint son plateau (sous-entraînement possible) ;
- les pertes de validation sont **bruitées** avec des pics isolés (epoch 13 : `2.864`, epoch 18 : `2.127`, epoch 20 : `1.788`) puis retombent ; le LR a été réduit deux fois (`5e-4` à l'epoch 20, `2.5e-4` à l'epoch 25) par `ReduceLROnPlateau` ;
- aucun signe franc de surapprentissage en fin de run : l'écart val − train final est négatif (`-0.0055`), mais la sélection du meilleur checkpoint et le bruit de validation imposent de rester prudent avec un seul seed.

Lecture prudente : un écart positif peut indiquer un début de surapprentissage, mais un seul run et un seul seed ne permettent pas de conclure. La validation sert aussi à l'early stopping et à la sélection du meilleur checkpoint.

## 3. Performance sur la validation (29–34)

Métriques en unités physiques, calculées sur les 300 000 lignes de validation.

| Cible | Unité | MAE | RMSE | R² | NMBE | biais | σ résidus | p95 abs | max abs |
|---|---|---|---|---|---|---|---|---|---|
| HLC | W/K | 26.5433 | 32.8674 | 0.4159 | -0.55 | 1.2111 | 32.8451 | 63.2177 | 153.8767 |
| HLC_mit | W/K | 21.3721 | 26.1881 | 0.0786 | 0.56 | -0.5955 | 26.1813 | 49.5646 | 100.8935 |
| HLC_ext | W/K | 13.7497 | 18.1315 | 0.7022 | -1.60 | 1.8065 | 18.0413 | 37.7656 | 121.4421 |
| tau_b | h | 20.3354 | 26.6147 | 0.4425 | 1.99 | -2.8516 | 26.4615 | 52.2254 | 199.0617 |
| tau_n | h | 5.5114 | 7.2012 | 0.4293 | 1.85 | -0.7843 | 7.1584 | 14.1485 | 52.2295 |
| tau_inf | h | 18.7730 | 24.5714 | 0.4427 | 2.01 | -2.6154 | 24.4318 | 48.2171 | 180.8494 |

## 4. Cohérence physique

| Contrôle | Valeur |
|---|---|
| Positivité des prédictions (6 cibles) | HLC = 100.00 %, HLC_mit = 100.00 %, HLC_ext = 100.00 %, tau_b = 100.00 %, tau_n = 100.00 %, tau_inf = 100.00 % |
| Résidu HLC max (|HLC − HLC_mit − HLC_ext|) | `1.526e-05` |
| Résidu HLC MAE | `4.068e-06` |
| Tolérance / violation rate | `0.001` / `0.0` |
| `evaluation_ok` / `nan_metrics` | `True` / `[]` |
| Identité HLC recalculée depuis les prédictions | max `1.000e-03` (seuil `2e-3`, CSV arrondi à 3 décimales) |
| `test_used` | `False` |

La positivité est structurelle (Softplus avec plancher) : 100 % ne prouve pas la qualité prédictive. La cohérence HLC est exacte par construction.

## 5. Généralisation par batch de validation

| Batch | HLC MAE / RMSE / R² | HLC_mit MAE / RMSE / R² | HLC_ext MAE / RMSE / R² | tau_b MAE / RMSE / R² | tau_n MAE / RMSE / R² | tau_inf MAE / RMSE / R² |
|---|---|---|---|---|---|---|
| 29 | 26.59 / 32.94 / 0.416 | 21.42 / 26.22 / 0.082 | 13.80 / 18.17 / 0.701 | 20.38 / 26.70 / 0.440 | 5.51 / 7.22 / 0.429 | 18.80 / 24.64 / 0.440 |
| 30 | 26.49 / 32.77 / 0.417 | 21.39 / 26.19 / 0.081 | 13.72 / 18.07 / 0.704 | 20.29 / 26.56 / 0.441 | 5.50 / 7.17 / 0.429 | 18.74 / 24.54 / 0.440 |
| 31 | 26.42 / 32.73 / 0.420 | 21.27 / 26.10 / 0.076 | 13.71 / 18.08 / 0.705 | 20.29 / 26.60 / 0.446 | 5.49 / 7.20 / 0.432 | 18.72 / 24.53 / 0.447 |
| 32 | 26.58 / 32.91 / 0.414 | 21.36 / 26.19 / 0.080 | 13.75 / 18.15 / 0.702 | 20.30 / 26.56 / 0.444 | 5.53 / 7.22 / 0.427 | 18.75 / 24.53 / 0.443 |
| 33 | 26.60 / 32.91 / 0.415 | 21.46 / 26.26 / 0.076 | 13.75 / 18.15 / 0.701 | 20.40 / 26.65 / 0.443 | 5.51 / 7.18 / 0.430 | 18.82 / 24.60 / 0.444 |
| 34 | 26.57 / 32.94 / 0.414 | 21.33 / 26.17 / 0.077 | 13.76 / 18.16 / 0.700 | 20.37 / 26.63 / 0.442 | 5.51 / 7.20 / 0.429 | 18.81 / 24.59 / 0.442 |

Dispersion du MAE HLC entre batches : min `26.42`, max `26.60`, moyenne `26.54` (unité : W/K).

### Cas les plus difficiles (résidu HLC absolu le plus grand)

| Rang | row | batch | HLC vrai | HLC prédit | erreur abs |
|---|---|---|---|---|---|
| 1 | 1199 | 29 | 355.075 | 201.198 | 153.877 |
| 2 | 118901 | 31 | 176.344 | 319.272 | 142.928 |
| 3 | 257367 | 34 | 315.282 | 173.088 | 142.194 |
| 4 | 220072 | 33 | 358.116 | 216.727 | 141.389 |
| 5 | 85670 | 30 | 355.561 | 215.833 | 139.728 |

Distribution des résidus HLC : moyenne `-1.2111`, écart-type `32.8451`, médiane `-3.0410`, min `-142.9280`, max `153.8770`.

## 6. Reproductibilité et traçabilité

| Élément | Valeur |
|---|---|
| Commit | `ab14dcc51427ed6374972b1a311636c158f40479` |
| Branche / dirty | `experiment/m2-cnn1d-kaggle` / `False` |
| Seed | 42 (config + checkpoint) |
| `best_model.pt` SHA-256 | `3f0ae01d3eb0d198b66210770f83db8c07a81f6482607dc7bc753b5efe644dda` |
| `last_model.pt` SHA-256 | `cfc8f34a908c656ca2061082f49cc74ec71555f5332e6209221377705e40a76e` |
| Normalizer hash interne (`normalization_hash`) | `ffd793deceb2481b9a10cb0ed645ec0938bad56cff2eb5e9f41eeb239e01a7a8` |
| Normalizer fichier `series_normalization.json` SHA-256 | `36b0e23a3c9297487d76d54b392891a4d8f021ef65534139d70dbd3f6ba2df5f` |
| Normalizer | `fit_on = train_only`, `n_rows_fit = 1 400 000`, `max_rows_per_batch = None`, ajusté sur 1–28 puis rechargé (`loaded:`) |
| Dataset fingerprint | `525762b4e9e9e91da09a1a669007ccbcf1aa7df3f7b5878fdc2366a268362585` |
| Checkpoint : epoch / seed / commit | `30` / 42 / `ab14dcc51427ed6374972b1a311636c158f40479` |
| MLflow | run `4c078872c82a4a88bf669e44cb1bb0d0` (expérience `CoEnergy-M2-CNN1D`) |

Note : le hash du normalizer inclut `metadata.created_at` ; il diffère donc entre deux ajustements identiques. L'identité des données doit être lue via `dataset_fingerprint`, identique entre smoke et run complet.

### Positionnement descriptif vs M0 / M1 (mêmes 300 000 lignes de validation 29–34)

| Modèle | HLC MAE | HLC RMSE | HLC R² | HLC_mit R² | HLC_ext R² |
|---|---|---|---|---|---|
| M0 MeanBaseline (`1975f37…`) | 35.1686 | 43.0050 | -0.0000 | -0.0000 | -0.0000 |
| M1 MLP (`5d0dcf5…`) | 28.8067 | 35.8656 | 0.3045 | 0.0686 | 0.5284 |
| M2 CNN1D (ce run) | 26.5433 | 32.8674 | 0.4159 | 0.0786 | 0.7022 |

Cette comparaison est **strictement descriptive** : un seul seed par modèle, des protocoles
d'entraînement différents (M1 : features + 100 epochs ; M2 : séries brutes + 30 epochs max),
et aucune analyse statistique multi-seed ni test d'hypothèse. Elle ne démontre **pas** la
supériorité de M2 sur M0 ou M1 ; elle situe les ordres de grandeur pour la phase F.

## 7. Limites

- **Un seul seed (42)** : aucune estimation de variance ni intervalle de confiance.
- **Validation utilisée pour l'early stopping et la sélection du checkpoint** : les métriques de validation sont légèrement optimistes par construction.
- **Aucune évaluation sur le jeu final 35–40** : interdit tant que le protocole n'est pas gelé ; aucune performance de test n'est affirmée.
- **Mono-GPU** : deux T4 visibles, une seule utilisée ; le temps par epoch n'est pas optimisé multi-GPU.
- **Aucune comparaison statistique multi-seed** avec M0/M1 ; les écarts observés sur un run unique ne suffisent pas à conclure à une supériorité.
- **Smoke test et budget probe non utilisés comme résultats de performance**.
- **Budget d'epochs saturé** : meilleure epoch = 30/30, early stopping non déclenché ; la validation diminuait encore, un entraînement plus long pourrait améliorer le modèle (mais toute modification du protocole doit être décidée hors de ce run).
- **Perte de validation bruitée** (pics isolés jusqu'à `2.864`) : la sélection du meilleur checkpoint sur un signal bruité peut être optimiste.

## 8. Tableau de contrôle final

| Contrôle | Résultat |
|---|---|
| Kernel | `m2-cnn1d-full-training` **v2** — COMPLETE (v1 = ERROR avant entraînement : bug de tri lexicographique du garde-fou du notebook, aucun artefact produit) |
| Commit | `ab14dcc51427ed6374972b1a311636c158f40479` (attendu `ab14dcc51427ed6374972b1a311636c158f40479`) |
| Git dirty | `False` |
| GPU | 2 visibles : Tesla T4, Tesla T4 ; device utilisé `cuda` |
| Dataset | `coenergy-development` (train 1–28, validation 29–34) ; final absent |
| Epochs réalisés | 30 / 30 |
| Best epoch | 30 |
| Durée | `2624.6 s` (training `2563.9 s`) |
| Train loss (dernière epoch) | `1.051261` |
| Validation loss (meilleure) | `1.045791` |
| 74 métriques | 74 / 74, toutes finies |
| Positivité | 100 % sur les 6 cibles |
| HLC residual | `1.526e-05` < `1e-3` |
| Checkpoints | `best_model.pt` + `last_model.pt` présents, rechargés |
| SHA256 | `3f0ae01d3eb0d198…` / `cfc8f34a908c656c…` |
| Normalizer | `train_only`, `n_rows_fit = 1,400,000`, fingerprint identique |
| MLflow | run `4c078872c82a4a88bf669e44cb1bb0d0`, artefacts + modèle loggés |
| Test final utilisé | `False` |
| Rapport scientifique | ce document |

## 9. Données brutes de référence

- `evaluation_summary.json` : `best_epoch = 30`, `best_val_loss = 1.045791`, `n_rows = 300000`.
- `metrics.json` : 74 clés, aucune non finie.
- `training_history.csv` : 30 lignes, `epoch_seconds` moyen `85.31 s`.
- `validation_predictions.csv` : 300,000 lignes ; `validation_residuals.csv` : 300,000 lignes.
- Checkpoints : `best_model.pt` (468,169 octets), `last_model.pt` (468,169 octets).
