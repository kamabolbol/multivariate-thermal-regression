# CoEnergy — Final Independent Test Campaign — M0-M5

- **Date UTC** : 2026-12-20T14:20:58+00:00
- **Campagne** : `coenergy_final_test_m0_m5_campaign_v001`
- **Protocole** : `coenergy_final_v001` — benchmark indépendant préenregistré en Phase G
- **Périmètre** : batches 35–40, six modèles M0–M5, 300 000 lignes
- **Verdicts** : `AUDIT_COMPLETE`, `AUTHORIZATION_RECORDED`, `TEST_DATA_ACCESS_GRANTED`, `CAMPAIGN_EXECUTED`, `RESULTS_VERIFIED`, `CAMPAIGN_DOCUMENTED`
- **Statut** : campagne exécutée en passage unique, inférence uniquement ; aucun entraînement, fine-tuning, recalibrage, réglage ni sélection officielle.

## 1. Cadre d'autorisation et audit préalable

- Autorisation : `coenergy_final_test_m0_m5_v001`, approuvée le `2026-12-20T14:11:43+00:00`, rôle `project_owner`.
- Canal d'approbation : instruction utilisateur explicite dans la session OpenCode.
- Signature cryptographique : aucune revendiquée (`signature_claimed=false`), conformément à l'exigence de ne pas inventer de signature.
- Verrou P13 : SHA-256 `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`, `test_access_authorized=false`, `selected_candidate=null`, `release_run_ids=[]`.
- Cohorte préenregistrée : `coenergy_internal_m0_m5_benchmark_v1`, SHA-256 `e3994a31f4f1cee6a1f4d2bf94ac9b4858d3e0aeefdf73086f240a815c362f7d`.
- Dataset final : `boulbebabouchelliga/coenergy-final-test`, 6 fichiers, `597617772` octets, manifestes vérifiés avant l'ouverture.
- Le rapport historique G01–G15 de la release M4 reste inchangé (`PASS=11`, `PASS_WITH_WARNINGS=1`, `FAIL=1`, `BLOCKED=1`, `NOT_EXECUTED=1`) ; la campagne M0–M5 est conduite sous l'autorisation humaine explicite et le mécanisme P14 dédié (`P14_ACCESS_IMPLEMENTED=true`), sans conversion artificielle des statuts historiques.

## 2. Modèles et contrats vérifiés

| Modèle | Nom | Run ID | Checkpoint SHA-256 | Normalizer SHA-256 | Paramètres | Layout |
|---|---|---|---|---|---:|---|
| M0 | M0_MeanBaseline | 5e5bfd62a8b4432eaba8b047656ee783 | n/a | cddb4fe291578a14617bd6740141f542638b4a235fa4c4f23a2c22008be300a5 | 0 | none |
| M1 | M1_MLP | 39d01d12caed4b8f98d56cd0841e1875 | 38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c | 76d01fc0fced977edf379773a8f802ccdc834f1e21152d2c7d89c6202b5ef00d | 4229 | tabular |
| M2 | M2_CNN1D | 229e22fcdfa246c2b6e0b52cab2a1cca | 921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549 | f53bd8ccb0403f61257b0cdbd4e6cc64b900181127a249de35aec9365355ece5 | 36581 | NCT |
| M3 | M3_GRU | 6a1a98273fd647479506680ffdc408e9 | c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8 | 81d0030b50a04fb491014349f78111ea5358855b59100269932fe5120f37883c | 13381 | NTC |
| M4 | M4_CNNGru | 381c3194a2ab4888a0fabe1de1938e45 | 0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72 | 729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029 | 19557 | NCT |
| M5 | M5_LSTM | d3cb2752452940199829214975909c57 | 3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370 | 729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029 | 17733 | NTC |

## 3. Ouverture contrôlée et intégrité des batches

| Batch | Lignes | SHA-256 | Octets | Durée (s) |
|---|---|---|---|---|
| 35 | 50000 | f05ddb3d5c2008a521d7dee8b677fb0256ddb081b9e28814d96c248a0f69f796 | 99602962 | 2.936 |
| 36 | 50000 | 2ee45fd24e18bfa423aed2db634d9ec78ab99d1f3ec7529cbfc10f009b78ee5c | 99602962 | 2.686 |
| 37 | 50000 | 75b902fe76fbbc0b735f5f1cf4acee1a1c06083925f138aa559416a6a7912e8c | 99602962 | 2.818 |
| 38 | 50000 | a47b5ce5237b234ed6edc4733c773222e1002e780e1aefd455a5e0ad77a9cca0 | 99602962 | 2.833 |
| 39 | 50000 | 66178b45d1a2e5891ed1ca97a6ecb5807a8414733f9951756b5f3684113155fe | 99602962 | 2.702 |
| 40 | 50000 | ac82e18f0380cb3428ff550b54c77d5e8015a9fb2dd6e107fcea6ff084110fc8 | 99602962 | 2.681 |

- Identité exacte des 6 batches vérifiée avant chargement (SHA-256 et tailles conformes aux manifestes).
- Couverture : 6 batches × 50000 lignes = 300000 lignes.
- Journal d'accès : `access_journal.jsonl` ; lease unique : `access_lease.json`.
- Aucune modification, filtrage arbitraire ou remplacement des données.

## 4. Métriques globales par modèle et cible

| Modèle | Nom | Cible | Unité | MAE | RMSE | R² | Biais | Médiane |err| | P95 |err| | P99 |err| | Max |err| | % positifs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | M0_MeanBaseline | HLC | W/K | 35.1135 | 42.9718 | -4.4954e-06 | -0.0911102 | 30.9164 | 81.5797 | 100.616 | 151.267 | 100 |
| M0 | M0_MeanBaseline | HLC_mit | W/K | 22.424 | 27.2948 | -4.0495e-08 | 0.00549263 | 20.1703 | 51.0035 | 66.7089 | 92.8342 | 100 |
| M0 | M0_MeanBaseline | HLC_ext | W/K | 28.5851 | 33.2055 | -8.46377e-06 | -0.0966029 | 28.1977 | 55.8902 | 62.4574 | 73.7917 | 100 |
| M0 | M0_MeanBaseline | tau_b | h | 27.9324 | 35.6225 | -5.47062e-06 | 0.0833184 | 23.6674 | 68.1173 | 105.314 | 226.757 | 100 |
| M0 | M0_MeanBaseline | tau_n | h | 7.49846 | 9.50679 | -5.93121e-06 | 0.0231528 | 6.39847 | 18.2101 | 27.7142 | 56.1668 | 100 |
| M0 | M0_MeanBaseline | tau_inf | h | 25.7678 | 32.8865 | -6.6404e-06 | 0.0847448 | 21.8158 | 62.8739 | 97.5074 | 217.579 | 100 |
| M1 | M1_MLP | HLC | W/K | 29.8675 | 37.0947 | 0.254827 | -1.75262 | 25.6455 | 72.0287 | 93.0708 | 169.295 | 100 |
| M1 | M1_MLP | HLC_mit | W/K | 21.4759 | 26.3646 | 0.0669959 | -1.24229 | 18.9626 | 50.064 | 65.5801 | 99.4727 | 100 |
| M1 | M1_MLP | HLC_ext | W/K | 19.0412 | 24.3199 | 0.463575 | -0.51033 | 15.2668 | 49.202 | 62.6653 | 114.773 | 100 |
| M1 | M1_MLP | tau_b | h | 21.9204 | 28.616 | 0.354685 | -1.53273 | 17.7781 | 56.0438 | 87.0532 | 197.777 | 100 |
| M1 | M1_MLP | tau_n | h | 5.9462 | 7.77324 | 0.331442 | -0.349382 | 4.798 | 15.3382 | 23.7104 | 55.8257 | 100 |
| M1 | M1_MLP | tau_inf | h | 20.1669 | 26.3233 | 0.359306 | -1.37404 | 16.3648 | 51.5517 | 80.1422 | 183.16 | 100 |
| M2 | M2_CNN1D | HLC | W/K | 25.899 | 32.2262 | 0.437592 | -1.40689 | 22.2268 | 62.5024 | 82.2995 | 154.295 | 100 |
| M2 | M2_CNN1D | HLC_mit | W/K | 21.2751 | 26.1558 | 0.0817159 | -1.40516 | 18.7463 | 49.8193 | 65.252 | 100.693 | 100 |
| M2 | M2_CNN1D | HLC_ext | W/K | 12.8167 | 17.0914 | 0.735065 | -0.00173308 | 9.77364 | 35.8086 | 51.6799 | 183.352 | 100 |
| M2 | M2_CNN1D | tau_b | h | 19.9995 | 26.0072 | 0.466982 | -1.01131 | 16.2831 | 50.6152 | 78.4469 | 185.602 | 100 |
| M2 | M2_CNN1D | tau_n | h | 5.44329 | 7.06991 | 0.446952 | -0.20565 | 4.44191 | 13.8039 | 21.0591 | 58.1226 | 100 |
| M2 | M2_CNN1D | tau_inf | h | 18.4726 | 24.0096 | 0.466985 | -0.898218 | 15.0761 | 46.7957 | 72.1011 | 171.551 | 100 |
| M3 | M3_GRU | HLC | W/K | 21.7031 | 27.232 | 0.598399 | -0.855651 | 18.3778 | 53.0443 | 71.5343 | 145.036 | 100 |
| M3 | M3_GRU | HLC_mit | W/K | 19.9807 | 24.7345 | 0.178805 | -0.97702 | 17.324 | 47.4978 | 62.5991 | 108.752 | 100 |
| M3 | M3_GRU | HLC_ext | W/K | 8.90253 | 12.2827 | 0.863174 | 0.121369 | 6.74114 | 24.6075 | 42.7449 | 101.581 | 100 |
| M3 | M3_GRU | tau_b | h | 17.4683 | 22.9854 | 0.583649 | -0.701892 | 13.8237 | 46.0088 | 68.6915 | 173.053 | 100 |
| M3 | M3_GRU | tau_n | h | 4.95156 | 6.4419 | 0.540841 | -0.173252 | 3.99242 | 12.7831 | 18.7953 | 53.052 | 100 |
| M3 | M3_GRU | tau_inf | h | 16.2176 | 21.3255 | 0.5795 | -0.651761 | 12.8501 | 42.5752 | 63.6156 | 157.116 | 100 |
| M4 | M4_CNNGru | HLC | W/K | 21.5846 | 26.9465 | 0.606777 | -0.34805 | 18.4421 | 52.3377 | 69.1481 | 133.743 | 100 |
| M4 | M4_CNNGru | HLC_mit | W/K | 19.8358 | 24.5828 | 0.188845 | -0.628801 | 17.1576 | 47.3864 | 62.2453 | 110.646 | 100 |
| M4 | M4_CNNGru | HLC_ext | W/K | 7.53909 | 10.251 | 0.904694 | 0.280752 | 5.89751 | 19.5602 | 34.4697 | 90.9287 | 100 |
| M4 | M4_CNNGru | tau_b | h | 17.4593 | 22.9418 | 0.585229 | -0.96053 | 13.8638 | 45.7948 | 68.4087 | 168.282 | 100 |
| M4 | M4_CNNGru | tau_n | h | 4.80064 | 6.24932 | 0.567884 | -0.215187 | 3.86338 | 12.4191 | 18.1888 | 47.1286 | 100 |
| M4 | M4_CNNGru | tau_inf | h | 16.1843 | 21.2603 | 0.582068 | -0.88521 | 12.8428 | 42.4504 | 63.3002 | 159.368 | 100 |
| M5 | M5_LSTM | HLC | W/K | 21.3505 | 26.7361 | 0.612893 | -1.0156 | 18.1368 | 52.0409 | 69.435 | 156.917 | 100 |
| M5 | M5_LSTM | HLC_mit | W/K | 19.9526 | 24.7095 | 0.180462 | -1.07513 | 17.2916 | 47.4505 | 62.6668 | 110.024 | 100 |
| M5 | M5_LSTM | HLC_ext | W/K | 8.06217 | 10.9907 | 0.890444 | 0.0595361 | 6.22488 | 21.6125 | 36.594 | 99.154 | 100 |
| M5 | M5_LSTM | tau_b | h | 17.403 | 22.8893 | 0.587124 | -0.539527 | 13.8121 | 45.7661 | 68.1507 | 170.71 | 100 |
| M5 | M5_LSTM | tau_n | h | 4.8793 | 6.34996 | 0.553854 | -0.171741 | 3.93293 | 12.6283 | 18.4813 | 53.6481 | 100 |
| M5 | M5_LSTM | tau_inf | h | 16.1685 | 21.2492 | 0.582503 | -0.514674 | 12.8434 | 42.3595 | 63.1182 | 158.845 | 100 |

Métriques complémentaires (MSE, NMBE, CV(RMSE), écart-type résidus, erreur relative MAE, corrélation de Pearson, ratio σ_pred/σ_true, médiane, P90/P95/P99, max) : voir `tables/metrics_global_by_model_target.csv` et `report.json`. Toute valeur indéfinie reste `NaN`/`null`, jamais remplacée par zéro.

## 5. Métriques par batch et variabilité inter-batch

Détail par batch : `tables/metrics_by_model_batch_target.csv`.
Synthèse inter-batch (MAE ; moyenne, σ ddof=0, min, max, CV, nombre de batches NaN) :

| Modèle | Cible | MAE moyenne batchs | σ batchs | MAE min | MAE max | CV (%) | Batchs NaN |
|---|---|---|---|---|---|---|---|
| M0 | HLC | 35.1135 | 0.0966933 | 35.0184 | 35.3032 | 0.275373 | 0 |
| M0 | HLC_mit | 22.424 | 0.0857291 | 22.3096 | 22.514 | 0.382309 | 0 |
| M0 | HLC_ext | 28.5851 | 0.0823897 | 28.4923 | 28.7026 | 0.288226 | 0 |
| M0 | tau_b | 27.9324 | 0.0568994 | 27.8195 | 27.9962 | 0.203704 | 0 |
| M0 | tau_n | 7.49846 | 0.0158363 | 7.48004 | 7.52736 | 0.211194 | 0 |
| M0 | tau_inf | 25.7678 | 0.0623203 | 25.6416 | 25.8272 | 0.241853 | 0 |
| M1 | HLC | 29.8675 | 0.0837869 | 29.7456 | 30.0215 | 0.280529 | 0 |
| M1 | HLC_mit | 21.4759 | 0.0705954 | 21.3548 | 21.5525 | 0.328719 | 0 |
| M1 | HLC_ext | 19.0412 | 0.0370964 | 18.9941 | 19.086 | 0.194822 | 0 |
| M1 | tau_b | 21.9204 | 0.0665724 | 21.8011 | 22.0216 | 0.303701 | 0 |
| M1 | tau_n | 5.9462 | 0.0226627 | 5.91328 | 5.9765 | 0.381129 | 0 |
| M1 | tau_inf | 20.1669 | 0.0676465 | 20.0391 | 20.2639 | 0.335433 | 0 |
| M2 | HLC | 25.899 | 0.0786937 | 25.7413 | 25.9774 | 0.303849 | 0 |
| M2 | HLC_mit | 21.2751 | 0.0799544 | 21.1459 | 21.379 | 0.375811 | 0 |
| M2 | HLC_ext | 12.8167 | 0.0397436 | 12.7484 | 12.868 | 0.310092 | 0 |
| M2 | tau_b | 19.9995 | 0.0737438 | 19.8711 | 20.0944 | 0.368728 | 0 |
| M2 | tau_n | 5.44329 | 0.0166738 | 5.41416 | 5.46361 | 0.306318 | 0 |
| M2 | tau_inf | 18.4726 | 0.0700982 | 18.3421 | 18.5688 | 0.379471 | 0 |
| M3 | HLC | 21.7031 | 0.0798244 | 21.5576 | 21.786 | 0.367801 | 0 |
| M3 | HLC_mit | 19.9807 | 0.0746627 | 19.881 | 20.0834 | 0.373674 | 0 |
| M3 | HLC_ext | 8.90253 | 0.0224545 | 8.86315 | 8.93657 | 0.252226 | 0 |
| M3 | tau_b | 17.4683 | 0.0547433 | 17.3765 | 17.5499 | 0.313386 | 0 |
| M3 | tau_n | 4.95156 | 0.0228061 | 4.91342 | 4.97733 | 0.460583 | 0 |
| M3 | tau_inf | 16.2176 | 0.0542336 | 16.1198 | 16.2969 | 0.334412 | 0 |
| M4 | HLC | 21.5846 | 0.083686 | 21.4537 | 21.6854 | 0.387711 | 0 |
| M4 | HLC_mit | 19.8358 | 0.0735906 | 19.7538 | 19.9492 | 0.370999 | 0 |
| M4 | HLC_ext | 7.53909 | 0.013559 | 7.52165 | 7.55839 | 0.179849 | 0 |
| M4 | tau_b | 17.4593 | 0.0665309 | 17.3536 | 17.5552 | 0.381063 | 0 |
| M4 | tau_n | 4.80064 | 0.020012 | 4.76405 | 4.8263 | 0.416862 | 0 |
| M4 | tau_inf | 16.1843 | 0.065593 | 16.0682 | 16.277 | 0.405288 | 0 |
| M5 | HLC | 21.3505 | 0.0704277 | 21.2288 | 21.4499 | 0.329865 | 0 |
| M5 | HLC_mit | 19.9526 | 0.0736039 | 19.8673 | 20.0676 | 0.368893 | 0 |
| M5 | HLC_ext | 8.06217 | 0.0145308 | 8.04368 | 8.08381 | 0.180234 | 0 |
| M5 | tau_b | 17.403 | 0.0514592 | 17.3209 | 17.4766 | 0.295692 | 0 |
| M5 | tau_n | 4.8793 | 0.0201078 | 4.84682 | 4.90299 | 0.412104 | 0 |
| M5 | tau_inf | 16.1685 | 0.0531372 | 16.0734 | 16.2452 | 0.328646 | 0 |

Synthèse complète toutes métriques : `tables/metrics_interbatch_summary.csv`.

## 6. Contrôles physiques

| Modèle | Lignes | Batches | Doublons | NaN/Inf | Positivité OK | Écart max HLC (W/K) | Taux violation HLC | Identité HLC OK |
|---|---|---|---|---|---|---|---|---|
| M0 | 300000 | [35, 36, 37, 38, 39, 40] | 0 | 0 | True | 0 | 0 | True |
| M1 | 300000 | [35, 36, 37, 38, 39, 40] | 0 | 0 | True | 1.52588e-05 | 0 | True |
| M2 | 300000 | [35, 36, 37, 38, 39, 40] | 0 | 0 | True | 1.52588e-05 | 0 | True |
| M3 | 300000 | [35, 36, 37, 38, 39, 40] | 0 | 0 | True | 1.52588e-05 | 0 | True |
| M4 | 300000 | [35, 36, 37, 38, 39, 40] | 0 | 0 | True | 1.52588e-05 | 0 | True |
| M5 | 300000 | [35, 36, 37, 38, 39, 40] | 0 | 0 | True | 1.52588e-05 | 0 | True |

Positivité détaillée par cible, min/max : `tables/physical_checks_by_model.csv`. Tolérance d'identité HLC : `0.001` W/K.

## 7. Ressources d'inférence et matériel

| Modèle | Nom | Paramètres | Layout | Forme entrée | Temps inférence (s) | Pic GPU (MiB) |
|---|---|---|---|---|---|---|
| M0 | M0_MeanBaseline | 0 | none | [2, 30] | 0.072 | 10.763 |
| M1 | M1_MLP | 4229 | tabular | [2, 30] | 3.003 | 11.919 |
| M2 | M2_CNN1D | 36581 | NCT | [2, 240] | 3.101 | 57.744 |
| M3 | M3_GRU | 13381 | NTC | [240, 2] | 2.863 | 1045.94 |
| M4 | M4_CNNGru | 19557 | NCT | [2, 240] | 4.011 | 591.571 |
| M5 | M5_LSTM | 17733 | NTC | [240, 2] | 2.674 | 1347.51 |

- Device : `cuda` ; GPU : `NVIDIA GeForce RTX 3050 6GB Laptop GPU` ; CPU : 13th Gen Intel(R) Core(TM) i7-13620H (16 threads) ; RAM : 7.466 GiB.
- Temps total d'inférence : 19.861 s ; pic RSS CPU processus : 1424.676 MiB.
- Versions : {"torch": "2.6.0+cu124", "numpy": "1.26.4", "pandas": "3.0.6", "pyarrow": "18.1.0", "scikit-learn": "1.9.1", "scipy": "1.17.1", "matplotlib": "3.11.2", "seaborn": "0.13.2"}.

## 8. Figures scientifiques

25 figures PNG/PDF générées à partir des seules prédictions réellement calculées :

- `figures/fig01_mae_by_model_target.png` / `figures/fig01_mae_by_model_target.pdf` — MAE par modèle et cible (PNG SHA-256 `6f5e38d7a3835618e0caecef78a6c9a50dcb21d7549fbe96c6864b4088895cca`)
- `figures/fig02_rmse_by_model_target.png` / `figures/fig02_rmse_by_model_target.pdf` — RMSE par modèle et cible (PNG SHA-256 `ac077da97cbd98ccecff0234d5658c06dae550c2055cc9892f29fb533aed95f0`)
- `figures/fig03_r2_by_model_target.png` / `figures/fig03_r2_by_model_target.pdf` — R² par modèle et cible (PNG SHA-256 `54600c0d634d6e3b644ce07a7507d0529923c0fa79f04c8cb8940a3baf1808d9`)
- `figures/fig04_bias_by_model_target.png` / `figures/fig04_bias_by_model_target.pdf` — Biais moyen par modèle et cible (PNG SHA-256 `2c78a2e08a6f0cf5b1a5ce2fac2ba19dc0eef6d2348418d26fa391b9d20a6bab`)
- `figures/fig05_mae_by_batch_target.png` / `figures/fig05_mae_by_batch_target.pdf` — MAE par batch et cible (PNG SHA-256 `d87c7d2ba5ffc2d7a2adba2046233605022167140fe77bc6e2a7e8d53a9e7bb9`)
- `figures/fig05b_r2_by_batch_target.png` / `figures/fig05b_r2_by_batch_target.pdf` — R² par batch et cible (PNG SHA-256 `3cade6e7eabc9489bdb9ea46b15fe976f6ed6fdc50fd33fe5669bab107d9842f`)
- `figures/fig07_abs_error_distribution_by_target.png` / `figures/fig07_abs_error_distribution_by_target.pdf` — Distribution des erreurs absolues par cible (PNG SHA-256 `ae65fd28ca99ff821645f5304bbc069d6c6c968a97d0fe6329a18a4f1497dc18`)
- `figures/fig08_true_vs_pred_HLC.png` / `figures/fig08_true_vs_pred_HLC.pdf` — Réel vs prédit — HLC (PNG SHA-256 `7640aa5502084d75a391afabae0001cf48b150f33705de9d109aecf221b23624`)
- `figures/fig08_true_vs_pred_HLC_ext.png` / `figures/fig08_true_vs_pred_HLC_ext.pdf` — Réel vs prédit — HLC_ext (PNG SHA-256 `dada4ab0449b0f48579a349ddb8027dad014df36462312f26073a6f1c39219c7`)
- `figures/fig08_true_vs_pred_HLC_mit.png` / `figures/fig08_true_vs_pred_HLC_mit.pdf` — Réel vs prédit — HLC_mit (PNG SHA-256 `dbb4bcc3f7f520d82a61b10de9a2d7a07ef6e8c2c61e7b53bd82b581e4d57fa8`)
- `figures/fig08_true_vs_pred_tau_b.png` / `figures/fig08_true_vs_pred_tau_b.pdf` — Réel vs prédit — tau_b (PNG SHA-256 `db503725c9d52b959c90a8d9902106ac56051bf2c4ab26abe9f2a02c4a050236`)
- `figures/fig08_true_vs_pred_tau_inf.png` / `figures/fig08_true_vs_pred_tau_inf.pdf` — Réel vs prédit — tau_inf (PNG SHA-256 `5bbdfb23b1df1595aaa7dafe278429d3f84d7b2e24fc779f5a6e3f1e28eda7d5`)
- `figures/fig08_true_vs_pred_tau_n.png` / `figures/fig08_true_vs_pred_tau_n.pdf` — Réel vs prédit — tau_n (PNG SHA-256 `d019e80fda8c2c59d496ce13478184722e161fe38967c819a0887aacddcce489`)
- `figures/fig09_residuals_HLC.png` / `figures/fig09_residuals_HLC.pdf` — Résidus vs prédit — HLC (PNG SHA-256 `77a434089324cedb7991e986ff0e17ca296658e109be2aa03e0195f7eca47d75`)
- `figures/fig09_residuals_HLC_ext.png` / `figures/fig09_residuals_HLC_ext.pdf` — Résidus vs prédit — HLC_ext (PNG SHA-256 `9cc70ed133849ec52483c68c8c5bb387d8b94c3133740f837bfbada91ccf3351`)
- `figures/fig09_residuals_HLC_mit.png` / `figures/fig09_residuals_HLC_mit.pdf` — Résidus vs prédit — HLC_mit (PNG SHA-256 `be6e5c8ae369bfa4d32b4c4cf5b12450486491bf0e7ec72ebd651b99bcf333d4`)
- `figures/fig09_residuals_tau_b.png` / `figures/fig09_residuals_tau_b.pdf` — Résidus vs prédit — tau_b (PNG SHA-256 `0a23d0dbddf1eb3dde4910192480be088cb20eb305bc0bdbecb680e5e56ea448`)
- `figures/fig09_residuals_tau_inf.png` / `figures/fig09_residuals_tau_inf.pdf` — Résidus vs prédit — tau_inf (PNG SHA-256 `daad57c1ad94591c89a0c45f8359075c3fffb0b387cd74b350ef2d33927b4481`)
- `figures/fig09_residuals_tau_n.png` / `figures/fig09_residuals_tau_n.pdf` — Résidus vs prédit — tau_n (PNG SHA-256 `ba766545a20f0732737f707cf05f1070d016fadbe8624d9d703c5170d4f80a0a`)
- `figures/fig10_positivity_by_model_target.png` / `figures/fig10_positivity_by_model_target.pdf` — Positivité des prédictions (PNG SHA-256 `1540b6ac4854b407cdc7993c0f19a24e371e48ef25685adb4edb842e65fdc453`)
- `figures/fig11_hlc_identity_check.png` / `figures/fig11_hlc_identity_check.pdf` — Identité HLC (PNG SHA-256 `6a826c530f6be77de028faa930284e8441338044e0849804b8c389edad079653`)
- `figures/fig12_performance_vs_parameters.png` / `figures/fig12_performance_vs_parameters.pdf` — Performance vs nombre de paramètres (PNG SHA-256 `58ff5669b072766512f371681f15a1dcf51aca6eb57b2a9e1d5749ea48777ba9`)
- `figures/fig13_inference_resources.png` / `figures/fig13_inference_resources.pdf` — Ressources d'inférence (PNG SHA-256 `bd4c4fc64f5cdf9b8088a6fb4691a333f56852751918844b4532d559cbff1b08`)
- `figures/fig14_interbatch_variability_mae_cv.png` / `figures/fig14_interbatch_variability_mae_cv.pdf` — Variabilité inter-batch (PNG SHA-256 `c4f984dc21b3191a6b4a09a1bea411dbeea11f7834de9a9ea7be1c879a1a0350`)
- `figures/fig15_global_dashboard.png` / `figures/fig15_global_dashboard.pdf` — Synthèse globale descriptive (PNG SHA-256 `955f3c9a47679ceac175c938ba5e0e8e8d874184afad2e2dd12e0c3ca904f03d`)

## 9. Vérification indépendante

- Source : relecture des fichiers `predictions/*.csv` et `predictions/*.parquet` sauvegardés.
- Statut : **`PASS`** ; écart max de recalcul des métriques : `0.0` ; écart max CSV↔Parquet : `4.999947122996673e-10`.
- Rapport : `independent_verification.json`.

## 10. Limites et interprétation

- Le split interne est `row_random` ; l'indépendance physique des simulations n'est pas garantie par la clé opérationnelle `(batch_id, row)`.
- HLC est reconstruite comme somme de HLC_mit et HLC_ext ; l'attribution d'erreur entre composantes n'est pas indépendante.
- Les métriques et comparaisons sont descriptives sur le test indépendant ; aucun seuil de performance officiel ni aucune sélection officielle de modèle n'est prononcé.
- Toute métrique indéfinie reste NaN/None et n'est jamais remplacée par zéro.
- Aucun entraînement, fine-tuning, recalibrage, réglage d'hyperparamètres ni sélection post-test n'a été effectué.

Aucun gagnant officiel n'est proclamé et aucune sélection n'est déduite de ces résultats. Les comparaisons par cible sont descriptives et doivent être lues avec les incertitudes inter-batch, les contrôles physiques et les limites ci-dessus.

## 11. Traçabilité et reproductibilité

- Rapport JSON complet : `report.json`.
- Prédictions : `predictions/M*_predictions.csv` et `.parquet`.
- Tables : `tables/*.csv`.
- Figures : `figures/*.png`, `figures/*.pdf`, `figures/figure_manifest.json`.
- Manifestes : `data_manifest.json`, `artifact_manifest.json`, `execution_journal.json`, `reproducibility_report.json`.
- Notebook exécuté avec véritable kernel Jupyter : `notebooks/release/coenergy_final_test_campaign_m0_m5_kaggle.ipynb`.


## 12. Exécution du notebook et reprise documentaire

- Notebook exécuté avec véritable kernel Jupyter (`ipykernel`, kernel `python3`) : **18/18 cellules code OK, 0 erreur**, `8.052 s` (SHA-256 notebook `ceadb2d452d6a1817d7ea4605a63d216728d3d29bc87c44ad4e763f7db5007a3`).
- Rapport d'exécution copié : `notebook_execution_report.json` (SHA-256 `147bc1f9baa213e2c52749d824b4483fcd44c1083316eff2726121949c652214`).
- Incident documenté : le premier passage avait déjà exécuté l'inférence unique réelle complète et réussi la vérification indépendante ; une erreur de sérialisation booléenne JSON a fait échouer l'assertion de la section 15. Les rapports ont été régénérés depuis les prédictions sauvegardées sans aucun nouvel accès aux batches (écart métriques `0.0`), puis le notebook a été rejoué en mode reprise/idempotent. Détails : `incident_report.md` / `incident_report.json`.
- Aucune exécution distante Kaggle ni upload privé n'a été effectué ; le notebook cible et ses métadonnées privées sont préparés localement (`kaggle_private_notebook_metadata.json`).
