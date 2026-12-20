# Inventaire des actifs de données — préparation finalisation

- **Date** : 2026-12-19
- **Périmètre** : split interne `internal_v001` (batches 1–28), sorties Kaggle brutes déjà présentes, table analytique Mission 2.
- **Batches 35–40** : aucun listing, lecture, `stat`, hash ou accès indirect ; le répertoire `Batchs/` n'a pas été inspecté.
- **Batches 29–34** : non utilisés pour la sélection (`historical_29_34_used_for_selection=false`) ; aucun accès effectué durant cette préparation.

## 1. Contrat de données déclaré

`configs/data.yaml` déclare :

- `dataset_version: v001`, `split_version: split_42_v001` ;
- `n_per_batch: 50000`, `sequence_length: 240`, `input_channels: [T_int, U]` (dimension 2) ;
- 6 cibles : `HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf` ;
- 4 champs de sollicitation active : `max_power_wat`, `prbs_min_duration_hours`, `prbs_max_duration_hours`, `prbs_probability_on` ;
- `test_batch_ids: [35, 36, 37, 38, 39, 40]` et `test_used_in_sprint_1: false`.

`configs/features.yaml` : `features_30_v002`, 30 features (16 statistiques, 8 temporelles, 4 chauffage, 2 physiques).

## 2. Manifeste de split interne `configs/splits/internal_v001.json`

- **SHA-256 fichier** : `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6`
- **Hash canonique** : `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` (conforme au verrou)
- `schema_version: coenergy_internal_split_v1`, `split_version: internal_v001`
- `strategy: row_random`, `rule: {kind: row_random_splitmix64_v1, val_fraction: 0.1, tie_breaker: row_index}`, `seed: 42`
- `source_batches`: 1–28, `train_batch_ids`: 1–28, `val_batch_ids: null`
- `batch_lengths`: 28 × 50 000 lignes
- `n_train_rows`: 1 260 000 ; `n_val_rows`: 140 000
- `row_key_definition`: `(batch_id, row)` ; `train_keys_sha256`: `10d6a2fc…` ; `val_keys_sha256`: `d3799025…`
- `dataset_fingerprint`: `577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917`
- `normalization_hash`: `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28`
- `test_batches_accessed: false`
- Limites déclarées : clé `(batch_id, row)` opérationnelle de traçabilité, pas un identifiant scientifique officiel ; aucune métadonnée bâtiment/scénario/famille disponible.

> Les fichiers bruts `Batchs/` n'ont pas été listés. Les comptages ci-dessus proviennent exclusivement du manifeste de split déjà présent.

## 3. Sorties Kaggle brutes inventoriées (`reports/kaggle/raw/`)

| Paquet | Fichiers | Taille | Rôle |
|---|---:|---:|---|
| `p00_coenergy-p00-kaggle-preflight` | 13 | 1,1 Mo | préflight |
| `p00_coenergy-p00-kaggle-preflight_final` | 17 | 1,2 Mo | préflight final |
| `p02_coenergy-p02-kaggle-pipeline_final` | 10 | 0,1 Mo | pipeline |
| `p02_coenergy-p02-kaggle-pipeline_v3` | 9 | 0,1 Mo | pipeline |
| `p15_m3_v4_complete` | 50 | 80,4 Mo | run M3 GRU (`6a1a9827…`) |
| `p16_m4_cnngru_v1` | 49 | 80,9 Mo | run M4 CNN-GRU (`381c3194…`) |
| `p17_m5_lstm_v1` | 49 | 80,7 Mo | run M5 LSTM (`d3cb2752…`) |
| `p18_mission2_v1` … `p22_mission2_v5` | 7 chacun | < 0,1 Mo chacun | versions antérieures Mission 2 |
| `p23_mission2_v6` | 12 | 51,3 Mo | **version retenue** Mission 2 |
| `p24_m0_v1` | 20 | 39,3 Mo | M0 v1 |
| `p25_m0_v2` | 32 | 77,5 Mo | run M0 MeanBaseline (`5e5bfd62…`) |
| `p26_m1_v1` | 22 | 39,7 Mo | M1 v1 |
| `p27_m2_cnn1d_v1` | 49 | 82,2 Mo | run modèle M2 CNN1D (`229e22fc…`) |
| `p28_m1_v2` | 50 | 79,3 Mo | run M1 MLP (`39d01d12…`) |
| `p29_explainability_v1` | 861 | 6,0 Mo | explicabilité v1 |
| `p29_explainability_v2` | 1420 | 7,9 Mo | **explicabilité v2** (référence) |
| `p30_m3_seed43_v1` | 49 | 80,4 Mo | run M3 GRU seed 43 (`43ec0e63…`) |

Tous ces fichiers sont préexistants et n'ont pas été modifiés.

## 4. Actifs Mission 2 (`p23_mission2_v6`)

Fichiers principaux sous `reports/kaggle/raw/p23_mission2_v6/output/mission2/` :

| Fichier | Taille | SHA-256 |
|---|---:|---|
| `mission2_analytic_table.parquet` | 49 838 379 | `82ee3bffd49c9e5256f7b9d3d4d1d4ff49c276f2ede657e36f384dac9b9a7926` |
| `mission2_analytic_table_sample.csv` | 1 372 756 | `83a07d1e2c2f1df3d5720e9f36ea3c7cf77690375e396513d8faa8ab979eda2f` |
| `mission2_report.json` | 33 176 | `7157bc9caca33f06efaac415e0f92336956de08b2286d499ddf995a51b6e77ee` |
| `mission2_report.md` | 4 327 | `36205a331a4374b37cabb8573f869cc5ed5c47cec2f256a3523fd7407ae92c67` |

Copies documentaires dans `reports/mission2/` (non modifiées) :

- `mission2_report.json` : même SHA-256 `7157bc9c…` ;
- `mission2_report.md` : même SHA-256 `36205a33…` ;
- `mission2_analytic_table_schema.json` : `1206f2b843f8de83b16d5556510917258f9e24aba0b90baf3056a3fb53fc6f75` ;
- `README.md` : `6bbc6384b56f80b8879974950d9be5e95e9e2761cf225778512d265bdc5e00a7`.

### 4.1 Caractéristiques de la table analytique

- **Forme** : `140000` lignes × `44` colonnes (42 `float64`, 2 `int64`).
- **Valeurs manquantes** : `0`.
- **Batches** : 28 batches (1–28), `5000` lignes par batch, aucun batch 29–40.
- **Clé composite** : `['batch_id', 'row']` ; aucun doublon.
- **Origine de `row`** : `predictions_row_origin = validation_sequence` ; `row` est mappé vers la ligne locale du batch via le manifeste `internal_v001` (valeurs 0–49 999 par batch), et non l'index séquentiel global `0..139999` du CSV `validation_predictions.csv` (voir `mission2_readiness.md`).
- **Colonnes** :
  - clés : `batch_id`, `row` ;
  - vérité/prédiction par cible (12) : `true_<cible>`, `pred_<cible>` pour les 6 cibles ;
  - résidus et erreurs absolues (12) : `residual_<cible>`, `abs_error_<cible>` ;
  - 18 features : `T_int_*` (7), `U_*` (7), `max_power_wat`, `prbs_min_duration_hours`, `prbs_max_duration_hours`, `prbs_probability_on`.
- **Conventions vérifiées** :
  - `residual_<cible> = pred_<cible> - true_<cible>` (écart max nul sur les 140 000 lignes) ;
  - `abs_error_<cible> = |residual_<cible>|` ;
  - cohérence physique `HLC = HLC_mit + HLC_ext` : écart max observé `1.526e-05` sur les prédictions, `2.289e-05` sur les vérités ;
  - aucune feature constante ; toutes les 18 features sont finies et non nulles.
- **Échantillon CSV** : 2 000 premières lignes, mêmes colonnes, clés identiques, écart numérique max vs table `9.09e-13`.
- **Rapport `mission2_report.json`** : `execution_status=EXECUTED_REAL_INTERNAL_SPLIT`, `causal_claim=false`, `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`, `duplicates_on_join_key=0`, `missing_values=0`.

## 5. Lien avec les autres inventaires

- Artefacts d'entraînement, checkpoints et prédictions : `model_artifacts_inventory.md`.
- Explicabilité Captum/SHAP : `explainability_inventory.md`.
- Préparation Mission 2 et anomalies documentaires : `mission2_readiness.md`.
- État des dépendances/ressources : `environment_readiness.md`.
