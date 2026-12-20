# Dictionnaire des données et des artefacts — CoEnergy

Ce dictionnaire documente les schémas canoniques du dépôt et les principaux artefacts produits. Les chemins canoniques sont centralisés dans `src/coenergy/data/paths.py` et les constantes de contrat dans `src/coenergy/data/schema.py`.

## 1. Données brutes (batchs)

- **Format** : 40 batchs `Batchs/batch_*.pt` (ignorés par Git, non inclus dans le dépôt).
- **Taille par batch** : `N_PER_BATCH = 50 000` simulations ; `N_BATCHES = 40`.
- **Fenêtre temporelle** : `T = 240`, `DT_SECONDS = 120` (8 h), `N_INPUT_CHANNELS = 2`.
- **Canaux d'entrée** (`INPUT_LABELS`) : `T_int` (°C), `U` (W).
- **Cibles** (`TARGET_LABELS`, ordre canonique) :

| Indice | Label | Unité | Origine / contrat |
|---:|---|---|---|
| 0 | `HLC` | W/K | reconstructible : `HLC = HLC_mit + HLC_ext` |
| 1 | `HLC_mit` | W/K | `Hb[:, 0]` |
| 2 | `HLC_ext` | W/K | `Hb[:, 1]` |
| 3 | `tau_b` | h | `CDT[:, 0]` |
| 4 | `tau_n` | h | `CDT[:, 1]` |
| 5 | `tau_inf` | h | `CDT[:, 2]` |

- **Contraintes** : toutes les cibles sont strictement positives ; identité `HLC = HLC_mit + HLC_ext` avec tolérance `1e-3` ; l'ordre `HLC_mit`, `HLC_ext` est un contrat figé.
- **Champs de sollicitation** (`SOLICITATION_FIELD_NAMES`, ordre observé) : `max_power_wat`, `start_amplitude_wat`, `end_amplitude_wat`, `start_period_hours`, `end_period_hours`, `transition_speed`, `phase_shift`, `average_fluctuation_wat`, `prbs_min_duration_hours`, `prbs_max_duration_hours`, `prbs_probability_on`, `prbs_seed`. Seuls `max_power_wat`, `prbs_min_duration_hours`, `prbs_max_duration_hours`, `prbs_probability_on` sont actifs dans le dataset ; les autres servent à la traçabilité.
- **Accès test** : les batches `35–40` sont verrouillés ; aucun accès n'est autorisé sans validation formelle des conditions G01–G15 et mécanisme officiel de déverrouillage.

## 2. Splits

### 2.1 Split interne `configs/splits/internal_v001.json`

Champs principaux : `schema_version` (`coenergy_internal_split_v1`), `split_version` (`internal_v001`), `strategy` (`row_random`), `seed` (`42`), `source_batches` (`1..28`), `row_key_definition` (`(batch_id, row)`), `batch_lengths` (50 000 par batch), `n_train_rows` (`1 260 000`), `n_val_rows` (`140 000`), `rule` (`row_random_splitmix64_v1`, `val_fraction=0.1`), `train_keys_sha256`, `val_keys_sha256`, `dataset_fingerprint`, `normalization_hash`, `test_batches_accessed=false`, `limitations`, `hash` (`c3f6d56e…`).

### 2.2 Splits historiques

- `configs/data.yaml` définit : train `1–28`, validation historique `29–34`, test verrouillé `35–40` (`test_used_in_sprint_1: false`).
- Les runs internes M0–M5 utilisent `internal_v001` (1–28) ; les batches 29–34 ne servent qu'à une comparaison historique descriptive.

## 3. Normalisation

- **Features tabulaires** : `data/processed/normalization.json` (standard, `fit_on=train_only`, `ddof=0`, `epsilon=1e-8`) ; le fichier historique `standard_v001.json` est conservé inchangé.
- **Séries brutes** : `normalization.json` dans le répertoire du run (ex. M4 SHA `729465ef…`, hash canonique `db16ab5c…`), ajusté sur les 1 260 000 lignes train internes uniquement.
- Champs : `method`, `fit_on`, `ddof`, `epsilon`, statistiques par canal/cible, `n_rows_fit`, empreinte du dataset, SHA-256.

## 4. Features `features_30_v002`

Contrat exécutable : `src/coenergy/features/schema.py` ; contrat déclaratif : `configs/features.yaml` ; version `features_30_v002`, `feature_count=30`. Conventions : `ddof=0`, quantiles par interpolation linéaire, pentes par heure, variance nulle → features concernées à 0, corrélation indéfinie → 0.

### 4.1 Statistiques (16 features, canaux `T_int` et `U`)

Pour chaque canal `x` (`T_int__*` et `U__*`) : `mean` (`mean(x)`), `std` (`std(x)`, ddof=0), `min`, `max`, `median` (q0.5), `q25`, `q75`, `iqr` (`q75 - q25`). Unités : °C pour `T_int`, W pour `U` ; `iqr` dans l'unité du canal.

### 4.2 Temporelles (8 features, canaux `T_int` et `U`)

Pour chaque canal : `final` (`x_{T-1}`), `slope_per_hour` (pente OLS × 3600/dt), `diff_std_per_hour` (`std(x_{t+1}-x_t) × 3600/dt`, ddof=0), `peak_position_hour` (`argmax_t(x_t) × dt / 3600`, en h).

### 4.3 Chauffage (4 features sur `U`)

`U__activation_rate` (fraction `U_t > 0`), `U__n_starts` (nombre de fronts montants, `U_{-1}=0`), `U__mean_on_duration` (durée moyenne des séquences ON, en pas de 2 min), `U__max_off_duration_hour` (plus longue interruption, en h).

### 4.4 Physiques (2 features transverses, canal logique `phys`)

`phys__corr_TU` = Pearson(`T_int`, `U`) (corrélation, jamais causalité ; 0 si écart-type nul) ; `phys__temp_amp_per_kwh` = `(max T - min T) / max(energy_kwh, eps)` (°C/kWh), avec `energy_kwh = mean(U) × T × dt / 3.6e6` et valeur 0 si `energy_kwh < eps`.

## 5. Dataset traité

- **Layout** : `data/processed/features/features_30_v002/{raw,normalized}/part-batch_XX.parquet` (non versionné, reproductible), 1 700 000 lignes sur les batches 1–34 historiques, 50 000 lignes par partition.
- **Couches** : `raw/` en unités physiques, `normalized/` standardisée train-only ; métadonnées `quality/feature_schema.json`.
- **Chargement** : `ThermalSimulationDataset` itère par partitions (une seule en mémoire), source `parquet` ou `pt`.

## 6. Artefacts d'un run d'entraînement

Chaque run vérifié contient au minimum : `config.yaml`, `environment.json`, `lineage.json`, `git_diff.patch` (si arbre sale), `metrics.json` (66 métriques), `training_history.csv`, `validation_predictions.csv`, `validation_residuals.csv`, `best_model.pt`, `training_curves.png`. Les runs M4 ajoutent notamment `normalization.json`, `evaluation_summary.json`, `artifact_manifest.json`, `split_manifest.json`, `publication_report.json`.

- `validation_predictions.csv` : colonnes d'identification (`batch_id`, `row`) et paires `true_<cible>` / `pred_<cible>` pour les six cibles, en unités physiques.
- `evaluation_summary.json` : métriques par cible (`mae_*`, `rmse_*`, `r2_*`, `nmbe_*`, `bias_*`, `residual_std_*`, quantiles), contrôles physiques et provenance.
- `normalization.json` : statistiques train-only et hash canonique.

## 7. Manifeste de gel release M4

`configs/releases/coenergy_m4_release_v001.json` (SHA `337d2762…`) :

| Clé | Contenu |
|---|---|
| `release_id` | `coenergy_m4_release_v001` |
| `release_status` | `BLOCKED` |
| `candidate_status` | `CANDIDATE_FROZEN` |
| `run_id` | `381c3194a2ab4888a0fabe1de1938e45` |
| `architecture` | CNN1D-GRU, 19 557 paramètres, `HLC = HLC_mit + HLC_ext` |
| `input_contract` | séries brutes `NCT`, `(2, 240)`, canaux `T_int`, `U`, normalisation `series_standard_v001` |
| `outputs.order` | `HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf` |
| `artifact_hashes` | SHA-256 des 8 artefacts gelés (checkpoint `0b228228…`, prédictions `72c73add…`, etc.) |
| `source_run` | répertoire source, commit, epoch 95, `best_val_loss=0.750516…`, `test_used=false`, `historical_29_34_used_for_selection=false` |
| `evaluation_plan` | plan final préspécifié (6 batchs test, métriques, contrôles, Mission 2 A–J, interdits) |
| `test_status` | `NOT_EXECUTED_BLOCKED`, `test_batches_accessed=false`, motifs bloquants |
| `definition_conflicts` | `CANDIDATE_INPUT_MISMATCH`, `CANDIDATE_OUTPUT_ORDER_MISMATCH` (`blocking=true`) |
| `frozen_protocol` | hashes verrou/split/dataset, `test_access_authorized=false`, `selected_candidate=null` |

## 8. Statuts de release et d'intégration

- **Statuts release autorisés** : `PRE_RELEASE_AUDIT`, `CANDIDATE_FROZEN`, `RELEASE_READY`, `CONDITIONAL_AUTHORIZATION_VALIDATED`, `FINAL_TEST_ACCESS_GRANTED`, `FINAL_TEST_RUNNING`, `FINAL_TEST_COMPLETE`, `FINAL_TEST_FAILED`, `FINAL_TEST_INCOMPLETE`, `BLOCKED`.
- **Statuts intégration rapport** : `REPORT_INTEGRATION_PENDING`, `REPORT_INTEGRATION_RUNNING`, `REPORT_INTEGRATION_COMPLETE`, `REPORT_INTEGRATION_FAILED`, `REPORT_INTEGRATION_BLOCKED`.
- **Statuts d'évaluation des gates** : `PASS`, `PASS_WITH_WARNINGS`, `FAIL`, `BLOCKED`, `NOT_EXECUTED`, `NOT_APPLICABLE`.
- **État courant** : release `BLOCKED`, intégration `REPORT_INTEGRATION_BLOCKED`, autorisation `NOT_GRANTED`, test `NOT_EXECUTED_BLOCKED`.
