# Rapport d'implémentation M2 — CNN1D sur séries brutes

> Date : 2026-12-15.
> Branche : `experiment/m2-cnn1d-kaggle`, base `b9e3992` ; `baseline-reference` = `d0f3fb6`.
> Périmètre : implémentation du pipeline M2 complet, tests synthétiques, validation
> locale réduite en mode smoke. Aucun entraînement complet n'a été lancé.
> Aucun batch de test 35–40 n'a été ouvert ; aucune mission Kaggle n'a été exécutée.

## 1. Résumé exécutif

Le modèle M2 CNN1D est implémenté et intégré à la chaîne existante :

- **Modèle** `ThermalCNN1D` (`src/coenergy/models/cnn1d.py`) : encodeur convolutif
  configurable sur `(B, 2, 240)` → représentation `(B, 128)`, têtes `Hb` (2) et
  `CDT` (3), sorties positives, `HLC = HLC_mit + HLC_ext`. Enregistré dans
  `configs/model_registry.toml` ; `build_model("cnn1d")` est opérationnel.
- **Données et normalisation** : dataset lazy dédié (`SeriesSimulationDataset`)
  acceptant le layout plat local `Batchs/` ou le layout Kaggle
  `train/` + `validation/`, un seul batch en RAM par partition, contrôle des
  dimensions/finitude et refus des batches 35–40 avant tout accès disque.
  Normalizer temporel train-only (`T_int`, `U`, six cibles), JSON avec hash
  SHA-256 vérifié au chargement.
- **Entraînement et tracking** : réutilisation de `Trainer`, `compute_loss`,
  `build_target_statistics`, `ArtifactWriter`, `tracking`, `evaluator`,
  `metrics`, `residuals`, `seeding`, `lineage`, `environment`. Expérience
  MLflow `CoEnergy-M2-CNN1D`, 66 métriques physiques historiques + 8 métriques
  M2 (positivité × 6, résidu HLC max/MAE), pertes train/val, temps par epoch,
  hash normalizer et checkpoint.
- **CLI** : `scripts/train_cnn1d.py` avec `--config`, `--data-dir`,
  `--batch-size`, `--epochs` et les options cohérentes (`--seed`, `--device`,
  `--num-workers`, `--smoke-test`, `--experiment-name`, `--run-name`,
  `--output-dir`, etc.), toutes documentées dans `--help`.
- **Validation** : `uv run pytest -q` → **325 passed**. Smoke test local sur
  `Batchs/` avec `--smoke-test --device cpu --batch-size 8 --epochs 1
  --max-rows-per-batch 16` réussi (run MLflow `a99872cca87944c090d661ce1650e31f`,
  1 epoch, 13,1 s, 66 métriques valides, aucune NaN, HLC cohérent, checkpoint
  et artefact complet). Aucun batch 35–40 lu.

## 2. Périmètre, contraintes et garanties

Contraintes respectées :

- **Test 35–40 verrouillé** : `TEST_BATCHES` est refusé par
  `validate_allowed_batch_ids`, `resolve_batch_path`, `SeriesSimulationDataset`,
  `fit_series_normalization` et `load_batch(..., allow_test=False)` avant toute
  ouverture de fichier. Les tests utilisent un fichier sentinelle
  `batch_35.pt` illisible : aucun test ni smoke run ne l'a ouvert.
- **Pas de fuite train/validation** : le fit du normalizer est limité à un
  sous-ensemble non vide de `TRAIN_BATCHES` (1–28) ; un batch 29–34 lève
  `NormalizationError`, un batch 35–40 lève `PermissionError`. L'expérience
  vérifie en plus la cohérence `metadata.batch_ids == train_ids`, la nature
  `fit_on="train_only"`, la disjointude des splits et l'absence de test.
- **M0/M1 et baseline intacts** : aucune modification de `baseline-reference`,
  des configs M0/M1 (`configs/model.yaml`, `configs/training.yaml`,
  `configs/experiment.yaml`, `configs/data.yaml`, `configs/features.yaml`),
  de `scripts/train_mlp.py`, ni des checkpoints/métriques M0/M1 existants.
- **Pas d'entraînement complet** : seule la passe smoke réduite a été exécutée.
- **Pas de notebook Kaggle**, aucune action réseau Kaggle dans cette mission.
- **Pas de données sources modifiées** ; aucun `.pt` ni secret ajouté à Git.

## 3. Architecture du modèle CNN1D

Fichier : `src/coenergy/models/cnn1d.py`.

### 3.1 Encodeur `CNN1DEncoder`

Par défaut :

| Bloc | Opération | Sortie |
|---|---|---|
| 1 | `Conv1d(2→32, k=7, p=3)` + `BatchNorm1d` + `ReLU` + `MaxPool1d(2)` | `(B, 32, 120)` |
| 2 | `Conv1d(32→64, k=5, p=2)` + `BatchNorm1d` + `ReLU` + `MaxPool1d(2)` | `(B, 64, 60)` |
| 3 | `Conv1d(64→128, k=3, p=1)` + `BatchNorm1d` + `ReLU` + `AdaptiveAvgPool1d(1)` | `(B, 128, 1)` → `(B, 128)` |

L'architecture est configurable (`input_channels`, `sequence_length`,
`conv_channels`, `kernels`, `paddings`, `pool_sizes`, `activation`, `dropout`)
et validée (longueurs cohérentes, canaux/noyaux positifs, noyaux impairs,
dimensions d'entrée contrôlées à chaque `forward`). `architecture_config()`
retourne une structure JSON-sérialisable et reconstructible.

### 3.2 Têtes et contrat physique

- Tête `Hb`: `Linear(128, 2)` + `Softplus` + plancher `SOFTPLUS_FLOOR = 1e-6`.
- Tête `CDT`: `Linear(128, 3)` + `Softplus` + plancher `1e-6`.
- `HLC = Hb.sum(dim=1, keepdim=True)` : reconstruction exacte, sans tête
  redondante.
- Sortie contrat : `{"HLC": (B, 1), "Hb": (B, 2), "CDT": (B, 3)}`, valeurs
  strictement positives et finies ; validée par `validate_model_output`.
- Initialisation optionnelle des biais de têtes via `inverse_softplus` des
  moyennes cibles train (`hb_means`, `cdt_means`), comme M1.
- Nombre de paramètres par défaut : **36 581**. `architecture_config()`
  documente `output_dim = 6`, `hb_dim = 2`, `cdt_dim = 3`, activations
  `softplus` et `hlc_reconstruction = "HLC = HLC_mit + HLC_ext"`.

### 3.3 Registre et factory

`configs/model_registry.toml` complète l'entrée `cnn1d` avec
`module = "coenergy.models.cnn1d"`, `class = "ThermalCNN1D"` et
`default_config`. `resolve_model_class("cnn1d")`, `build_model("cnn1d")` et
`model_metadata("cnn1d")` (`implemented: true`) fonctionnent sans modifier M0/M1.
Les modèles déclarés non implémentés `gru` et `cnn_gru` continuent de lever
`ModelNotImplementedError`.

## 4. Pipeline de données

Fichiers : `src/coenergy/data/series_dataset.py`,
`src/coenergy/data/series_normalization.py`.

### 4.1 Dataset `SeriesSimulationDataset`

- Résolution des layouts : plat (`data_dir/batch_<id>.pt`) ou Kaggle
  (`data_dir/train/` pour 1–28, `data_dir/validation/` pour 29–34). Un layout
  mixte incomplet est refusé.
- Lecture lazy **partition par partition** : conversion d'un batch via
  `load_batch(..., allow_test=False)`, extraction `(N, 2, 240)` par
  `torch.stack([indoor_temperature, indoor_U], dim=1)`, puis transformation par
  le normalizer fourni. Une seule partition normalisée est conservée en cache
  (`_cache_partition`) ; `iter_batches` travaille par batch de lignes sans
  concaténer les 50 000 lignes du batch.
- Contrôles systématiques : présence des champs requis, dimensions `T_int/U`
  `(N, 240)` identiques, `Hb (N, 2)`, `CDT (N, 3)`, `HLC (N,)` ou `(N, 1)`,
  longueur temporelle `T = 240`, batch non vide, absence de NaN/Inf sur
  séries et cibles, séries/cibles normalisées finies.
- Cibles physiques exposées : `HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`,
  `tau_inf` ; cibles normalisées `targets` au format attendu par
  `compute_loss`/`predict_physical`.
- Option `max_rows_per_batch` réservée aux smoke tests (plafonne les lignes
  lues par partition sans changer le schéma).
- Clé d'entrée exposée : `series` ; les identifiants de simulation sont
  reconstruits comme `(batch_id - 1) * 50 000 + index`.

### 4.2 Garde test et validation des splits

`resolve_batch_path` et `validate_allowed_batch_ids` refusent :

- tout batch de `TEST_BATCHES` (35–40) par `PermissionError` **avant** de
  construire un chemin ou d'ouvrir un fichier ;
- tout identifiant inconnu, liste vide ou doublon par `SeriesDatasetError`.

Le fichier sentinelle `batch_35.pt` placé dans les fixtures de test reste
inchangé (`b"sentinel-do-not-read"`), ce qui prouve l'absence d'accès disque.

## 5. Normalisation temporelle train-only

- `fit_series_normalization(data_dir, batch_ids, ...)` calcule en streaming
  (accumulation `float64`) les moyennes/écarts-types :
  - par canal d'entrée : `T_int`, `U` (statistiques scalaires applicables à
    toute la longueur `T = 240`) ;
  - par cible physique : `HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`,
    `tau_inf`.
- Contrôle strict : `batch_ids` non vide, sans doublon, sous-ensemble de
  `TRAIN_BATCHES` ; tout batch validation/test est refusé. Paramètres `ddof`
  et `epsilon` configurés (`ddof=0`, `epsilon=1e-8`).
- Payload JSON auditable :
  - `metadata` : version, méthode, `fit_on="train_only"`, `batch_ids`,
    `n_rows_fit`, `n_series_values`, `max_rows_per_batch`,
    `dataset_fingerprint` (SHA-256 des tailles/chemins des batchs),
    `source_layout`, date UTC ;
  - `inputs` : `{T_int: {mean, std}, U: {mean, std}}` ;
  - `targets` : `{cible: {mean, std}}` compatible avec
    `build_target_statistics` ;
  - `hash` : SHA-256 canonique du payload sans clé `hash`.
- `save_series_normalization` recalcule et vérifie le hash avant écriture
  atomique logique ; `load_series_normalization` vérifie schéma, valeurs
  numériques, positivité des écarts-types et hash (toute altération lève
  `NormalizationError`).
- `load_or_fit_series_normalization` recharge un fichier existant avec contrôle
  du split train, ou ajuste sur train puis sauvegarde. En mode smoke sans
  `--normalization-path`, le normalizer reste en mémoire et n'écrit pas le
  chemin canonique (`checkpoints/M2_CNN1D_seed42/series_normalization.json`
  absent après le smoke).
- Le scaler M1 (`normalization.json` avec section `features`) n'est pas
  réutilisé ni écrasé.

## 6. Entraînement, perte et adaptation de l'existant

- **Perte** : `SmoothL1Loss(beta=1.0)` en espace normalisé, poids
  `HLC=1.0`, `Hb=1.0`, `CDT=2.0` (identiques à M1), reconstruction de `HLC`
  en physique puis restandardisation via `build_target_statistics`.
- **Optimiseur / scheduler** : `AdamW` (`lr=1e-3`, `weight_decay=1e-4`),
  `ReduceLROnPlateau(factor=0.5, patience=3)`, gradient clipping `1.0`,
  `epochs=30`, `patience=8`, `batch_size=128`, `seed=42`, device `auto`.
  Aucune boucle parallèle : `--num-workers` n'accepte que `0` (un seul batch en
  RAM, partition par partition).
- **Adaptations minimales rétrocompatibles** :
  - `src/coenergy/training/loop.py` : `input_key="features"` optionnel dans
    `_batch_to_device`, `train_one_epoch`, `validate_loss`, `predict_physical`.
    Le défaut préserve M1.
  - `src/coenergy/training/trainer.py` : `input_key="features"` et
    `feature_normalization=None` optionnels (défaut
    `normalization.get("features", {})`), transmis à la boucle et à
    `save_checkpoint`. M1 inchangé.
  - `src/coenergy/tracking.py` : `experiment_name: str | None = None`
    optionnel sur `setup_mlflow` et `start_model_run`, prioritaire sur la clé
    `experiment_key` lorsqu'il est fourni. Le défaut historique est inchangé.
- **Checkpoint** : réutilise `save_checkpoint` (atomique), contient modèle,
  optimiseur, scheduler, config, normalisation, cibles de normalisation,
  `model_config = architecture_config()`, seed, commit et `best_val_loss`.
  `best_model.pt` et `last_model.pt` sont produits sous
  `checkpoint_root/<run_id>/`, puis `best_model.pt` est copié dans les
  artefacts de run et son SHA-256 est calculé.

## 7. Métriques et évaluation

- **66 métriques physiques historiques** conservées : 11 métriques
  (`mae`, `rmse`, `r2`, `cv_rmse`, `nmbe`, `bias`, `residual_std`,
  `p90_abs_error`, `p95_abs_error`, `p99_abs_error`, `max_abs_error`) × 6
  cibles (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`). Aucune
  MAPE.
- **Métriques M2 ajoutées** (8) :
  - `pct_positive_<cible>` pour les 6 cibles ;
  - `hlc_residual_max_abs` = `max |HLC - HLC_mit - HLC_ext|` ;
  - `hlc_residual_mae` = moyenne de la valeur absolue de ce résidu.
- `metrics.json` contient 74 clés (66 + 8). Les pertes `train_loss`,
  `val_loss`, `epoch_seconds`, `lr`, `grad_norm` sont journalisées par epoch
  dans `training_history.csv` et MLflow ; les moyennes et durées totales sont
  dans `evaluation_summary.json` et MLflow (`mean_epoch_seconds`,
  `elapsed_seconds`).
- Cohérence HLC vérifiée par `evaluate_predictions` (`hlc_consistency.ok`),
  résidus exportés dans `validation_residuals.csv`, prédictions dans
  `validation_predictions.csv`. L'évaluation finale reste sur le split
  validation 29–34 uniquement.

## 8. Orchestration MLflow et traçabilité

Fichier : `src/coenergy/training/cnn_experiment.py`.

- Expérience MLflow : **`CoEnergy-M2-CNN1D`**, déclarée explicitement dans
  `configs/models/m2_cnn1d.yaml` (`mlflow.experiment_name`).
  *Choix documenté* : contrairement à l'audit initial qui envisageait une
  entrée dans `configs/mlflow.yaml`, cette clé n'a pas été ajoutée à
  `configs/mlflow.yaml`. L'inspection qualité historique (`MF-002`) compare
  en effet l'inventaire des expériences déclarées dans ce fichier au store
  MLflow et ses tests figent les 5 expériences historiques ; modifier ce
  fichier aurait introduit des régressions hors périmètre M2. Le nom explicite
  M2 est donc porté par la configuration M2 et passé via
  `start_model_run(..., experiment_name=...)`.
- Tags automatiques conservés : modèle (`model_id=M2`, `model_name=M2_CNN1D`,
  `model_type=cnn1d`, `model_family=convolutional`, `model_version=1.0`),
  Git (`git_commit`, `git_branch`, `git_dirty`), environnement Python/Torch/
  CUDA/GPU/MLflow. Tags M2 : `phase=phase2`, `stage=training`,
  `split=validation`, `normalization=train_only`, `test_used=false`,
  `dataset_id`, `dataset_version`, `dataset_hash`, `normalizer_hash`,
  `split_name`, `seed`, `smoke_test`, `checkpoint_sha256`,
  `artifact_status=complete`.
- Paramètres journalisés : configuration modèle/architecture
  (`architecture_config` JSON), dimensions, hyperparamètres (seed, batch size,
  epochs, patience, optimizer, lr, weight decay, scheduler, grad clip,
  loss/beta/poids), normalisation (méthode, fit-on, source, hash, empreinte,
  lignes vues), dataset id/version/split/nombre de batches et de lignes,
  paramètres du modèle, hash checkpoint, chemin checkpoint, commit/dirty,
  device, commande, mode smoke.
- Métriques journalisées : `val_<métrique>` pour les 74 métriques, pertes
  train/val par epoch, `best_val_loss`, `best_epoch`, `elapsed_seconds`,
  `n_parameters`, `mean_epoch_seconds`, `final_train_loss`,
  `final_val_loss`, `lr`, `grad_norm`, `epoch_seconds`.
- Artefacts obligatoires M2 (`M2_MANDATORY_ARTIFACTS`) : `config.yaml`,
  `metrics.json`, `normalization.json`, `model_summary.txt`,
  `environment.json`, `lineage.json`, `training_history.csv`,
  `training_curves.png`, `validation_predictions.csv`,
  `validation_residuals.csv`, `best_model.pt`, `evaluation_summary.json`
  (+ `git_diff.patch`). Le run local est écrit sous `reports/<run_id>/` et
  checkpoint sous `checkpoint_root/<run_id>/` ; `best_model.pt` est en plus
  copié dans les artefacts du run. Les artefacts sont poussés dans MLflow
  (`checkpoint/` et `reports/`) et le modèle est journalisé via
  `log_model_pickle` avec exemple `(1, 2, 240)`.

## 9. CLI et configuration M2

### 9.1 `scripts/train_cnn1d.py`

Arguments (tous documentés dans `--help`) :

- requis : `--data-dir` (layout plat ou `train/`+`validation/`) ;
- attendus : `--config` (défaut `configs/models/m2_cnn1d.yaml`),
  `--batch-size`, `--epochs` ;
- complémentaires : `--seed`, `--patience`, `--device {auto,cpu,cuda}`,
  `--num-workers` (doit valoir 0), `--smoke-test`,
  `--max-rows-per-batch`, `--experiment-name`, `--run-name`, `--output-dir`,
  `--normalization-path`, `--refit-normalization`.

Comportement smoke : `epochs=1` si non fourni, plafond de lignes par batch
`64` par défaut (override possible), tag `smoke_test=true`, normalizer non
écrit au chemin canonique par défaut, suffixe `_smoke` sur le run name par
défaut. Le script se contente de charger la config, appliquer les overrides,
préparer le normalizer, appeler `run_cnn_experiment` et afficher le résumé
(run id, chemins, hash normalizer/checkpoint, métriques, positivité, résidu
HLC, NaN, cohérence HLC, artefacts).

### 9.2 Configuration et chargeur

- `configs/models/m2_cnn1d.yaml` : blocs `model`, `data`, `training`, `loss`,
  `normalization`, `checkpointing`, `mlflow` ; splits exacts
  `train=1..28`, `validation=29..34`, `test=35..40` ; `fit_on=train_only`.
- `src/coenergy/config.py` : dataclasses gelées `M2ModelConfig`,
  `M2DataConfig`, `M2NormalizationConfig`, `M2Config` ; chargeur
  `load_m2_config` (validation dimensions `input_channels=2`, `sequence_length=240`,
  cibles 6, `hb_dim=2`, `cdt_dim=3`, sortie `softplus`, reconstruction HLC,
  splits exacts, méthode/fit-on, hyperparamètres). Le bloc entraînement
  réutilise `_parse_training_config` (découpage interne commun à
  `load_training_config`) sans changer le comportement M1.

## 10. Tests et qualité logicielle

### 10.1 Tests ajoutés / adaptés

- `tests/test_cnn1d.py` (13 tests) : dimensions des blocs, rejets d'entrées et
  paramètres invalides, sorties/positivité/physique, 6 cibles, nombre de
  paramètres 36 581, init des biais par moyennes, gradients finis, CPU/CUDA,
  `architecture_config` sérialisable et reconstructible, registre/factory,
  chargement de config et rejets de configurations incompatibles.
- `tests/test_series_dataset.py` (13 tests) : extraction, contrôles
  dimensions/finitude, layouts plat/Kaggle, refus 35–40 avant disque,
  normalisation/transformation train et validation sans refit,
  `max_rows_per_batch`, fit train-only et égalité aux statistiques de
  référence, refus d'un batch validation au fit, sauvegarde/rechargement/hash,
  détection d'altération, recharge avec contrôle de split, schéma invalide.
- `tests/test_cnn_training.py` (4 tests) : loss finie + pas d'optimisation
  modifiant les poids, boucle validation, checkpoint roundtrip CNN,
  métriques M2, expérience MLflow complète (artefacts, hash, checkpoint
  rechargeable, sentinelle test intacte, paramètres/tags/métriques MLflow).
- `tests/m2_helpers.py` : générateur de batches synthétiques conforme au format
  réel ; aucune donnée réelle lue par les tests.
- `tests/test_architecture_contracts.py` : mise à jour d'**évolution** de deux
  assertions historiques devenues fausses par l'implémentation de M2
  (`cnn1d` n'est plus « déclaré mais non implémenté » ; `implemented` vaut
  `True`) et ajout d'un test de contrat `build_model("cnn1d")`. `gru` et
  `cnn_gru` restent testés comme non implémentés. Ce n'est pas une régression
  masquée mais l'évolution attendue du contrat ; aucun autre test historique
  n'a été modifié.

### 10.2 Résultats des commandes

- `uv run pytest -q` : **325 passed** (dernière exécution complète sur l'arbre
  de travail avant rédaction du présent rapport).
- `uv run ruff check .` : 25 erreurs préexistantes dans 4 scripts racine
  historiques hors périmètre M2 (`audit_all.py`, `explore.py`,
  `explore_base.py`, `util_assessement.py`, présents au commit `9c707f5`).
  **0 erreur** sur l'ensemble des fichiers M2 modifiés/créés
  (`uv run ruff check <fichiers M2>` → `All checks passed!`).
- `uv run ruff format --check .` : 4 fichiers historiques racine seraient
  reformatés (les mêmes) ; **0 fichier M2** à reformater
  (`uv run ruff format --check <fichiers M2>` → tous conformes).
- Aucun test historique supprimé ; aucune régression constatée.

## 11. Validation locale — smoke test sur données réelles autorisées

Commande exécutée :

```bash
uv run python scripts/train_cnn1d.py \
  --data-dir Batchs --smoke-test --device cpu \
  --batch-size 8 --epochs 1 --max-rows-per-batch 16 \
  --output-dir /tmp/opencode/m2_smoke_checkpoints \
  --run-name S2_M2_CNN1D_smoke_local
```

Résultats observés :

| Élément | Valeur |
|---|---|
| Run MLflow | `a99872cca87944c090d661ce1650e31f` — `FINISHED` |
| Expérience | `CoEnergy-M2-CNN1D` (id `867836193248535916`) |
| Modèle | `M2` / `M2_CNN1D`, 36 581 paramètres |
| Données lues | layout plat `Batchs/`, batches train 1–28 et validation 29–34 uniquement, 16 lignes/batch |
| Normalizer | ajusté train-only sur 1–28, 448 lignes vues ; hash `2966dce786d3530b020b2684b08f009a02a715804dd6467a8112a6e1edcaae59` |
| Checkpoint | `/tmp/opencode/m2_smoke_checkpoints/.../best_model.pt`, SHA-256 `cf6cc34135b05c22fd0f14379f4d607eb08aafeafe3c668b89a2224c6caeb596` |
| Epoch 1 | `train_loss=1.69849`, `val_loss=1.68769`, `lr=1e-3`, `grad_norm=0.309`, 11,4 s |
| Durée totale | 13,1 s |
| Validation | 96 lignes (6 batchs × 16), 66 métriques physiques, aucune NaN |
| Positivité | 100,00 % pour les 6 cibles |
| Résidu HLC | max `7.629e-06`, MAE `3.497e-06`, `hlc_consistency.ok = True` |
| MAPE | absent |
| MLflow | 86 métriques, tags `model_id=M2`, `test_used=false`, `normalization=train_only`, `smoke_test=True`, `artifact_status=complete`, `git_commit=b9e3992...`, `git_dirty=True` (arbre de travail non encore commité au moment du smoke) |
| Artefacts | 13 fichiers : `best_model.pt`, `config.yaml`, `environment.json`, `evaluation_summary.json`, `git_diff.patch`, `lineage.json`, `metrics.json`, `model_summary.txt`, `normalization.json`, `training_curves.png`, `training_history.csv`, `validation_predictions.csv`, `validation_residuals.csv` |
| Normalizer canonique | non écrit (`checkpoints/M2_CNN1D_seed42/series_normalization.json` absent) |

Métriques physiques de validation (smoke, non interprétables scientifiquement
car 16 lignes/batch et 1 epoch) :

| Cible | MAE | RMSE | R² | NMBE |
|---|---:|---:|---:|---:|
| HLC | 37,5033 | 45,9447 | -0,0059 | 1,967 |
| HLC_mit | 21,4054 | 26,3086 | -0,0250 | 1,766 |
| HLC_ext | 25,8042 | 31,3699 | 0,0019 | 2,154 |
| tau_b | 27,8214 | 34,6376 | 0,0077 | -0,102 |
| tau_n | 7,7220 | 9,7518 | -0,0083 | 0,939 |
| tau_inf | 25,7361 | 31,7373 | 0,0040 | -0,825 |

Observation non bloquante : le store MLflow fichier local existant émet un
avertissement `Malformed experiment '1'` (répertoire `mlruns/1/` sans
`meta.yaml`, antérieur à cette mission). Le nouveau run et l'expérience M2
ont été créés et relus correctement ; aucune donnée M0/M1 n'a été modifiée.

## 12. Compatibilité M0/M1 et évolution des tests historiques

- Les valeurs par défaut des APIs partagées sont inchangées :
  `input_key="features"`, `feature_normalization=None` (retombe sur
  `normalization["features"]`), `experiment_name=None`. La suite M1 historique
  passe sans modification de ses tests.
- Seuls deux tests de `tests/test_architecture_contracts.py` portaient
  explicitement sur l'état « cnn1d non implémenté » ; ils ont été mis à jour
  pour refléter l'implémentation M2 et couvrir le nouveau contrat, évolution
  documentée en §10.1.
- `configs/mlflow.yaml` et `configs/experiment.yaml` restent inchangés ; la
  liste d'artefacts obligatoires M2 est définie dans
  `cnn_experiment.M2_MANDATORY_ARTIFACTS`. La liste `mandatory_artifacts` M1
  n'est pas altérée.
- Aucun run MLflow M0/M1 existant n'a été modifié ; le smoke a créé sa propre
  expérience/run.

## 13. Fichiers livrés et modifications

Nouveaux fichiers :

| Fichier | Rôle |
|---|---|
| `src/coenergy/models/cnn1d.py` | `CNN1DEncoder`, `ThermalCNN1D`, `architecture_config()` |
| `src/coenergy/data/series_dataset.py` | dataset lazy séries brutes, layouts, garde test |
| `src/coenergy/data/series_normalization.py` | normalizer train-only, hash SHA-256, save/load |
| `src/coenergy/training/cnn_experiment.py` | orchestration entraînement + MLflow + artefacts |
| `scripts/train_cnn1d.py` | CLI M2 documentée |
| `configs/models/m2_cnn1d.yaml` | configuration M2 |
| `tests/m2_helpers.py` | fixtures synthétiques |
| `tests/test_cnn1d.py` | tests modèle/registre/config |
| `tests/test_series_dataset.py` | tests données/normalisation |
| `tests/test_cnn_training.py` | tests entraînement/checkpoint/MLflow |
| `reports/m2_pipeline/implementation_report.md` | présent rapport |

Fichiers existants modifiés (adaptations minimales) :

| Fichier | Modification |
|---|---|
| `configs/model_registry.toml` | `module`, `class`, `default_config` pour `cnn1d` |
| `src/coenergy/config.py` | chargeur `M2Config`/`load_m2_config`, docstring mise à jour |
| `src/coenergy/tracking.py` | `experiment_name` optionnel |
| `src/coenergy/training/loop.py` | `input_key` optionnel |
| `src/coenergy/training/trainer.py` | `input_key` et `feature_normalization` optionnels |
| `tests/test_architecture_contracts.py` | évolution des assertions `cnn1d` + test contrat |

Aucune modification de `baseline-reference`, des configs M0/M1, des
checkpoints/métriques M0/M1, des données sources, ni ajout de `.pt` ou de
secrets à Git.

## 14. Réserves, limites et risques

1. **Pas d'entraînement complet** : aucune performance de convergence réelle
   n'est évaluée ici ; le smoke valide uniquement la chaîne technique.
2. **Rapport et smoke sur arbre non commité** : le smoke a été exécuté avant le
   commit final (`git_dirty=True`). Pour un run complet de référence, relancer
   depuis un commit propre et consigner le `git_commit`/`git_dirty` du run.
3. **Avertissement MLflow local** : le dossier historique `mlruns/1/` sans
   `meta.yaml` génère un avertissement de lecture du store fichier ; sans effet
   sur le run M2, mais à nettoyer/migrer séparément si souhaité.
4. **`--num-workers` limité à 0** : cohérent avec le chargement lazy monoprocessus
   actuel ; un parallélisme DataLoader pourra être étudié ultérieurement sans
   changer le format des données.
5. **Taille du normalizer / smoke** : en mode smoke, le fit parcourt les 28
   batchs train en lisant réellement les fichiers (plafonnés ensuite à N lignes
   par batch) ; c'est volontaire pour valider le pipeline réel, mais ce n'est
   pas un entraînement complet.
6. **Licence Kaggle `CC0-1.0`** : réserve déjà signalée lors de la publication
   (`reports/kaggle_preparation/publication_report.md`) ; conservée par défaut
   par la CLI Kaggle, à confirmer côté utilisateur. Sans impact sur M2.
7. **Ruff global** : les 25 erreurs et 4 fichiers non formatés sont strictement
   préexistants dans 4 scripts racine historiques ; ils n'ont pas été touchés
   pour ne pas élargir le périmètre ni modifier des fichiers hors mission.

## 15. Conclusion et prochaines étapes

La chaîne M2 CNN1D est prête pour un entraînement complet contrôlé. Les
prochaines étapes recommandées sont :

1. committer ce lot sur `experiment/m2-cnn1d-kaggle` (sans `.pt`, sans secret,
   sans fichier de run local) et vérifier un status propre ;
2. lancer un run complet depuis ce commit propre sur le GPU/CPU cible avec
   `configs/models/m2_cnn1d.yaml` (normalizer canonique écrit sur train 1–28),
   puis suivre les métriques MLflow `CoEnergy-M2-CNN1D` ;
3. comparer les 66 métriques physiques M2 à M1/M0 sur validation 29–34, sans
   jamais évaluer sur 35–40 dans cette phase ;
4. réserver l'évaluation finale `coenergy-final-test` à une étape dédiée et
   documentée, sans l'attacher au développement.

## Tableau final de conformité

| Exigence / vérification | Statut | Preuve |
|---|---|---|
| Modèle `(B, 2, 240)` → `{"HLC": (B,1), "Hb": (B,2), "CDT": (B,3)}` | OK | `cnn1d.py`, tests `test_cnn1d.py`, `validate_model_output` |
| Positivité + `HLC = HLC_mit + HLC_ext` | OK | Softplus plancher `1e-6`, somme exacte, tests + smoke (100 %, résidu ~7,6e-6) |
| Backbone `(B, 128)` configurable | OK | `CNN1DEncoder.architecture_config()`, test reconstructible |
| Dataset train/validation + layout plat ou Kaggle | OK | `series_dataset.py`, tests layouts plat/Kaggle |
| Lecture lazy un batch en RAM | OK | cache partition unique, `iter_batches` partition par partition |
| Vérifications dimensions/finitude | OK | `extract_batch_arrays`, tests rejets NaN/dimensions |
| Normalisation fit train-only 1–28 | OK | `fit_series_normalization`, refus batch 29–34, tests |
| Normalizer sauvegarde + hash + rechargement | OK | JSON SHA-256, test altération, smoke recharge |
| 66 métriques physiques comparables (11 × 6) | OK | `metrics.json` évaluation 66 clés, smoke et tests |
| Positivité + résidu HLC + MAE cohérence | OK | 8 métriques M2 (6 + 2), smoke et tests |
| Train/val loss + temps par epoch | OK | `training_history.csv`, MLflow (`epoch_seconds`, `mean_epoch_seconds`) |
| Pas de MAPE | OK | vérifié dans `metrics.json` du test et du smoke |
| Expérience MLflow `CoEnergy-M2-CNN1D` | OK | run smoke `a99872cc...`, expérience id `867836193248535916` |
| Logs Git commit/dirty, dataset id/version, split, seed, config, architecture, hyperparamètres, hash normalizer/checkpoint, métriques, artefacts, durée | OK | paramètres/tags/artefacts relus sur le run smoke, tests MLflow |
| CLI `--config`, `--data-dir`, `--batch-size`, `--epochs` + options | OK | `scripts/train_cnn1d.py --help` |
| Tests synthétiques unitaires | OK | 30 tests M2 dédiés + 1 contrat, aucune donnée réelle lue |
| `uv run pytest -q` | OK | 325 passed |
| `uv run ruff check .` | OK* | 0 erreur fichiers M2 ; 25 préexistantes scripts racine historiques |
| `uv run ruff format --check .` | OK* | 0 fichier M2 à reformater ; 4 scripts racine historiques préexistants |
| Validation smoke locale sans entraînement complet | OK | run `a99872cc...`, 1 epoch, 13,1 s, 96 lignes val, 13 artefacts |
| Aucun batch test 35–40 chargé | OK | `PermissionError` avant disque + sentinelle `batch_35.pt` intacte |
| `baseline-reference` / M0 / M1 intacts | OK | `baseline-reference=d0f3fb6`, diff limité aux fichiers listés §13 |
| Aucun `.pt` / secret ajouté à Git | OK | `git status` vérifié avant commit, `.pt` ignorés |
| Test final 35–40 | **UNTOUCHED** | Aucun accès, aucun entraînement, aucune évaluation ; garde test active |
