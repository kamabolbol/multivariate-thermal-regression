# Audit d'implémentation M2 — CNN1D sur séries brutes

> Date : 2026-12-15. Branche : `experiment/m2-cnn1d-kaggle`, base `b9e3992`.
> Périmètre : lecture seule du dépôt et d'un seul batch autorisé (`batch_1.pt`)
> pour établir le format réel. Aucun batch 35–40 ouvert, aucun entraînement.

## 1. Cartographie du pipeline existant

### 1.1 `scripts/train_mlp.py` (M1)

Point d'entrée mince (130 lignes) :

1. lit les arguments (`--epochs`, `--patience`, `--batch-size`, `--seed`,
   `--device`, `--run-name`) ;
2. charge `ProjectConfig` via `coenergy.config.load_project_config`
   (`configs/{data,features,model,training,experiment,mlflow}.yaml` +
   `model_registry.toml`) ;
3. applique les overrides CLI par `dataclasses.replace` ;
4. charge `normalization.json` (features 30 + cibles) et vérifie que
   `metadata.batch_ids == train_batch_ids` ;
5. appelle `run_training_experiment` (`coenergy.training.experiment`) ;
6. affiche run id, checkpoint, métriques physiques.

Toute la logique d'entraînement, de tracking et d'artefacts vit dans
`coenergy.training.experiment` ; la boucle dans `coenergy.training.trainer`
(`Trainer`) ; les calculs dans `coenergy.training.loop`.

### 1.2 Création et registre des modèles

- `configs/model_registry.toml` : clés `mean_baseline` (M0), `mlp` (M1),
  `cnn1d` (M2), `gru` (M3), `cnn_gru` (M4). Champs : `id`, `name`, `family`,
  `version`, `architecture`, `description`, `module`, `class`,
  `default_config`.
- `coenergy.models.registry.load_registry` valide unicité ID/noms et
  cohérence `module`/`class` (tous deux présents ou absents).
- `coenergy.models.factory.build_model` importe
  `coenergy.models.<module>` (préfixe `coenergy.models.` obligatoire),
  instancie la classe avec les `kwargs`, puis vérifie le contrat via
  `ThermalModelProtocol` (`forward` + `architecture_config`).
- Un modèle sans `module`/`class` lève `ModelNotImplementedError`.
- **Constat** : `cnn1d` est déclaré **sans** `module`/`class`. Il est donc
  actuellement non implémenté et `build_model("cnn1d")` lève explicitement.

### 1.3 Contrat physique (`src/coenergy/models/base.py`)

`validate_model_output` impose que `forward` retourne un dict avec :

| Clé | Forme | Contrainte |
|---|---|---|
| `HLC` | `(B, 1)` | fini, ≥ 0 |
| `Hb` | `(B, 2)` | fini, ≥ 0, colonnes `[HLC_mit, HLC_ext]` |
| `CDT` | `(B, 3)` | fini, ≥ 0, colonnes `[tau_b, tau_n, tau_inf]` |

et `HLC == Hb[:, 0] + Hb[:, 1]` à `CONSTRAINT_TOLERANCE = 1e-3` près.
Le modèle M1 (`coenergy.models.mlp.ThermalModel`) satisfait ce contrat par
Softplus + plancher `SOFTPLUS_FLOOR = 1e-6` et `HLC = hb.sum(dim=1)` exact.

### 1.4 Format réel des `.pt` (vérifié sur `Batchs/batch_1.pt`)

Sérialisation pickle de `thermal_dynamics_sim.utils.data_to_save.ToSaveSimul`
(classe de compatibilité fournie par `coenergy.data.loader`). Champs observés :

| Attribut | Forme | dtype | Contenu |
|---|---|---|---|
| `HLC` | `(50000,)` | float32 | cible HLC |
| `Hb` | `(50000, 2)` | float32 | `[HLC_mit, HLC_ext]` |
| `CDT` | `(50000, 3)` | float32 | `[tau_b, tau_n, tau_inf]` |
| `indoor_temperature` | `(50000, 240)` | float32 | série `T_int` |
| `indoor_U` | `(50000, 240)` | float32 | série `U` |
| `solicitation` | `(50000, 12)` | float32 | paramètres de sollicitation |
| `Hb_labels` | list | — | `['HLC_mit', 'HLC_ext']` |
| `solicitation_field_names` | list | — | 12 noms |

Toutes les valeurs de `batch_1.pt` sont finies. `HLC == Hb.sum(dim=1)` vérifié.
Les séries brutes d'entrée CNN sont donc `torch.stack([indoor_temperature,
indoor_U], dim=1)` → `(N, 2, 240)`, sans extraction des 30 features.

### 1.5 Chargement des cibles et des données

- `coenergy.data.loader.load_batch(batch_id, batch_dir, *, allow_test=False)` :
  enregistre le module de compatibilité pickle puis `torch.load(
  weights_only=False)`. Refuse tout batch de `TEST_BATCHES` (35–40) avant
  accès disque si `allow_test=False` (défaut).
- `load_batch` attend un répertoire contenant `batch_<id>.pt`.
- `coenergy.data.torch_dataset.ThermalSimulationDataset` supporte
  `source="pt"` mais :
  - exige un `normalization.json` avec section `features` (30 features) ;
  - calcule les 30 features (`extract_features`) à chaque partition ;
  - suppose `N_PER_BATCH = 50 000` lignes ;
  - expose les séries brutes normalisées par des statistiques de **features**,
    pas par des statistiques de séries.
  Il n'est donc pas adapté tel quel au CNN1D sans surcoût CPU et sans
  normalisation dédiée.

### 1.6 Normalisation existante

- `coenergy.data.normalization` : `StandardScaler` par `partial_fit` sur
  partitions Parquet, `normalization.json` avec sections `inputs`, `targets`,
  `features` ; `load_normalization` valide les trois sections (dont 30 features).
- **Manquant** : normalizer temporel dédié aux séries brutes `(2, 240)`
  (fit train-only, transformation train/validation, sauvegarde JSON, hash,
  rechargement, contrôle d'intégrité). Non réutilisable tel quel car
  `load_normalization` impose la section `features` du contrat v002.

### 1.7 Métriques et évaluation

- `coenergy.evaluation.metrics` : unique source de vérité, **11 métriques ×
  6 cibles = 66 valeurs** sur valeurs physiques dénormalisées :
  `mae`, `rmse`, `r2`, `cv_rmse`, `nmbe`, `bias`, `residual_std`,
  `p90_abs_error`, `p95_abs_error`, `p99_abs_error`, `max_abs_error`.
- `coenergy.evaluation.evaluator.evaluate_predictions` : vérifie cibles/tailles,
  valeurs finies, positivité des prédictions, calcule les 66 métriques, les
  statistiques de résidus et `check_hlc_consistency` (erreur max, taux de
  violation, `ok`).
- **Réutilisable intégralement pour M2**. S'ajoutent des métriques propres
  à M2 : taux de positivité par cible, résidu physique
  `HLC - HLC_ext - HLC_mit` (max et MAE), temps par epoch (déjà dans
  l'historique), pertes train/validation (déjà dans la boucle).

### 1.8 Boucle d'entraînement, checkpoint, tracking

- `coenergy.training.loop` :
  - `LossWeights(hlc=1.0, hb=1.0, cdt=2.0)` ;
  - `build_target_statistics(normalization, device)` lit
    `normalization["targets"][name]["mean"|"std"]` ;
  - `compute_loss` : `SmoothL1Loss` dans l'espace normalisé, `HLC` reconstruit
    en physique puis restandardisé ; retourne perte totale + composantes ;
  - `train_one_epoch`, `validate_loss`, `predict_physical` itèrent
    `dataset.iter_batches(...)` et lisent **`batch["features"]`** (nom de clé
    codé en dur) ;
  - `predict_physical` utilise `OUTPUT_SLICES` et `batch["targets_physical"]`.
- `coenergy.training.trainer.Trainer` : epochs, validation, scheduler,
  early stopping (`EarlyStopping(patience)`), `best_model.pt` et
  `last_model.pt`, évaluation finale, retour `TrainingResult`.
  `Trainer.fit` appelle `save_checkpoint` avec
  `feature_normalization=self.normalization["features"]` (clé absente d'un
  normalizer de séries).
- `coenergy.training.checkpoint` : `save_checkpoint` / `load_checkpoint`
  atomiques ; le payload contient modèle, optimiseur, scheduler, config,
  normalisation, `model_config = model.architecture_config()`, seed, commit,
  `best_val_loss`.
- `coenergy.tracking` : `start_model_run(model_key, experiment_key, run_name,
  extra_tags)` pose les tags du registre + tags d'environnement (Git), refuse
  les tags protégés/réservés. `configs/mlflow.yaml` déclare les expériences
  `sprint1_baselines`, `sprint1_mlp`, `sprint2_features`,
  `sprint2_deeplearning`, `sprint3_final` ; **aucune entrée M2 CNN1D**.
  `log_model_pickle` a par défaut un exemple `(1, 2, 240)`, adapté au CNN1D.
- `coenergy.training.artifacts.ArtifactWriter` : écriture et vérification des
  artefacts obligatoires ; la liste `configs/experiment.yaml` est propre à M1
  (`feature_schema.json`, `data_manifest.json`, etc.).
- `coenergy.utils.environment.collect_environment`, `coenergy.lineage` :
  réutilisables pour la traçabilité.

### 1.9 Configuration

- `coenergy.config` est l'unique lecteur de YAML ; validation inter-fichiers
  (`validate_consistency`) orientée M1 (`model.input_dim == feature_count`).
- `configs/models/` **n'existe pas**. Créer `configs/models/m2_cnn1d.yaml`
  nécessite un chargeur dédié dans `coenergy.config` (pas de lecture directe
  dans les scripts), sans toucher aux configs M0/M1.

### 1.10 Protections des splits

- `coenergy.data.schema` : `TRAIN_BATCHES = 1..28`, `VAL_BATCHES = 29..34`,
  `TEST_BATCHES = 35..40`.
- `load_batch` refuse 35–40 sauf `allow_test=True`.
- `ThermalSimulationDataset._validate_batch_ids` refuse tout batch de test
  (`PermissionError`) et tout batch hors 1–34.
- `experiment._validate_splits` vérifie disjointude, absence de test et
  cohérence normalisation/train.
- **À répliquer** dans le dataset séries et le chargeur de configuration M2.

## 2. Composants réutilisables

| Composant | Module | Usage M2 |
|---|---|---|
| Contrat physique | `coenergy.models.base` | validation sorties |
| Factory / registre | `coenergy.models.factory`, `registry` | résolution `cnn1d` |
| Softplus inverse / plancher | `coenergy.models.mlp` | init têtes + positivité |
| Loader `.pt` + garde test | `coenergy.data.loader` | lecture batches 1–34 |
| Schéma constantes/splits | `coenergy.data.schema` | cibles, splits, `OUTPUT_SLICES` |
| Loss / statistiques cibles | `coenergy.training.loop` | `compute_loss`, `build_target_statistics` |
| Boucle d'entraînement | `coenergy.training.loop`, `trainer` | via adaptation `input_key` |
| Checkpoint | `coenergy.training.checkpoint` | best/last, rechargement |
| Seeding | `coenergy.training.seeding` | reproductibilité |
| Artefacts | `coenergy.training.artifacts` | run complet |
| Tracking | `coenergy.tracking` | run MLflow, tags Git, log modèle |
| Évaluation / métriques | `coenergy.evaluation.*` | 66 métriques + cohérence HLC |
| Traçabilité | `coenergy.lineage`, `utils.environment` | commit, diff, environnement |
| Config YAML | `coenergy.config.load_yaml` | lecture sûre M2 |

## 3. Composants manquants

1. `src/coenergy/models/cnn1d.py` : `CNN1DEncoder` + modèle `ThermalCNN1D`
   (contrat `{"HLC", "Hb", "CDT"}`, `architecture_config()`).
2. Entrée `module`/`class`/`default_config` de `cnn1d` dans
   `configs/model_registry.toml`.
3. Dataset séries brutes :
   - résolution des deux layouts (`Batchs/` plat et
     `train/` + `validation/` Kaggle) ;
   - lecture lazy un batch en RAM, garde test 35–40 ;
   - extraction `(N, 2, 240)` + cibles physiques/normalisées ;
   - validation des dimensions et des valeurs finies ;
   - paramètre optionnel de plafonnement de lignes (smoke test).
4. Normalizer temporel séries :
   - fit train-only (moyenne/écart-type par canal `T_int`, `U` + stats cibles) ;
   - transformation train/validation sans refit ;
   - sauvegarde JSON, hash SHA-256, rechargement et vérification du hash.
5. Chargeur de configuration M2 (`M2Config`) dans `coenergy.config` +
   `configs/models/m2_cnn1d.yaml`.
6. Orchestration M2 (`coenergy.training.cnn_experiment`) :
   - réutilise `Trainer`, `compute_loss`, `ArtifactWriter`, `tracking` ;
   - expérience MLflow `CoEnergy-M2-CNN1D` (entrée `m2_cnn1d` dans
     `configs/mlflow.yaml`) ;
   - logs complets (Git, dataset id/version, split, seed, config,
     architecture, hyperparamètres, hash normalizer, hash checkpoint,
     métriques, artefacts, durée) ;
   - métriques M2 additionnelles (positivité, résidu physique, temps/epoch).
7. `scripts/train_cnn1d.py` : CLI complète et documentée.
8. Tests automatisés M2 (modèle, données, normalisation, entraînement,
   checkpoint, MLflow) sur données synthétiques.
9. Rapports `implementation_audit.md` (ce fichier) et
   `implementation_report.md`.

## 4. Adaptations minimales de l'existant

| Fichier | Adaptation | Compatibilité |
|---|---|---|
| `src/coenergy/training/loop.py` | paramètre optionnel `input_key="features"` dans `train_one_epoch`, `validate_loss`, `predict_physical`, `_batch_to_device` | défaut inchangé → M1 intact |
| `src/coenergy/training/trainer.py` | paramètres optionnels `input_key="features"` et `feature_normalization=None` (défaut `normalization["features"]` ou `{}`) | défaut inchangé → M1 intact |
| `src/coenergy/tracking.py` | paramètre optionnel `experiment_name=None` sur `start_model_run` pour un nom explicite | défaut inchangé |
| `configs/model_registry.toml` | ajout `module`, `class`, `default_config` pour `cnn1d` | M0/M1 inchangés |
| `configs/mlflow.yaml` | ajout de l'expérience `m2_cnn1d` | existantes inchangées |
| `tests/test_architecture_contracts.py` | deux assertions historiques supposaient `cnn1d` non implémenté ; elles porteront sur `gru`/`cnn_gru` encore non implémentés et sur `cnn1d` implémenté | évolution attendue, documentée dans le rapport final |

Aucune modification de `configs/model.yaml`, `configs/training.yaml`,
`scripts/train_mlp.py`, des checkpoints, des métriques M0/M1, ni de
`baseline-reference`.

## 5. Décisions de conception

- **Pas de parallélisation DataLoader** : l'existant impose un chargement
  partition par partition mono-processus (un batch en RAM). `--num-workers`
  est exposé pour l'interface mais seule la valeur `0` est acceptée.
- **Positivité** : comme M1, Softplus + plancher `1e-6` sur `Hb` et `CDT`,
  `HLC = sum(Hb)` exact. Aucune pénalité arbitraire supplémentaire.
- **Normalisation** : statistiques par canal sur les séries brutes
  (moyenne/écart-type scalaires par canal, applicables à tout `T`) et
  statistiques cibles par variable, ajustées exclusivement sur les batches
  1–28. Le payload reste compatible avec `build_target_statistics`.
- **Loss** : `SmoothL1Loss(beta=1.0)` dans l'espace normalisé avec les mêmes
  poids que M1 (`HLC=1`, `Hb=1`, `CDT=2`), pour permettre la comparaison
  scientifique.
- **Métriques** : 66 métriques physiques historiques réutilisées telles
  quelles + métriques M2 explicites (positivité, résidu physique, temps).
  Pas de MAPE (instable près de zéro).
