# Journal — Sprint 1

## 2026-12-09 — J1

### Tâche 1.1 — Inspection

- 40 batchs présents dans `Batchs/` (3,8 Go).
- `batch_1 (copier 1).pt` et `batch_2 (copier 1).pt` sont des copies exactes
  (md5 identiques) de `Batchs/batch_1.pt` et `Batchs/batch_2.pt`.
- Aucun dépôt Git initialisé, aucun `pyproject.toml`, aucun `uv.lock`.
- Python système : 3.14.10 ; `uv` : 0.13.4.
- GPU : NVIDIA RTX 3050 6 Go, pilote 550.163.01 / CUDA 12.4.
- Ancien `.venv` (Python 3.14, torch CPU) déplacé en `.venv_py314_backup`.

### Tâche 1.2 — Python 3.12

- `uv python install 3.12` : CPython 3.12.15 déjà disponible.
- `uv python pin 3.12` : `.python-version` créé.
- `uv venv --python 3.12` : nouvel environnement `.venv`.
- Vérification : `uv run python --version` → Python 3.12.15.

### Tâche 1.3 — Initialisation du projet

- `pyproject.toml` créé avec packaging `src/coenergy`, dépendances scientifiques,
  MLflow, TensorBoard, pytest, Ruff.
- Source PyTorch explicite : index `pytorch-cu124`.
- `uv.lock` généré (`uv lock` : 126 paquets résolus).
- Arborescence créée : `configs/`, `data/processed/`, `artifacts/`, `reports/`,
  `checkpoints/`, `scripts/`, `tests/`, `src/coenergy/`.
- `README.md` et `.gitignore` créés.
- Aucun fichier `.pt` supprimé ou déplacé.

### Traçabilité MLflow — décision d'architecture

- Tracking local persistant : `file:./mlruns`.
- Expériences séparées : baseline, MLP, deep learning, évaluation finale.
- Configuration transverse dans `configs/experiment.yaml`.
- Chaque run devra journaliser : tags, versions, Git SHA, split, manifeste de
  données, normalisation, métriques par cible, artefacts et checkpoint.
- Aucun run M0/M1 ne sera lancé avant que cette intégration soit testée.

### Tâche 1.4 — PyTorch CUDA

- `uv sync` terminé : 123 paquets installés, dont `torch==2.6.0+cu124`.
- Vérification réelle :
  - `torch.__version__` = `2.6.0+cu124`
  - `torch.cuda.is_available()` = **True**
  - `torch.version.cuda` = `12.4`
  - GPU détecté : `NVIDIA GeForce RTX 3050 6GB Laptop GPU`
- Versions : Python 3.12.15, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1,
  scikit-learn 1.9.1, MLflow 3.18.1, TensorBoard 2.22.0.
- Le module `coenergy.data.schema` n'existe pas encore : normal à ce stade.
- Statut CUDA : **opérationnel**, pas de fallback CPU nécessaire.

### Tâche 1.5 — Arborescence finalisée

- `src/coenergy/{data,features,models,training,analysis}/` avec `__init__.py`.
- `scripts/`, `configs/`, `tests/`, `data/processed/`.
- `artifacts/{checkpoints,figures,tensorboard,models}/`, `reports/{metrics,figures,audits}/`,
  `checkpoints/`, `mlruns/`.
- `.gitignore` final : `.venv/`, `.venv_py314_backup/`, `__pycache__/`, `*.pyc`,
  `*.pt`, `Batchs/*.pt`, `data/processed/*.json`, `data/processed/*.parquet`,
  `artifacts/`, `mlruns/`, `reports/`, `checkpoints/`, `*.log`, caches pytest/Ruff.
- Aucun `.pt` déplacé, modifié ou supprimé.

### Tâche 1.6 — `src/coenergy/data/schema.py`

- Constantes : `N_PER_BATCH=50_000`, `T=240`, `DT_SECONDS=120`, `N_BATCHES=40`.
- `HB_LABELS = ["HLC_mit", "HLC_ext"]` avec `IDX_HLC_MIT=0`, `IDX_HLC_EXT=1`.
- `CDT_LABELS = ["tau_b", "tau_n", "tau_inf"]`.
- `TARGET_LABELS` dans l'ordre du contrat : `HLC`, `HLC_mit`, `HLC_ext`,
  `tau_b`, `tau_n`, `tau_inf`.
- `ACTIVE_SOLICITATION` = 4 champs réellement variables.
- Splits : train 1–28, validation 29–34, test 35–40.
- Chemins absolus dérivés de `PROJECT_ROOT` (pas de dépendance au cwd).
- Vérification : `schema OK`.

### Tâche 1.7 — `src/coenergy/data/loader.py`

- `list_batches()` trie **numériquement** via regex `^batch_(\d+)\.pt$` ;
  les copies `batch_1 (copier 1).pt` sont ignorées.
- `load_batch()` charge **un seul** batch, `map_location="cpu"`,
  `weights_only=False`, avec modules de compatibilité pickle enregistrés
  (`thermal_dynamics_sim.utils.data_to_save.ToSaveSimul`).
- Garde-fou : `load_batch(35..40)` lève `PermissionError` sauf `allow_test=True`.
- `iter_batches()` libère chaque batch avant le suivant.
- Vérification : 40 batchs, ordre `[1..40]`, `batch_1.HLC.shape == (50000,)`.

### Tâche 1.8 — `src/coenergy/data/validation.py`

- Contrôles : attributs requis, shapes, dtypes flottants, ordre `Hb_labels`,
  champs de sollicitation, NaN/Inf, positivité, plages physiques,
  contrainte `HLC = HLC_mit + HLC_ext` (tolérance `1e-3`).
- `collect_validation_issues()` accumule tous les problèmes ;
  `validate_batch_report()` retourne un rapport détaillé ;
  `validate_batch()` retourne `True` ou lève `BatchValidationError`.
- Résultat batch 1 : `constraint_max_abs_error = 3.05e-05`, 0 NaN, 0 Inf,
  `HLC ∈ [99.47, 365.83]`, `Hb_min = 38.44`, `CDT_min = 20.61`,
  `T_int ∈ [0.84, 14.10]`, `U ∈ [0, 7999.95]`.

### Tâche 1.9 — Tests pytest

- `tests/conftest.py` : fixtures `batch_1` (session, chargé une seule fois) et
  `synthetic_batch` (petit batch valide en mémoire).
- `tests/test_schema.py` : ordre Hb, dimensions, splits disjoints et complets.
- `tests/test_loader.py` : tri numérique, ignoring des copies, chargement réel,
  batch absent, identifiants invalides, **test set 35–40 inaccessible**.
- `tests/test_validation.py` : batch 1 valide, rapport, mauvais ordre Hb,
  contrainte violée, NaN, mauvaise dimension.
- `uv run pytest tests/ -v` → **20 passed**.
- `uv run ruff check src tests scripts` → **All checks passed**.
- `uv run ruff format --check` → conforme.

### État Git

- Aucun dépôt Git n'existe encore dans le projet. Aucun SHA ne sera inventé
  dans les runs MLflow tant que `git init` n'est pas fait.

## 2026-12-09 — Vérification configuration MLflow

**Action** : vérification complète de MLflow (installation, tracking URI, run de
test, artefacts, modèle, UI, nettoyage).

**Résultat :**
- MLflow **3.18.1** installé.
- Tracking URI absolu : `file:///home/stone/Bureau/DataCoEnergy/mlruns`
  (configuré dans `configs/mlflow.yaml`).
- Contrainte MLflow ≥ 3.18 : le backend filesystem est bloqué par défaut.
  Opt-out officiel utilisé : `MLFLOW_ALLOW_FILE_STORE=true`
  (à définir dans l'environnement de tous les futurs scripts/UI/entraînements).
- Run de test `TEST_config_validation` créé, modèle rechargé avec succès
  (`mlflow.pytorch.load_model` → sortie `(2, 2)`), puis **supprimé
  définitivement** via `mlflow gc` (5 runs de test au total, y compris les
  tentatives échouées).
- 4 expériences configurées (ids réels) :
  - `CoEnergy_Sprint1_Baselines` → `735640718809531063`
  - `CoEnergy_Sprint1_MLP` → `640571743299727653`
  - `CoEnergy_Sprint2_DeepLearning` → `825190769751021276`
  - `CoEnergy_Sprint3_FinalEvaluation` → `808631603013437063`
- UI MLflow : `HTTP 200`, HTML servi sur `127.0.0.1:5000`, puis arrêtée
  (aucun processus restant, port fermé).
- Structure `mlruns/` validée : `meta.yaml`, `params/`, `metrics/`, `tags/`,
  `artifacts/test/`, `artifacts/checkpoints/`.
- Modèle : MLflow 3 stocke les modèles loggués dans
  `mlruns/<exp_id>/models/m-<id>/artifacts` (Logged Models), plus dans
  `artifacts/model/` comme en MLflow 2.
- Format de sérialisation : `pt2` par défaut en MLflow 3.18 exige une
  `ModelSignature` basée sur `TensorSpec` et fige la taille de batch ;
  `serialization_format="pickle"` a été retenu pour le test afin de permettre
  l'inférence avec un batch variable.

**Décision** : MLflow est opérationnel avec stockage persistant.
La variable `MLFLOW_ALLOW_FILE_STORE=true` devra être centralisée dans le futur
module `coenergy/tracking.py` (ou exportée dans l'environnement) avant tout run
M0/M1.

**Prochaine étape** : dataset lazy + splits + normalisation train-only, puis
M0 baseline avec run MLflow complet (42 métriques).

## 2026-12-10 — Phase 1, Tâche 1 : nettoyage MLflow

- UI MLflow : aucun processus `mlflow ui` actif.
- `mlruns/735640718809531063/models/` : **déjà absent** avant la commande
  (les 5 Logged Models fantômes avaient été purgés lors du `mlflow gc`).
  `rm -rf` exécuté sans effet, aucun modèle résiduel.
- `mlruns/735640718809531063/` ne contient plus que `meta.yaml`.
- 0 run actif dans les 4 expériences ; `mlruns/models/` est vide.
- **Anomalie constatée** : une 5e expérience vide `sprint1_baselines`
  (minuscule, id `817025488263689070`) existe depuis 20:10, hors des 4
  expériences prévues. Non supprimée sans validation.
- Aucun `.pt` touché, aucun entraînement lancé.

### Phase 1, Tâche 2 : registre TOML

- `configs/model_registry.toml` créé : 5 modèles (`M0` à `M4`) avec
  `id`, `name`, `family`, `version`, `description`.
- Validation `tomllib` : 5 sections, champs obligatoires présents.
- Vérification supplémentaire : IDs uniques (`M0..M4`), noms uniques,
  champs non vides.
- Extensible par simple ajout d'une section `[models.<key>]`, sans modifier
  le code.

### Phase 1, Tâche 3 : `src/coenergy/tracking.py`

- Module créé : chargement/validation du registre TOML, tags modèle et
  environnement, URI depuis `configs/mlflow.yaml`, `setup_mlflow`,
  context manager `start_model_run`, `log_model_pickle`.
- `MLFLOW_ALLOW_FILE_STORE=true` centralisé par `os.environ.setdefault`
  avant tout import MLflow.
- Validation réelle :
  - registre : 5 modèles, tags M1 corrects (`model_id=M1`, etc.) ;
  - env : `git_commit=unversioned`, Python 3.12.15, torch 2.6.0+cu124,
    CUDA True, RTX 3050, MLflow 3.18.1 ;
  - URI et expérience corrects ;
  - tags protégés : `extra_tags={"model_id": ...}` → `ValueError` **avant**
    création du run ;
  - modèle inconnu → `ValueError` avec la liste des clés.
- Run de validation réel `TEST_tracking_validation` (M2, modèle pickle
  `(1, 2, 240)`), statut FINISHED, puis supprimé et purgé.
- **Découverte** : `mlflow gc` ne purge pas les Logged Models ; il faut
  `client.delete_logged_model(model_id)` puis `mlflow gc`. Les deux ont été
  appliqués, le dossier `models/` de l'expérience est de nouveau vide.
- `log_model_pickle` accepte désormais `input_example` optionnel : la valeur
  par défaut `(1, 2, 240)` convient aux modèles séries brutes, mais M1 (MLP
  30 features) devra passer `torch.randn(1, 30)`.
- Ruff : `All checks passed`, fichier formaté.
- Aucun `.pt` touché, aucun entraînement lancé.

### Phase 1, Tâche 3 — validation finale (6 commandes)

- Registre : 5 modèles, tags affichés pour chaque clé.
- Tag protégé : rejet `ValueError` avant création de run.
- `MLFLOW_ALLOW_FILE_STORE` : repopulé à `true` par l'import de
  `coenergy.tracking` même après `os.environ.pop`.
- Run dynamique `TEST_tracking_dynamic` : `ac008625ff9e4792b9839cc277545c2f`,
  expérience `CoEnergy_Sprint1_Baselines`, **18 tags** dont `model_id=M1`,
  `model_name=M1_MLP`, `model_family=neural_network`, `git_commit=unversioned`,
  `cuda_available=True`.
- Run supprimé puis purgé (`gc`). État final : 0 run actif, 0 Logged Model,
  dossier d'expérience réduit à `meta.yaml`.

## 2026-12-10 — Sprint 1, clôture des fondations

### Audit (avant intervention)

- 9 constats, dont 2 critiques/élevés : aucun dépôt Git, 5 configs YAML jamais
  lues. Détail complet dans `reports/sprint1_audit.md`.
- Modules conservés sans refonte : `schema.py`, `loader.py`, `validation.py`,
  `model_registry.toml`, `mlflow.yaml`.

### Configuration centralisée

- `src/coenergy/config.py` : chargement YAML typé (dataclasses gelées),
  validation par fichier puis validation **inter-fichiers**
  (`validate_consistency`).
- Échecs bloquants : dimensions/labels/splits divergents, `input_dim` ≠ nombre
  de features, `output_order` ≠ cibles, seed ≠ 42, URI non absolu, noms
  d'expériences dupliqués, `test_used_in_sprint_1=true`.
- `tracking.py` ne lit plus aucun YAML : il passe par `config.py`.
- `configs/experiment.yaml` dédupliqué : `tracking.source: configs/mlflow.yaml`.

### Manifeste de données

- `src/coenergy/data/manifest.py` + `scripts/build_dataset_manifest.py`.
- 40 batchs, SHA-256 par fichier, hash agrégé
  `1a40d2e0ef7712f20db071b4b0314f0b7556f9ed532df2ecb927dc0f42518653`.
- 34 batchs inspectés et validés (1 700 000 simulations), 6 verrouillés
  (`not_run_test_locked`, dimensions `null`), 0 invalide.
- `--verify --check-hashes` : manifeste conforme aux 40 fichiers.

### MLflow

- `tracking.run_smoke_test()` : crée expérience/run/param/métrique/tag/artefact
  dans un store **temporaire**, relit chaque valeur, nettoie. 5/5 checks.
- `scripts/test_mlflow.py` (polluant) remplacé par
  `scripts/mlflow_smoke_test.py`.
- Tags `mlflow.*` désormais refusés dans `extra_tags`.
- Store projet inchangé : 5 expériences, **0 run**, 52 Ko.

### Tests et qualité

- 20 → **55 tests**, `55 passed in 5.93s`.
- Nouveaux : `test_config.py`, `test_manifest.py`,
  `test_loader_robustness.py`, `test_tracking_smoke.py`.
- Ruff : `All checks passed`, 22 fichiers formatés.

### Hygiène

- `.gitignore` réécrit (`reports/` versionnable, `*.bak`, `.env`, caches).
- `Makefile` (install/test/lint/format/check/manifest/mlflow-smoke/mlflow-ui).
- `README.md` réécrit pour refléter l'état réel.
- Suppression de `tracking.py.bak` et de `scripts/test_mlflow.py`.
- Dépôt Git initialisé sur `main`.

## 2026-12-10 — Sprint 2, feature engineering et dataset Parquet

### Audit et migration de contrat

- Les 30 features n'existaient que sous forme de listes YAML ; aucun code.
- Contrat v001 (A20 + B10) sans familles chauffage (C) ni physique (D).
- Mesures : 44,1 % des séries `U` constantes, skewness jusqu'à ±1,16e26,
  8 337 corrélations indéfinies sur le batch 1.
- Migration validée `features_30_v001 → features_30_v002` :
  A16 + B8 + C4 + D2 = 30.
- Retraits justifiés par mesure : variance, amplitude, skewness, kurtosis,
  diff_mean, autocorr_lag1/lag10, `T_int__initial` (constante sur 1,7 M),
  `energy_kwh` (r = 1,0000 avec `U__mean`).
- Candidats C écartés après mesure : `mean_on_power` (r = 1 avec `U__max`),
  `time_to_first_on_hour` (r = 1 avec `U__peak_position_hour`).
- Famille C finale : activation_rate, n_starts, mean_on_duration,
  max_off_duration_hour.

### Implémentation

- `features/schema.py` : contrat exécutable (formule, unité, cas limite).
- `features/extraction.py` : calcul vectorisé torch, 30 features, garde-fous
  zéro-variance, corrélation indéfinie → 0, pas de NaN/Inf.
- `features/pipeline.py` : partition par batch, IDs déterministes, split,
  cibles dans l'ordre `HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf`.
- `features/quality.py` : accumulateur streaming (moyennes/variances/
  corrélations exactes, quantiles sur échantillon déterministe).
- `data/dataset.py` : Parquet snappy, écriture atomique `.tmp` → `os.replace`,
  marqueurs `_SUCCESS`, SHA-256, reprise.
- `data/splits.py`, `data/normalization.py`, `scripts/build_features.py`,
  `scripts/finalize_dataset.py`.
- `tracking.start_pipeline_run` : run pipeline sans clé de modèle, mêmes
  garde-fous de tags que `start_model_run` (logique factorisée).

### Exécution réelle

- 34 batchs (1–34), **1 700 000 lignes**, 38,5 s, 0 échec.
- Couche brute : 276 Mo ; couche normalisée : 276 Mo.
- Scaler ajusté sur **1 400 000 lignes de train** (batchs 1–28), 0,7–1,0 s.
- Anti-fuite : écart max moyenne 0,9718, écart-type 7,4347 vs fit train+val.
- Hash Parquet déterministe (métadonnées sans horodatage) : deux `--force`
  produisent le même hash brut et le même hash normalisé.
- Reprise vérifiée : second passage, 34/34 ignorés, manifeste inchangé.
- Tests : **100 passed** (55 → 100), Ruff OK, format OK.

### Qualité mesurée (1,7 M lignes)

- 0 NaN, 0 Inf, 0 feature constante.
- 7 paires |r| ≥ 0,95, toutes statistiques (`U__max↔U__q75`, quantiles T_int),
  conservées et documentées.
- Dérive inter-batchs max |z| = 0,014.
- Corrélations linéaires features/cibles faibles (|r| max 0,089) : constat
  documenté, justifie un modèle non linéaire et un enrichissement physique.

### MLflow

- Nouvelle expérience `CoEnergy_Sprint2_Features` (id 370308173057247809).
- Run features canonique `e38e49e982a24d15bcece4834026bfae` : 1,7 M lignes,
  30 features, 13 artefacts.
- Run normalisation canonique `d0e3ede2690c4ca49504f42a7b036162` : scaler
  train-only, 34 partitions, 4 artefacts.
- Un run FAILED (`96a8ed03e106…`) conservé comme trace du bug de clé corrigé.

### Interdits respectés

- Aucun `.pt` modifié ; aucun batch 35–40 lu ; aucun entraînement M0/M1 ;
  aucune expérience MLflow supprimée.

## 2026-12-11 — Phase 2 : baseline M0 et MLP M1

### Étape A — Split canonique

- `scripts/create_splits.py` génère `data/processed/splits/split_42_v001.json`
  (train 1–28, validation 29–34, test 35–40 verrouillé) et la copie de
  compatibilité `data/processed/splits.json`.
- Couverture 1–40, aucun doublon, aucune intersection train/validation.
- `tests/test_splits.py` : 6 passed. Aucun `.pt` lu.

### Étape B — Normalisation train-only

- `scripts/compute_normalization.py` parcourt **un seul batch à la fois** avec
  `iter_batches(TRAIN_BATCHES)` ; accumulation `float64` de `sum` et
  `sum of squares` (`ddof=0`).
- 28 batchs × 50 000 simulations × 240 pas = **336 000 000** observations
  d'entrée et **1 400 000** observations de cible par variable.
- Sortie : `data/processed/normalization.json`.
- Statistiques principales :
  - `T_int` : moyenne 5,7612 °C, écart-type 1,2773 °C.
  - `U` : moyenne 4 957,40 W, écart-type 2 504,01 W.
  - `HLC` : moyenne 218,6648 W/K, écart-type 42,9582 W/K.
  - `HLC_mit` : 106,0333 ± 27,2687 W/K ; `HLC_ext` : 112,6315 ± 33,2087 W/K.
  - `tau_b` : 143,6217 ± 35,6250 h ; `tau_n` : 42,3881 ± 9,5164 h ;
    `tau_inf` : 130,1140 ± 32,8907 h.
- Contrôles : aucune colonne constante, toutes les valeurs finies,
  `mean(HLC) = mean(HLC_mit) + mean(HLC_ext)` à moins de 1e-3.
- Les statistiques des 30 features ne sont **pas** recalculées : référence et
  hash SHA-256 de `standard_v001.json` (`b48262c…`) dans la section
  `features`. Le fichier `standard_v001.json` est inchangé.
- Hash dataset de référence : `1a40d2e0…` ; hash du manifeste normalisé :
  `4718c3a4…`.

### Étape C — Dataset PyTorch lazy et métriques

- `src/coenergy/data/torch_dataset.py` :
  - source `parquet` (features `features_30_v002` précalculées) et source `pt`
    (calcul à la volée, séries brutes `(2, 240)` et sollicitation).
  - cache LRU de taille 1 : un seul batch en mémoire, pas de concaténation.
  - cibles exposées en normalisé (`targets`) et en physique
    (`targets_physical`) ; dénormalisation avec les statistiques train-only.
  - `noise_std` optionnel, générateur seedé, cibles jamais bruitées.
  - **verrou de test** : `PermissionError` levée avant tout accès disque pour
    tout batch 35–40.
- `src/coenergy/training/metrics.py` : 8 métriques physiques × 6 cibles =
  **48 métriques** (`mae`, `rmse`, `r2`, `cv_rmse`, `nmbe`, `p90_abs_error`,
  `p95_abs_error`, `max_abs_error`). Les cas indéfinis retournent `NaN`, jamais
  une valeur masquée.
- Tests dédiés : dataset, métriques, absence de fuite de test. Le dataset
  réel a été chargé (batch 1) pour vérifier formes, dtypes et cohérence
  `HLC = HLC_mit + HLC_ext`.

### Étape D — M0 Mean Baseline

- `scripts/train_baseline.py`, run MLflow **`M0_MeanBaseline`**
  (`ceea1b75f7ce4581a685dd4b1851a98f`, expérience `sprint1_baselines`).
- Prédiction : moyenne train de chaque cible ; `HLC` prédit par
  `mean(HLC_mit) + mean(HLC_ext)`.
- Validation : 300 000 lignes (batchs 29–34), 48 métriques, aucun NaN.
- Artefacts : `config.yaml`, `metrics.json`, `evaluation_summary.json`,
  `environment.json`, `normalization.json` (copie).
- Résultats : R² ≈ 0 pour toutes les cibles, cohérent avec un prédicteur
  constant. Le NMBE est quasi nul (< 0,06 %), ce qui valide la reconstruction
  de `HLC`.

### Étape E — M1 MLP

- `src/coenergy/models/mlp.py` : `30 → 64 (ReLU) → 32 (ReLU)`, têtes
  `Hb(2)` et `CDT(3)` en Softplus, `HLC = HLC_mit + HLC_ext`. Biais initiaux
  calés sur les moyennes train, en utilisant un `inverse_softplus` stable.
- `src/coenergy/training/loop.py` : perte Smooth L1 (`beta=1`) dans l'espace
  normalisé, poids `HLC=1`, `Hb=1`, `CDT=2`. `HLC` est reconstruit en physique
  puis restandardisé avec ses propres statistiques, jamais par somme de
  composantes normalisées d'échelles différentes.
- Entraînement : seed 42 (Python, NumPy, PyTorch CPU/CUDA), batch 256
  (divergence documentée avec `configs/training.yaml` qui indique 64),
  AdamW (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau`
  (`factor=0.5`, `patience=5`), gradient clipping 1.0, 100 epochs maximum,
  patience 10. `CUBLAS_WORKSPACE_CONFIG=:4096:8` pour le déterminisme CUDA.
- Run MLflow **`M1_MLP`** (`ac2d5593d7b344c6a21a2081424ad625`, expérience
  `sprint1_mlp`) : **FINISHED**, 57 métriques MLflow, 31 paramètres,
  `test_used=false`.
- Meilleure epoch : **99**, `val_loss = 1,17321` (Smooth L1 normalisé).
  Durée : 2 956,5 s (~49 min) sur RTX 3050 6 Go.
- Checkpoint complet :
  `checkpoints/M1_MLP_seed42/ac2d5593d7b344c6a21a2081424ad625/best_model.pt`
  (modèle, optimiseur, scheduler, config, normalisation, normalisation des
  features, seed, Git SHA, `best_val_loss`) ; copie `last_model.pt`.
- Artefacts du run : `config.yaml`, `metrics.json`,
  `evaluation_summary.json`, `normalization.json`, `model_summary.txt`,
  `training_history.csv`, `training_curves.png`, prédictions et résidus de
  validation, manifestes split/données/schéma, `environment.json`,
  `best_model.pt`, et le modèle MLflow sérialisé (LoggedModel
  `m-cc97a322982246e7b7ed718eeb0ea6a3`, statut READY, rechargé et testé).
- Deux runs intermédiaires ont été arrêtés et marqués **KILLED** (non
  supprimés) : `6f890625…` (variable de déterminisme cuBLAS manquante) et
  `d00d9291…` (redémarrage pour allonger le timeout d'orchestration). Aucun
  artefact scientifique n'en provient.

### Étape F — Validation finale

- `uv run pytest -q` : **261 passed** (dont 31 tests dataset/métriques/fuite,
  20 tests modèle/boucle, 6 tests split).
- Ruff et format : **OK sur les 16 fichiers Phase 2**. Les 25 erreurs Ruff
  restantes sont préexistantes dans les scripts racine historiques
  (`audit_all.py`, `util_assessement.py`, `explore.py`, `explore_base.py`) et
  hors périmètre Phase 2.
- Aucun `.pt` modifié (aucun mtime postérieur au début de la session) ;
  aucun batch 35–40 chargé ; `audit_results.json` (mtime 9 déc.) jamais lu.
- `git_dirty=true` au moment du run : le code Phase 2 et le sous-système CQAF
  ne sont pas encore commités. Le checkpoint enregistre donc
  `git_commit=6734a17` **et** l'état dirty. Le `config.yaml` du run et la
  normalisation copiée suffisent à rejouer l'expérience, mais un commit
  ultérieur est recommandé pour figer le SHA exact du code.

### Tableau M0 — validation (300 000 lignes)

| Cible | MAE | RMSE | R² | CV(RMSE) % | NMBE % | P90 | P95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HLC | 35,1686 | 43,0050 | -0,0000 | 19,6656 | 0,0074 | 70,6252 | 81,4610 | 153,8647 |
| HLC_mit | 22,4259 | 27,2827 | -0,0000 | 25,7402 | -0,0384 | 43,6613 | 50,9156 | 93,7333 |
| HLC_ext | 28,5984 | 33,2237 | -0,0000 | 29,4828 | 0,0504 | 51,6438 | 55,9037 | 74,1822 |
| tau_b | 27,9739 | 35,6456 | -0,0000 | 24,8281 | -0,0366 | 55,0335 | 68,3887 | 226,1971 |
| tau_n | 7,5195 | 9,5325 | -0,0000 | 22,4841 | 0,0202 | 14,7035 | 18,2729 | 66,9198 |
| tau_inf | 25,8072 | 32,9141 | -0,0000 | 25,3033 | -0,0275 | 50,8549 | 63,0691 | 209,3478 |

### Tableau M1 — validation (300 000 lignes, meilleure epoch 99)

| Cible | MAE | RMSE | R² | CV(RMSE) % | NMBE % | P90 | P95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HLC | 28,8067 | 35,8656 | 0,3045 | 16,4009 | 0,8926 | 58,9492 | 69,8346 | 149,5967 |
| HLC_mit | 21,4221 | 26,3308 | 0,0686 | 24,8421 | 1,4867 | 42,5606 | 50,1733 | 100,8137 |
| HLC_ext | 17,6130 | 22,8164 | 0,5284 | 20,2473 | 0,3338 | 38,9018 | 47,0136 | 164,4513 |
| tau_b | 21,3565 | 27,8613 | 0,3891 | 19,4062 | 0,7806 | 43,7546 | 54,4972 | 193,1082 |
| tau_n | 5,8032 | 7,5867 | 0,3666 | 17,8945 | 0,6240 | 11,9519 | 14,9503 | 54,5902 |
| tau_inf | 19,6703 | 25,6622 | 0,3921 | 19,7283 | 0,7762 | 40,2873 | 50,2022 | 172,9637 |

### Intégrité du jeu de test 35–40

| Contrôle | Résultat |
|---|---|
| Batchs utilisés par le dataset | 1–34 uniquement (`ALLOWED_BATCHES`) |
| Accès 35–40 | `PermissionError` avant tout accès disque |
| Test d'absence de fuite | 7 tests dédiés, dont refus avant appel du loader |
| Manifeste dataset | 35–40 : `inspected=false`, `not_run_test_locked`, `n_simulations=null` |
| `.pt` modifiés | aucun |
| `audit_results.json` | jamais lu (mtime 9 déc.) |
| Runs M0/M1 | `test_used=false` dans les tags et configs |

### Limites connues

- `HLC_mit` reste difficile à identifier (R² = 0,069) : la décomposition
  `HLC = HLC_mit + HLC_ext` est identifiable en somme, moins en répartition.
- Le NMBE de M1 est positif (sous-estimation moyenne) sur toutes les cibles,
  entre 0,33 % et 1,49 % ; la perte Smooth L1 ne pénalise pas explicitement le
  biais.
- Le run M1 n'a pas déclenché l'early stopping avant l'epoch 99 ; la val loss
  continuait de décroître lentement. Une recherche d'hyperparamètres
  (poids de perte, scheduler, features) reste à faire.
- Le dépôt est dirty ; le SHA enregistré ne couvre pas les fichiers non
  commités.

## 2026-12-13 — Gel de la baseline M0/M1 et CI/CD

### Référence `baseline_v001`

- M0 : run `1975f37cf7d9436094384bb64c8a1010` (`S1_M0_MeanBaseline_seed42_v001`),
  66 métriques, baseline sans paramètres (pas de checkpoint : non applicable).
- M1 : run `5d0dcf596daa48939b758095a3f1da72` (`S1_M1_MLP_30features_seed42_v001`),
  66 métriques, `batch_size=256`, checkpoint `72537609564e…` (SHA-256).
- M1 historique : run `ac2d5593d7b344c6a21a2081424ad625`, 48 métriques.
- Non-régression : 48 métriques communes, écart absolu maximal **0,0** (bit à bit).
- Tags posés : `reference=baseline_v001`, `frozen_at`, `n_metrics=66`,
  `regression_check=passed`, `batch_size=256` (M1 uniquement).
- Script idempotent : `scripts/freeze_reference.py` (seconde exécution →
  « tags modifiés : aucun »).
- Manifeste machine : `configs/baseline_reference.json`.
- Rapport d'intégrité : `reports/baseline_reference_2026-12-13.md`.

### Décision — batch canonique

- `configs/training.yaml` passe de `batch_size: 64` à `batch_size: 256`.
- 256 est la valeur réellement utilisée par la référence M1 gelée.
- **Batch 64 conservé comme variante expérimentale pour les expériences
  post-M2.** Aucun autre hyperparamètre n'est modifié.
- Aucun run n'a été relancé, aucun `.pt` modifié, aucun batch 35–40 accédé.
