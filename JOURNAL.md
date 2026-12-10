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
