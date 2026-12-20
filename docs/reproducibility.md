# Reproductibilité

## 1. Environnement

- Python **3.12** épinglé (`.python-version`), dépendances verrouillées par
  `uv.lock`.
- `uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning` installe l'environnement complet en préservant les extras optionnels (`captum`, `shap`, `optuna`) et la stack Jupyter du groupe `notebook`.
- Commande nue `uv sync --frozen` (sans `--all-groups` ni extras) : compatible avec `uv.lock` mais **désinstallerait** les paquets optionnels du `.venv` ; à éviter sauf environnement minimal volontaire.
- Vérification de cohérence : `uv lock --check` (`Resolved 177 packages`).
- `torch==2.6.0` provient de l'index `pytorch-cu124` déclaré dans
  `pyproject.toml`. En CI, le wheel CPU est installé explicitement.

## 2. Graines et déterminisme

`coenergy.training.seeding.seed_everything` fixe :

- `PYTHONHASHSEED`, `random`, NumPy, PyTorch CPU/CUDA ;
- `torch.backends.cudnn.deterministic = True` et `benchmark = False` ;
- `torch.use_deterministic_algorithms(True, warn_only=True)` ;
- `CUBLAS_WORKSPACE_CONFIG=:4096:8` avant la première opération cuBLAS.

Le déterminisme strict n'est jamais garanti à 100 % sur GPU ; les runs
documentent le périphérique utilisé. Pour M2, `training.deterministic` est
transmis à `seed_everything` : à `false`, les algorithmes déterministes sont
désactivés explicitement.

`best_model.pt` et `last_model.pt` sont persistés. Pour les séries M3/M4/M5, la
reprise est disponible via `--resume-checkpoint <last_model.pt>` (CLI
`scripts/train_series.py`) ou `resume_checkpoint` dans
`run_series_experiment`. Le checkpoint contient l'état modèle, optimiseur,
scheduler, early stopping, historique et un `extra_state` (epoch, meilleure
valeur, patience, ressources d'exécution). Limites documentées :

- l'état RNG interne du générateur du dataset n'est pas restauré à l'identique ;
  la graine configurée est réappliquée ;
- si `best_model.pt` est absent au moment de la reprise, le checkpoint de
  reprise est copié comme meilleur modèle initial ;
- le déterminisme strict sur GPU reste non garanti.

Les runs M2 historiques restent inchangés et ne bénéficient pas de cette reprise.

## 3. Données et normalisation

- Splits verrouillés : train **1–28**, validation **29–34**, test **35–40**.
- Pour les runs internes M0–M5 (et les campagnes P5–P13), le split de sélection est le split
  interne S1 `configs/splits/internal_v001.json` : tirage 90/10 par ligne
  `(batch_id, row)` avec seed 42, strictement dans 1–28, manifeste hashé
  (`hash=c3f6d56e…`, `normalization_hash=db16ab5c…`). Les batches 29–34 ne
  servent qu'à une comparaison historique descriptive ; 35–40 ne sont jamais
  accédés. La limite d'indépendance des simulations (clé opérationnelle, pas
  d'identifiant scientifique officiel) est documentée dans le manifeste et les
  protocoles.
- Le test n'est jamais chargé pendant l'entraînement ; `test_used_in_sprint_1`
  vaut `False` et `_validate_splits` refuse tout batch de test.
- La normalisation M1 (features) est ajustée sur le train uniquement et
  stockée dans `data/processed/normalization.json` (artefact canonique).
- La normalisation temporelle M2 est stockée par défaut sous
  `checkpoints/M2_CNN1D_seed42/series_normalization.json` (ou sous
  `--output-dir`), avec SHA-256, empreinte du contenu des batchs de fit et
  contrôle strict au rechargement. En smoke test sans chemin explicite, elle
  reste en mémoire.
- Chaque run copie `normalization.json` ; les runs M1 copient en plus
  `split_manifest.json`, `data_manifest.json` et `feature_schema.json`.

## 4. Traçabilité d'un run

Chaque run contient au minimum :

| Artefact | Contenu |
|---|---|
| `config.yaml` | configuration complète et overrides |
| `environment.json` | versions, matériel, RAM, tags de provenance |
| `lineage.json` | provenance, commit, parent, branche, état source/Git |
| `git_diff.patch` | diff complet si l'arbre Git runtime était sale |
| `metrics.json` | 66 métriques de validation |
| `training_history.csv` | une ligne par epoch |
| `validation_predictions.csv` | vérité / prédiction par cible |
| `validation_residuals.csv` | résidus signés par cible |
| `best_model.pt` | checkpoint complet (modèle, optimiseur, config) |
| `training_curves.png` | courbes train/val |

Un artefact manquant fait échouer le run (`ArtifactError`) : un run incomplet
n'est jamais marqué `SUCCESS`.

### Provenance Git ou snapshot

- Si `.git` est disponible, `coenergy.lineage` conserve la lecture Git runtime
  (`provenance_source="git"`, `git_available=true`, `git_history_included=true`)
  et enregistre aussi l'état de l'arbre de travail (`dirty`) et le diff.
- Si `.git` est absent, la provenance est lue dans
  `SNAPSHOT_PROVENANCE.json`, cherché à la racine du projet puis dans son parent
  immédiat. Le manifeste doit respecter le schéma
  `coenergy_snapshot_provenance_v1` avec commit et parent complets, branche non
  vide et `git_history_included=false`. Un manifeste absent, malformé ou
  incohérent lève une `LineageError` bloquante : aucun run ne retombe
  silencieusement sur `unversioned`.
- Pour un snapshot, le parent est enregistré comme déclaré dans le manifeste
  (`parent_verification="declared_in_manifest"`) car l'historique Git n'est pas
  inclus. `git_dirty` vaut alors `"unknown"` (aucune vérification runtime) et
  `source_tree_clean` n'est `true` que si les métadonnées de construction
  (`git archive <commit>`, compteurs et fichiers inclus) le justifient.
- La provenance résolue est réutilisée de manière identique dans les tags et
  paramètres MLflow, `lineage.json`, `config.yaml`, `environment.json` et
  `evaluation_summary.json`. Le nom du run utilise les 7 premiers caractères du
  commit résolu.

## 5. MLflow

- Store de référence : SQLite `mlflow.db` à la racine du dépôt (`configs/mlflow.yaml`,
  `tracking_uri: "sqlite:///mlflow.db"`), non versionné. Les artefacts sont
  écrits séparément sous `mlartifacts/` (`artifact_root: "mlartifacts"`), également
  non versionnés. Les deux chemins sont ignorés par `.gitignore`.
- Les profils d'exécution P15 peuvent surcharger le store via
  `COENERGY_MLFLOW_TRACKING_URI` (local SQLite ou Kaggle SQLite
  `/kaggle/working/coenergy_runs/mlflow.db`), sans modifier les
  hyperparamètres ; les runs enrichissent `config.yaml`, `evaluation_summary.json`
  et les tags MLflow avec les ressources détectées et le profil utilisé.
- Un ancien store FileStore `mlruns/` peut subsister dans l'historique ; il n'est
  plus le backend de référence. `mlflow.db` et ses fichiers `-shm`/`-wal` sont
  ignorés par Git.
- MLflow 3 exige `MLFLOW_ALLOW_FILE_STORE=true` pour les stores fichiers ; la
  variable est posée dans `coenergy.tracking` avant toute création de store.
- `scripts/mlflow_preflight.py` vérifie le backend SQLite (création d'expérience,
  logging/relecture tag, paramètre et métrique, reprise, isolation des erreurs) ;
  `scripts/mlflow_smoke_test.py` vérifie l'enregistrement **et** la restitution
  dans un store temporaire ; il ne touche jamais `mlruns/` ni `mlflow.db` du dépôt.

## 6. Sans dataset complet

Les tests qui nécessitent `Batchs/` ou les partitions matérialisées sont
explicitement ignorés si ces fichiers sont absents (`pytest.skip`). La CI ne
télécharge ni dataset, ni GPU, et n'exécute jamais le jeu de test verrouillé.

Commandes testées :

```bash
uv lock --check
uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning
uv run python -c "import torch; print(torch.__version__)"
uv run python -c "import coenergy; print('Import OK')"
uv run python -m jupyter kernelspec list
uv run ruff check src tests scripts
uv run pytest -q
```

> `ruff format --check src tests scripts` n'est pas vert sur le travail historique (70 fichiers à reformater) et n'est pas utilisé comme gate ; le lint de référence est `uv run ruff check src tests scripts` → `All checks passed!`.

## 7. Limites connues

- Les seuils `max_p99_*` / `max_residual_std_*` de `configs/quality.yaml` sont
  provisoires et non bloquants.
- Les anciens backends MLflow (`mlruns/`, `mlflow.db` historique) ne sont plus
  le store de référence ; la remédiation retient SQLite (`mlflow.db`) avec
  artefacts disque sous `mlartifacts/` (voir `reports/final/mlflow_sqlite_validation_report.md`).
- M2 (CNN1D sur séries brutes), M3 (GRU), M4 (CNN1D-GRU) et M5 (LSTM) sont
  implémentés ; les exécutions internes M0–M5, la Mission 2 et l'explicabilité
  p29 sont documentées dans `reports/final/`, `reports/kaggle/` et
  `docs/reports/finalization/`. Les campagnes Optuna restent `ABANDONED_OUT_OF_SCOPE` ;
  les seeds supplémentaires, Deep Ensemble et le réentraînement final ne sont pas exécutés.
- Extras optionnels épinglés et paresseux : `captum==0.8.0`, `shap==0.47.0`,
  `optuna==4.2.0` ; présents dans `.venv` pour captum/shap, Optuna non lancé.
  Les dry-runs restent disponibles sans eux.
- Le protocole final P13 est gelé dans `configs/final_protocol.lock.json`
  (`test_access_authorized=false`, `selected_candidate=null`,
  `release_run_ids=[]`). La release M4 reste **`BLOCKED`** : G05 `PASS_WITH_WARNINGS`
  (identité historique M4 confirmée avec avertissements ; écart de libellé historique
  `features_30_v002`/`HLC/Hb_ext/Hb_mit` vs séries brutes `(2,240)` et ordre canonique
  `HLC/HLC_mit/HLC_ext/tau_b/tau_n/tau_inf` ; correction uniquement dans la proposition
  `configs/releases/coenergy_m4_release_v002_proposed.json` NON ACTIVÉE ; non `PASS` strict),
  G07 `FAIL` (mécanisme officiel de déverrouillage absent,
  `P14_ACCESS_IMPLEMENTED=false`), G10 `BLOCKED`, G15 `NOT_EXECUTED`.
  `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` n'est **pas déclenchée** (`NOT_GRANTED`).
  Voir `docs/reports/finalization/m4_identity_reconciliation.md/.json`.
  Voir `docs/reports/release/pre_release_audit.md`, `gates_g01_g15.md`,
  `authorization_status.md`.
- **Stack Jupyter provisionnée dans l'environnement UV** : groupe `notebook`
  (`ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`,
  `jupyter-client 8.10.0`, `jupyter-core 5.9.1`, `ipython 9.19.1`), kernel
  `python3` enregistré dans `.venv`. Les notebooks finaux sont exécutés de haut
  en bas avec un véritable kernel Jupyter par
  `uv run python scripts/execute_notebook_kernel.py` :
  `notebooks/assessment_coenergy_final.ipynb` (16 sections, 16/16 cellules code,
  0 erreur, 6 figures PNG) et `notebooks/release/coenergy_m4_final_test_kaggle.ipynb`
  (6/6 cellules code, 0 erreur, mode bloqué). Le rapport historique
  `notebook_execution_report.md` (notebook 13, runner Python) est conservé comme
  preuve antérieure sans réécriture. Voir `notebooks/README.md` et
  `docs/reports/finalization/assessment_notebook_execution_report.json`.
- **Reproductibilité de la finalisation** : environnement provisionné par
  `uv lock --check` et `uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning`
  (stack Jupyter requise ; verrou de protocole non modifié). Aucun entraînement,
  réglage, nouveau seed, GPU ni Optuna. Suite complète :
  `uv run pytest -q` → **530 passed, 4 warnings** (305.29 s) ; Ruff
  `uv run ruff check src tests scripts` → `All checks passed!` ; les scripts
  historiques racine comportent des erreurs de lint préexistantes non masquées
  (voir `docs/reports/finalization/final_delivery_report.md`). Voir
  `docs/reports/finalization/global_project_audit.md`,
  `docs/reports/maintenance/cleanup_inventory.md` et
  `docs/reports/finalization/github_publishability_audit.md`.
- Kaggle (P15) est un environnement complémentaire explicite : mêmes configs,
  seeds, split et normalisation ; checkpoints et `/kaggle/working` sont
  éphémères et doivent être synchronisés avant la fin de session. Voir
  `docs/guides/kaggle_execution.md`.
- Les checkpoints utilisent `torch.load(..., weights_only=False)` : ne charger
  que des checkpoints produits par le projet.
