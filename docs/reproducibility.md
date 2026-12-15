# Reproductibilité

## 1. Environnement

- Python **3.12** épinglé (`.python-version`), dépendances verrouillées par
  `uv.lock`.
- `uv sync --all-groups` installe l'environnement complet.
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

`best_model.pt` et `last_model.pt` sont persistés, mais il n'existe pas encore
de reprise d'entraînement (`--resume`) : les checkpoints ne contiennent ni
l'état RNG/générateur du dataset ni l'état complet de l'early stopping et de
l'historique. Une réexécution repart de l'epoch 1 avec la graine configurée.

## 3. Données et normalisation

- Splits verrouillés : train **1–28**, validation **29–34**, test **35–40**.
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
| `environment.json` | versions, matériel, RAM, tags Git |
| `lineage.json` | commit, branche, propreté, SHA-256 du diff |
| `git_diff.patch` | diff complet si l'arbre était sale |
| `metrics.json` | 66 métriques de validation |
| `training_history.csv` | une ligne par epoch |
| `validation_predictions.csv` | vérité / prédiction par cible |
| `validation_residuals.csv` | résidus signés par cible |
| `best_model.pt` | checkpoint complet (modèle, optimiseur, config) |
| `training_curves.png` | courbes train/val |

Un artefact manquant fait échouer le run (`ArtifactError`) : un run incomplet
n'est jamais marqué `SUCCESS`.

## 5. MLflow

- Store de référence : `mlruns/` à la racine du dépôt (non versionné).
- `configs/mlflow.yaml` utilise un chemin **relatif** (`mlruns`), résolu contre
  la racine du projet ; un URI `file:///…` absolu reste accepté.
- MLflow 3 exige `MLFLOW_ALLOW_FILE_STORE=true` : la variable est posée dans
  `coenergy.tracking` avant toute création de store.
- `scripts/mlflow_smoke_test.py` vérifie l'enregistrement **et** la restitution
  dans un store temporaire ; il ne touche jamais `mlruns/`.

## 6. Sans dataset complet

Les tests qui nécessitent `Batchs/` ou les partitions matérialisées sont
explicitement ignorés si ces fichiers sont absents (`pytest.skip`). La CI ne
télécharge ni dataset, ni GPU, et n'exécute jamais le jeu de test verrouillé.

Commandes :

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
```

## 7. Limites connues

- Les seuils `max_p99_*` / `max_residual_std_*` de `configs/quality.yaml` sont
  provisoires et non bloquants.
- Deux backends MLflow ont coexisté historiquement (`mlruns/` et `mlflow.db`) ;
  `mlflow.db*` est désormais ignoré et le store de référence est `mlruns/`.
- M2 (CNN1D sur séries brutes) est implémenté ; M3–M4 restent non implémentés
  et exigeront une décision scientifique explicite.
- Les checkpoints utilisent `torch.load(..., weights_only=False)` : ne charger
  que des checkpoints produits par le projet.
