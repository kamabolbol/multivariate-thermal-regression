# Architecture CoEnergy

> État : branche `experiment/m2-cnn1d-kaggle` — décembre 2026.
> Ce document décrit l'architecture **cible atteinte** du refactoring : packages,
> frontières et flux de données. Il ne remplace pas les contrats scientifiques,
> qui restent la référence. Voir aussi `docs/reports/finalization/architecture_documentation.md`.

## 1. Principe directeur

Une seule responsabilité par module, un seul sens de dépendance :

```
data ──► features ──► models ──► training ──► scripts
                         │           │
                         └──► evaluation ◄──┘
                                 │
                             tracking (optionnel)
```

`evaluation` ne dépend ni de `training` ni du tracking. `training.trainer` ne
dépend pas de MLflow. Les scripts ne contiennent aucune logique métier : ils
lisent les arguments, appliquent des overrides explicites et appellent le
moteur.

## 2. Packages

| Package | Rôle | Point d'entrée |
|---|---|---|
| `coenergy.data` | I/O Parquet, manifestes, normalisation, dataset lazy | `data.paths`, `data.torch_dataset` |
| `coenergy.features` | Contrat des 30 features, calcul batch par batch | `features.schema` |
| `coenergy.models` | Contrat commun, registry TOML, factory, M0–M5 | `models.build_model` |
| `coenergy.training` | Boucle, callbacks, checkpoints, artefacts, expériences séries | `training.experiment`, `training.series_experiment` |
| `coenergy.evaluation` | 66 métriques, résidus, comparaison, Mission 2 A–J, release M4, garde P14 | `evaluation.metrics`, `evaluation.mission2_complete`, `evaluation.release_m4` |
| `coenergy.tracking` | Wrapper MLflow, tags, smoke test | `tracking.start_model_run` |
| `coenergy.quality` | CQAF lecture seule, règles et portes | `coenergy.quality.QualityEngine` |
| `coenergy.lineage` | Empreinte Git et diff | `lineage.git_snapshot` |
| `coenergy.utils` | Sérialisation JSON, environnement | `utils.serialization` |

### Modules feuilles

- `data.paths` : unique source des chemins canoniques. Aucun cycle d'import.
- `data.schema` : contrat des cibles, splits, `OUTPUT_SLICES`.
- `models.registry` : unique parseur de `configs/model_registry.toml`.

## 3. Chargement des données

```
Batchs/batch_XX.pt
   │  (loader)
   ▼
data/processed/features/features_30_v002/
   ├── raw/part-batch_XX.parquet
   ├── normalized/part-batch_XX.parquet
   └── quality/feature_schema.json
   │
   ▼ ThermalSimulationDataset(source="parquet"|"pt")
batch = {features (N,30), targets (6), targets_physical (6)}
```

- Itération **par partitions** : aucune concaténation de toutes les simulations.
- Cache mémoire d'une seule partition.
- La normalisation est un artefact canonique unique
  (`data/processed/normalization.json`), ajusté sur le train uniquement.

## 4. Modèles

`configs/model_registry.toml` déclare M0–M4 ; `configs/model_registry_extensions/m5_lstm.toml` ajoute M5 sans modifier le fichier verrouillé. Un modèle sans `module`/`class` est **déclaré mais non implémenté** : la factory lève `ModelNotImplementedError`, elle n'invente rien.

Contrat commun (`models.base`) :

- `forward(features) -> {"HLC": (N,1), "Hb": (N,2), "CDT": (N,3)}` ;
- sorties positives en unités physiques ;
- `HLC == Hb[:,0] + Hb[:,1]` à `1e-5` près ;
- `architecture_config() -> dict`.

Modèles implémentés : M0 `MeanBaseline`, M1 `ThermalModel` (MLP features 30), M2 `ThermalCNN1D`, M3 `ThermalGRU`, M4 `ThermalCNNGru` (hybride layout `NCT`, 19 557 paramètres), M5 `ThermalLSTM`. Détail : `docs/model_card.md`.

## 4bis. Release M4 et garde du test

- `evaluation.release_m4` vérifie les artefacts gelés M4, recalcule les métriques internes, construit le bundle d'inférence, exécute un smoke test synthétique déterministe, définit le plan d'évaluation final préspécifié et détecte les conflits de définition demandé/réel.
- `evaluation.final_test_guard` expose `P14_ACCESS_IMPLEMENTED=false` et refuse systématiquement tout accès aux batches 35–40 (`FinalTestAccessError`), même avec un payload d'autorisation. Aucun mécanisme de déverrouillage officiel n'est implémenté (G07 `FAIL`).
- Le manifeste `configs/releases/coenergy_m4_release_v001.json` fige le candidat M4 (`CANDIDATE_FROZEN`) avec `release_status=BLOCKED`, `test_status=NOT_EXECUTED_BLOCKED` et deux conflits bloquants (`CANDIDATE_INPUT_MISMATCH`, `CANDIDATE_OUTPUT_ORDER_MISMATCH`).
- Les notebooks finaux sont `notebooks/assessment_coenergy_final.ipynb` (**16 sections**, exécuté réellement avec un véritable kernel Jupyter `ipykernel` via `scripts/execute_notebook_kernel.py`) et `notebooks/release/coenergy_m4_final_test_kaggle.ipynb` (release Kaggle distinct, bloqué et idempotent tant que l'autorisation n'est pas valide, 6/6 cellules code exécutées par le même kernel).
- La stack Jupyter (`ipykernel`, `nbclient`, `nbconvert`, `nbformat`, `jupyter-client`, `jupyter-core`) est provisionnée dans `.venv` via le groupe `notebook` de `pyproject.toml`/`uv.lock` ; le kernel `python3` est disponible (`uv run python -m jupyter kernelspec list`). Le verrou de protocole, le split et les historiques restent inchangés.

## 5. Entraînement

```
scripts/train_mlp.py
   └── training.experiment.run_training_experiment
          ├── validation des splits (aucun batch 35–40)
          ├── build_model + optimizer + scheduler + loss
          ├── Trainer.fit
          │      ├── train_one_epoch
          │      ├── validate_loss
          │      ├── EarlyStopping / callbacks
          │      └── checkpoint.save_checkpoint (atomique)
          ├── evaluate_predictions
          └── ArtifactWriter (liste mandatory_artifacts vérifiée)
```

Un run est marqué `artifact_status=complete` uniquement si tous les artefacts
obligatoires existent. Sinon `ArtifactError` interrompt le run.

## 6. Évaluation

`evaluation.metrics` contient l'unique implémentation des 11 métriques ×
6 cibles = 66 valeurs. `training.metrics` ne fait que réexporter pour
compatibilité. Le CQAF consomme `evaluation.evaluate_all` et
`evaluation.comparison.compare_models` : il ne réimplémente aucune métrique.

## 7. Tracking

- URI résolue depuis `configs/mlflow.yaml`, portable : `mlruns` est interprété
  relativement à la racine du dépôt (ou un URI `file:///…` absolu reste accepté).
- Tags d'environnement (Git, Python, torch, CUDA) automatiques.
- `lineage.json` + `git_diff.patch` archivés dans le run.
- Un seul store de référence par projet (`mlruns/`), jamais versionné.

## 8. Ce qui a été supprimé

- Imports locaux créateurs de cycles dans `data.manifest`.
- Duplication du parseur de registre entre `tracking` et `models.registry`.
- Duplication de `save_checkpoint`/`load_checkpoint` entre `loop` et
  `checkpoint`.
- `compare_models` et la canonicalisation des prédictions dans l'inspecteur
  CQAF (déplacés dans `evaluation`).
- Orchestration monolithique de `scripts/train_mlp.py` (741 → ~150 lignes).
