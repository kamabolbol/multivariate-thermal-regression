# Architecture CoEnergy

> État : branche `refactor/architecture-ml-platform` — décembre 2026.
> Ce document décrit l'architecture **cible atteinte** du refactoring : packages,
> frontières et flux de données. Il ne remplace pas les contrats scientifiques,
> qui restent la référence.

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
| `coenergy.models` | Contrat commun, registry TOML, factory, M0/M1 | `models.build_model` |
| `coenergy.training` | Boucle, callbacks, checkpoints, artefacts, expérience | `training.experiment` |
| `coenergy.evaluation` | 66 métriques, résidus, comparaison | `evaluation.evaluate_predictions` |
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

`configs/model_registry.toml` déclare M0–M4. Un modèle sans `module`/`class`
est **déclaré mais non implémenté** : la factory lève
`ModelNotImplementedError`, elle n'invente rien.

Contrat commun (`models.base`) :

- `forward(features) -> {"HLC": (N,1), "Hb": (N,2), "CDT": (N,3)}` ;
- sorties positives en unités physiques ;
- `HLC == Hb[:,0] + Hb[:,1]` à `1e-5` près ;
- `architecture_config() -> dict`.

Seuls M0 (`MeanBaseline`) et M1 (`ThermalModel`) sont implémentés. M5 n'existe
pas.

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
