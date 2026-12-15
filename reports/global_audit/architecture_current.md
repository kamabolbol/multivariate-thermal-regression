# Architecture actuelle — CoEnergy

> Audit en lecture seule. État observé : HEAD `53c6023` sur `baseline-reference`.
> Date : 2026-12-15. Les chemins cités sont relatifs à la racine du dépôt.

## 1. Vue d'ensemble

Le dépôt implémente une chaîne supervisée tabulaire, pas encore une plateforme
ML complète :

```
Batchs/batch_XX.pt
   │ load_batch (pickle) + validate_batch
   ▼
data/processed/features/features_30_v002/
   ├── raw/part-batch_XX.parquet          (34 partitions)
   ├── normalized/part-batch_XX.parquet   (34 partitions)
   ├── manifest.json / normalized_manifest.json
   └── quality/feature_schema.json
   │ ThermalSimulationDataset(source="parquet")
   ▼
features (N, 30) ──► M0 MeanBaseline  (sans paramètres)
                 └─► M1 ThermalModel (MLP 30→64→32)
   │
   ▼
training.experiment.run_training_experiment
   ├── Trainer.fit (epochs, early stopping, checkpoint atomique)
   ├── evaluate_predictions (66 métriques)
   ├── ArtifactWriter.assert_complete
   └── tracking.start_model_run (MLflow file-store)
   │
   ▼
reports/<run_id>/ + checkpoints/ + mlruns/
```

## 2. Couches et frontières

| Couche | Modules | Responsabilité | Frontière observée |
|---|---|---|---|
| Données | `coenergy.data.*` | loader, validation, manifeste, splits, normalisation, dataset lazy | N'importe ni features ni modèles |
| Features | `coenergy.features.*` | contrat `features_30_v002`, extraction vectorisée, pipeline par batch | Dépend de `data.schema` uniquement |
| Modèles | `coenergy.models.*` | contrat commun, registry TOML, factory, M0/M1 | Ne dépend ni du training ni du tracking |
| Entraînement | `coenergy.training.*` | boucle, callbacks, checkpoints, artefacts, expérience | `trainer` sans MLflow (test dédié) |
| Évaluation | `coenergy.evaluation.*` | 66 métriques, résidus, comparaison, canonicalisation | Indépendant de `training` |
| Tracking | `coenergy.tracking` | wrapper MLflow, tags, smoke test | Optionnel, importé par les scripts |
| Qualité | `coenergy.quality.*` | CQAF : 92 règles, inspecteurs, portes | `import coenergy.quality` sans Airflow/Streamlit/MLflow |
| Outils | `coenergy.lineage`, `coenergy.utils` | empreinte Git, sérialisation JSON, environnement | Feuilles |

Vérification : `uv run python scripts/ci_checks.py imports` → tous les imports
critiques OK, aucun import de MLflow/Streamlit/Airflow par le cœur.

## 3. Flux de données détaillé

### 3.1 Ingestion

- `src/coenergy/data/loader.py` : `torch.load(..., weights_only=False)` avec un
  module de compatibilité `thermal_dynamics_sim.utils.data_to_save`. Risque
  pickle assumé et documenté.
- `src/coenergy/data/validation.py` : dimensions, types, labels, NaN/Inf,
  positivité, plages physiques, contrainte `HLC = HLC_mit + HLC_ext`.
- `src/coenergy/data/manifest.py` : SHA-256 par fichier, `aggregate_sha256`
  déterministe, batchs 35–40 marqués `not_run_test_locked` sans inspection.

### 3.2 Features

- `src/coenergy/features/schema.py` : `FeatureSpec` (nom, famille, canal, unité,
  formule, description, cas limite), 30 features, ordre figé. Garde-fou
  `FEATURE_COUNT == 30` à l'import.
- `src/coenergy/features/extraction.py` : opérations tenseur `(n, T)`, aucune
  boucle Python par simulation ; cas limites explicites (série constante,
  corrélation indéfinie, énergie nulle).
- `src/coenergy/features/pipeline.py` : calcul par blocs (`chunk_size=8192`),
  identifiants globaux déterministes, contrôle de finitude avant écriture.

### 3.3 Preprocessing

- `src/coenergy/data/normalization.py` : `StandardScaler.partial_fit` en
  streaming, `fit_on: train_only`, `targets_normalized: false`. Le fichier
  canonique est `data/processed/normalization.json` (sections
  `inputs/targets/features/metadata`).
- `normalization.json` observé : `count` cibles = 1 400 000 (28 batchs × 50 000),
  `count` entrées = 336 000 000 (1,4 M × 240 pas) ; `metadata` porte
  `split=train_only`, `batch_ids=[1..28]`, `n_batches=28`, `n_rows=1 400 000`,
  `seed=42`, `dataset_hash=1a40d2e0…` et `feature_manifest_hash=4718c3a4…`.

### 3.4 Modèles

- `configs/model_registry.toml` : M0 et M1 avec `module` + `class` ; M2–M4
  déclarés sans implémentation.
- `src/coenergy/models/base.py` : contrat `forward(features) ->
  {"HLC", "Hb", "CDT"}`, positivité, reconstruction HLC, métadonnées.
- `src/coenergy/models/mlp.py` : encodeur 30→64→32, têtes softplus, biais
  initiaux ciblant les moyennes.
- `src/coenergy/models/factory.py` : lève `ModelNotImplementedError` pour M2–M4 ;
  M5 n'existe pas.

### 3.5 Entraînement

- `scripts/train_mlp.py` (130 lignes) : arguments + appel à
  `training.experiment.run_training_experiment`.
- `scripts/train_baseline.py` : M0 autonome, liste d'artefacts réduite à 6.
- `src/coenergy/training/experiment.py` : seul module combinant Trainer, MLflow
  et ArtifactWriter ; validation stricte des splits (aucun batch 35–40).
- `src/coenergy/training/artifacts.py` : écriture atomique par répertoire,
  `assert_complete()` avant le tag `artifact_status=complete`.

### 3.6 Évaluation et tracking

- `src/coenergy/evaluation/metrics.py` : 11 métriques × 6 cibles = 66.
- `src/coenergy/evaluation/residuals.py` : CSV de prédictions/résidus écrits en
  `:.6g` (6 chiffres significatifs) — point critique pour CQAF (voir R-06).
- `src/coenergy/tracking.py` : URI relative `mlruns`, `MLFLOW_ALLOW_FILE_STORE`,
  tags Git/Python/torch/GPU/modèle, artefacts par run.

## 4. Qualité (CQAF)

```
coenergy.quality
├── rules.py        92 RuleSpec (66 mandatory)
├── registry.py     enregistrement, overrides
├── config.py       lecture/validation de configs/quality.yaml
├── engine.py       dispatch inspecteurs + agrégation + portes (assess)
├── inspectors/     data, features, dataset, preprocessing, model, mlflow, infrastructure
├── reporting.py    report.json/report.md + history.jsonl
├── cli.py          rules/data/features/dataset/preprocessing/model/mlflow/infrastructure/gate/list/show
└── integrations/   airflow.py, streamlit.py (paresseux, optionnels)
```

Le CQAF est **implémenté et testé** (nombreux tests `tests/test_quality_*.py`),
mais **non branché** : aucun script d'entraînement ne l'appelle, la CI ne
l'exécute pas, et la cible `make quality` est cassée (`exit 2`, sous-commande
obligatoire). Voir R-01.

## 5. CI/CD

| Workflow | Déclencheur | Contenu | État observé |
|---|---|---|---|
| `ci.yml` | push/PR `main`, `baseline-reference` | uv sync, torch CPU, ruff check/format, `ci_checks configs/imports/integrity`, pytest + junit | Vert (runs documentés) |
| `ml-validation.yml` | push/PR + manuel | `ci_checks configs/manifest/integrity`, puis MLflow lecture seule **si secret** | Bloc MLflow `skipped` |
| `cd.yml` | manuel | `verify_release.py`, bundle, publication production | Jamais exécuté sur GitHub |

## 6. Ce qui n'existe pas (à ne pas confondre avec l'existant)

- Pas de M2/M3/M4 implémenté, pas de M5.
- Pas de serving, pas d'API, pas d'orchestrateur, pas de monitoring continu.
- Pas d'évaluation sur le test 35–40.
- Pas d'outil de typage statique, pas de mesure de couverture.
- Pas de validation MLflow distante exécutée, pas de release GitHub produite.
- Pas de politique de dérive ni de réentraînement automatisé.

## 7. Écarts documentation ↔ code

| Affirmation | Réalité observée |
|---|---|
| `docs/cqaf.md` : « CI: NOT FOUND », « aucun modèle réel » | `.github/workflows/` existe ; M0/M1 exécutés |
| `reports/cqaf_implementation_2026-12-11.md` : CI absente | CI présente et verte depuis `c4ff627` |
| `configs/experiment.yaml` : 12 artefacts obligatoires | M0 n'en exige que 6 (`scripts/train_baseline.py:38-45`) |
| `docs/reproducibility.md` : run reproductible | run de référence produit sur arbre sale (`git_dirty=true`) |

Ces écarts sont des risques documentaires, pas des preuves de dysfonctionnement
du code : chaque affirmation a été confrontée au dépôt.
