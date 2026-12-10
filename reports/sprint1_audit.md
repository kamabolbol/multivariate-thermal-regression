# Sprint 1 — Rapport d'audit et de validation

**Date** : 2026-12-10
**Périmètre** : fondations logicielles et scientifiques (Git, configuration,
manifeste de données, tests, MLflow).
**Hors périmètre** : feature engineering, modélisation, évaluation (sprints 2+).

---

## 1. Constats d'audit (avant intervention)

| # | Constat | Gravité | Preuve |
|---|---|---|---|
| 1 | Aucun dépôt Git | Critique | `fatal: not a git repository` |
| 2 | 5 configurations YAML sur 7 lues par aucun module | Élevée | `grep yaml src/` → seul `mlflow.yaml` lu |
| 3 | Aucun manifeste ni hash de données | Élevée | `data/manifests/` inexistant |
| 4 | `.gitignore` excluait `reports/` (livrables non versionnables) | Moyenne | ancien `.gitignore` |
| 5 | Aucun test de fichier corrompu, de type inattendu ou de budget mémoire | Moyenne | `tests/` : 20 tests, aucune de ces branches |
| 6 | `scripts/test_mlflow.py` polluait le **vrai** store et ne vérifiait pas la restitution | Moyenne | script sans nettoyage, run `TEST_config_validation` |
| 7 | `src/coenergy/tracking.py.bak` résiduel, non ignoré | Faible | 704 octets |
| 8 | README annonçait 4 modules vides (`dataset`, `features`, `models`, `training`) | Moyenne | comparaison README / arborescence |
| 9 | `experiment.yaml` dupliquait URI et noms d'expériences avec `mlflow.yaml`, avec un URI **relatif** incohérent | Moyenne | `uri: file:./mlruns` |

**Ce qui a été conservé sans modification de fond** : `schema.py`, `loader.py`,
`validation.py` (fonctionnels et testés), `model_registry.toml`, `mlflow.yaml`.

---

## 2. Actions réalisées

### Lot A — Configuration centralisée

- Création de `src/coenergy/config.py` : lecture YAML typée (dataclasses
  gelées), validation par fichier, puis **validation de cohérence
  inter-fichiers** (`validate_consistency`).
- Contrôles bloquants ajoutés :
  - dimensions et labels identiques à `schema.py` ;
  - splits identiques à `TRAIN/VAL/TEST_BATCHES` et disjoints ;
  - `test_used_in_sprint_1` interdit ;
  - `model.input_dim == features.feature_count` ;
  - `model.output_order == TARGET_LABELS` ;
  - `training.seed == DEFAULT_SEED` ;
  - URI de tracking absolu `file:///…` ;
  - noms d'expériences uniques ;
  - `loss.weights` limité à `{HLC, Hb, CDT}`.
- `tracking.py` ne lit plus aucun YAML : il passe par `config.py`.
- `configs/experiment.yaml` : suppression de la duplication
  (`tracking.source: configs/mlflow.yaml` au lieu d'un URI et de noms recopiés).

### Lot B — Manifeste de données

- Création de `src/coenergy/data/manifest.py` :
  - `sha256_file` (lecture par blocs, mémoire constante) ;
  - `describe_batch` (fichier + hash + contenu si autorisé) ;
  - `build_dataset_manifest` / `write_manifest` / `load_manifest` ;
  - `aggregate_sha256` déterministe et indépendant de l'ordre ;
  - `verify_manifest` (existence, taille, hash optionnel).
- **Verrou de test respecté** : les batchs 35–40 sont enregistrés avec
  `validation_status = "not_run_test_locked"` et des dimensions à `null`.
  Aucune métadonnée n'est inventée.
- Création de `scripts/build_dataset_manifest.py` (génération et vérification).

### Lot C — Smoke test MLflow

- Ajout de `tracking.run_smoke_test()` : crée une expérience, un run, un
  paramètre, une métrique, un tag et un artefact, puis **relit** chaque valeur
  et **nettoie** le run et l'expérience.
- Par défaut, le test s'exécute dans un **répertoire temporaire** : le store
  du projet n'est jamais touché.
- Remplacement de `scripts/test_mlflow.py` (polluant) par
  `scripts/mlflow_smoke_test.py`.
- Ajout d'un garde-fou : les tags `mlflow.*` fournis via `extra_tags` sont
  refusés (en plus des tags du registre et d'environnement).

### Lot D — Tests

Nouveaux fichiers :

| Fichier | Contenu |
|---|---|
| `tests/test_config.py` | chargement, cohérence, YAML absent/invalide, divergences |
| `tests/test_manifest.py` | SHA-256, verrou test, inspection, aller-retour JSON, vérification |
| `tests/test_loader_robustness.py` | fichier corrompu, objet inattendu, batch absent, budget mémoire |
| `tests/test_tracking_smoke.py` | smoke test, isolation du store, séparation des expériences, tags refusés |

### Lot E — Hygiène et outillage

- `.gitignore` réécrit : exclusion des données lourdes, artefacts, caches,
  secrets, `*.bak` ; **`reports/` redevient versionnable**.
- `Makefile` : `install`, `test`, `lint`, `format`, `check`, `manifest`,
  `manifest-verify`, `mlflow-smoke`, `mlflow-ui`, `clean`.
- `README.md` réécrit pour décrire l'état **réel**.
- Suppression de `src/coenergy/tracking.py.bak` et de
  `scripts/test_mlflow.py` (remplacé).
- Dépôt Git initialisé (`main`).

---

## 3. Preuves de validation (exécutions réelles)

### 3.1 Tests

```
$ uv run pytest -q
.......................................................                  [100%]
55 passed in 5.93s
```

Progression : **20 → 55 tests**, sans régression (les 20 tests d'origine passent
toujours).

### 3.2 Lint / format

```
$ uv run ruff check src tests scripts
All checks passed!

$ uv run ruff format --check src tests scripts
22 files already formatted
```

### 3.3 Manifeste

```
$ uv run python scripts/build_dataset_manifest.py
Manifeste écrit : data/manifests/dataset_manifest.json
  dataset_version  : v001
  batchs listés    : 40
  batchs inspectés : 34
  simulations      : 1 700 000
  verrouillés      : 6
  invalides        : 0
  aggregate_sha256 : 1a40d2e0ef7712f20db071b4b0314f0b7556f9ed532df2ecb927dc0f42518653
```

```
$ uv run python scripts/build_dataset_manifest.py --verify --check-hashes
Manifeste conforme : 40 batchs.        # taille + SHA-256 recalculés
```

### 3.4 Smoke test MLflow

```
$ uv run python scripts/mlflow_smoke_test.py
{
  "tracking_uri": "file:///tmp/coenergy_mlflow_smoke_y9ae4bh4",
  "run_id": "b493ab6cc4b447ffb5a08d44fde4512c",
  "checks": {
    "experiment_created": true,
    "param_retrieved": true,
    "metric_retrieved": true,
    "tag_retrieved": true,
    "artifact_retrieved": true
  }
}
Smoke test MLflow : OK
```

### 3.5 Store MLflow du projet — inchangé

```
expériences : 5
  CoEnergy_Sprint1_Baselines        runs=0
  CoEnergy_Sprint1_MLP              runs=0
  CoEnergy_Sprint2_DeepLearning     runs=0
  CoEnergy_Sprint3_FinalEvaluation  runs=0
  sprint1_baselines                 runs=0
taille : 52K
```

Le smoke test n'a créé aucun run dans le store réel.

### 3.6 Dépôt Git

```
50 fichiers indexés, plus gros fichier : 1,3 Mo (figure PNG)
aucun .pt / .venv / mlruns / Batchs indexé
```

---

## 4. Décisions techniques

| Décision | Justification |
|---|---|
| `config.py` unique, dataclasses gelées + `lru_cache` | une seule source de vérité, échec au démarrage plutôt que run faux |
| Validation de cohérence inter-fichiers | supprime la classe de bugs « YAML décoratif » |
| `experiment.yaml` pointe vers `mlflow.yaml` | supprime la duplication URI/expériences |
| Manifeste JSON (pas de base) | diff-able, versionnable, sans dépendance |
| Batchs de test non inspectés | respect strict du verrou 35–40 ; pas d'invention |
| Smoke test en store temporaire | ne pollue jamais le store de preuve |
| `mlflow.*` refusés dans `extra_tags` | protège les tags réservés |
| Suppression de `.bak` et de l'ancien script | élimine les duplications et la pollution |
| `reports/` versionné, `*.csv`/`*.parquet` ignorés | traçabilité des livrables sans binaire lourd |

---

## 5. Risques résiduels

| Risque | Statut | Mitigation prévue |
|---|---|---|
| `torch.load(weights_only=False)` | **accepté** (données de confiance) | SHA-256 dans le manifeste ; provenance documentée |
| Expérience MLflow orpheline `sprint1_baselines` | **ouvert** | suppression après accord explicite |
| Pas de test de reproductibilité bout-en-bout | ouvert | sprint 3/4 (deux runs → mêmes métriques) |
| `num_workers: 0` dans `training.yaml` | à revoir au sprint 3 | benchmark DataLoader |
| Pas de CI | ouvert | non bloquant pour la deadline |

---

## 6. Critères d'acceptation du Sprint 1

| Critère | État | Preuve |
|---|---|---|
| Installation reproductible | ✅ | `uv.lock`, Python 3.12 épinglé, `make install` |
| Données identifiables | ✅ | `dataset_manifest.json`, 40 SHA-256, hash agrégé |
| Batchs chargeables indépendamment | ✅ | `load_batch`, tests, budget mémoire < 150 Mio |
| Tests passent | ✅ | 55/55 en 5,93 s |
| MLflow enregistre et restitue | ✅ | smoke test 5/5, store projet inchangé |
| Aucune régression | ✅ | 20 tests d'origine toujours verts |
| Code versionné | ✅ | dépôt Git, commit initial |

---

## 7. Reste à faire (Sprint 2)

1. `dataset.py` (`Dataset` / `DataLoader`) et normalisation ajustée sur le train.
2. Extraction des 30 features déclarées dans `configs/features.yaml`.
3. Persistance Parquet versionnée + statistiques de qualité.
4. Expérience MLflow dédiée au pipeline de features.
5. Étude d'identifiabilité (`tau_b` vs `tau_inf`, r ≈ 0,996).
