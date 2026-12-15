# Inventaire des preuves — audit global CoEnergy

> Chaque ligne associe une affirmation à une preuve vérifiable, la commande
> exécutée et le résultat observé. Les statuts utilisent le vocabulaire imposé :
> IMPLEMENTED, TESTED, VALIDATED, CONFIGURED, PLANNED, FAILED, NOT_VERIFIED.
> Audit strictement en lecture seule ; aucun batch 35–40 chargé.

## 1. État du dépôt

| Affirmation | Statut | Preuve | Commande | Résultat |
|---|---|---|---|---|
| HEAD sur `baseline-reference` | VALIDATED | `git rev-parse HEAD` | `git rev-parse HEAD && git branch --show-current` | `53c6023…`, `baseline-reference` |
| `main` absente du remote | VALIDATED | `git ls-remote --heads origin` | idem | seul `baseline-reference` |
| Arbre propre hors `plannn` | VALIDATED | `git status --porcelain` | idem | `?? plannn` uniquement |
| Rapport de run ignoré par Git | VALIDATED | `.gitignore:52` | `git check-ignore -v reports/<run_id>` | correspondance ligne 52 |
| Dépôt sans binaire interdit versionné | TESTED | `scripts/ci_checks.py integrity` | `uv run python scripts/ci_checks.py integrity` | OK |

## 2. Données

| Affirmation | Statut | Preuve | Commande | Résultat |
|---|---|---|---|---|
| 40 batchs, 34 inspectés, 1,7 M simulations | VALIDATED | `data/manifests/dataset_manifest.json` | script Python de lecture du manifeste | `n_batches_listed=40`, `n_batches_inspected=34`, `n_simulations_inspected=1700000` |
| Batchs 35–40 non inspectés | VALIDATED | même manifeste | idem | `validation_status=not_run_test_locked`, `inspected=false`, `n_simulations=null` |
| Hash dataset | VALIDATED | manifeste + `configs/baseline_reference.json` | `python` comparaison `aggregate_sha256` | `1a40d2e0…` identique |
| Aucun batch invalide | VALIDATED | manifeste | idem | liste `invalid` vide |
| 240 pas de temps | VALIDATED | manifeste | idem | `n_timesteps=240` |
| Features matérialisées 34 partitions / 1,7 M | VALIDATED | `data/processed/features/features_30_v002/manifest.json` | lecture JSON | `n_partitions=34`, `n_rows=1700000`, `aggregate_sha256=5b3879f1…` |
| Pas de fuite test | TESTED | `tests/test_phase2_no_test_leak.py` | `uv run pytest -q` | 294 passed |
| Loader pickle non sécurisé | IMPLEMENTED (risque assumé) | `src/coenergy/data/loader.py` | lecture | `torch.load(weights_only=False)` documenté |

## 3. Features et preprocessing

| Affirmation | Statut | Preuve | Commande | Résultat |
|---|---|---|---|---|
| Contrat 30 features exécutable | VALIDATED | `src/coenergy/features/schema.py` | import + test | `FEATURE_COUNT=30`, test dédié |
| Features sans NaN/Inf/constantes | VALIDATED | `reports/sprint2/quality_report.md` | lecture | 0 / 0 / 0 sur 1,7 M |
| Features redondantes conservées | VALIDATED | même rapport | lecture | 7 paires `|r| ≥ 0,95`, dont `U__max`/`U__q75` = 1,0000 |
| Corrélation features/cibles faible | VALIDATED | même rapport | lecture | max `|r| = 0,0892` (`T_int__final` vs `tau_inf`) |
| Normalisation train-only | VALIDATED | `data/processed/normalization.json` | lecture | `count=1 400 000` cibles, `train_only` |
| Hash normalisation | VALIDATED | `configs/baseline_reference.json` | `sha256sum` | `62999c06…` identique |
| Test d'absence de fuite | TESTED | `tests/test_normalization.py:64` | `uv run pytest` | passé |
| Cibles non normalisées | VALIDATED | `normalization.json` | lecture | `targets_normalized=false` |

## 4. Modèles et science

| Affirmation | Statut | Preuve | Commande | Résultat |
|---|---|---|---|---|
| M0 et M1 implémentés | VALIDATED | `configs/model_registry.toml`, `src/coenergy/models/` | lecture + tests | `MeanBaseline`, `ThermalModel` |
| M2–M4 non implémentés | VALIDATED | `src/coenergy/models/factory.py` | test `test_declared_but_unimplemented_models_fail_explicitly` | `ModelNotImplementedError` |
| M1 exécuté, 66 métriques | VALIDATED | `reports/5d0dcf59…/metrics.json` | script | 66 clés |
| M1 best epoch 99 | VALIDATED | `reports/5d0dcf59…/evaluation_summary.json` | lecture | `best_epoch=99`, `best_val_loss=1.173206199760437` |
| M0 sans checkpoint | VALIDATED | `configs/baseline_reference.json` | lecture | `checkpoint_status=not_applicable` |
| Hash checkpoint M1 | VALIDATED | manifeste | `sha256sum` | `72537609…` identique |
| Non-régression M1/M0 vs historiques | VALIDATED | métriques locales | script comparaison | 48 métriques communes, `max_abs_delta=0.0` pour chaque couple |
| Cohérence HLC au niveau modèle | VALIDATED | `evaluation_summary.json` | lecture | `max_abs_error=1.52587890625e-05`, `violation_rate=0.0`, `ok=true` |
| Performance M1 vs M0 | VALIDATED | `metrics.json` | script | M1 meilleur sur les 6 cibles ; R² 0,0686–0,5284 |
| Test jamais évalué | VALIDATED | `evaluation_summary.json`, tags | lecture | `test_used=false`, `test_batches_used=false` |
| Run produit sur arbre sale | VALIDATED | `lineage.json`, `configs/baseline_reference.json` | lecture | `git_dirty=true`, `n_dirty_files=80`, commit `6734a17` |

## 5. MLflow

| Affirmation | Statut | Preuve | Commande | Résultat |
|---|---|---|---|---|
| 16 artefacts M1 | VALIDATED | `mlruns/640571743299727653/5d0dcf59…/artifacts` | `find` | 16 fichiers |
| 6 artefacts M0 | VALIDATED | `mlruns/735640718809531063/1975f37c…/artifacts` | `find` | 6 fichiers |
| Tags de référence présents | VALIDATED | `tags/` du run M1 | lecture | `reference`, `frozen_at`, `n_metrics=66`, `regression_check=passed`, `batch_size=256` |
| Batch 256 canonique | VALIDATED | `configs/training.yaml`, tag | lecture | 256 |
| Store relatif | VALIDATED | `configs/mlflow.yaml` | lecture | `tracking_uri: "mlruns"` |
| Expérience `mlruns/1` corrompue | FAILED (non bloquant) | `mlruns/1/meta.yaml` absent | `mlflow` search | `Malformed experiment '1'` |
| Validation MLflow distante | NOT_VERIFIED | `.github/workflows/ml-validation.yml` | lecture | job conditionnel, secret absent → skipped |
| M0 taggé complet avec 6 artefacts | FAILED (incohérence) | `tags/artifact_status` + `scripts/train_baseline.py:38-45` | lecture | `complete` vs 12 exigés par le projet |

## 6. CQAF

| Affirmation | Statut | Preuve | Commande | Résultat |
|---|---|---|---|---|
| 92 règles, 66 obligatoires | VALIDATED | `src/coenergy/quality/rules.py` | script `RULE_SPECS` | 92 / 66 |
| Sévérités | VALIDATED | idem | idem | CRITICAL 32, HIGH 38, MEDIUM 15, LOW 7 |
| Domaines | VALIDATED | idem | idem | MLFLOW 18, FEATURE 15, MODEL 14, DATASET 12, INFRA 12, DATA 11, PREPROCESSING 10 |
| Inspecteurs et portes | IMPLEMENTED + TESTED | `src/coenergy/quality/`, `tests/test_quality_*.py` | `pytest` | 294 passed (dont tests qualité) |
| Inspection M1 réelle | FAILED (faux positif) | rapport CQAF généré en mémoire | script `QualityEngine.model(...)` | `FAIL`, score 78,95, `ML-008` et `ML-009` |
| Cause du FAIL | VALIDATED | `residuals.py:90-91` (`:.6g`) | script | écart max 0,001, taux 8,16 % > 1e-6 |
| Intégration pipeline | FAILED | scripts d'entraînement, `ci.yml` | `grep` | aucun appel |
| Cible `make quality` | FAILED | `Makefile:79-80`, `cli.py:31` | exécution | exit 2, sous-commande requise |
| Seuils provisoires | CONFIGURED (non calibrés) | `configs/quality.yaml` | lecture | mention `provisional`, `min_r2=0.0` |
| Documentation CQAF à jour | FAILED | `docs/cqaf.md`, rapport du 11/12 | lecture | « CI: NOT FOUND », « aucun modèle réel » |

## 7. Tests et CI/CD

| Affirmation | Statut | Preuve | Commande | Résultat |
|---|---|---|---|---|
| 294 tests locaux | VALIDATED | `tests/` | `uv run pytest -q` | `294 passed in 30.74s` |
| Clone propre sans dataset | VALIDATED | rapport CI/CD | `pytest` en clone | 275 passed, 19 skipped, 0 failed (documenté) |
| Ruff check/format | VALIDATED | `pyproject.toml` | `uv run ruff check` / `format --check` | OK / 118 fichiers formatés |
| `ci_checks configs` | VALIDATED | `scripts/ci_checks.py` | exécution | OK, batch 256, hyperparamètres inchangés |
| `ci_checks imports` | VALIDATED | idem | exécution | OK, pas de MLflow/Streamlit/Airflow dans le cœur |
| `ci_checks integrity` | VALIDATED | idem | exécution | OK, test verrouillé, aucun binaire |
| Workflows GitHub verts | VALIDATED (documenté) | `reports/ci_cd_implementation_2026-12-13.md` | lecture | runs `49168459918`, `49168459873` sur `53c6023` |
| CD exécutée | NOT_VERIFIED | `.github/workflows/cd.yml` | lecture | jamais exécutée sur GitHub |
| Bundle de release local | TESTED | `scripts/verify_release.py` | exécution documentée | bundle M1 OK |
| Typage statique | PLANNED | `pyproject.toml` | `grep` | aucun mypy/pyright |
| Couverture | PLANNED | idem | `grep` | aucune mesure |

## 8. Reproductibilité

| Affirmation | Statut | Preuve | Commande | Résultat |
|---|---|---|---|---|
| Dépendances verrouillées | VALIDATED | `uv.lock`, `pyproject.toml` | lecture | présents |
| Python épinglé | VALIDATED | `.python-version`, `requires-python` | lecture | 3.12 |
| Graines fixées | IMPLEMENTED | `src/coenergy/training/seeding.py` | lecture + tests | oui |
| Déterminisme strict GPU | NOT_VERIFIED | `seeding.py` | lecture | `warn_only=True` |
| Baseline reconstruisible depuis un commit | FAILED | `lineage.json` | lecture | arbre sale, 80 fichiers |
| Hashes des artefacts | VALIDATED | manifeste | `sha256sum` | metrics M0/M1, checkpoint M1, normalisation, dataset OK |

## 9. Vérifications impossibles

| Élément | Raison | Conséquence |
|---|---|---|
| Validation MLflow distante | secret `MLFLOW_TRACKING_URI` absent | job `skipped`, non présenté comme succès |
| CD sur GitHub | même secret + approbation production non configurée | chemin de release non prouvé |
| API GitHub détaillée | `gh` CLI absent | statuts CI repris des rapports, pas re-interrogés |
| Reproductibilité bit-à-bit du run M1 | arbre sale + GPU | non démontrable depuis un commit |
| Batchs 35–40 | interdiction d'accès | aucune statistique test |
