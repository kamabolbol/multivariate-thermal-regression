# Validation CI GitHub — Phase D

- **Date** : 2026-12-20
- **Statut** : `PASS` pour la validation statique/YAML et le dry-run local ; **`NOT_EXECUTED`** pour l'exécution réelle sur GitHub Actions (aucun staging/commit/push).

## 1. Modifications des workflows

### `.github/workflows/ci.yml`

- Déclencheurs conservés `main`, `baseline-reference`, ajout de `experiment/m2-cnn1d-kaggle` en `push`/`pull_request` et ajout de `workflow_dispatch`.
- `uv sync --locked --no-install-package torch --extra explain-captum --extra explain-shap` pour installer les extras requis par les tests d'explicabilité sans télécharger le wheel CUDA.
- Installation CPU : `uv pip install --python .venv/bin/python "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu`.
- Tous les `uv run` passent en `uv run --no-sync` après synchronisation explicite, afin de ne pas resynchroniser/retirer les extras ni le torch CPU.
- **Ruff format** : étape `ruff format --check` retirée des gates (décision validée `PRESERVE`) avec commentaire explicite ; **`ruff check src tests scripts`** conservé. Aucun fichier reformaté ; 70 fichiers restent non conformes au formatage (dette documentée).

### `.github/workflows/ml-validation.yml`

- Ajout de la branche `experiment/m2-cnn1d-kaggle` aux triggers push/PR ; `workflow_dispatch` déjà présent.
- `uv run --no-sync` et torch CPU ciblé ; pas de changement de politique MLflow (lecture seule conditionnée au secret).

### `.github/workflows/cd.yml`

- `workflow_dispatch` et protection production conservés ; aucune publication automatique ajoutée.
- `uv run --no-sync python scripts/verify_release.py` après synchronisation sans torch ; secret `MLFLOW_TRACKING_URI` et approbation humaine inchangés.

## 2. Contrôles exécutés

| Contrôle | Résultat |
|---|---|
| Parsing YAML des 3 workflows (`yaml.safe_load`) | `PASS` — jobs lus : `ci.yml: tests` ; `cd.yml: package, publish` ; `ml-validation.yml: reference-manifest, mlflow-availability, mlflow-readonly` |
| Triggers relus | `PASS` — branche expérimentale couverte par CI/ML Validation ; CD en `workflow_dispatch` uniquement |
| `uv lock --check` | `PASS` — `Resolved 177 packages` |
| `uv sync --locked --offline --dry-run --no-install-package torch --extra explain-captum --extra explain-shap` | `PASS` — lock accepté, extras résolus ; le dry-run local signale qu'il retirerait `optuna/colorlog/torch` car non demandés par cette commande (aucune action réelle) |
| `uv run --offline ruff check --no-cache src tests scripts` | `PASS` — `All checks passed!` |
| `ruff format --check src tests scripts` | `WARNING` — 70 fichiers seraient reformatés, 148 déjà formatés ; non gate depuis Phase D |
| Tests ciblés sans accès `Batchs/` (`test_cnn_gru_model.py`, `test_release_m4.py`, `test_final_test_guard.py`, `test_architecture_contracts.py`) | `PASS` — **30 passed in 17.42s** |
| Suite complète `pytest -q` | **NON EXÉCUTÉE en Phase D** (pour ne pas accéder à `Batchs/` ; dernière preuve antérieure : 530 passed, 4 warnings) |
| Exécution réelle GitHub Actions | **NON EXÉCUTÉE** (aucun push/commit/staging autorisé ; pas de validation runner distant) |

## 3. Cohérence Torch CPU / GPU

- `pyproject.toml` et `uv.lock` épinglent `torch==2.6.0` via l'index `pytorch-cu124` (`2.6.0+cu124` local/GPU).
- La CI utilise le wheel CPU `torch==2.6.0` du dépôt PyTorch CPU pour éviter CUDA/NVIDIA sur `ubuntu-latest` ; la version majeure/mineure reste alignée (2.6.0).
- Aucun changement de l'environnement local GPU/`.venv` n'a été effectué ; le dry-run n'a rien modifié.

## 4. Limites et risques

- Une exécution réelle de CI reste nécessaire après staging/commit/push autorisés ; la présente validation n'est **pas** une preuve de succès GitHub Actions.
- Le test d'intégrité CI (`scripts/ci_checks.py integrity`) charge le batch 35 pour vérifier le refus avant accès disque ; il est conçu pour refuser avant accès mais n'a pas été exécuté en Phase D par respect de l'interdiction d'accès `Batchs/`/35–40.
- Les tests d'explicabilité nécessitent les extras `explain-captum` et `explain-shap` — désormais installés par le workflow, sans skips artificiels.
