# H9 — Audit de reproductibilité et de la CI

- **Date UTC** : 2026-12-20T14:56:33+00:00
- **Verdict** : **`PASS_WITH_WARNINGS`**
- **Données de test lues pendant H9** : non (`FINAL_TEST_DATA = NOT_ACCESSED`).

## 1. Audit Git

- Branche : `experiment/m2-cnn1d-kaggle`
- HEAD exact : `bf6c7639e2a21b76572eb3235427cfd37c4d5c24`
- Commit parent : `49bc23e16032a81515e3f500a55b706c6e7ef25c`
- Remote `origin/experiment/m2-cnn1d-kaggle` : `bf6c7639e2a21b76572eb3235427cfd37c4d5c24	refs/heads/experiment/m2-cnn1d-kaggle` (correspond au HEAD : `True`)
- Modifications staged préexistantes : `0`
- Modifications unstaged trackées : `JOURNAL.md, src/coenergy/evaluation/final_test_guard.py, src/coenergy/evaluation/release_m4.py, tests/test_final_test_guard.py, tests/test_release_m4.py`
- Fichiers non suivis : `433`
- Travail préservé : `JOURNAL.md` et modifications campaign H5/H6 traitées séparément via allowlist H11.

## 2. Workflows GitHub Actions

| Workflow | Présent | Inspecté | Exécuté/vérifié en direct |
|---|---|---|---|
| `.github/workflows/ci.yml` | oui | oui | non (`NOT_VERIFIED`, gh absent / dépôt privé) |
| `.github/workflows/ml-validation.yml` | oui | oui | non (`NOT_VERIFIED`) |
| `.github/workflows/cd.yml` | oui | oui | non (`NOT_VERIFIED`) |

Contrôles de sécurité CI : `uv sync --locked`, `ruff check src tests scripts`, `ci_checks` configs/imports/integrity, `pytest` CPU sans dataset complet, permissions `contents: read` pour CI/ML validation, MLflow secret optionnel, CD manuel avec approbation production, aucun accès batches 35–40, aucun téléchargement automatique du dataset final, aucun contournement P14/G07.

## 3. Audit uv

- `uv --version` : `0.13.4`
- `uv lock --check` : **PASS** (`Resolved 177 packages`)
- `uv sync --locked` : **PASS** technique mais retire 7 extras optionnels (`captum`, `shap`, `optuna` et dépendances) car les extras ne sont pas inclus.
- `uv run python --version` : **PASS** (`Python 3.12.15`)
- `uv run python -m pip check` : **NOT_RUN** — `No module named pip` dans le venv uv.
- `uv pip check` : **PASS** (`All installed packages are compatible`, 168 paquets après restauration des extras).
- `uv sync --locked --all-groups --extra explain-captum --extra explain-shap --extra tuning` : **PASS** ; `uv.lock` non modifié.
- `.python-version` = `3.12`, `requires-python = "==3.12.*"`, package `src/coenergy` via Hatchling.

## 4. Imports réels testés

```text
coenergy.config, coenergy.data, coenergy.features, coenergy.models,
coenergy.training, coenergy.evaluation, coenergy.quality,
coenergy.evaluation.final_test_guard, coenergy.evaluation.final_test_campaign,
coenergy.evaluation.release_m4, coenergy.data.schema, coenergy.models.factory
```

Résultat : **PASS** (12/12 imports OK, aucun module artificiel créé).

## 5. Qualité et tests

- `uv run ruff check src tests scripts` : **PASS** — `All checks passed!`
- `uv run ruff check .` : **FAIL** — `365 errors` préexistantes, concentrées dans les notebooks historiques et scripts racine hors périmètre CI.
- `uv run pytest -q` après `uv sync --locked` nu : **FAIL** — `9 failed, 529 passed, 1 warning` causé par l’absence des extras optionnels `captum` et `shap`.
- `uv run pytest -q` après restauration des extras verrouillés : **PASS** — `538 passed, 4 warnings in 490.51s`.
- Tests P14/G07, refus par défaut, autorisation valide, altération, lease unique et protection des batches 35–40 présents.

## 6. Limites et avertissements

- uv sync --locked seul retire les extras optionnels et fait échouer 9 tests d explicabilité ; installer les extras verrouillés pour la suite complète (comme la CI).
- python -m pip check non exécutable car pip absent du venv uv ; uv pip check utilisé à la place et PASS.
- ruff check . échoue sur 365 erreurs préexistantes (notebooks historiques/scripts racine) ; le gate CI ruff check src tests scripts passe.
- CI GitHub Actions présente et inspectée mais aucun run distant vérifié avant push (gh absent, dépôt privé).

## 7. Verdict H9

**`PASS_WITH_WARNINGS`** : reproductibilité uv et imports vérifiés ; suite complète passe avec extras verrouillés ; CI live non vérifiée avant push et `ruff check .` conserve une dette historique hors gate CI.
