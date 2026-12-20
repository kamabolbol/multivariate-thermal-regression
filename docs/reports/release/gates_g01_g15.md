# Conditions G01–G15 — évaluation formelle

- **Date (UTC)** : 2026-12-20 (réévaluation après provisionnement de la stack Jupyter UV)
- **Release** : `coenergy_m4_release_v001`
- **Décision** : `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` **NON DÉCLENCHÉE** (`NOT_GRANTED`)
- **Statut release** : `BLOCKED`
- **Accès test 35–40** : `false`

| ID | Condition | Statut | Preuve principale |
|---|---|---|---|
| G01 | Audits global/scientifique, inventaire nettoyage, audit GitHub | `PASS` | `docs/reports/finalization/global_project_audit.md`, `scientific_audit.md`, `docs/reports/maintenance/cleanup_inventory.md`, `github_publishability_audit.md` |
| G02 | Verrou initial intact (`ok=true`, `test_access_authorized=false`, `selected_candidate=null`) | `PASS` | `scripts/check_final_protocol.py`, SHA `7c4224b6…` |
| G03 | Split interne et normalisation train-only intacts | `PASS` | SHA split `f25df013…`, hash `c3f6d56e…`, normalisation `db16ab5c…` |
| G04 | Artefacts M4 gelés intacts, métriques internes recalculées | `PASS` | 31/31 contrôles, écart recalcul `1.51e-12`, checkpoint `0b228228…`, prédictions `72c73add…` |
| G05 | Identité historique du candidat M4 réconciliée (architecture, séries brutes `(2,240)`, ordre canonique) ; écart de libellé historique tracé, correction proposée non activée | **`PASS_WITH_WARNINGS`** | `m4_identity_reconciliation.json/.md`, `m4_architecture_verification.json`, proposition `coenergy_m4_release_v002_proposed.json` NON ACTIVÉE |
| G06 | Aucun accès 35–40, garde par défaut refuse | `PASS` | `final_test_guard.py`, tests, logs smoke |
| G07 | Mécanisme officiel de déverrouillage sûr disponible/testé | **`FAIL`** | `P14_ACCESS_IMPLEMENTED=false`, garde refuse toujours |
| G08 | Aucune modification historique, aucun entraînement/outil interdit ; mise à jour outillage Jupyter documentée sans toucher au verrou de protocole | `PASS` | 12/12 hashes verrouillés, git sans staging/commit, aucun entraînement/Optuna/GPU ; `pyproject.toml`/`uv.lock` mis à jour uniquement pour le groupe `notebook` |
| G09 | Manifeste de gel release M4 + smoke test autorisé | `PASS` | `configs/releases/coenergy_m4_release_v001.json`, `smoke_test.json` PASS |
| G10 | Autorisation conditionnelle `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` valide | **`BLOCKED`** | G05 non PASS strict (`PASS_WITH_WARNINGS`), G07 `FAIL`, G15 `NOT_EXECUTED` |
| G11 | Plan d'évaluation final préspécifié et séparation stricte des 3 niveaux | `PASS` | `pre_release_audit.json` → `predefined_final_plan` |
| G12 | Environnement/outillage conformes : stack Jupyter réelle provisionnée dans l'environnement UV, kernel `python3` (`ipykernel`) disponible, notebooks exécutés avec un véritable kernel Jupyter | `PASS` | `pyproject.toml`, `uv.lock`, `scripts/execute_notebook_kernel.py`, `scripts/verify_assessment_notebook.py`, `assessment_notebook_verification.json` |
| G13 | Notebook Kaggle release M4 distinct, idempotent, protégé, bloqué sans autorisation | `PASS` | `notebooks/release/coenergy_m4_final_test_kaggle.ipynb` |
| G14 | Notebook assessment final unique **16 sections**, exécuté réellement avec un véritable kernel Jupyter | `PASS` | `notebooks/assessment_coenergy_final.ipynb` + `assessment_notebook_execution_report.json` + `assessment_notebook_verification.json` |
| G15 | Test indépendant 35–40 et Mission 2 finale exécutés et intégrés | **`NOT_EXECUTED`** | aucun accès autorisé ; aucune métrique finale produite ; `docs/reports/release/final_test_report_m4.md` |

**Décompte** : 11 `PASS`, 1 `PASS_WITH_WARNINGS` (`G05`), 1 `FAIL` (`G07`), 1 `BLOCKED` (`G10`), 1 `NOT_EXECUTED` (`G15`).

## Mise à jour d'outillage (G12/G14)

- Le groupe de dépendances `notebook` a été ajouté à `pyproject.toml` : `ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`, `jupyter-client 8.10.0`, `jupyter-core 5.9.1`, `ipython 9.19.1`.
- `uv lock` et `uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning` ont été exécutés pour provisionner cet environnement ; `uv lock --check` est vert (`Resolved 177 packages`). Les extras optionnels existants sont préservés.
- Le kernel `python3` est détecté dans `.venv` (`uv run python -m jupyter kernelspec list`), et les deux notebooks finaux ont été exécutés de haut en bas par `scripts/execute_notebook_kernel.py` (`nbclient` + `ipykernel`).
- Cette mise à jour d'outillage est explicitement autorisée par l'audit final et ne modifie ni le verrou `configs/final_protocol.lock.json`, ni le split, ni la normalisation, ni les artefacts/manifestes historiques.

## Règle d'autorisation

L'autorisation conditionnelle du responsable n'est déclenchée que si G01 est `PASS` ou `PASS_WITH_WARNINGS` sans risque bloquant et G02–G15 sont tous `PASS`. Aucun statut `PASS_WITH_WARNINGS` (G05), `FAIL`, `BLOCKED`, `NOT_EXECUTED` ou non vérifiable n'est converti en `PASS`. G05 demeure donc bloquant pour l'autorisation conditionnelle stricte, en plus de G07, G10 et G15. En conséquence, l'ouverture des batches 35–40 est interdite et le statut release demeure `BLOCKED`.
