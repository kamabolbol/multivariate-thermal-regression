# Critères d'acceptation A01–A20 — assessment CoEnergy

- **Date (UTC)** : 2026-12-20
- **Verdict final** : **`ASSESSMENT_BLOCKED`**
- **Statut release** : `BLOCKED` — autorisation `NOT_GRANTED` — intégration `REPORT_INTEGRATION_BLOCKED` — test final `NOT_EXECUTED_BLOCKED`
- **Accès batches 35–40 / `Batchs/`** : aucun (aucun listage, lecture, hash ni `stat`)

## Synthèse

Tous les pans indépendants autorisés de l'assessment sont finalisés et vérifiés : audit du dépôt, package Python/PyTorch, environnement UV avec véritable stack Jupyter, notebook scientifique unique en 16 sections exécuté par un kernel `ipykernel`, suite de tests `530 passed`, documentation et rapports alignés. Le test final indépendant 35–40 et la release restent bloqués par les gates : G05 `PASS_WITH_WARNINGS` (non `PASS` strict), G07 `FAIL` (`P14_ACCESS_IMPLEMENTED=false`), G10 `BLOCKED` et G15 `NOT_EXECUTED`. Aucun résultat final n'est simulé.

**Décompte** : `BLOCKED`=1, `PASS`=12, `PASS_WITH_WARNINGS`=7.

| ID | Critère | Résultat exigé | Statut | Preuve principale | Commentaire |
|---|---|---|---|---|---|
| A01 | Audit du dépôt | Complet | **`PASS`** | `docs/reports/finalization/global_project_audit.md/.json, git_inventory.md, github_publishability_audit.md` | Inventaire Git, code, configs, notebooks, tests, docs, rapports, hashes et blocages documentés sans accès à Batchs/. |
| A02 | Provenance des runs | Vérifiée | **`PASS_WITH_WARNINGS`** | `reports/final/final_validation_report.json, reports/final/mlflow_sqlite_validation_report.json, reports/final/new_runs_inventory.json` | 6/6 runs M0–M5 VERIFIED (artefacts, MLflow SQLite, prédictions, checkpoints) ; réserve : provenance Git limitée pour certains historiques et échecs remplacés conservés. |
| A03 | Modèles M0–M5 | Vérifiés | **`PASS`** | `docs/reports/finalization/global_project_audit.json (model_architecture_audit), docs/reports/finalization/scientific_audit.json, docs/model_card.md` | Instanciation défensive et forward synthétique : dimensions, layouts NCT/NTC, paramètres (M0 0, M1 4229, M2 36581, M3 13381, M4 19557, M5 17733), positivité, identité HLC, déterminisme, contrats de sortie. |
| A04 | PyTorch | Exclusif pour le Deep Learning | **`PASS`** | `src/coenergy/models/*.py, grep tensorflow/keras/jax = 0 import` | Toutes les architectures DL M1–M5 reposent sur PyTorch ; aucune dépendance DL concurrente détectée. |
| A05 | Architecture Python | Cohérente et importable | **`PASS`** | `src/coenergy/, tests/, pyproject.toml, uv run python -c 'import coenergy'` | Package importable depuis l'environnement UV, modules propriétaires réutilisés sans duplication, tests d'architecture et de contrats PASS. |
| A06 | Typage et documentation | Vérifiés | **`PASS_WITH_WARNINGS`** | `docstrings/annotations des modules de finalisation, docs/architecture.md, docs/reports/finalization/architecture_documentation.md, ruff check src tests scripts` | Modules de finalisation typés et documentés ; réserve : dette historique de formatage/typage partiel hors périmètre ciblé, non masquée. |
| A07 | UV | Installation validée | **`PASS`** | `pyproject.toml, uv.lock, .python-version, uv lock --check, uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning` | Environnement Python 3.12.15, torch 2.6.0+cu124 et stack Jupyter (ipykernel 7.4.0, nbclient 0.11.0, nbconvert 7.18.0, nbformat 5.11.1) validés dans .venv ; extras optionnels préservés. |
| A08 | Lockfile | Cohérent | **`PASS`** | `uv.lock, commande uv lock --check` | uv lock --check : Resolved 177 packages ; aucun écart de résolution. |
| A09 | Tests | Exécutés et rapportés | **`PASS`** | `docs/reports/finalization/final_delivery_report.md, verification_summary.json, pytest_finalization.log, junit_finalization.xml` | Suite complète : 530 passed, 4 warnings in 305.29s ; Ruff src/tests/scripts : All checks passed! ; tests ciblés release/garde/modèles PASS. |
| A10 | Notebook | Exécuté de bout en bout | **`PASS`** | `notebooks/assessment_coenergy_final.ipynb, docs/reports/finalization/assessment_notebook_execution_report.json, assessment_notebook_verification.json` | Véritable kernel Jupyter ipykernel python3 dans l'environnement UV : 16/16 cellules code exécutées, 0 erreur, 16 sections, 6 figures PNG réelles, imports coenergy. |
| A11 | EDA | Complète et interprétée | **`PASS_WITH_WARNINGS`** | `notebooks/assessment_coenergy_final.ipynb sections 2–3, docs/reports/finalization/scientific_audit.md/.json` | Audit données/features, statistiques, distributions, colinéarité, contraintes et figures ; réserve : pas d'EDA exhaustif par famille/scénario, limites d'indépendance documentées. |
| A12 | Comparaison interne | Vérifiée | **`PASS`** | `reports/final_comparison/final_comparison.json, docs/reports/finalization/experiments_inventory.md` | 6/6 runs vérifiés sur validation interne 1–28 ; comparaison par cible MAE/RMSE/R²/biais/NMBE strictement descriptive (eligible_for_selection=false). |
| A13 | Mission 2 | Résultats réconciliés | **`PASS_WITH_WARNINGS`** | `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_complete_manifest.json, audit provenance, Mission 2 interne M4` | Manifeste SHA vérifié 30/30 fichiers, provenance M3 corrigée/documentée, analyses A–J descriptives ; réserve : 1 WARNING auto-référentiel historique non modifié. |
| A14 | Explicabilité | Résultats et limites vérifiés | **`PASS_WITH_WARNINGS`** | `reports/kaggle/raw/p29_explainability_v2/output/explainability/reports/campaign_report.json` | 27 tentatives, 24 succès, 3 échecs shap_deep (background requis) non masqués, stabilité IG max_abs_diff=0.0, attribution HLC dérivée. |
| A15 | Test 35–40 | Exécuté selon les gates | **`BLOCKED`** | `docs/reports/release/gates_g01_g15.json, authorization_status.json, final_test_report_m4.md` | Non exécuté (NOT_EXECUTED_BLOCKED) : G05 PASS_WITH_WARNINGS non PASS strict, G07 FAIL (P14_ACCESS_IMPLEMENTED=false), G10 BLOCKED, G15 NOT_EXECUTED ; aucun batch 35–40 accédé. |
| A16 | Absence de fuite | Vérifiée | **`PASS`** | `configs/final_protocol.lock.json, configs/splits/internal_v001.json, final_test_guard.py, tests/test_final_test_guard.py, tests/test_release_m4.py` | Split interne 1–28, normalisation train-only, batches 29–34 non utilisés pour sélection, accès 35–40 refusé par garde, manifestes test_batches_accessed=false. |
| A17 | Documentation | Cohérente | **`PASS`** | `README.md, JOURNAL.md, notebooks/README.md, docs/, docs/reports/finalization/, docs/reports/release/` | Documentation alignée sur l'état réel : UV/Jupyter, notebook 16 sections, 530 tests, gates et release BLOCKED. |
| A18 | GitHub | Structure propre | **`PASS_WITH_WARNINGS`** | `docs/reports/finalization/github_publishability_audit.md, .gitignore` | .gitignore corrigé pour publier docs/reports/release/, notebooks/release/, reports/release/ ; aucun secret réel détecté ; réserve : fichiers historiques non suivis, script sys (~46,7 Mo), aucun commit/staging. |
| A19 | Rapport final | Présent | **`PASS`** | `docs/reports/finalization/final_delivery_report.md, final_project_status.md, acceptance_criteria_a01_a20.md/.json, docs/reports/release/final_test_report.md` | Rapport de clôture, statut, critères d'acceptation et rapport de test final bloqué présents et cohérents. |
| A20 | Reproductibilité | Démontrée dans les limites documentées | **`PASS_WITH_WARNINGS`** | `docs/reproducibility.md, docs/reports/finalization/reproducibility_report.md, uv.lock, scripts/execute_notebook_kernel.py` | Versions verrouillées, commandes UV testées, notebook exécuté par kernel réel, seeds et artefacts documentés ; réserves : déterminisme GPU non garanti et test final non exécuté. |

## Verdict

**`ASSESSMENT_BLOCKED`** : le périmètre bloqué est explicitement le test indépendant 35–40, la Mission 2 finale et la release M4. Les conditions de levée sont détaillées dans `docs/reports/release/authorization_status.md` et `docs/reports/release/final_test_report_m4.md`.

Machine : `docs/reports/finalization/acceptance_criteria_a01_a20.json`.
