# Inventaire de nettoyage — CoEnergy (lecture seule)

- **Date** : 2026-12-20
- **Statut** : inventaire et propositions uniquement — **aucune suppression, aucun déplacement, aucun renommage**.
- **Exclusions absolues** : `Batchs/` et les batches 35–40 n'ont jamais été listés, lus, hachés ou statés. `.git/` exclu de l'inventaire de taille.
- **Livrable machine** : `docs/reports/maintenance/cleanup_inventory.json`.

## 1. Synthèse par catégorie

| Catégorie | Nombre d'entrées | Taille cumulée | Politique |
|---|---:|---:|---|
| `KEEP_CRITICAL` | 7 | ~6,58 Go | À préserver (inclut `.venv` actif, verrou, split, artefacts M4, manifeste de gel) |
| `KEEP_SCIENTIFIC` | 12 | ~775 Mo | Résultats scientifiques et sorties Kaggle brutes : ne jamais déplacer/supprimer |
| `KEEP_SOURCE` | 7 | ~7,3 Mo | Code source, configs, tests, docs, notebooks, CI |
| `KEEP_HISTORICAL` | 28 | ~346 Mo | Éléments historiques/exploration préexistants |
| `ARCHIVE_CANDIDATE` | 1 | ~1,37 Go | `.venv_py314_backup` — archivage éventuel après validation humaine |
| `REVIEW_REQUIRED` | 1 | ~579 Mo | `data/processed` — données dérivées reproductibles, ne pas supprimer sans décision |
| `DELETE_SAFE` | 19 | ~4,1 Mo | Caches régénérables (`__pycache__`, `.pytest_cache`, `.ruff_cache`) |

Note : `KEEP_CRITICAL` inclut `.venv` (~6,5 Go), non supprimable tant que l'environnement `.venv` est utilisé pour les tests et l'exécution réelle.

## 2. Éléments critiques et scientifiques à préserver

- `configs/final_protocol.lock.json` — verrou initial immuable, SHA `7c4224b6…`.
- `configs/splits/internal_v001.json` — split interne 1–28, SHA `f25df013…`.
- `reports/kaggle/raw/p16_m4_cnngru_v1/` — artefacts gelés M4 (checkpoint, normalizer, prédictions internes, manifeste).
- `configs/releases/coenergy_m4_release_v001.json` — manifeste de gel release M4.
- `configs/model_registry.toml` et `configs/models/m4_cnn_gru.yaml` — fichiers verrouillés.
- `reports/kaggle/raw/` (~760 Mo) — **ne jamais déplacer ni supprimer** : preuves brutes Kaggle hachées.
- `reports/final/`, `reports/final_comparison/`, `reports/analysis/`, `reports/mission2/`, `reports/explainability/`, `reports/m2_pipeline/`, `reports/m2_scientific_analysis/`, `reports/audits/`, `reports/experiments/` — rapports et analyses internes.
- `data/manifests/` — manifeste SHA-256 des batchs (métadonnées uniquement).

## 3. Fichiers racine historiques / d'exploration (préservés)

`JOURNAL.md`, `NoteJour1`, `plannn`, `startégieGlobal`, `audit_all.py`, `audit_results.json`, `best_epochs_per_target.py`, `compare_models.py`, `explore.py`, `explore_base.py`, `import_kaggle_to_sqlite.py`, `mine_all_results.py`, `mine_v2.py`, `util_assessement.py`, `verify_all_runs.py`, `mlflow.db`, `mlruns/`, `mlruns_backup_20261210_164115/`, `figures/`, `checkpoints/`, `artifacts/`, `sys` (~46,7 Mo).

Ces entrées sont classées `KEEP_HISTORICAL` (ou `REVIEW_REQUIRED`/`ARCHIVE_CANDIDATE` selon le cas) et ne doivent pas être supprimées sans validation humaine explicite.

## 4. Candidats de nettoyage (proposition seulement)

- `DELETE_SAFE` (19 répertoires de caches, ~4,1 Mo) : supprimables sans perte scientifique, mais **aucune suppression effectuée**.
- `ARCHIVE_CANDIDATE` : `.venv_py314_backup` (~1,37 Go) — archive externe après validation humaine.
- `REVIEW_REQUIRED` : `data/processed` (~579 Mo) — données dérivées reproductibles via `make dataset`, à conserver tant que la reproductibilité locale ou des notebooks en dépendent ; toute suppression exige une validation humaine distincte.
- `reports/<uuid>/` racine : répertoires de runs historiques, à conserver (classés `KEEP_HISTORICAL`).

## 5. Garanties

Aucun `git reset --hard`, `git clean -fd`, `git rm`, `git add -A`, `git push --force`, déplacement de `reports/kaggle/raw` ou suppression n'a été exécuté. Toute opération de nettoyage future doit faire l'objet d'une validation humaine distincte.
