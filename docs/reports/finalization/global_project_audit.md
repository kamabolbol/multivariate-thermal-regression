# Audit global du projet CoEnergy — état vérifié au 2026-12-20

- **Périmètre** : dépôt local, protocole gelé, artefacts internes M0–M5, candidat M4, Mission 2 interne, explicabilité interne, outillage et inventaire de nettoyage.
- **Statut global** : **`BLOCKED`** pour l'ouverture du test 35–40, **non bloquant** pour l'exploitation des résultats internes déjà vérifiés.
- **Portée en lecture seule des données** : aucun batch 35–40 ni le dossier `Batchs/` n'ont été listés, lus, hachés, statés ou inspectés. Aucun entraînement, réglage, nouveau seed, campagne GPU ou Optuna n'a été exécuté. La seule mise à jour d'outillage est l'ajout de la stack Jupyter requise au groupe `notebook` (`uv lock`/`uv sync`), sans modifier le verrou de protocole, le split, la normalisation ni les historiques. Aucun commit, push, staging, reset, clean ou suppression n'a été effectué.
- **Livrable machine** : `docs/reports/finalization/global_project_audit.json`.

## 1. État Git et intégrité du dépôt

| Élément | Valeur vérifiée |
|---|---|
| Branche | `experiment/m2-cnn1d-kaggle` |
| HEAD | `5c13eaaa83340767e27a3540ea0ca04d2742a0e4` |
| Entrées `git status --short` | 153 (dont 30 fichiers suivis modifiés, 123 entrées non suivies, 0 staging) |
| `git diff --cached` | vide |
| Commit / push / staging | aucun |
| Fichiers verrouillés | 12/12 hashes inchangés |

Les modifications suivies (`.gitignore`, `JOURNAL.md`, `Makefile`, `README.md`, `configs/mlflow.yaml`, `configs/model_registry.toml`, `docs/architecture.md`, `docs/reproducibility.md`, `pyproject.toml`, `scripts/train_baseline.py`, `scripts/verify_release.py`, `src/coenergy/**`, `tests/**`, `uv.lock`) et les nombreux fichiers/répertoires non suivis historiques sont préservés tels quels. Nos seuls ajouts sont des livrables nouveaux du protocole de release, la stack Jupyter du groupe `notebook` et les mises à jour documentaires ciblées. `.gitignore` n'ignore plus les preuves/notebooks de release versionnés (`docs/reports/release/`, `notebooks/release/`, `reports/release/`).

## 2. Protocole, split et normalisation

- **Verrou** : `configs/final_protocol.lock.json`, SHA-256 fichier `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`.
- **Contrôle officiel** : `scripts/check_final_protocol.py` → `ok=true`, `protocol_version=coenergy_final_v001`, `test_access_authorized=false`, `selected_candidate=null`, `candidate_run_ids=[]`, `release_run_ids=[]`, `human_approval_required=true`, 12 fichiers verrouillés vérifiés, aucune écriture MLflow.
- **Split interne** : `configs/splits/internal_v001.json`, SHA fichier `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6`, hash manifeste `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`, `row_random`, seed 42, batches 1–28, 1 260 000 lignes train / 140 000 validation.
- **Normalisation** : hash canonique `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28`, `fit_on=train_only`, batches 1–28, `n_rows_fit=1260000`, fichier `normalization.json` SHA `729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029`, empreinte dataset `577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917`.

## 3. Candidat M4 CNN1D-GRU

| Élément | Valeur vérifiée |
|---|---|
| Run | `381c3194a2ab4888a0fabe1de1938e45` (`M4_CNNGru`, `cnn_gru`, seed 42) |
| Répertoire | `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45/` |
| Checkpoint | `best_model.pt`, SHA `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` |
| Prédictions internes | `validation_predictions.csv`, SHA `72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b` |
| Architecture | CNN1D-GRU, layout `NCT`, entrée `[T_int, U]` × 240, Conv1d(2→32,k=5,p=2)+BN+ReLU, GRU hidden 64, têtes Hb(2) + CDT(3) softplus, `HLC = HLC_mit + HLC_ext`, 19 557 paramètres |
| Vérification | 31/31 contrôles PASS, 0 échec ; recalcul des métriques depuis le CSV : écart max `1.51e-12` |
| Smoke test | PASS (inférence synthétique déterministe, positivité, identité HLC exacte, garde P14 refuse 35–40) |
| Manifeste de gel | `configs/releases/coenergy_m4_release_v001.json`, SHA `337d276217a18f9d399f0b8e3dcf54292a295a6cafe4d086b4febe23aa051894` |

### Conflits de définition historiques et réconciliation G05

1. **`CANDIDATE_INPUT_MISMATCH`** : le protocole de release décrit le candidat M4 comme basé sur `features_30_v002` (dimension d'entrée 30). L'artefact M4 gelé réel consomme les **séries brutes** `T_int/U` de forme `(N, 2, 240)` avec normalisation train-only. Aucun artefact M4 gelé basé sur les 30 features n'existe dans le dépôt.
2. **`CANDIDATE_OUTPUT_ORDER_MISMATCH`** : l'ordre demandé (`HLC`, `Hb_ext`, `Hb_mit`, `tau_b`, `tau_n`, `tau_inf`) contredit le contrat canonique vérifié (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`).

Ces conflits historiques ne sont ni masqués ni requalifiés silencieusement : l'identité historique du candidat M4 est confirmée avec avertissements par `docs/reports/finalization/m4_identity_reconciliation.md/.json` (architecture, entrées séries brutes `(2,240)`, ordre canonique des sorties, checkpoint strictement compatible, artefacts et MLflow concordants). G05 est réévalué **`PASS_WITH_WARNINGS`** (non `PASS` strict) et la correction documentaire existe uniquement dans `configs/releases/coenergy_m4_release_v002_proposed.json` (**NON ACTIVÉE**) ; le manifeste historique v001 reste intact. G05 reste bloquant pour la règle stricte G02–G15 `PASS`, de même que G07, G10 et G15 ; l'ouverture du test 35–40 demeure interdite.

### Métriques internes M4 (validation 1–28, n = 140 000)

| Cible | Unité | MAE | RMSE | R² | NMBE | Biais |
|---|---|---:|---:|---:|---:|---:|
| `HLC` | W/K | 20.8689 | 26.0785 | 0.6319 | 0.2292 | -0.5012 |
| `HLC_mit` | W/K | 19.5296 | 24.2393 | 0.2082 | 0.7664 | -0.8128 |
| `HLC_ext` | W/K | 7.0629 | 9.8036 | 0.9130 | -0.2769 | +0.3117 |
| `tau_b` | h | 17.0009 | 22.3320 | 0.6051 | 0.6373 | -0.9154 |
| `tau_n` | h | 4.7690 | 6.1954 | 0.5751 | 0.4368 | -0.1851 |
| `tau_inf` | h | 15.7840 | 20.7184 | 0.6012 | 0.6476 | -0.8427 |

Contrôles physiques : 100 % de prédictions positives ; identité `HLC - HLC_mit - HLC_ext` max `1.526e-05 W/K` (seuil `1e-3`) ; 0 doublon `(batch_id,row)` ; 0 non-fini ; 28 batches couverts.

## 4. Modèles internes M0–M5 et comparaison descriptive

- Validation finale : `6/6 VERIFIED` (M0, M1, M2, M3, M4, M5), 41–42 contrôles par modèle, 0 échec.
- MAE internes HLC : M0 `35.198`, M1 `29.818`, M2 `25.839`, M3 `21.670`, M4 `20.869`, M5 `21.294` W/K.
- MAE internes HLC_ext : M4 `7.063` (meilleur), M3 `8.876`, M5 `8.048`.
- Comparaison purement descriptive sur validation interne 1–28 ; `selected_candidate=null` ; aucune sélection officielle effectuée ; les batches 29–34 restent descriptifs uniquement.

### Audit des architectures, paramètres et contrats M0–M5

Instanciation défensive des six architectures sur entrées synthétiques déterministes (aucun checkpoint ni batch chargé) :

| Modèle | Entrée | Layout | Paramètres | Positivité | Identité `HLC` max | Déterminisme | Contrat sortie |
|---|---|---|---:|---|---:|---|---|
| M0 `MeanBaseline` | `(2, 30)` | tabulaire | 0 | oui | 0.0 | oui | OK |
| M1 `MLP` | `(2, 30)` | tabulaire | 4 229 | oui | 0.0 | oui | OK |
| M2 `CNN1D` | `(2, 2, 240)` | `NCT` | 36 581 | oui | 0.0 | oui | OK |
| M3 `GRU` | `(2, 240, 2)` | `NTC` | 13 381 | oui | 0.0 | oui | OK |
| M4 `CNNGru` | `(2, 2, 240)` | `NCT` | 19 557 | oui | 0.0 | oui | OK |
| M5 `LSTM` | `(2, 240, 2)` | `NTC` | 17 733 | oui | 0.0 | oui | OK |

- Softplus sur toutes les sorties, ordre canonique `HLC/HLC_mit/HLC_ext/tau_b/tau_n/tau_inf`, `HLC = HLC_mit + HLC_ext` exacte sur entrées synthétiques, M4 rejette explicitement une entrée tabulaire 30 features.
- Contrat `features_30_v002` : 30 features (16 statistiques, 8 temporelles, 4 chauffage, 2 physiques), cohérent avec `src/coenergy/features/schema.py`.

### Réconciliation MLflow et expériences M0–M5

- Rapport de validation dédié : `reports/final/mlflow_sqlite_validation_report.json` (SHA `ec6cd0d1…`), **6/6 runs `VERIFIED/FINISHED`** sur les bases SQLite archivées par run (M0/M1 `local_cpu`, M2–M5 `kaggle_gpu`), `test_used=false`, `historical_runs_modified=false`.
- Les 6 runs M0–M5 sont aussi `VERIFIED` dans `reports/final/final_validation_report.json` (41–42 contrôles par run, 0 échec, écart max recalcul `< 8.3e-10`, cohérence HLC max `1.526e-05 W/K`).
- Échecs historiques remplacés conservés : `p15_m3_v3`, `p24_m0_v1`, `p26_m1_v1` (documentés dans le rapport MLflow et `experiments_inventory.md`).
- La base locale racine `mlflow.db` (12 runs d'exploration incluant features/normalisation et M0 v1) n'est pas une preuve de release ; aucune modification ne lui a été apportée.

## 5. Mission 2 interne M4 et explicabilité

- Mission 2 M4 : 140 000 lignes, batches 1–28, `causal_claim=false`, `test_batches_accessed=false`, provenance 42/42 PASS, manifeste 42 fichiers SHA `6fee79a2…`.
- Analyse A : 648 tests de corrélation, 106 significatifs après correction BH.
- Analyse H : CV inter-batch maximal `0.0144` (`HLC_ext`), ratio max/min maximal `1.0627`, aucun trend batch/MAE significatif (`p_BH >= 0.9978`).
- Analyse I : 18 features, rang de la matrice standardisée **14/18**, nombre de condition `7.88e15`, paires dupliquées exactes (`U_max`/`max_power_wat`) et quasi-dupliquées (`prbs_min_duration_hours`/`prbs_max_duration_hours`).
- Décomposition HLC : part de variance résiduelle `HLC_mit` `86.33 %`, `HLC_ext` `14.12 %`, terme croisé `-0.45 %` ; conditionnée par l'identité algébrique, non causale.
- Explicabilité p29 v2 : 24 succès / 27 tentatives ; 3 échecs `shap_deep` documentés (background requis).

## 6. Environnement et outillage

- Python 3.12.15, torch 2.6.0+cu124, pandas 3.0.6, pyarrow 18.1.0, mlflow 3.18.1, captum 0.8.0, shap 0.47.0, pytest 9.2.0, ruff 0.17.6.
- Stack Jupyter réelle provisionnée dans l'environnement UV (`groupe notebook`) : `ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`, `jupyter-client 8.10.0`, `jupyter-core 5.9.1`, `ipython 9.19.1`. Kernel `python3` détecté dans `.venv` ; notebooks finaux exécutés avec `scripts/execute_notebook_kernel.py` (`nbclient` + `ipykernel`).
- Notebook assessment final : **16 sections**, 34 cellules (18 markdown + 16 code), 16/16 cellules code exécutées, 0 erreur, 6 figures PNG réelles ; notebook release : 6/6 cellules code exécutées en mode bloqué. Vérification : `docs/reports/finalization/assessment_notebook_verification.json` (`PASS`).
- `uv lock --check` : vert (`Resolved 177 packages`). `uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning` : cohérent avec `uv.lock` et les extras optionnels conservés. `uv run pytest -q` : **530 passed, 4 warnings** ; `uv run ruff check src tests scripts` : `All checks passed!`. Optuna reste `ABANDONED_OUT_OF_SCOPE`.

## 7. Nettoyage et intégrité

- Inventaire complet sans suppression : `docs/reports/maintenance/cleanup_inventory.md/.json`.
- Aucun fichier/dossier supprimé, déplacé ou renommé ; les sorties Kaggle brutes et les artefacts historiques restent intacts.

## 8. Verdict

| Domaine | Statut |
|---|---|
| Intégrité du verrou, split, normalisation, artefacts M4 | `PASS` |
| Résultats internes M0–M5 et Mission 2 interne | `PASS` (internes uniquement) |
| Identité historique du candidat M4 réconciliée (G05, non `PASS` strict) | `PASS_WITH_WARNINGS` |
| Mécanisme officiel de déverrouillage P14 (G07) | `FAIL` |
| Autorisation conditionnelle | `BLOCKED` / non déclenchée |
| Test indépendant 35–40 | `NOT_EXECUTED` |
| **Statut global release** | **`BLOCKED`** |

Le dépôt n'est pas bloqué pour l'analyse interne, mais il est **interdit d'accès au test 35–40** tant que G05 (`PASS_WITH_WARNINGS`, correction proposée non activée), G07 (`FAIL`) et les autres conditions ne sont pas résolues et que l'autorisation conditionnelle n'est pas formellement validée.

**Verdict d'audit global** : `ASSESSMENT_BLOCKED` pour le test final indépendant et la release (statut release `BLOCKED`, autorisation `NOT_GRANTED`, intégration `REPORT_INTEGRATION_BLOCKED`) ; les pans indépendants (audits, modèles, notebooks 16 sections avec kernel Jupyter réel, tests, documentation) sont finalisés et vérifiés. Critères d'acceptation détaillés : `docs/reports/finalization/acceptance_criteria_a01_a20.md/.json`.
