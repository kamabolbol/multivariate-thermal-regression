# CoEnergy — Identification d'indicateurs thermiques

Dépôt local CoEnergy, branche `experiment/m2-cnn1d-kaggle`, HEAD `5c13eaaa83340767e27a3540ea0ca04d2742a0e4`. Ce README décrit l'état réel vérifié au 2026-12-20. Pour l'historique des décisions, voir [`JOURNAL.md`](JOURNAL.md) ; pour les preuves, voir [`docs/reports/README.md`](docs/reports/README.md).

> **Statut de publication** : dépôt destiné à un usage **privé** ; droits de publication et licence **non tranchés** (aucune licence ajoutée). Le test indépendant 35–40 reste verrouillé et la release M4 reste `BLOCKED`.

## Table des matières

1. [Présentation scientifique de CoEnergy](#1-présentation-scientifique-de-coenergy)
2. [Problème et identification des paramètres thermiques](#2-problème-et-identification-des-paramètres-thermiques)
3. [Séries temporelles d'entrée](#3-séries-temporelles-dentrée)
4. [Six sorties thermiques](#4-six-sorties-thermiques)
5. [Contraintes physiques](#5-contraintes-physiques)
6. [Architecture logicielle](#6-architecture-logicielle)
7. [Présentation de M0 à M5](#7-présentation-de-m0-à-m5)
8. [Statut individuel des modèles](#8-statut-individuel-des-modèles)
9. [Méthodologie d'entraînement](#9-méthodologie-dentraînement)
10. [Évaluation et métriques](#10-évaluation-et-métriques)
11. [Analyse des erreurs et résidus](#11-analyse-des-erreurs-et-résidus)
12. [Mission 2](#12-mission-2)
13. [Captum et SHAP](#13-captum-et-shap)
14. [Optuna](#14-optuna)
15. [MLflow et traçabilité](#15-mlflow-et-traçabilité)
16. [Reproductibilité](#16-reproductibilité)
17. [Installation](#17-installation)
18. [Commandes utiles](#18-commandes-utiles)
19. [Structure du dépôt](#19-structure-du-dépôt)
20. [Limites scientifiques](#20-limites-scientifiques)
21. [Statut du test indépendant](#21-statut-du-test-indépendant)
22. [Perspectives](#22-perspectives)

## 1. Présentation scientifique de CoEnergy

CoEnergy est un projet de recherche appliquée sur l'identification des paramètres thermiques d'un bâtiment à partir de séries temporelles de température intérieure `T_int` (°C) et de puissance de chauffage `U` (W). Le dépôt réunit :

- un package Python modulaire et typé (`src/coenergy/`) ;
- six modèles PyTorch M0–M5 (baseline, MLP, CNN1D, GRU, CNN1D-GRU, LSTM) ;
- un protocole de validation gelé et des résultats internes tracés ;
- une analyse des erreurs Mission 2, des études d'explicabilité Captum/SHAP et un suivi MLflow ;
- un environnement reproductible `uv`, une notebook d'assessment en 16 sections et une documentation d'audit.

Le projet ne revendique **aucune validation scientifique indépendante** : les résultats disponibles sont **internes** (validation 1–28). Le test final 35–40 n'a jamais été accédé.

## 2. Problème et identification des paramètres thermiques

Il s'agit d'estimer des paramètres physiques interprétables — déperditions thermiques et constantes de temps — à partir de réponses temporelles de bâtiment sous sollicitation de chauffage. Les difficultés principales sont :

- l'identifiabilité conjointe des composantes internes et externes de `HLC` ;
- la forte colinéarité de certaines caractéristiques de sollicitation ;
- la généralisation à des batches/scénarios non vus ;
- la séparation stricte entre évaluation interne descriptive et test indépendant verrouillé.

## 3. Séries temporelles d'entrée

- Deux canaux : `T_int` (°C) et `U` (W).
- Fenêtre : `T = 240` pas de `120 s` (8 h).
- Layouts modèle : `NCT (B, 2, 240)` pour M2/M4 et `NTC (B, 240, 2)` pour M3/M5 ; M1 utilise les 30 features `features_30_v002` (16 statistiques, 8 temporelles, 4 chauffage, 2 physiques).
- Source : 40 batchs `Batchs/batch_*.pt` (environ 3,8 Go, 2 000 000 simulations), **non versionnés**. `Batchs/`, `data/raw/`, `data/processed/`, `*.pt` et `*.parquet` sont exclus par `.gitignore`.

### Split et prévention des fuites

- **Split interne `internal_v001`** : `row_random` 90/10 seed 42 sur les batches 1–28 ; 1 260 000 lignes train / 140 000 lignes validation interne (5 000 par batch). Hash manifeste `c3f6d56e…`, SHA fichier `f25df013…`.
- **Normalisation train-only** : ajustée uniquement sur le train interne, hash `db16ab5c…` ; aucun batch 29–40 dans le fit.
- **Batches 29–34** : références descriptives historiques uniquement, jamais utilisés pour la sélection.
- **Batches 35–40** : test indépendant verrouillé ; aucun accès pendant cette phase.
- **Limite** : la clé `(batch_id, row)` est opérationnelle et ne constitue pas un identifiant scientifique officiel d'indépendance bâtiment/scénario/famille.

## 4. Six sorties thermiques

| Cible | Unité | Contrat |
|---|---|---|
| `HLC` | W/K | Coefficient global de déperdition thermique |
| `HLC_mit` | W/K | Composante interne de `HLC` (`Hb[:, 0]`) |
| `HLC_ext` | W/K | Composante externe de `HLC` (`Hb[:, 1]`) |
| `tau_b` | h | Constante de temps (`CDT[:, 0]`) |
| `tau_n` | h | Constante de temps (`CDT[:, 1]`) |
| `tau_inf` | h | Constante de temps (`CDT[:, 2]`) |

Ordre canonique figé : `HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf`.

## 5. Contraintes physiques

- Identité structurelle : `HLC = HLC_mit + HLC_ext` (reconstruction par somme des composantes, tolérance de contrôle `1e-3`).
- Positivité : **M1–M5** utilisent `softplus` et un plancher numérique ; **M0 (`MeanBaseline`)** retourne directement des buffers de moyennes positives, **sans Softplus**. La positivité de M0 est assurée par des valeurs de référence positives vérifiées à l'initialisation et par les contrôles de sortie.
- Sur les prédictions internes M4 : 100 % positives, écart maximal d'identité `HLC` `1.526e-05 W/K` ; le recalcul des métriques présente un écart maximal `1.51e-12`.
- Aucune conclusion causale n'est autorisée à partir des corrélations, résidus ou attributions (`causal_claim=false`).

## 6. Architecture logicielle

```text
src/coenergy/
├── config.py, tracking.py, lineage.py, execution.py, kaggle_integration.py
├── data/           # schéma, loader, validation, manifestes, splits, normalisation, datasets
├── features/       # contrat exécutable features_30_v002 (30 features)
├── models/         # contrats, registry TOML, factory, M0–M5 PyTorch
├── training/       # boucle, trainer, checkpoints, artefacts, expériences séries
├── evaluation/     # metrics, evaluator, residuals, Mission 2, release_m4, final_test_guard
├── explainability/ # adaptateurs Captum/SHAP, contrats, campagnes, stockage
├── uncertainty/    # incertitude (non réentraînée dans la finalisation)
├── quality/        # CQAF en lecture seule
└── utils/
```

Principes : une responsabilité par module, imports métier depuis `src/coenergy/`, pas de duplication de `metrics.py`, `trainer.py`, `normalization.py`, `evaluator.py`, `registry.py` ou `final_test_guard.py`. Les scripts sont des wrappers CLI ; `evaluation.final_test_guard` refuse les batches 35–40 et `evaluation.release_m4` vérifie les artefacts gelés M4.

## 7. Présentation de M0 à M5

| ID | Modèle | Famille | Entrée | Layout | Paramètres | Activation / remarque |
|---|---|---|---|---|---:|---|
| M0 | `M0_MeanBaseline` | baseline | moyennes train | tabulaire | 0 | buffers positifs, **sans Softplus** ; identité HLC exacte |
| M1 | `M1_MLP` | MLP | 30 features `features_30_v002` | tabulaire | 4 229 | Softplus ; têtes `Hb(2)` / `CDT(3)` |
| M2 | `M2_CNN1D` | CNN 1D | séries brutes `(B,2,240)` | `NCT` | 36 581 | Softplus ; blocs 32/64/128 |
| M3 | `M3_GRU` | GRU | séries brutes `(B,240,2)` | `NTC` | 13 381 | Softplus ; `hidden_size=64` |
| M4 | `M4_CNNGru` | hybride | séries brutes `(B,2,240)` | `NCT` | 19 557 | Softplus ; Conv1d(2→32,k=5)+BN+ReLU→GRU(32→64) ; candidat gelé `v001` |
| M5 | `M5_LSTM` | LSTM | séries brutes `(B,240,2)` | `NTC` | 17 733 | Softplus ; `hidden_size=64`, non bidirectionnel |

Le registre central est `configs/model_registry.toml` (M0–M4) ; M5 est déclaré dans `configs/model_registry_extensions/m5_lstm.toml` sans modifier le registre verrouillé. Détail : [`docs/model_card.md`](docs/model_card.md).

> **Note de traçabilité M0** : le champ `output_activation: softplus` de `configs/models/m0_mean_baseline_internal_v001.yaml` est déclaratif et n'est pas appliqué par `MeanBaseline.forward()`. La configuration historique n'est pas modifiée ; la documentation décrit désormais le comportement réel.

## 8. Statut individuel des modèles

Distinction stricte des niveaux de preuve :

| Modèle | Implémenté | Instanciable | Entraîné | Entraînement vérifié | Évalué | Validé scientifiquement |
|---|---|---|---|---|---|---|
| M0 | Oui | Oui | Oui — run `5e5bfd62a8b4432eaba8b047656ee783` (`local_cpu`) | Oui — `VERIFIED` | Oui — validation interne 1–28 (140 000 lignes) | **Non** — baseline descriptive, aucun test indépendant |
| M1 | Oui | Oui | Oui — run `39d01d12caed4b8f98d56cd0841e1875` (`local_cpu`) | Oui — `VERIFIED` | Oui — validation interne 1–28 | **Non** — évaluation interne uniquement |
| M2 | Oui | Oui | Oui — run `229e22fcdfa246c2b6e0b52cab2a1cca` (`kaggle_gpu`) | Oui — `VERIFIED` | Oui — validation interne 1–28 | **Non** — évaluation interne uniquement |
| M3 | Oui | Oui | Oui — run `6a1a98273fd647479506680ffdc408e9` (`kaggle_gpu`) | Oui — `VERIFIED` | Oui — validation interne 1–28 | **Non** — évaluation interne uniquement |
| M4 | Oui | Oui | Oui — run `381c3194a2ab4888a0fabe1de1938e45` (`kaggle_gpu`) | Oui — `VERIFIED`, artefacts 31/31 | Oui — validation interne 1–28 | **Non** — candidat gelé `v001`, release `BLOCKED`, G05 `PASS_WITH_WARNINGS` |
| M5 | Oui | Oui | Oui — run `d3cb2752452940199829214975909c57` (`kaggle_gpu`) | Oui — `VERIFIED` | Oui — validation interne 1–28 | **Non** — évaluation interne uniquement |

- Validation des runs : `reports/final/final_validation_report.json` (`6/6 VERIFIED`, écart de recalcul maximal `< 8.3e-10`, `test_used=false`).
- Aucun candidat n'est éligible à la sélection officielle (`reports/final_comparison/final_comparison.json` : `eligible_for_selection=false`, `selected_candidate=null`).
- Les notebooks M0–M5 archivés ne sont pas réexécutés dans cette phase ; les preuves Kaggle et MLflow archivées restent la référence.

## 9. Méthodologie d'entraînement

- **Perte** : `SmoothL1Loss(beta=1.0)` multi-sorties avec pondérations effectives `HLC: 1.0`, `Hb: 1.0`, `CDT: 2.0`.
- **Optimisation** : AdamW (`lr=1e-3`, `weight_decay=1e-4`), gradient clipping `1.0`, scheduler `ReduceLROnPlateau`, early stopping (patience 12 sur les runs internes M0–M5), seed 42.
- **Initialisation / sorties** : têtes contraintes positives par Softplus pour M1–M5 ; `MeanBaseline` M0 sans Softplus (buffers positifs).
- **Determinisme** : seeds Python/NumPy/PyTorch, `cudnn.deterministic=True`, `torch.use_deterministic_algorithms(True, warn_only=True)` ; le déterminisme strict GPU n'est pas garanti.
- **Réentraînement** : aucun nouvel entraînement, recalibrage, nouveau seed ou campagne GPU n'a été lancé dans la finalisation.

## 10. Évaluation et métriques

- **Métriques** : 11 métriques × 6 cibles = 66 valeurs (`evaluation/metrics.py`) : MAE, RMSE, R², biais, NMBE, CV(RMSE), écart-type résiduel, p90/p95/p99, erreur absolue maximale, etc. Les analyses ajoutent médiane, corrélation vérité/prédiction et ratio `σ_pred/σ_true`.
- **Règle de comparaison** : par cible, métrique primaire MAE puis RMSE, `|NMBE|`, R² ; pas de score global unique.
- **Validation interne M0–M5** : `6/6 VERIFIED` ; prédictions positives 100 % ; identité HLC vérifiée ; recalcul des métriques cohérent.
- **Comparaison interne descriptive** (MAE `HLC` en W/K) : M0 `35.198`, M1 `29.818`, M2 `25.839`, M3 `21.670`, M4 `20.869`, M5 `21.294`. M4 obtient les meilleures MAE descriptives internes sur les 6 cibles, **sans sélection officielle** : tous les candidats restent `eligible_for_selection=false` (`declared_descriptive_only`).
- **Test final 35–40** : aucun résultat final, aucune métrique finale calculée ou simulée. Voir section 21 et `docs/reports/release/final_test_report_m4.md`.

## 11. Analyse des erreurs et résidus

Les analyses disponibles sont **descriptives et internes** (validation 1–28), sans affirmation causale :

- **Mission 2 interne** : analyses A–J sur 140 000 lignes (corrélations, tests multiples BH, décomposition de variance, quintiles, parts d'erreur, colinéarité, robustesse inter-batch) ; rapport `reports/mission2/README.md` et `docs/reports/finalization/mission2_final_report.md`.
- **Résidus et calibration** : rapports `reports/analysis/science_diagnostic.md`, `reports/analysis/hlc_mit_analysis.md`, synthèse `reports/final/final_validation_report.md` et dossier `reports/final/calibration/` (figures et résumés par modèle).
- **Constats principaux** : `HLC_mit` est moins identifiable seul (R² interne M4 `0.208`) que `HLC_ext` (`R² 0.913`) ; biais négatifs sur `HLC` et les constantes de temps ; colinéarité forte des features de sollicitation (18 features, rang `14`, condition number `7.88e15`).
- **Robustesse inter-batch interne M4** : CV des MAE `0.0086`–`0.0144`, ratio max/min `1.0400`–`1.0627`, aucune tendance monotone significative après BH — cela **ne remplace pas** une validation indépendante.
- Index : [`docs/error_analysis.md`](docs/error_analysis.md).

## 12. Mission 2

Mission 2 regroupe les analyses d'erreurs et d'identifiabilité préspécifiées A–J :

- **Campagne de référence M3 v6** : table analytique `140000 × 44`, analyses A–J descriptives, `causal_claim=false`, `test_batches_accessed=false`, `historical_29_34_used_for_selection=false` ; manifeste `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_complete_manifest.json` (30/30 fichiers vérifiés), audit de provenance `PASS_WITH_WARNINGS` (`52 PASS`, `1 WARNING` d'auto-référence historique documenté, non modifié).
- **Analyse interne M4 archivée séparément** : `reports/kaggle/raw/p23_mission2_m4_v001` (provenance vérifiée dans les rapports dédiés).
- **Mission 2 finale 35–40** : non exécutée (`BLOCKED`), dépend du test indépendant et des gates de release.
- Détail : `docs/reports/finalization/mission2_final_report.md`, `docs/reports/finalization/mission2_m3_m4_comparison.md`, `reports/mission2/README.md`.

## 13. Captum et SHAP

- **Implémentation** : adaptateurs paresseux dans `src/coenergy/explainability/` ; extras optionnels `explain-captum` (`captum==0.8.0`) et `explain-shap` (`shap==0.47.0`).
- **Méthodes Captum** : `integrated_gradients`, `occlusion`, `feature_ablation`, `permutation` ; **méthodes SHAP** : `shap_deep`, `shap_gradient`, `shap_permutation`, `shap_kernel`.
- **Campagne p29 v2 archivée** (`device=cpu`, `sample_size=8`, `seed=42`, `window_size=10`) : **27 tentatives, 24 succès, 3 échecs** `shap_deep` (erreur `background requis pour shap_deep`) pour M3/M4/M5, non masqués et non contournés. Stabilité `integrated_gradients` exacte (`max_abs_diff=0.0`) sur les comparaisons archivées.
- **Limites** : l'attribution de `HLC` est dérivée de `HLC_mit + HLC_ext` (non indépendante) ; `causal_claim=false` ; la campagne historique p29 v1 est partielle (15 succès / 27 tentatives) et ne doit pas être confondue avec p29 v2.
- Index : [`docs/explainability.md`](docs/explainability.md).

## 14. Optuna

- Extra optionnel `tuning` : `optuna==4.2.0` déclaré dans `pyproject.toml` ; aucun script d'optimisation réelle n'a été exécuté.
- Rapport de faisabilité : `reports/tuning/optuna_feasibility_report.json/.md` → statut **`BLOCKED_GPU_QUOTA_AND_BUDGET`** (coût estimé ~1 002 h GPU contre ~29,68 h restantes) ; décision pour la finalisation : **`ABANDONED_OUT_OF_SCOPE`**.
- Les plans `reports/tuning/optuna_*_plan_dry_run.json` sont des **dry-runs** ; aucun résultat expérimental Optuna n'est présenté.
- Toute campagne future exigerait un nouveau cadre budgétaire et un protocole pré-enregistré.

## 15. MLflow et traçabilité

- Backend de référence : SQLite `mlflow.db` (local/Kaggle), artefacts sous `mlartifacts/` ; ces fichiers sont ignorés par Git.
- Validation des preuves archivées : `reports/final/mlflow_sqlite_validation_report.json/.md` → **`6/6` runs `VERIFIED/FINISHED`** (M0/M1 `local_cpu`, M2–M5 `kaggle_gpu`), `test_used=false`, `historical_runs_modified=false`, `test_batches_accessed=false`.
- Inventaire : `reports/final/new_runs_inventory.json` (6 runs vérifiés, 5 autres exécutions Kaggle réelles, 10 tentatives remplacées/échouées documentées, 4 campagnes non exécutées/bloquées).
- La base locale d'exploration racine n'est pas une preuve de release ; les preuves de release sont les bases SQLite archivées par run et les rapports vérifiés.
- Lineage et provenance : `lineage.json`, tags Git, `environment.json`, `evaluation_summary.json` ; la provenance Git de certains historiques est limitée et documentée.

## 16. Reproductibilité

- **Environnement local** : Python `3.12.15`, PyTorch `2.6.0+cu124`, pandas `3.0.6`, pyarrow `18.1.0`, MLflow `3.18.1`, captum `0.8.0`, shap `0.47.0`, Optuna `4.2.0` (non lancé), pytest `9.2.0`, Ruff `0.17.6`, stack Jupyter (`ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`).
- **Verrou de protocole** : `configs/final_protocol.lock.json` SHA `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` ; split `f25df013…` ; normalisation `db16ab5c…`.
- **Environnements d'entraînement archivés** : M0/M1 `local_cpu` ; M2–M5 Kaggle GPU Tesla T4 ; p29 v1 environnement CUDA distinct ; p29 v2 `device=cpu`.
- **Notebook d'assessment final** : `notebooks/assessment_coenergy_final.ipynb`, 16 sections, 34 cellules (18 markdown + 16 code), 16/16 cellules code exécutées avec un **véritable kernel Jupyter** `ipykernel`, 0 erreur, 6 figures PNG ; preuves `docs/reports/finalization/assessment_notebook_execution_report.json` et `docs/reports/finalization/assessment_notebook_verification.json` (`PASS`). Notebook release M4 : 6/6 cellules code, 0 erreur, mode bloqué idempotent.
- **Notebook Kaggle final** : `notebooks/coenergy_kaggle_final.ipynb`, **21 sections**, 43 cellules (22 markdown + 21 code), exécuté localement avec un **véritable kernel Jupyter** `ipykernel` : **21/21 cellules code, 0 erreur**, sans accès `Batchs/` ni 35–40 ; M0 « Historique indisponible », 3 échecs `shap_deep` affichés, Optuna non exécuté, test final bloqué. Validation : `docs/reports/kaggle_preparation/kaggle_notebook_validation.json` (`PASS`). **Aucune exécution Kaggle réelle n'est revendiquée.**
- **Visualisations Kaggle** : `reports/kaggle/figures/` (10 sous-dossiers, **38 figures** PNG/PDF, 12 figures Mission 2 réutilisées, catalogues `figure_catalog.json`, `visualization_execution_report.json`, `visualization_manifest.json`) ; génération reproductible par `scripts/build_kaggle_visualizations.py`.
- **Préparation Kaggle** : `docs/reports/kaggle_preparation/` (bundle code privé reproductible, audit données, reproductibilité, statut final) ; bundle local hors dépôt (`coenergy_code/`, 259 fichiers, sans données/checkpoints/secrets) — **aucune publication Kaggle réelle effectuée**.
- **Qualité** : dernière suite complète enregistrée `530 passed, 4 warnings in 305.29s` ; `uv run ruff check src tests scripts` : `All checks passed!` ; décision Phase D : `ruff format --check` **préservé sans reformatage massif** et retiré des gates CI, car 70 fichiers historiques seraient reformatés.
- **Reproductibilité** : dépendances verrouillées par `uv.lock` ; commandes testées ci-dessous ; limites : déterminisme GPU non garanti, test final 35–40 bloqué, certaines preuves brutes volumineuses conservées hors Git. Détail : `docs/reproducibility.md`, `docs/reports/finalization/reproducibility_report.md`.

## 17. Installation

Prérequis : Python 3.12 et `uv` (`0.13.x` vérifié localement).

```bash
uv lock --check
uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning
uv run python -c "import torch; print(torch.__version__)"
uv run python -c "import coenergy; print('Import OK')"
uv run python -m jupyter kernelspec list
```

> `uv sync --frozen` sans `--all-groups`/extras est cohérent avec le lock mais retirerait les extras optionnels du `.venv`. En CI GitHub, la variante CPU `torch==2.6.0` est installée afin d'éviter un GPU/driver NVIDIA ; l'entraînement local/GPU conserve `torch==2.6.0+cu124` issu de l'index `pytorch-cu124`.

## 18. Commandes utiles

```bash
# Vérifications statiques et protocole (sans accès Batchs/)
uv run ruff check src tests scripts
uv run python scripts/check_final_protocol.py --lock configs/final_protocol.lock.json
uv run python scripts/verify_m4_identity_reconciliation.py
uv run python scripts/verify_m4_architecture.py
uv run python scripts/verify_assessment_notebook.py

# Notebooks finaux avec véritable kernel Jupyter
uv run python scripts/execute_notebook_kernel.py \
  --notebook notebooks/assessment_coenergy_final.ipynb \
  --report docs/reports/finalization/assessment_notebook_execution_report.json
uv run python scripts/execute_notebook_kernel.py \
  --notebook notebooks/release/coenergy_m4_final_test_kaggle.ipynb \
  --report docs/reports/release/release_notebook_execution_report.json

# Notebook Kaggle final : figures, validation, exécution locale contrôlée
uv run python scripts/build_kaggle_visualizations.py
uv run python scripts/verify_kaggle_final_notebook.py
uv run python scripts/execute_notebook_kernel.py \
  --notebook notebooks/coenergy_kaggle_final.ipynb \
  --report docs/reports/kaggle_preparation/kaggle_execution_report.json

# Bundle code Kaggle privé (dry-run puis bundle hors dépôt, sans publication)
uv run python scripts/sync_kaggle_workspace.py --profile configs/execution/kaggle_v001.yaml --dry-run
uv run python scripts/sync_kaggle_workspace.py --profile configs/execution/kaggle_v001.yaml --destination /tmp/coenergy_kaggle_code --execute

# Cibles Makefile
make lint
make test
make verify-notebook
make protocol
make audit
```

- **Ne pas lancer** `make features`, `make normalize`, `make finalize`, `make train-m0` ou `make train-m1` dans le cadre de la préparation de publication : ces cibles modifieraient données ou entraînements.
- `uv run pytest -q` exécute la suite complète ; sur un poste où `Batchs/batch_1.pt` est présent, certains tests chargent le batch 1 (autorisé) ; ne jamais étendre à 35–40.
- Ne jamais lancer de script générique susceptible de parcourir `Batchs/` ou les batches 35–40.

## 19. Structure du dépôt

```text
configs/           # configs, registre, split, protocole gelé, manifestes de release
src/coenergy/      # package Python modulaire (data, features, models, training, evaluation, …)
scripts/           # CLI, vérifications, release, notebooks, Mission 2, explicabilité
notebooks/         # assessment final, release, notebooks M0–M5, préparation historique
tests/             # suite pytest sans dataset complet (530 tests enregistrés)
docs/              # documentation canonique + index d'évaluation/erreurs/explicabilité
docs/reports/      # rapports d'audit, finalisation, release, préparation GitHub
reports/           # rapports synthétiques, preuves finales, release (brut Kaggle exclu)
figures/           # figures historiques suivies
JOURNAL.md         # journal des opérations réelles
Makefile           # cibles reproductibles
pyproject.toml     # dépendances, extras, groupes dev/notebook, configuration pytest/ruff
uv.lock            # résolution verrouillée (177 paquets vérifiés)
```

- **Hors dépôt Git principal** (décision validée) : `livrable/`, conservé sur disque mais ignoré par `.gitignore` ; `reports/kaggle/raw/` (preuves brutes volumineuses) et `sys` sont également exclus.
- Les rapports synthétiques (`reports/final/`, `reports/release/`, `reports/analysis/`, `docs/reports/finalization/`, `docs/reports/`) restent publiables dans un dépôt **privé**.
- **Métadonnées GitHub proposées** (non appliquées automatiquement, visibilité privée inchangée) :
  - Description : `Multivariate thermal parameter identification using time-series deep learning, physics-constrained regression, and reproducible ML experimentation.`
  - Topics : `machine-learning`, `deep-learning`, `pytorch`, `time-series`, `thermal-modeling`, `building-energy`, `regression`, `mlflow`, `explainable-ai`, `scientific-machine-learning`.
- Aucune licence ni déclaration de droits n'est ajoutée tant que la décision humaine n'est pas tranchée.

## 20. Limites scientifiques

1. **Validation interne uniquement** : le test indépendant 35–40 n'a pas été exécuté ; aucune généralisation externe n'est démontrée.
2. **Split `row_random`** : sans identifiant scientifique d'indépendance entre simulations/bâtiments/scénarios/familles.
3. **Identifiabilité** : `HLC_mit` peu prédictible seul (R² interne M4 `0.208`), colinéarité des features de sollicitation (rang `14/18`), attributions individualisées limitées.
4. **Biais et robustesse** : biais négatifs sur `HLC` et les constantes de temps ; robustesse inter-batch interne ne remplace pas une validation indépendante.
5. **Explicabilité partielle** : 3 échecs `shap_deep` (background requis) non contournés ; attribution `HLC` dérivée ; pas de conclusion causale.
6. **Optuna et multi-seeds/Deep Ensemble** : non exécutés/bloqués (quota/budget) ; aucun résultat inventé.
7. **Réconciliation M4** : G05 `PASS_WITH_WARNINGS` (écart de libellé historique corrigé uniquement dans une proposition non activée ; manifeste v001 intact) et G07 `FAIL` (`P14_ACCESS_IMPLEMENTED=false`).
8. **Formatage** : 70 fichiers historiques ne sont pas conformes à `ruff format --check` ; le formatage est préservé sans diff massif, ce qui reste une dette documentée.
9. **Publication** : dépôt privé, droits/licence non décidés ; certaines preuves brutes volumineuses et chemins locaux historiques restent hors périmètre de publication.

## 21. Statut du test indépendant

- **Batches 35–40** : toujours verrouillés ; aucun listage, lecture, hash ou `stat` ; garde `final_test_guard.py` avec `P14_ACCESS_IMPLEMENTED=false`.
- **Autorisation conditionnelle** `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` : **`NOT_GRANTED`** ; `test_access_authorized=false` ; `selected_candidate=null`.
- **Gates G01–G15** : `11 PASS`, `1 PASS_WITH_WARNINGS` (`G05`), `1 FAIL` (`G07`), `1 BLOCKED` (`G10`), `1 NOT_EXECUTED` (`G15`).
- **Release M4 `coenergy_m4_release_v001`** : candidat `CANDIDATE_FROZEN`, smoke test synthétique `PASS`, mais **release `BLOCKED`**, test final **`NOT_EXECUTED_BLOCKED`**, intégration **`REPORT_INTEGRATION_BLOCKED`**.
- **Verdict d'assessment** : `ASSESSMENT_BLOCKED` ; rapports : `docs/reports/release/gates_g01_g15.md`, `authorization_status.md`, `final_test_report_m4.md`, `docs/reports/finalization/acceptance_criteria_a01_a20.md/.json`.

## 22. Perspectives

1. **Décider humainement G05** : approuver ou non la proposition `configs/releases/coenergy_m4_release_v002_proposed.json` (actuellement non activée) ou définir un autre candidat conforme, sans altérer le verrou ni les faits historiques.
2. **Implémenter et tester G07** : mécanisme officiel de déverrouillage sûr, distinct du garde d'entraînement, journalisé, à passage unique ; aucune simulation par simple variable d'environnement.
3. **Réévaluer G01–G15** et déclencher l'autorisation uniquement si toutes les conditions sont satisfaites ; exécuter alors un seul passage 35–40 sans réentraînement, réglage ni sélection post-hoc.
4. **Finaliser la gouvernance GitHub** : décision explicite sur droits/licence, périmètre de publication privée, staged explicite après validation, nettoyage contrôlé des chemins locaux et des preuves brutes hors périmètre.
5. **Améliorer la qualité logicielle** : résorber progressivement la dette de formatage sans diff massif non revu, compléter les tests/typage, maintenir les index documentaires sans dupliquer les rapports historiques.
6. **Recherche future** : études multi-seeds/Deep Ensemble et Optuna uniquement dans un nouveau cadre budgétaire et protocole pré-enregistré ; aucune exécution n'est autorisée à ce stade.
