# CoEnergy — Identification d'indicateurs thermiques

Dépôt privé CoEnergy, branche de travail `experiment/m2-cnn1d-kaggle`. État scientifique et technique vérifié au **2026-12-20** après la campagne locale M0–M5 et la préparation H6. La vérification de publication H13 est consignée localement dans `docs/reports/h13_github_publication.md` (rapport généré après push). Pour l'historique réel des opérations, voir [`JOURNAL.md`](JOURNAL.md) ; pour les index de preuves, voir [`docs/reports/README.md`](docs/reports/README.md).

> **Statut** : dépôt **privé** ; droits de publication et licence **non tranchés** (aucune licence ajoutée). Les résultats de test indépendant disponibles sont **locaux** et vérifiés ; la préparation/soumission Kaggle distante H6 **n'est pas** une exécution distante vérifiée et aucun résultat distant n'est revendiqué.

## Table des matières

1. [Présentation scientifique](#1-présentation-scientifique)
2. [Architecture réelle](#2-architecture-réelle)
3. [Environnement reproductible](#3-environnement-reproductible)
4. [Protocole des données](#4-protocole-des-données)
5. [État des modèles M0–M5](#5-état-des-modèles-m0m5)
6. [Campagne finale M0–M5](#6-campagne-finale-m0m5)
7. [Livrables officiels](#7-livrables-officiels)
8. [Limites et perspectives](#8-limites-et-perspectives)
9. [Vérification finale](#9-vérification-finale)

## 1. Présentation scientifique

CoEnergy traite de la **régression thermique multivariée** : identifier des paramètres physiques interprétables d'un bâtiment à partir de séries temporelles de température intérieure `T_int` (°C) et de puissance de chauffage `U` (W).

- **Entrées** : deux canaux `T_int` et `U`, fenêtre de `T = 240` pas de `120 s` (8 h) ; pour M1, 30 features tabulaires `features_30_v002`.
- **Sorties physiques** : `HLC`, `HLC_mit`, `HLC_ext` (W/K) et `tau_b`, `tau_n`, `tau_inf` (h). Contrat modèle interne : clés `HLC`, `Hb` (2 composantes), `CDT` (3 composantes), ordre canonique `HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf`.
- **Contraintes physiques** : positivité des sorties (`softplus` + plancher numérique pour M1–M5 ; buffers positifs pour M0) et identité structurelle `HLC = HLC_mit + HLC_ext`, tolérance de contrôle `1e-3 W/K`.
- **Objectifs scientifiques** : comparer six architectures M0–M5 sur un protocole commun préenregistré, contrôler la cohérence physique, quantifier les erreurs par cible et par batch, tracer la provenance et documenter honnêtement les limites. Aucune conclusion causale n'est autorisée (`causal_claim=false`).

## 2. Architecture réelle

```text
src/coenergy/
├── __init__.py, config.py, tracking.py, lineage.py, execution.py, kaggle_integration.py
├── analysis/
├── data/           # schema, loader, validation, manifest, splits, normalization, internal_splits, torch_dataset, series_dataset, series_normalization, dataset, paths
├── features/       # schema features_30_v002, extraction, pipeline, quality
├── models/         # base, registry, factory, baseline (M0), mlp (M1), cnn1d (M2), gru (M3), cnn_gru (M4), lstm (M5)
├── training/       # loop, trainer, checkpoints, artifacts, artifact_contract, experiment, cnn_experiment, series_experiment, physics_regularizers, seeding, callbacks, metrics, publication
├── evaluation/     # metrics, evaluator, residuals, calibration, comparison, diagnostics, predictions, science,
│                   # mission2, mission2_models, mission2_complete, multiseed,
│                   # final_comparison, final_test_guard, final_test_campaign, release_m4
├── explainability/ # contracts, adapters, captum_adapter, shap_adapter, campaign, sampling, storage
├── uncertainty/    # ensembles
├── tuning/         # config, folds, runner, spaces
├── quality/        # moteur CQAF en lecture seule et inspecteurs
└── utils/          # environment, serialization
```

Séparation des responsabilités :

- **Code source** : package modulaire `src/coenergy/`, sans duplication des modules centraux (`metrics`, `trainer`, `normalization`, `evaluator`, `registry`, `final_test_guard`).
- **Données** : `Batchs/`, `data/raw/`, `data/processed/`, `data/manifests/` ; les données brutes et dérivées volumineuses ne sont pas versionnées.
- **Configuration** : `configs/` (modèles, split `internal_v001`, protocole final verrouillé, releases, autorisations, exécution, explicabilité, tuning).
- **Expériences et preuves** : `reports/` (sorties synthétiques, preuves archivées) ; `reports/kaggle/raw/` exclu de Git.
- **Notebooks** : `notebooks/` (assessment final 16 sections, release M4, notebooks M0–M5 historiques, préparation Kaggle, campagne finale locale, notebook H6 préparé).
- **Documentation** : `docs/` et `docs/reports/` (protocoles, audits, rapports H9/H11/H12/H13, rapports scientifiques).
- **Tests** : `tests/` (suite pytest CPU sans dataset complet ; 538 tests collectés).
- **CI/CD** : `.github/workflows/ci.yml`, `ml-validation.yml`, `cd.yml`.
- **Outillage** : `pyproject.toml`, `uv.lock`, `.python-version`, `Makefile`.

Modules clés de la campagne : `coenergy.evaluation.final_test_guard` (garde P14/G07, refus par défaut, autorisation hashée, journalisation, lease unique), `coenergy.evaluation.final_test_campaign` (audit, inférence M0–M5, métriques, contrôles, figures, rapports), `coenergy.evaluation.release_m4` (vérification des artefacts M4 gelés).

## 3. Environnement reproductible

- **Python** : `.python-version` = `3.12`, `requires-python = "==3.12.*"`, testé `Python 3.12.15`.
- **Gestionnaire** : `uv 0.13.4` ; verrou `uv.lock` non modifié (177 paquets résolus).
- **Commande d'installation complète** (extras optionnels inclus) :

```bash
uv lock --check
uv sync --locked --all-groups --extra explain-captum --extra explain-shap --extra tuning
uv run python --version
uv pip check
```

> `uv sync --locked` seul est cohérent avec le lock mais retire les extras optionnels (`captum`, `shap`, `optuna`) ; 9 tests d'explicabilité échouent alors faute de dépendances optionnelles. La CI et la suite complète installent les extras verrouillés. `python -m pip check` n'est pas disponible dans le venv uv sans module `pip` ; `uv pip check` a été utilisé et passe.

- **Tests et qualité** :

```bash
uv run ruff check src tests scripts        # gate CI : All checks passed!
uv run pytest -q                           # avec extras : 538 passed, 4 warnings
uv run python scripts/ci_checks.py configs --report reports/ci_configs.md
uv run python scripts/ci_checks.py imports --report reports/ci_imports.md
uv run python scripts/ci_checks.py integrity --report reports/ci_integrity.md
```

`uv run ruff check .` remonte 365 erreurs préexistantes concentrées dans les notebooks historiques et scripts racine hors périmètre CI ; le gate CI reste `ruff check src tests scripts`. La dette de formatage historique (`ruff format --check`) est préservée sans reformatage massif.

- **Imports vérifiés** : `coenergy.config`, `coenergy.data`, `coenergy.features`, `coenergy.models`, `coenergy.training`, `coenergy.evaluation`, `coenergy.quality`, ainsi que `final_test_guard`, `final_test_campaign`, `release_m4`, `data.schema`, `models.factory`.
- **CI GitHub Actions** : trois workflows présents et inspectés (`ci.yml`, `ml-validation.yml`, `cd.yml`) : `uv sync --locked`, torch CPU, Ruff `src tests scripts`, `ci_checks`, pytest sans GPU/dataset complet, permissions `contents: read` pour CI/ML validation, MLflow secret optionnel, CD manuel avec approbation production. Aucun accès aux batches 35–40, aucun téléchargement automatique du dataset final, aucun contournement P14/G07. L'exécution distante de la CI est vérifiée après push dans H13 (voir rapport H13).

## 4. Protocole des données

| Batches | Rôle |
|---|---|
| 1–28 | Développement interne et validation interne `internal_v001` (`row_random` 90/10, seed 42 : 1 260 000 train / 140 000 validation interne) |
| 29–34 | Validation historique/descriptive uniquement ; jamais utilisés pour la sélection |
| 35–40 | Test indépendant final ; accès uniquement via autorisation humaine explicite et mécanisme P14/G07 |

- **Données brutes du test final non publiées** : `Batchs/`, le dataset privé `coenergy-final-test` et les prédictions volumineuses ne sont pas versionnés ; aucun batch 35–40 brut n'est inclus dans Git.
- **Normalisation train-only** : ajustée uniquement sur le train interne (batches 1–28) ; hash normalizer `db16ab5c…` pour les séries ; normalisation spécifique M1 `features_30_v002` ; aucun batch 29–40 dans le fit.
- **Accès test réel** : la campagne locale a consommé **une seule fois** l'autorisation `coenergy_final_test_m0_m5_v001` (`lease` local `CONSUMED_SINGLE_PASS`, journal distinct dans `reports/kaggle/final_test_campaign/`). Une autorisation distincte `coenergy_final_test_m0_m5_kaggle_v001` et un addendum H6 ont été enregistrés pour une éventuelle passe distante Kaggle unique séparée ; le lease local historique reste inchangé.
- **Limite** : la clé `(batch_id, row)` est opérationnelle et ne prouve pas l'indépendance physique entre simulations/bâtiments/scénarios.

## 5. État des modèles M0–M5

| Modèle | Code présent | Instanciable | Entraînement vérifié | Test indépendant vérifié |
|---|---|---|---|---|
| M0 `M0_MeanBaseline` | Oui (`models/baseline.py`) | Oui (préflight synthétique) | Oui — run `5e5bfd62a8b4432eaba8b047656ee783`, `VERIFIED` interne | Local : oui — campagne 35–40 `RESULTS_VERIFIED` ; Kaggle distant : non vérifié |
| M1 `M1_MLP` | Oui (`models/mlp.py`) | Oui | Oui — run `39d01d12caed4b8f98d56cd0841e1875`, `VERIFIED` interne | Local : oui ; Kaggle distant : non vérifié |
| M2 `M2_CNN1D` | Oui (`models/cnn1d.py`) | Oui | Oui — run `229e22fcdfa246c2b6e0b52cab2a1cca`, `VERIFIED` interne | Local : oui ; Kaggle distant : non vérifié |
| M3 `M3_GRU` | Oui (`models/gru.py`) | Oui | Oui — run `6a1a98273fd647479506680ffdc408e9`, `VERIFIED` interne | Local : oui ; Kaggle distant : non vérifié |
| M4 `M4_CNNGru` | Oui (`models/cnn_gru.py`) | Oui | Oui — run `381c3194a2ab4888a0fabe1de1938e45`, `VERIFIED` interne (31/31 contrôles) | Local : oui ; Kaggle distant : non vérifié |
| M5 `M5_LSTM` | Oui (`models/lstm.py`) ; extension registre `configs/model_registry_extensions/m5_lstm.toml` | Oui | Oui — run `d3cb2752452940199829214975909c57`, `VERIFIED` interne | Local : oui ; Kaggle distant : non vérifié |

- **Ne pas confondre** : architecture déclarée, implémentation, instanciation, entraînement vérifié et évaluation indépendante sont distingués ci-dessus.
- Les six modèles disposent d'un entraînement interne vérifié (`6/6 VERIFIED`, validation 1–28, `test_used=false`) et ont été évalués localement sur le test indépendant 35–40 dans la campagne commune M0–M5, en inférence seule.
- Les checkpoints/normalizers/configs gelés ont été vérifiés par SHA-256 avant la campagne locale (`docs/reports/phase_g_preregistration/model_cohort_manifest.json`).
- Aucun candidat n'est sélectionné officiellement (`selected_candidate=null`, `release_run_ids=[]`) ; aucun gagnant n'est proclamé.

## 6. Campagne finale M0–M5

### Protocole et garde P14/G07

- **Protocole** : `coenergy_final_v001` (verrou P13 `configs/final_protocol.lock.json`, SHA `7c4224b6…`, `test_access_authorized=false`, `selected_candidate=null`).
- **Garde P14/G07** : `P14_ACCESS_IMPLEMENTED=true` ; refus par défaut ; autorisation humaine explicite hashée, périmètre batches 35–40 / modèles M0–M5, vérification des hashes, journalisation horodatée et **lease à passage unique**. Le garde d'entraînement (`SeriesSimulationDataset`/`load_batch`) reste inchangé et refuse 35–40 par défaut.
- **Autorisation locale** : `configs/authorizations/final_test_campaign_m0_m5_v001.json` ; approbation enregistrée sans signature cryptographique inventée ; lease local `CONSUMED_SINGLE_PASS`.
- **Addendum H6** : `docs/protocols/h6_kaggle_protocol_addendum.md/.json` ; autorisation distincte `configs/authorizations/final_test_campaign_m0_m5_kaggle_v001.json` pour une éventuelle passe Kaggle unique séparée, sans réutilisation du lease local.

### Exécution locale vérifiée (référence)

- Notebook exécuté avec véritable kernel Jupyter (`ipykernel`, kernel `python3`) : `notebooks/release/coenergy_final_test_campaign_m0_m5_kaggle.ipynb` (18 sections, 18/18 cellules code OK, 0 erreur ; SHA-256 `ceadb2d4…`).
- **6 batches × 50 000 lignes = 300 000 lignes** ; hashes des six batches vérifiés avant chargement ; un seul passage.
- **Inférence uniquement** : aucun entraînement, fine-tuning, recalibrage, tuning ou sélection post-test.
- **Métriques** : MAE, MSE, RMSE, R², biais, NMBE, médiane, P90/P95/P99, max absolu, CV(RMSE), écart-type résiduel, MAE relative, Pearson, ratio σ, taux positifs ; globales, par cible, par batch et variabilité inter-batch (7 tables CSV).
- **Contrôles physiques** : positivité 100 % sur les 6 modèles et 6 cibles ; identité `HLC = HLC_mit + HLC_ext` écart max `1.52587890625e-05 W/K` (< `1e-3`) ; 0 NaN/Inf ; 0 doublon `(batch_id,row)`.
- **Vérification indépendante** depuis prédictions sauvegardées : `RESULTS_VERIFIED`, écart max de recalcul des métriques `0.0`, écart CSV↔Parquet `4.999947e-10`.
- **Figures** : 25 figures PNG + PDF (MAE, RMSE, R², biais, performance par batch, distribution des erreurs absolues, réel/prédit et résidus par cible, positivité, identité HLC, performance vs paramètres, ressources, variabilité inter-batch, dashboard global).
- **Rapports** : `reports/kaggle/final_test_campaign/report.md/.json`, `reproducibility_report.*`, `execution_journal.*`, `incident_report.*`, manifestes et `docs/reports/final_test_campaign/` (audit, synthèse, gates, incident).
- **Résultats descriptifs (HLC, MAE locale)** : M0 `35.1135`, M1 `29.8675`, M2 `25.8990`, M3 `21.7031`, M4 `21.5846`, M5 `21.3505` W/K — aucun gagnant officiel proclamé, aucune sélection post-test.
- **Incident documenté** : premier passage notebook après inférence réelle complète et vérification réussie, échec d'assertion dû à une sérialisation booléenne JSON `bool→0/1` ; rapports régénérés depuis prédictions sauvegardées sans nouvel accès test (écart métriques `0.0`), notebook rejoué en mode reprise/idempotent (18/18 OK). Détail : `docs/reports/final_test_campaign/incident_report.md`.

### Préparation et état Kaggle distant H6

- **Autorisation H6 enregistrée** : décision humaine « `oui autoriseeeerrrr` » via conversation ChatGPT, sans nom légal inventé ni signature cryptographique ; addendum protocolaire hashé ; nouveau lease/Journal dédiés `/kaggle/working/coenergy_final_test_campaign_kaggle_h6/` ; le lease local historique reste `CONSUMED_SINGLE_PASS`.
- **Bundle code privé H6** : `reports/kaggle/h6_kaggle_preparation/code_bundle/` (code/configs/checkpoints/normalizers vérifiés, aucune donnée brute de test) ; manifeste SHA-256 `10297197…` ; dataset privé téléversé `boulbebabouchelliga/coenergy-h6-code-m0-m5-v1` (statut `ready`).
- **Notebook contraintes H6** : `notebooks/release/coenergy_h6_kaggle_final_campaign_m0_m5.ipynb` (18 sections), bloqué par défaut sans autorisation distante, vérifie le bundle et les manifestes avant toute lecture ; SHA-256 `3dd05c45…`.
- **État distant réel** : le notebook H6 a été poussé en version 2 ; **aucune exécution distante n'est vérifiée comme réussie** et aucun résultat Kaggle distant n'est présenté. Une tentative antérieure a été annulée par erreur par l'utilisateur ; le dernier statut consulté est en erreur/non concluant. La comparaison local/Kaggle (`scripts/compare_local_kaggle_campaign.py`) est préparée et testée en auto-comparaison (`PASS`) mais n'est pas appliquée à des résultats distants inexistants.
- **Ne pas confondre** : la campagne locale vérifiée n'est **pas** une exécution Kaggle distante ; les livrables H6 de préparation ne constituent pas une preuve d'exécution distante.

## 7. Livrables officiels

| Livrable | État | Preuve / emplacement |
|---|---|---|
| 1. `notebooks/assessment_coenergy_final.ipynb` | Présent, exécuté avec véritable kernel Jupyter (`ipykernel`), 16 sections, 16/16 cellules code OK, 0 erreur ; vérification `PASS` | `docs/reports/finalization/assessment_notebook_execution_report.json`, `assessment_notebook_verification.json` ; notebook campagne locale 18 sections vérifié séparément |
| 2. Architecture Python modulaire | Présente (`src/coenergy/`), imports réels testés 12/12, modules M0–M5 et gardes P14/G07 présents | `src/coenergy/`, `tests/`, audit H9 |
| 3. `pyproject.toml` | Présent ; dépendances, extras, groupes dev/notebook, package Hatchling `src/coenergy` ; `uv lock --check` PASS | `pyproject.toml`, `docs/reports/h9_reproducibility_audit.md` |
| 4. `uv.lock` | Présent et inchangé ; 177 paquets résolus ; synchronisation verrouillée testée | `uv.lock`, audit H9 |

## 8. Limites et perspectives

- **Identifiabilité** : `HLC_mit` reste peu identifiable seul (R² interne M4 `0.208` vs `HLC_ext` `0.913`) ; colinéarité des features (18 features, rang 14) et attribution non indépendante de `HLC = HLC_mit + HLC_ext`.
- **Prédiction** : biais négatifs sur `HLC` et les constantes de temps ; robustesse inter-batch locale ne remplace pas une réplication indépendante distante ; split `row_random` sans identifiant scientifique d'indépendance.
- **Explicabilité** : 3 échecs `shap_deep` (background requis) non masqués ; méthodes non supportées explicites ; pas de conclusion causale.
- **Optuna / multi-seeds / Deep Ensemble** : Optuna non exécuté (`BLOCKED_GPU_QUOTA_AND_BUDGET`, `ABANDONED_OUT_OF_SCOPE`) ; aucun résultat inventé.
- **Gouvernance** : G05 reste `PASS_WITH_WARNINGS` pour la release M4 historique v001 (non converti en PASS) ; release M4 `BLOCKED` ; historique G01–G15 non modifié par la campagne M0–M5.
- **Qualité** : `ruff check .` conserve 365 erreurs préexistantes hors gate CI ; formatage historique non massivement réécrit.
- **Kaggle** : exécution distante H6 non vérifiée ; aucun résultat distant ni log Kaggle fabriqué. Une nouvelle exécution devra être contrôlée dans un notebook Kaggle exécuté et ses sorties comparées aux références locales sans forcer l'égalité.
- **Publication** : dépôt privé ; licence/droits non décidés ; les prédictions CSV/Parquet volumineuses, checkpoints, bundles binaires et preuves contenant des chemins locaux ou des données brutes sont exclus du dépôt public/commit.

Perspectives : réplication distante Kaggle validée (si autorisée et réussie) avec comparaison local/Kaggle documentée ; résorption progressive de la dette de formatage ; études multi-seeds/Optuna dans un cadre budgétaire et protocolaire distinct ; décision humaine sur licence/droits.

## 9. Vérification finale

- **Branche de départ** : `experiment/m2-cnn1d-kaggle`, HEAD de départ `bf6c7639e2a21b76572eb3235427cfd37c4d5c24`.
- **Contrôles H9** : `uv lock --check` PASS ; `uv sync --locked` PASS (avec réserve extras) ; imports 12/12 PASS ; `ruff check src tests scripts` PASS ; `pytest -q` avec extras `538 passed, 4 warnings` ; `ruff check .` FAIL 365 erreurs préexistantes ; CI live `NOT_VERIFIED` avant push → vérifiée après push dans H13.
- **Vérification des données** : aucun batch 35–40 lu pendant H9/H11/H12/H13 ; `FINAL_TEST_DATA = NOT_ACCESSED` pour ces phases.
- **Intégrité historique** : résultats locaux et manifestes historiques préservés ; aucun commit/push forcé, aucune réécriture d'historique.
- **Rapports H9/H11/H12/H13** : `docs/reports/h9_reproducibility_audit.*`, `docs/reports/h11_campaign_commit_audit.*`, `docs/reports/h12_readme_update.md`, `docs/reports/h13_github_publication.*`.
