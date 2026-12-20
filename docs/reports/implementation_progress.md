# Suivi d'implémentation — phases CoEnergy P0 → P15

> Date de départ : 2026-12-16
> Dernière mise à jour : 2026-12-18
> Contrainte permanente : batches 35–40 strictement interdits (aucun listing, lecture, accès disque) ; batches 29–34 réservés à une comparaison historique descriptive ; aucun artefact historique M2 modifié.

## Statuts

| Phase | Statut | Notes |
|---|---|---|
| P0 — Audit M2-30E / M2-100E | COMPLETED | Audit lecture seule, rapports `reports/audits/m2_30e_100e/`, tests dédiés. |
| P1 — Diagnostic `HLC_mit`, métadonnées, split interne 1–28 | COMPLETED | Split S1 90/10 par ligne seed 42, manifeste hashé `configs/splits/internal_v001.json`, normalisation train-only, limite d'indépendance documentée. |
| P2 — Infrastructure explicabilité | COMPLETED (code + tests) | Adaptateurs Captum/SHAP paresseux, stockage/reprise, contrats ; extras non installés. |
| P3 — GRU M3 | COMPLETED (code + tests synthétiques) | `ThermalGRU` NTC `(B,240,2)`, moteur `run_series_experiment`, CLI `train_series.py` ; entraînement réel non exécuté ici. |
| P4 — CNN1D-GRU M4 | COMPLETED (code + tests synthétiques) | `ThermalCNNGru` NCT `(B,2,240)` sans pooling global avant GRU, même manifeste que M3. |
| P5 — Campagne explicabilité baselines | COMPLETED (infrastructure) | Protocole hashé, plan/dry-run, parité, reprise, tests ; exécution réelle en attente de checkpoints et extras. |
| P6 — Diagnostic scientifique | COMPLETED (code + tests) | Hypothèses falsifiables `hypotheses_v001.yaml`, diagnostic scientifique, tests. |
| P7 — Optuna encadré | COMPLETED (code + tests, dry-run) | `src/coenergy/tuning/*`, configs `configs/tuning/gru_v001.yaml` et `cnn_gru_v001.yaml`, script `run_optuna_study.py` ; folds `batch_holdout` disjoints 1–28, une étude par cible, objectif MAE par cible, dry-run par défaut, import Optuna paresseux, reprise SQLite. Exécution réelle en attente de l'installation d'Optuna. |
| P8 — Explicabilité optimisés | COMPLETED (infrastructure + parité) | Parité stricte P5/P8 vérifiée par `tests/test_explainability_parity.py` ; exécution réelle en attente du checkpoint optimisé et des extras. |
| P9 — Calibration et traçabilité `batch_id` | COMPLETED | Calibration post-hoc désactivée par défaut, `batch_id` rétrocompatible, nouveaux exports en précision supérieure, historiques inchangés. |
| P10 — Multi-seeds | COMPLETED (code + tests) | Protocole/config/script, agrégation par métrique, bootstrap apparié, dispersion inter-seeds ; exécution réelle non lancée. |
| P11 — Deep Ensembles | COMPLETED (code + tests) | Protocole/config/script, incertitude empirique, tests ; exécution réelle non lancée. |
| P12 — Physics-informed conditionnel | COMPLETED (décision + code) | Aucune contrainte physique supplémentaire approuvée ; portail de refus et régulariseurs conditionnels testés. |
| P13 — Comparaison finale et gel | COMPLETED (verrou) | Classement par cible (MAE primaire, puis RMSE, |NMBE|, R² descriptif, ID), protocole final et verrou `configs/final_protocol.lock.json` valide (`selected_candidate=null`, `release_run_ids=[]`, `test_access_authorized=false`). |
| P14 — Test final 35–40 | BLOCKED | Préparation documentaire et garde par refus permanent uniquement ; aucune fonction d'accès test ; autorisation humaine explicite et nominative requise. |
| P15 — Intégration Kaggle | COMPLETED (code + tests + documentation) | Profils explicites local/Kaggle, contrôle ressources bloquant, reprise checkpoint, MLflow enrichi, module `kaggle_integration`, script de synchronisation, notebooks GRU/CNN1D-GRU, guide, audit local, tests de compatibilité. Aucun réseau ni test accédé. |

## Journal

- Initialisation du journal d'implémentation.
- **P0** : audit M2-30E (4 contrôles) et M2-100E (10 contrôles), rapports et tests.
- **P1** : split interne S1 régénéré ; hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`, normalizer `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` ; tests P1/P3/P4 passants.
- **P2–P4** : infrastructure explicabilité, modèles M3/M4, registre, configs, moteur séries et CLI ; tests synthétiques.
- **P5/P8** : campagnes, protocoles hashés, parité, reprise ; test de parité dédié ajouté (`test_explainability_parity.py`).
- **P6** : diagnostic scientifique et hypothèses falsifiables.
- **P9** : calibration/résidus et traçabilité `batch_id` rétrocompatible.
- **P10/P11** : multi-seeds et deep ensembles (agrégation et incertitude testées).
- **P12** : décision physics-informed documentée ; portail de refus.
- **P13** : comparaison finale, gel et vérification de release ; verrou valide.
- **P14** : préparation bloquée ; aucun accès 35–40.
- **P15** : profils `configs/execution/local_v001.yaml` et `kaggle_v001.yaml`, `src/coenergy/execution.py`, intégration `scripts/train_series.py` (`--execution-config`, `--environment`, `--resume-checkpoint`), reprise checkpoint `Trainer`, enrichissement MLflow, `src/coenergy/kaggle_integration.py`, `scripts/sync_kaggle_workspace.py`, notebooks `notebooks/coenergy_gru_kaggle.ipynb` et `notebooks/coenergy_cnn1d_gru_kaggle.ipynb`, guide `docs/guides/kaggle_execution.md`, audit `reports/audits/kaggle_p15/sync_dry_run.json`, tests `tests/test_kaggle_integration.py`. Audit sans réseau ni accès test.
- **P7** : tuning Optuna encadré, folds internes disjoints, objectif par cible sans score global, dry-run par défaut, import paresseux, reprise SQLite ; tests `tests/test_optuna_tuning.py` passants.
- Validations ciblées exécutées : P15/séries/P8/P12/P13/P14/P9 (50 tests) et P7/P6/P11/P10/P5 (21 tests) ; suite complète : **455 passed** (`pytest -q`). `ruff check` et `ruff format --check` passent sur les nouveaux modules/tests et `scripts/train_series.py`. `scripts/check_final_protocol.py` confirme `ok=true`. Aucun entraînement réel ni accès 35–40.

## Expérimentations réelles (démarrage)

- **Étape 1 — audit pré-entraînement** : dépendances installées (`captum==0.8.0`, `shap==0.47.0`, `optuna==4.2.0`) ; CUDA/GPU RTX 3050 6 GiB disponibles ; profils local/Kaggle validés ; données 1–28 finies/positives et identité `HLC` vérifiée ; smoke test MLflow OK ; verrou P13 valide (`test_access_authorized=false`).
- **Correction bloquante** : le normalizer lié au manifeste verrouillé utilisait le hash du manifeste avant ajout de `normalization_hash`. Ajout de `normalization_binding_hash` dans `internal_splits.py` et adaptation de `series_experiment.py`, `train_series.py`, `run_explainability.py`, `build_internal_split.py` ; hash `db16ab5c…` reproduit exactement sans modifier le manifeste ni les protocoles. Rapport : `reports/experiments/coenergy_real_v001/step1_audit.md`.
- **Dépendances** : NumPy 2.5.5 conservé (pyarrow 26 / MLflow exigent NumPy ≥ 2) malgré la métadonnée `numpy<2` de Captum 0.8.0 ; smoke tests fonctionnels Captum/SHAP/Optuna OK.

## Blocages et autorisations humaines restantes

- **P14 accès test 35–40** : bloqué en attente d'une autorisation humaine explicite et nominative ; aucune fonction d'accès n'est implémentée.
- **Extras `captum==0.8.0`, `shap==0.47.0`, `optuna==4.2.0`** : non installés ; les exécutions réelles P5/P8/P7 et les campagnes réelles dépendent de leur installation/validation de compatibilité Python 3.12 / torch 2.6.0.
- **Publication M2+** : refusée tant que `selected_candidate`/`release_run_ids` du verrou P13 ne sont pas mis à jour par décision humaine.
- **Datasets Kaggle** : restent privés ; licence CC0-1.0 à valider humainement avant tout partage public ; aucun upload/publication effectué.

## Correction de statut datée — 2026-12-18 (remédiation globale P0–P8)

Note ajoutée sans réécrire les entrées historiques ci-dessus ni les rapports d'audit historiques.

- **Extras installés mais non validés fonctionnellement sur données réelles** : `captum==0.8.0`, `shap==0.47.0` et `optuna==4.2.0` sont présents dans l'environnement local (avec `torch 2.6.0+cu124`, `numpy 2.5.5`, `mlflow 3.18.1`). Seuls des smokes synthétiques CPU minuscules (Captum, SHAP) et des validations statiques/dry-run (Optuna) ont été exécutés dans cette remédiation ; aucune explication sur données/checkpoints réels, aucune étude Optuna réelle, aucune base SQLite d'étude et aucun entraînement M0–M4 n'ont été lancés ici.
- **Distinction M2 / M3 (et M4)** : M2 `cnn1d` utilise le contrat M2, le layout `NCT` et son historique propre (validation 29–34, configs `m2_cnn1d*.yaml`) ; M3 `gru` utilise le contrat M3, le layout `NTC` et le split interne `internal_v001` (batches 1–28) ; M4 `cnn_gru` utilise le contrat M4, le layout `NCT` et le même split interne 1–28. Les faits Kaggle lecture seule restent : M2-30E `COMPLETE`, M2-100E `ERROR` après 100 epochs (`missing report artifact git_diff.patch` dans le vérificateur), M3-100E sur `internal_v001` `ERROR` (`MlflowException`, backend fichier MLflow en maintenance) ; leurs sorties ne sont pas accessibles localement et n'ont été ni retéléchargées ni relancées. Les runs M2/M3 ne sont donc pas des candidats validés ; le verrou reste `selected_candidate=null`.
- **Besoin d'un wrapper SHAP ciblé** : les explainers SHAP `DeepExplainer`/`GradientExplainer` attendent une sortie tenseur et non un dictionnaire `{"Hb", "CDT", "HLC"}`. L'adaptateur sélectionne donc explicitement une cible tensorielle via une enveloppe PyTorch (`HLC` = `HLC_mit + HLC_ext`, cibles `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`) ; `shap_permutation` et `shap_kernel` exigent en plus une enveloppe aplatie `(B, 480)` puis un remodelage canonique `(B, 2, 240)`. Les méthodes SHAP non supportées sont refusées explicitement, sans résultat synthétique factice.
- **Mission 2 — modèle d'erreur et jointure** : non implémentés dans cette remédiation ; aucun modèle d'erreur ni jointure de Mission 2 n'est validé ou disponible ici.
- **DuckDB** : son absence n'est pas un blocage pour M3/M4 ; les moteurs séries M3/M4 s'appuient sur les chargeurs PyTorch/parquet existants et le manifeste interne.
- **Contrat d'artefacts et publication P1/P2** : contrats versionnés M0–M4 (`coenergy_artifact_contract_v1`), manifeste (`coenergy_artifact_manifest_v1`) et rapport de publication (`coenergy_publication_report_v1`), finaliseur résilient (`TRAINING_COMPLETED`, `ARTIFACTS_WRITTEN`, `ARTIFACTS_VERIFIED`, `MLFLOW_LOGGED`, `PUBLICATION_COMPLETED`) et omission explicite de `git_diff.patch` sur snapshot propre sans faux fichier vide. Suite CPU complète : 486 passed, 0 erreur/échec/skip, JUnit séparé `reports/remediation/pytest_full_cpu_20261218.xml` ; `reports/junit.xml` historique non modifié. `ruff check` passe sur les fichiers modifiés/nouveaux ; verrou `configs/final_protocol.lock.json` inchangé et valide (`ok=true`).
