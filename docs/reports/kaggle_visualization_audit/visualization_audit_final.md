# Audit final — préparation notebook Kaggle et visualisations CoEnergy (Phase A)

- **Date** : 2026-12-20
- **Périmètre** : audit en lecture seule du dépôt, des modules, données autorisées, résultats MLflow, modèles, historiques, figures, rapports, environnement Kaggle et préparation GitHub. **Aucun accès à `Batchs/` ni aux batches 35–40 ; aucun entraînement, aucune campagne finale, aucun staging/commit/push.**
- **Rapports produits** (seuls fichiers créés en Phase A) :
  - `docs/reports/kaggle_visualization_audit/visualization_inventory.md`
  - `docs/reports/kaggle_visualization_audit/visualization_inventory.json`
  - `docs/reports/kaggle_visualization_audit/model_history_inventory.md`
  - `docs/reports/kaggle_visualization_audit/data_source_inventory.md`
  - `docs/reports/kaggle_visualization_audit/visualization_coverage_matrix.md`
  - `docs/reports/kaggle_visualization_audit/kaggle_environment_audit.md`
  - `docs/reports/kaggle_visualization_audit/github_kaggle_integration_audit.md`
  - `docs/reports/kaggle_visualization_audit/visualization_audit_final.md`

## 1. Verdict Phase A

# `READY_WITH_WARNINGS`

Le dépôt dispose de suffisamment de sources internes vérifiées pour construire le notebook scientifique final et les visualisations internes en Phase D/E, sous réserve des avertissements ci-dessous. **La campagne finale 35–40 reste `BLOCKED`** par les gates de release (G05 `PASS_WITH_WARNINGS`, G07 `FAIL`, G10 `BLOCKED`, G15 `NOT_EXECUTED`) : l'autorisation utilisateur de campagne ne remplace pas les prérequis techniques et l'autorisation officielle.

## 2. Inventaire des modules principaux

| Chemin | Rôle | Classes / éléments clés | Fonctions principales | Dépendances | Maturité | Kaggle | Limites | Réutilisation |
|---|---|---|---|---|---|---|---|---|
| `src/coenergy/config.py` | Configuration centralisée validée | `ConfigError`, `DataConfig`, `ModelConfig`, `TrainingConfig`, `ProjectConfig`, `M2*` | `load_yaml`, `load_*_config`, `validate_consistency`, `load_project_config` | PyYAML, pathlib | `VERIFIED` (tests config) | Compatible | Configuration M0 historique `output_activation: softplus` déclarative non appliquée | Importer les loaders ; ne pas recoder de chemins |
| `src/coenergy/data/loader.py` | Chargement batchs + garde test | `ToSaveSimul` | `load_batch`, `list_batches`, `batch_path`, `iter_batches` | torch, pathlib | `VERIFIED` | Compatible sous réserve chemins Kaggle | Refuse 35–40 ; ne jamais appeler sur test en Phase A | Charger via dataset dev uniquement (1–34) |
| `src/coenergy/data/schema.py` | Schéma/contrats/constantes | constantes | dimensions, labels, `TEST_BATCHES`, `CONSTRAINT_TOLERANCE` | aucun | `VERIFIED` | Compatible | Unités tau = h dans le dépôt | Importer constantes pour titres/unités |
| `src/coenergy/data/validation.py` | Validation batch | `BatchValidationError`, `BatchValidationReport` | `validate_batch`, `validate_batch_report`, `collect_validation_issues` | torch, numpy | `VERIFIED` | Compatible | Nécessite données chargées | Utiliser dans notebook dev avec batchs autorisés |
| `src/coenergy/data/internal_splits.py` | Split interne 1–28 | `InternalSplitError` | `build_internal_split`, `validate_internal_split`, `manifest_hash`, `split_batches` | numpy, torch, hashlib | `VERIFIED` | Compatible | Split `row_random` sans indépendance garantie | Réutiliser manifeste/contrôles |
| `src/coenergy/data/series_dataset.py` | Dataset séries lazy | `SeriesSimulationDataset`, `SeriesDatasetError` | `detect_layout`, `extract_batch_arrays`, `validate_allowed_batch_ids` | torch, pyarrow | `VERIFIED` | Compatible | Un batch en mémoire ; chemins à configurer | Utiliser pour EDA temporelle Kaggle |
| `src/coenergy/data/normalization.py`, `series_normalization.py` | Normalisation train-only | `NormalizationError` | `fit_standard_scaler`, `transform_frame`, `fit_series_normalization`, `load_or_fit_series_normalization` | numpy, pandas, sklearn, torch | `VERIFIED` | Compatible | Ne pas ajuster sur validation/test | Charger normalizer gelé (`db16ab5c…`) |
| `src/coenergy/data/dataset.py`, `manifest.py`, `torch_dataset.py`, `splits.py` | Partitions Parquet, manifestes, datasets, splits historiques | `DatasetError`, `ThermalSimulationDataset` | `write_partition`, `build_dataset_manifest`, `verify_manifest` | pandas, pyarrow, torch | `VERIFIED` (tests) | Compatible | Ne pas confondre `splits.py` 29–34 historique et `internal_v001` | Réutiliser métadonnées/manifests |
| `src/coenergy/features/schema.py`, `extraction.py`, `pipeline.py`, `quality.py` | Contrat 30 features et extraction/qualité | `FeatureSpec`, `FeatureAccumulator`, `FeatureExtractionError` | `extract_features`, `build_batch_frame`, `feature_statistics`, `make_figures` | torch, numpy, pandas, matplotlib | `VERIFIED` | Compatible | Colinéarité / redondances documentées | Réutiliser pour figures features |
| `src/coenergy/models/base.py` | Contrat commun sorties | `ModelContractError`, `ThermalModelProtocol` | `validate_model_output` | torch | `VERIFIED` | Compatible | Tolérance HLC `1e-3` | Valider toute inférence |
| `src/coenergy/models/baseline.py` | M0 MeanBaseline | `MeanBaseline` | `forward`, `architecture_config` | torch | `VERIFIED` | Compatible | **Pas de Softplus** ; buffers positifs ; 0 paramètre ; pas d'historique d'epoch | Instancier via factory ou classe |
| `src/coenergy/models/mlp.py` | M1 MLP features 30 | `ThermalModel`, `MLPEncoder` | `forward`, `inverse_softplus` | torch | `VERIFIED` | Compatible | 4 229 paramètres | Instancier via factory |
| `src/coenergy/models/cnn1d.py` | M2 CNN1D séries | `ThermalCNN1D`, `CNN1DEncoder` | `forward` | torch | `VERIFIED` | Compatible | Layout `NCT` ; 36 581 paramètres | Instancier via factory |
| `src/coenergy/models/gru.py` | M3 GRU séries | `ThermalGRU` | `forward` | torch | `VERIFIED` | Compatible | Layout `NTC` ; 13 381 paramètres | Instancier via factory |
| `src/coenergy/models/cnn_gru.py` | M4 CNN1D-GRU hybride | `ThermalCNNGru`, `TemporalCNNEncoder` | `forward` | torch | `VERIFIED` | Compatible | 19 557 paramètres ; candidat gelé G05 warning | Instancier via factory |
| `src/coenergy/models/lstm.py` | M5 LSTM séries | `ThermalLSTM` | `forward` | torch | `VERIFIED` | Compatible | 17 733 paramètres ; registre extension | Instancier via factory |
| `src/coenergy/models/factory.py`, `registry.py` | Résolution sécurisée registre | `ModelNotImplementedError`, `RegistryError`, `ModelRecord` | `build_model`, `model_metadata`, `load_registry` | tomllib, importlib, torch | `VERIFIED` | Compatible | Modèle sans module/classe échoue explicitement | Utiliser factory, ne pas dupliquer |
| `src/coenergy/training/trainer.py`, `loop.py`, `callbacks.py`, `seeding.py` | Boucle, perte, callbacks, seeds | `Trainer`, `TrainingResult`, `RunContext`, `EarlyStopping`, `LossWeights` | `compute_loss`, `train_one_epoch`, `validate_loss`, `predict_physical`, `plot_training_curves` | torch, numpy, matplotlib | `VERIFIED` | Compatible | Déterminisme GPU non garanti | Réutiliser pour comprendre loss/historiques |
| `src/coenergy/training/experiment.py`, `cnn_experiment.py`, `series_experiment.py` | Orchestration entraînements M1/M2/M3–M5 | `ExperimentOutcome`, `CNNExperimentOutcome`, `SeriesExperimentOutcome` | `run_training_experiment`, `run_cnn_experiment`, `run_series_experiment` | torch, numpy, mlflow (via publication) | `VERIFIED` | Compatible | Ne jamais relancer sans autorisation ; M0 sans historique | Lire contrats/configs, pas relancer |
| `src/coenergy/training/checkpoint.py`, `artifacts.py`, `artifact_contract.py`, `publication.py` | Checkpoints/artefacts/manifestes/MLflow publication | `ArtifactWriter`, `ArtifactError`, `ArtifactContract` | `save_checkpoint`, `load_checkpoint`, `verify_artifact_manifest` | torch, yaml, json | `VERIFIED` | Compatible | `torch.load(weights_only=False)` : checkpoints de confiance uniquement | Utiliser pour vérifier hashes/artefacts |
| `src/coenergy/training/physics_regularizers.py` | Portail P12 | `PhysicsRegularizerError` | `available_physics_regularizers`, `get_physics_regularizer` | stdlib | `IMPLEMENTED` / aucune contrainte additionnelle approuvée | Compatible | Ne pas inventer de pénalités | Mentionner dans limites |
| `src/coenergy/evaluation/metrics.py`, `evaluator.py`, `predictions.py`, `residuals.py` | 66 métriques, évaluation, canonicalisation, résidus | `EvaluationError`, `EvaluationResult`, `PredictionFormatError` | `evaluate_all`, `evaluate_predictions`, `canonical_predictions`, `residuals`, `check_hlc_consistency` | numpy, pandas | `VERIFIED` | Compatible | Résidus signés `r = prédit − réel` ; unités h | Réutiliser pour figures prédictions/résidus |
| `src/coenergy/evaluation/diagnostics.py`, `calibration.py`, `comparison.py` | Diagnostics, calibration descriptive, comparaison | `CalibrationError` | `calibration_stats`, `decile_error_table`, `hlc_mit_accounting`, `compare_models` | numpy, pandas | `VERIFIED` | Compatible | Calibration post-hoc interdite par défaut | Réutiliser pour analyses |
| `src/coenergy/evaluation/final_comparison.py`, `final_test_guard.py` | Comparaison descriptive + verrou P13/P14 | `FinalProtocolError`, `FinalTestAccessError` | `check_protocol_lock`, `require_test_access`, `validate_release_authorization` | stdlib | `VERIFIED` ; P14 `NOT_IMPLEMENTED` (`P14_ACCESS_IMPLEMENTED=False`) | Compatible | **Ne jamais contourner** ; test 35–40 refusé | Vérifier gates avant toute campagne |
| `src/coenergy/evaluation/release_m4.py` | Gel/vérification/inférence M4 | `ReleaseM4Error` | `verify_m4_artifacts`, `load_m4_inference_bundle`, `predict_series_physical`, `predefined_evaluation_plan`, `run_m4_smoke_test` | torch, numpy, pandas, yaml | `VERIFIED` artefacts 31/31 | Compatible | Release `BLOCKED` ; G05 warning | Préparer checkpoints gelés M4 uniquement après décision |
| `src/coenergy/evaluation/mission2_complete.py`, `mission2_models.py`, `mission2.py`, `science.py`, `multiseed.py` | Mission 2 A–J, campagnes, diagnostic, multi-seeds | `Mission2Error`, `CampaignError`, `ModelCampaign`, `ScienceDiagnosticError`, `MultiSeedError` | `run_analyses`, `run_campaign`, `build_science_diagnostic`, `aggregate_seed_metrics` | numpy, pandas, scipy, sklearn, matplotlib | `VERIFIED` (Mission 2 complète) | Compatible | Descriptif, `causal_claim=false` ; M3 v6 et M4 séparés | Réutiliser résultats et figures validées |
| `src/coenergy/explainability/` | Adaptateurs Captum/SHAP, contrats, sampling, stockage, campagne | `ExplanationContractError`, `OptionalDependencyError`, `ExplanationStore`, `SamplingPlan` | `explain_captum`, `explain_shap`, `explain_shap` lazy, `deterministic_sample`, `build_context`, `validate_protocol` | torch, numpy, captum/shap optionnels | `IMPLEMENTED_AND_EXECUTED` (p29 v2 24/27) | Compatible si extras installés | `shap_deep` échoue (background requis) ; HLC dérivé ; dépendances optionnelles | Utiliser stores/CSV p29 v2 ; afficher échecs |
| `src/coenergy/tracking.py`, `utils/environment.py`, `lineage.py` | MLflow, environnement, provenance Git/snapshot | — | `setup_mlflow`, `start_model_run`, `collect_environment`, `resolve_provenance` | mlflow, torch, subprocess | `VERIFIED` | Compatible | Store SQLite local ; secret MLflow non affiché | Lire les preuves MLflow, ne pas modifier |
| `src/coenergy/tuning/config.py`, `folds.py`, `spaces.py`, `runner.py` | Encadrement Optuna | `TuningConfig`, `TuningFoldError`, `TuningError` | `build_tuning_plan`, `run_study`, `require_optuna` | optuna import paresseux | `IMPLEMENTED_NOT_EXECUTED` | Compatible | Aucune étude réelle ; quota bloqué | Présenter l'état et dry-runs seulement |
| `src/coenergy/uncertainty/ensembles.py` | Deep Ensembles/intervalles | `DeepEnsembleError` | `aggregate_ensemble`, `ensemble_interval_coverage` | numpy | `IMPLEMENTED_NOT_EXECUTED` (multi-seeds bloqués) | Compatible | Dépend de multi-seeds non exécutés | Mentionner limites |
| `src/coenergy/quality/` | CQAF lecture seule (92 règles) | `QualityEngine`, inspecteurs, `RuleRegistry` | `main`, inspections, rapports | stdlib + inspecteurs | `VERIFIED` (tests) | Compatible | Seuils provisoires | Utiliser sans créer un second moteur |
| `src/coenergy/kaggle_integration.py`, `execution.py` | Profils local/Kaggle, packaging et garde-fous | `KaggleIntegrationError`, `KaggleSecurityError`, `ExecutionProfile` | `audit_existing_kaggle_assets`, `package_code_bundle`, `compatibility_report`, `load_execution_profile` | stdlib, yaml | `VERIFIED` | **Cœur de l'intégration Kaggle** | Ne pas inclure de données/secrets ; dataset final séparé | Réutiliser pour bundle code Kaggle |
| `src/coenergy/analysis/` | Paquet placeholder | — | — | — | `MISSING/VIDE` | — | Ne pas dupliquer d'analyse | Utiliser `evaluation`/`analysis` existants |

## 3. État des six modèles et des historiques

| Modèle | Implémenté / instanciable | Entraîné / vérifié | Évalué interne | Validé scientifiquement | Historique par époque | Courbe |
|---|---|---|---|---|---|---|
| M0 | Oui (`MeanBaseline`) | Oui — `5e5bfd62…`, `VERIFIED` | Oui — 140 000 lignes, 66 métriques | **Non** | **INDISPONIBLE** | **ABSENTE** |
| M1 | Oui (`ThermalModel`) | Oui — `39d01d12…`, `VERIFIED` | Oui | **Non** | 100 lignes + MLflow 100 steps | Oui, validée |
| M2 | Oui (`ThermalCNN1D`) | Oui — `229e22fc…`, `VERIFIED` | Oui | **Non** | 95 lignes + MLflow 95 steps | Oui, validée |
| M3 | Oui (`ThermalGRU`) | Oui — `6a1a9827…`, `VERIFIED` | Oui | **Non** | 100 lignes + MLflow 100 steps | Oui, validée |
| M4 | Oui (`ThermalCNNGru`) | Oui — `381c3194…`, `VERIFIED` | Oui | **Non** — release `BLOCKED` | 100 lignes + MLflow 100 steps | Oui, validée |
| M5 | Oui (`ThermalLSTM`) | Oui — `d3cb2752…`, `VERIFIED` | Oui | **Non** | 100 lignes + MLflow 100 steps | Oui, validée |

- Tous les candidats sont `eligible_for_selection=false` (`declared_descriptive_only`). Aucun meilleur modèle n'est déclaré.
- Les historiques M1–M5 sont authentiques (`training_history.csv`, `artifact_manifest.json` mandatory `VERIFIED`, MLflow metrics par epoch). **M0 n'a que 66 métriques finales à step=0** : afficher « Historique indisponible ».
- Divergence à tracer : les archives M0/M1 montrent un environnement type Kaggle CPU (`Python 3.13.18`, `torch 2.11.0+cpu`, `data_root=/kaggle/input/...`) alors que le rapport de validation les libelle `local_cpu`.

## 4. Inventaire des données et résultats

- **Données brutes `Batchs/`** : jamais accédées en Phase A ; métadonnées uniquement (`data/manifests/dataset_manifest.json` : 40 batchs listés, 34 inspectés, 35–40 non inspectés). Aucun notebook ne doit charger 35–40.
- **Split de travail** : `configs/splits/internal_v001.json`, 1 260 000 train / 140 000 validation interne, batches 1–28, seed 42, clé `(batch_id, row)`, hash `c3f6d56e…`, normalisation train-only `db16ab5c…`.
- **Attention protocole** : `configs/data.yaml` conserve `val_batch_ids=29–34` (historique) ; ne pas l'utiliser comme validation du modèle courant. Les batches 29–34 sont descriptifs/historiques uniquement. `reports/m2_scientific_analysis` est une analyse historique sur **29–34 (300 000 lignes)** à ne pas mélanger avec les résultats internes 1–28.
- **Prédictions/résidus** : 6 modèles × 140 000 lignes × 14/8 colonnes ; CSV volumineux ~24,7/13,5 Mo hors Git (`reports/kaggle/raw/` exclu).
- **Calibration** : `reports/final/calibration/M0..M5/calibration_summary.json` (140 000 lignes) et courbes PNG ; M0 n'expose pas `evaluation_summary_split`/`test_used` dans son résumé de calibration (warning).
- **Mission 2** : table analytique M3 v6 `140 000 × 44` (49,8 Mo, SHA `82ee3bff…`), 30/30 fichiers vérifiés ; M4 42 fichiers vérifiés ; 6 figures validées par modèle (SHA dans manifestes).
- **Explicabilité p29 v2** : 27 tentatives, 24 succès, 3 échecs `shap_deep` (M3/M4/M5, background requis) ; `attribution_summary.csv` 1 152 lignes ; `stores/` 1 248 `.npz` avec attributions `(2, 240)` float32 ; plots 21 PNG présents mais non hachés par figure.
- **Optuna** : aucun essai réel ; `BLOCKED_GPU_QUOTA_AND_BUDGET`, `ABANDONED_OUT_OF_SCOPE` ; dry-runs seulement.
- **Figures existantes** : **135** fichiers dans 33 répertoires, dont **28 `EXISTING_VALIDATED`** et **107 `EXISTING_UNVERIFIED`**. Aucune figure finale 35–40, aucune figure Optuna.

## 5. PASS / WARNING / FAIL / BLOCKED / NOT_EXECUTED

### PASS
- Dépôt, modules et architecture inventoriés sans duplication ; imports/contrats principaux disponibles.
- Six runs internes M0–M5 `6/6 VERIFIED` ; métriques 66/74, prédictions/résidus 140 000 lignes disponibles pour chaque modèle.
- Split interne `internal_v001` et verrou P13 intacts (`test_access_authorized=false`, `selected_candidate=null`, `release_run_ids=[]`).
- Mission 2 M3/M4 complète avec manifestes SHA vérifiés et 6 figures chacune.
- Historiques M1–M5 disponibles et authentiques (100/95/100/100/100 lignes) + courbes PNG vérifiées.
- Profil Kaggle centralisé `configs/execution/kaggle_v001.yaml` et outils `sync_kaggle_workspace.py`/`kaggle_integration.py` opérationnels statiquement.
- Audit GitHub Phase D disponible (`docs/reports/github_preparation/`), `.gitignore` protège `Batchs/`, `data/raw`, `*.pt`, `*.parquet`, `mlflow.db`, `reports/kaggle/raw`, `livrable/`, `sys`.
- Aucun secret affiché ; aucun fichier historique modifié en Phase A.

### WARNING
- `notebooks/coenergy_kaggle_final.ipynb` absent ; `docs/reports/kaggle_preparation/` absent ; `reports/kaggle/figures/` absent.
- 107 figures existantes non vérifiées par manifeste/hash de figure ; privilégier régénération depuis sources vérifiées.
- **M0 sans historique par époque** : courbe impossible sans fabrication.
- Divergence d'environnement archivé M0/M1 (`local_cpu` vs archive Kaggle CPU Python 3.13.18/torch 2.11 CPU).
- `reports/m2_scientific_analysis` porte sur 29–34 (300 000 lignes), protocole différent du split interne 1–28.
- p29 v2 : 3 échecs `shap_deep`, plots non hachés par figure, attribution `HLC` dérivée, résultats non causaux.
- `reports/final/calibration/M0` n'a pas les champs `evaluation_summary_split`/`test_used`.
- Environnement Kaggle réel non exécuté/validé en Phase A ; dépendances optionnelles non garanties sur Kaggle.
- Unité historique des `tau_*` en heures alors que l'énoncé de mission mentionne « s » ; conserver le contrat existant et le documenter.
- Dette Ruff format préservée (70 fichiers), CI réelle non exécutée ; aucun staging/commit/push.

### FAIL
- Aucun FAIL technique supplémentaire constaté en Phase A pour la préparation notebook interne.
- Pour la release/campagne : G07 `FAIL` (`P14_ACCESS_IMPLEMENTED=false`) tel qu'historique ; documenté ci-dessous en BLOCKED.

### BLOCKED
- **Campagne finale 35–40** : bloquée par G05 `PASS_WITH_WARNINGS` non strict, G07 `FAIL`, G10 `BLOCKED`, G15 `NOT_EXECUTED` ; release M4 `BLOCKED`, autorisation `NOT_GRANTED`, intégration `REPORT_INTEGRATION_BLOCKED`.
- Accès à `Batchs/` local interdit en Phase A ; aucune figure temporelle nouvelle issue des `.pt` locaux en Phase A.
- `shap_deep` M3/M4/M5 bloqué par `background requis` (non contourné).
- Optuna réel bloqué par quota/budget (`BLOCKED_GPU_QUOTA_AND_BUDGET`) et abandonné pour la finalisation (`ABANDONED_OUT_OF_SCOPE`).

### NOT_EXECUTED
- Exécution Kaggle du notebook final, campagne finale, évaluation 35–40, figure de campagne finale.
- Entraînement, réentraînement, tuning, multi-seeds, Deep Ensemble, réentraînement final.
- Exécution SHAP/Captum sur données complètes (non autorisée ; uniquement réutilisation des archives/stores).
- Scan exhaustif de secrets de l'historique Git.
- CI GitHub réelle (aucun staging/commit/push).

## 6. Figures réalisables / impossibles

### Réalisables (sources vérifiées)
- Distributions/boxplots/violin des 6 cibles et par batch (depuis `validation_predictions.csv` 140 000 lignes).
- Comparaison MAE/RMSE/R²/nombre de paramètres/coût M0–M5 (depuis `final_comparison.json`/`final_validation_report.json`).
- Courbes loss train/val et métriques par époque M1–M5 (depuis `training_history.csv`).
- Réel vs prédit, résidus, biais, extrêmes, MAE/RMSE par batch (depuis CSV prédictions/résidus).
- Identité HLC, positivité, distributions d'écarts physiques (depuis CSV + evaluation summaries).
- Mission 2 : réutilisation directe de 12 figures validées (6 M3 v6 + 6 M4) et tableaux/heatmaps A–J.
- Features : distributions, corrélations, avant/après normalisation, features-cibles à partir des parquets `features_30_v002` autorisés (1–34) — avec contrôle de non-fuite.
- Explicabilité : synthèses SHAP/Captum à partir des stores `.npz` p29 v2 (1 248 fichiers) et `method_summaries/` ; marquer les 3 échecs `shap_deep` et la nature dérivée de `HLC`.
- Dashboard global interne à partir des résultats vérifiés (Phase F).

### Impossibles / à ne pas fabriquer
- **Courbe d'entraînement M0** : `MISSING_DATA` (aucun historique par époque ; métriques finales uniquement).
- **SHAP Deep M3/M4/M5** : `BLOCKED` (échec `background requis`).
- **Optuna** : `NOT_EXECUTED` (aucune étude réelle ; ne pas présenter les dry-runs comme résultats).
- **Toute figure de test final 35–40** : `BLOCKED` tant que gates non PASS ; aucune prédiction finale n'existe.
- **Figures M2 historique 29–34** : ne pas les fusionner avec 1–28 sans étiquette de protocole ; elles ne sont pas un test indépendant.

## 7. Risques de reproductibilité

1. **Séparation des protocoles** : `configs/data.yaml` (val 29–34 historique), `internal_v001` (1–28), `reports/m2_scientific_analysis` (29–34) et test 35–40 doivent être distingués dans chaque figure/tableau.
2. **M0/M1** : divergence de libellé `local_cpu` vs archive Kaggle CPU ; environnements PyTorch/Python différents (3.13.18/torch 2.11 CPU vs projet 3.12/2.6).
3. **M0 historique absent** : ne pas reconstruire de courbe ; signaler l'absence.
4. **Figures existantes non hachées** : 107 fichiers `EXISTING_UNVERIFIED` ; privilégier données sources vérifiées et régénération en Phase E.
5. **Explicabilité** : p29 v2 sur 8 échantillons, device CPU, 3 échecs SHAP Deep, attributions `HLC` dérivées ; pas de conclusion causale.
6. **Optuna/multi-seeds/Deep Ensemble** : non exécutés ; aucun résultat à afficher.
7. **Kaggle** : pas d'exécution réelle en Phase A ; chemins et dépendances à valider en Phase C ; sorties `/kaggle/working` éphémères.
8. **GitHub** : dépôt privé, licence non décidée, aucun staging/commit/push ; données brutes/checkpoints hors Git ; secrets jamais affichés.
9. **Campagne finale** : bloquée par G05/G07/G10/G15 ; l'autorisation utilisateur ne contourne pas P14 ; aucune donnée 35–40 lue.

## 8. Plan précis des phases suivantes

| Phase | Objet | Préconditions / contenu | Statut attendu |
|---|---|---|---|
| **B** | Modernisation GitHub (déjà réalisée en Phase D précédente) | Maintenir README/docs/workflows/.gitignore ; ne pas reformater 70 fichiers ; ne pas stage/commit/push ; vérifier compatibilité Kaggle dans docs | `READY_WITH_WARNINGS` |
| **C** | Préparation Kaggle | Choisir Option 2 (dataset privé de code) + profil `kaggle_v001.yaml` ; valider `sync_kaggle_workspace.py --dry-run` puis bundle (sans données/secrets/checkpoints) ; documenter versions/GPU/datasets ; préparer `docs/reports/kaggle_preparation/` | `READY_WITH_WARNINGS` |
| **D** | Notebook `notebooks/coenergy_kaggle_final.ipynb` | 21 sections obligatoires ; imports depuis `coenergy` ; sources internes vérifiées ; M0 historique affiché « indisponible » ; pas de chemins locaux/secrets ; pas de 35–40 ; validation locale avec kernel Jupyter réel ; rapport d'exécution | `READY_WITH_WARNINGS` |
| **E** | Visualisations | Créer `reports/kaggle/figures/01…10` ; générer depuis sources vérifiées ; catalogues `figure_catalog.json`, `visualization_execution_report.json`, `visualization_manifest.json` avec SHA/statuts/interprétations/limites ; ne pas fabriquer M0/SHAP Deep/Optuna | `READY_WITH_WARNINGS` |
| **F** | Dashboard global | Synthèse interne M0–M5 + Mission 2 + limites ; uniquement résultats vérifiés ; pas de mélange de protocoles | `PASS_WITH_WARNINGS` |
| **G** | Checkpoints et préenregistrement | Vérifier hashes M0–M5, architectures, normalizers, cohorte préenregistrée M0–M5 ; distinguer benchmark et sélection officielle ; ne remplacer aucun checkpoint | `PASS` pour documents ; cohorte registre à créer |
| **H** | Gates de release | G05/G07/G10/G15 restent non satisfaites : **arrêt avant ouverture** ; ne pas modifier verrou/splits/manifestes ; documenter conditions manquantes | `BLOCKED` |
| **I** | Campagne finale Kaggle | **Non exécutable tant que Phase H n'est pas PASS** ; après gates : notebook séparé, checkpoints gelés, dataset `coenergy-final-test`, mesures/prédictions/figures/report ; sinon ne pas ouvrir 35–40 | `BLOCKED` |
| **J** | Documentation finale | Mettre à jour rapports/manifestes sans modifier historiques ; intégrer résultats réels uniquement ; statut final honnête | conditionné à I |

**Arrêt de la Phase A : en attente de validation humaine explicite avant toute Phase suivante.**
