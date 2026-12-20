# Catalogue des notebooks Kaggle (préparation P0–P15)

Ce catalogue décrit les 15 notebooks préparés dans
`notebooks/kaggle_preparation/` (numérotation `00` à `14`). Ces notebooks sont
des **supports de préparation et d'audit** : ils s'appuient sur les modules
réels de `src/coenergy/` et ne réimplémentent aucun pipeline, aucune
architecture, ni aucune métrique.

- Manifeste machine : `reports/audits/kaggle_notebooks/notebook_manifest.json`
- Rapport de validation statique :
  `reports/audits/kaggle_notebooks/static_validation_report.md`
- Sécurité : `docs/guides/kaggle_notebook_safety.md`
- Ordre d'exécution : `docs/guides/kaggle_notebook_execution_order.md`
- Méthode d'audit : `docs/guides/kaggle_notebook_audit.md`

## 1. En-tête obligatoire

Chaque notebook commence par une cellule Markdown regroupant :

- titre ;
- **Identifiant** ;
- **Objectif** ;
- **Statut** ;
- **Dépendances** ;
- **Entrées** ;
- **Sorties** ;
- **Préconditions** ;
- **Coût estimé** ;
- **Restrictions** ;
- **Date**.

Les cellules de code portent en métadonnée `coenergy_cell_kind` l'une des
classifications suivantes : `SAFE_TO_RUN`, `REQUIRES_MODEL_ARTIFACT`,
`REQUIRES_DATA_ARTIFACT`, `EXPENSIVE_EXECUTION`, `NOT_EXECUTED`,
`FORBIDDEN_TEST_ACCESS`, `MANUAL_CONFIGURATION`.

## 2. Vue d'ensemble

| # | Notebook | Rôle | Cellules (code) | Classes de cellules |
|---|---|---|---:|---|
| 00 | `00_coenergy_kaggle_environment.ipynb` | Environnement, profils d'exécution, verrou P13 | 12 (5) | `SAFE_TO_RUN` |
| 01 | `01_coenergy_data_audit_eda.ipynb` | Schéma physique, bornes des splits, plan EDA | 12 (5) | `SAFE_TO_RUN`, `REQUIRES_DATA_ARTIFACT`, `NOT_EXECUTED` |
| 02 | `02_coenergy_data_pipeline.ipynb` | Manifeste de split, normalisation train-only, dataset lazy | 10 (4) | `SAFE_TO_RUN`, `REQUIRES_DATA_ARTIFACT` |
| 03 | `03_coenergy_gru_experiment.ipynb` | M3 GRU : configuration, architecture, contrat HLC | 14 (6) | `SAFE_TO_RUN`, `EXPENSIVE_EXECUTION` |
| 04 | `04_coenergy_cnn1d_gru_experiment.ipynb` | M4 CNN1D-GRU : configuration, architecture, contrat HLC | 12 (5) | `SAFE_TO_RUN`, `EXPENSIVE_EXECUTION` |
| 05 | `05_coenergy_model_evaluation.ipynb` | Métriques, résidus, contrôles HLC, comparaison | 12 (5) | `SAFE_TO_RUN`, `REQUIRES_MODEL_ARTIFACT` |
| 06 | `06_coenergy_identifiability_analysis.ipynb` | Identifiabilité et sollicitation thermique (priorité scientifique) | 11 (5) | `SAFE_TO_RUN`, `REQUIRES_DATA_ARTIFACT`, `REQUIRES_MODEL_ARTIFACT` |
| 07 | `07_coenergy_captum_explainability.ipynb` | Infrastructure Captum, plan d'attribution | 11 (5) | `SAFE_TO_RUN`, `EXPENSIVE_EXECUTION` |
| 08 | `08_coenergy_shap_explainability.ipynb` | Audit de compatibilité SHAP, plan d'analyse | 11 (5) | `SAFE_TO_RUN`, `EXPENSIVE_EXECUTION` |
| 09 | `09_coenergy_optuna_optimization.ipynb` | Espaces de recherche, plan d'études Optuna | 11 (5) | `SAFE_TO_RUN`, `EXPENSIVE_EXECUTION` |
| 10 | `10_coenergy_multiseed_robustness.ipynb` | Protocole multi-seeds (42, 43, 44), outils statistiques | 9 (4) | `SAFE_TO_RUN` |
| 11 | `11_coenergy_deep_ensembles_uncertainty.ipynb` | Agrégation Deep Ensembles, couverture d'intervalles | 9 (4) | `SAFE_TO_RUN`, `EXPENSIVE_EXECUTION` |
| 12 | `12_coenergy_calibration_residuals.ipynb` | Biais, résidus, calibration, hétéroscédasticité | 7 (3) | `SAFE_TO_RUN` |
| 13 | `13_coenergy_final_comparison_report.ipynb` | Comparaison finale multicritère et verrou P13 | 9 (4) | `SAFE_TO_RUN` |
| 14 | `14_coenergy_reproducibility_submission.ipynb` | Inventaire, empreintes, validation, checklist de livrables | 11 (5) | `SAFE_TO_RUN` |

Total : 161 cellules, dont 70 cellules de code. Détail vérifié dans le
manifeste JSON.

## 3. Fiches détaillées

### 00 — Environnement Kaggle

- **Objectif** : préparer et contrôler l'environnement local/Kaggle sans rien
  entraîner.
- **Dépendances** : `coenergy.config`, `coenergy.execution`,
  `coenergy.kaggle_integration`, `coenergy.data.schema`, `coenergy.tracking`,
  `torch` (version uniquement).
- **Entrées** : `configs/execution/{local,kaggle}_v001.yaml`,
  `configs/splits/internal_v001.json`,
  `configs/models/{m3_gru,m4_cnn_gru}.yaml`,
  `configs/final_protocol.lock.json`, `configs/mlflow.yaml`.
- **Sorties** : existence et SHA-256 des fichiers, vérification du verrou P13,
  profils d'exécution, versions logicielles.
- **Restrictions** : aucun chargement de dataset, aucun batch 35–40, aucun
  entraînement, aucune modification de paramètre.

### 01 — Audit des données et EDA

- **Objectif** : documenter le schéma réel, les splits et le plan d'EDA.
- **Dépendances** : `coenergy.data.schema`,
  `coenergy.data.internal_splits`, `numpy`, `pandas` (plan seulement).
- **Entrées** : `configs/splits/internal_v001.json`, constantes du schéma.
- **Sorties** : inventaire du schéma, bornes des splits, plan EDA.
- **Restrictions** : batches 1–28 uniquement pour l'audit exploitable ;
  29–34 descriptifs ; 35–40 interdits ; corrélation ≠ causalité.

### 02 — Pipeline de données

- **Objectif** : valider le manifeste de split, la normalisation et le dataset
  lazy.
- **Dépendances** : `coenergy.data.internal_splits`,
  `coenergy.data.series_normalization`, `coenergy.data.series_dataset`,
  `coenergy.data.schema`.
- **Entrées** : `configs/splits/internal_v001.json`, normalizer éventuel.
- **Sorties** : validation du manifeste, hash de liaison normalisation, plan de
  construction du dataset.
- **Restrictions** : normalisation train-only (1–28) ; 35–40 refusés avant
  accès disque ; aucun batch chargé pendant la préparation.

### 03 — Expérience M3 GRU

- **Objectif** : décrire l'architecture GRU, la configuration et le protocole
  d'évaluation du run M3.
- **Dépendances** : `coenergy.config`, `coenergy.models.gru`,
  `coenergy.models.factory`, `coenergy.data.schema`,
  `coenergy.training.series_experiment` (description seulement).
- **Entrées** : `configs/models/m3_gru.yaml`,
  `configs/splits/internal_v001.json`.
- **Sorties** : configuration effective, architecture, contrat HLC, plan
  d'évaluation.
- **Restrictions** : aucun entraînement ; évaluation conditionnée à la fin
  effective du run Kaggle ; jamais batches 35–40 ; HLC = HLC_mit + HLC_ext ;
  aucun `.fit()` / `model.train()`.

### 04 — Expérience M4 CNN1D-GRU

- **Objectif** : décrire l'architecture CNN1D-GRU, la configuration et le
  protocole d'évaluation du run M4.
- **Dépendances** : `coenergy.config`, `coenergy.models.cnn_gru`,
  `coenergy.models.factory`, `coenergy.data.schema`.
- **Entrées** : `configs/models/m4_cnn_gru.yaml`,
  `configs/splits/internal_v001.json`.
- **Sorties** : configuration effective, architecture, contrat HLC, plan
  d'évaluation.
- **Restrictions** : identiques à M3 (split interne S1, normalisation
  train-only, aucun entraînement).

### 05 — Évaluation des modèles

- **Objectif** : documenter les métriques, la convention de résidus et le
  protocole d'évaluation physique.
- **Dépendances** : `coenergy.evaluation.metrics`,
  `coenergy.evaluation.evaluator`, `coenergy.evaluation.residuals`,
  `coenergy.evaluation.comparison`, `coenergy.evaluation.calibration`.
- **Entrées** : prédictions et vérités physiques (artefacts requis).
- **Sorties** : convention de résidus, liste des métriques, plan d'évaluation,
  contrôles HLC.
- **Restrictions** : `r = ŷ - y` ; `NMBE = 100 * Σ(y - ŷ) / Σ(y)` ; pas de score
  global unique ; batches 35–40 jamais évalués ici.

### 06 — Identifiabilité et sollicitation thermique

- **Objectif** : étudier l'influence des paramètres de sollicitation sur la
  précision d'identification des indicateurs physiques (priorité scientifique
  majeure).
- **Dépendances** : `coenergy.data.schema`,
  `coenergy.evaluation.metrics`, `coenergy.evaluation.diagnostics`,
  `numpy`, `pandas`.
- **Entrées** : champs de sollicitation et données autorisées batches 1–28.
- **Sorties** : distributions, corrélations, erreurs conditionnelles par
  cible, recommandations opérationnelles.
- **Restrictions** : batches 1–28 uniquement ; 29–34 descriptifs ; 35–40
  interdits ; distinguer erreur prédictive, sensibilité statistique,
  identifiabilité physique et limites du protocole.

### 07 — Explicabilité Captum

- **Objectif** : préparer Integrated Gradients, Saliency et DeepLift (si
  compatible) pour M3 GRU et M4 CNN1D-GRU.
- **Dépendances** : `coenergy.explainability.captum_adapter`,
  `coenergy.explainability.adapters`, `coenergy.explainability.sampling`,
  `captum` (extra `explain-captum`).
- **Entrées** : checkpoint modèle terminé, échantillon déterministe, baseline.
- **Sorties** : infrastructure, contrôles de compatibilité, plan d'analyse
  temporelle.
- **Restrictions** : aucune attribution calculée pendant la préparation ;
  cellule `EXPENSIVE_EXECUTION` verrouillée ; pas de conclusion causale.

### 08 — Explicabilité SHAP

- **Objectif** : préparer l'audit de compatibilité PyTorch, le choix des
  explainers SHAP, le background dataset et l'échantillonnage déterministe.
- **Dépendances** : `coenergy.explainability.shap_adapter`,
  `coenergy.explainability.sampling`, `shap` (extra `explain-shap`).
- **Entrées** : checkpoint modèle terminé, séries de validation autorisées,
  background dataset.
- **Sorties** : audit de compatibilité, plan d'analyse locale/globale, limites
  théoriques.
- **Restrictions** : aucun calcul SHAP pendant la préparation ; cellule
  `EXPENSIVE_EXECUTION` verrouillée ; tous les explainers ne supportent pas
  les architectures récurrentes.

### 09 — Optimisation Optuna

- **Objectif** : préparer les espaces de recherche officiels, études
  indépendantes, TPE, MedianPruner, reprise SQLite et suivi MLflow.
- **Dépendances** : `coenergy.tuning.config`, `coenergy.tuning.spaces`,
  `coenergy.tuning.runner`, `coenergy.tuning.folds`, `optuna` (extra `tuning`).
- **Entrées** : `configs/tuning/*.yaml`,
  `configs/splits/internal_v001.json`.
- **Sorties** : espaces de recherche validés, plan d'études par cible, verrou
  d'exécution.
- **Restrictions** : split interne S1 exclusif ; 29–34 jamais utilisés ;
  35–40 interdits ; objectif scalaire par cible, jamais de score global unique ;
  aucun `study.optimize()`.

### 10 — Multi-seeds et robustesse

- **Objectif** : comparer les runs par seeds, la dispersion des métriques, les
  intervalles de confiance et la stabilité des classements.
- **Dépendances** : `coenergy.evaluation.multiseed`, `numpy`, `pandas`.
- **Entrées** : protocole `configs/protocols/multiseed_v001.yaml`, runs
  existants (non lancés ici).
- **Sorties** : dispersion, moyenne/écart-type/IC, stabilité des classements.
- **Restrictions** : seeds du protocole uniquement (42, 43, 44), split interne
  S1, 35–40 interdits, dispersion descriptive seulement.

### 11 — Deep Ensembles et incertitude

- **Objectif** : agréger les prédictions multi-seeds, mesurer la variance
  inter-modèles et la couverture des intervalles.
- **Dépendances** : `coenergy.uncertainty.ensembles`,
  `coenergy.evaluation.multiseed`, `numpy`.
- **Entrées** : prédictions des membres (seeds du protocole), vérité
  validation 1–28.
- **Sorties** : agrégation, variance inter-membres, couverture/largeur des
  intervalles, régions peu fiables.
- **Restrictions** : membres issus des seeds du protocole uniquement ; split
  interne S1 ; 35–40 interdits ; distinguer épistémique / aléatoire / empirique ;
  aucun entraînement supplémentaire ; cellule `EXPENSIVE_EXECUTION` verrouillée.

### 12 — Calibration et résidus

- **Objectif** : analyser biais, résidus, calibration par cible,
  hétéroscédasticité et comparaison avant/après calibration.
- **Dépendances** : `coenergy.evaluation.calibration`,
  `coenergy.evaluation.residuals`, `numpy`.
- **Entrées** : prédictions et vérité validation ; jeu d'ajustement distinct
  pour toute calibration future.
- **Sorties** : biais, résidus, diagnostics de calibration,
  hétéroscédasticité.
- **Restrictions** : séparation stricte des données pour toute calibration ;
  aucun calibrateur ajusté sur le jeu d'évaluation ; batches 1–28 uniquement ;
  35–40 interdits.

### 13 — Comparaison scientifique finale

- **Objectif** : comparer M2, M3 GRU et M4 CNN1D-GRU (métriques par cible,
  robustesse, calibration, explicabilité, identifiabilité, coûts).
- **Dépendances** : `coenergy.evaluation.final_comparison`,
  `coenergy.evaluation.comparison`.
- **Entrées** : résultats expérimentaux consolidés (non produits ici).
- **Sorties** : tableau de décision multicritère documenté, recommandations.
- **Restrictions** : classement par cible (MAE primaire, puis RMSE, |NMBE|, R²),
  aucun score global unique ; distinguer M2 historique de M3/M4 futurs ;
  pas de sélection automatique ; verrou P13 lu en lecture seule.

### 14 — Reproductibilité et soumission

- **Objectif** : vérifier `pyproject.toml`/`uv.lock`, l'inventaire des modules
  et notebooks, les empreintes, les manifestes, les artefacts et les livrables.
- **Dépendances** : `coenergy.kaggle_integration`, `pyproject.toml`,
  `uv.lock`.
- **Entrées** : état du dépôt, configs épinglées, notebooks préparés.
- **Sorties** : inventaire, empreintes SHA-256, validation de manifestes,
  checklist des livrables.
- **Restrictions** : ne jamais déverrouiller le test (`test_access_authorized`
  reste `false`) ; batches 35–40 jamais consultés ; données privées uniquement,
  aucun upload Kaggle.

## 4. Statut de préparation

Tous les notebooks sont au statut `NOT_EXECUTED` : ils ne contiennent ni sortie
embarquée ni `execution_count`. Seules les cellules `SAFE_TO_RUN` ont été
exécutées lors de la validation statique ; aucune cellule coûteuse ne l'a été.
