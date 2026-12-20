# Intégration des modules CoEnergy pour Kaggle — Phase C

- **Date** : 2026-12-20
- **Principe** : réutiliser les modules existants de `src/coenergy/` ; aucune réimplémentation dans le notebook ; aucun entraînement.

## 1. Modules réutilisés

| Module / fonction | Rôle dans le notebook et les scripts | Preuve d'intégration |
|---|---|---|
| `coenergy.config` (`PROJECT_ROOT`, chargement configs) | Résolution portable de la racine code locale/Kaggle | Importé dans le notebook ; chemins relatifs uniquement |
| `coenergy.data.schema` (`TARGET_LABELS`, `TARGET_UNITS`, `CONSTRAINT_TOLERANCE`, `DT_SECONDS`, `TRAIN_BATCHES`, `VAL_BATCHES`, `TEST_BATCHES`) | Contrats, unités (W/K ; h), séparation des splits | Importé dans notebook, script figures et vérificateur |
| `coenergy.data.loader.load_batch` | Chargement du **seul batch de développement 1** pour les figures temporelles, avec `allow_test=False` | `scripts/build_kaggle_visualizations.py` ; aucun batch 35–40 |
| `coenergy.data.internal_splits` / `data_processed` normalisation | Lecture du split `internal_v001` et de `normalization.json` | Notebook section 4/8 ; fichier métadonnées inclus dans le bundle |
| `coenergy.features.schema` (`FEATURE_VERSION`, `FEATURE_COUNT`, `FEATURE_NAMES`, `feature_schema_dict`) | Contrat 30 features | Notebook section 7 |
| `coenergy.models.registry.load_registry`, `coenergy.models.factory.model_metadata` | Présentation des architectures M0–M5 sans entraînement | Notebook section 9 |
| `coenergy.execution` (`detect_resources`, `load_execution_profile`) | Profil Kaggle et contrôle ressources | Notebook section 3 ; script de bundle |
| `coenergy.evaluation.metrics` (`mae`) | Calcul de la MAE par batch pour la figure PRED-03 | `scripts/build_kaggle_visualizations.py` |
| `coenergy.evaluation.final_comparison` (fichier verrouillé, sans modification) | Référence des comparaisons internes | Lecture JSON `final_comparison.json` |
| `coenergy.evaluation.final_test_guard` | Garde P14 non contournée ; le notebook vérifie `test_access_authorized=false` via le verrou | Aucun appel de déverrouillage ; aucun accès 35–40 |
| `coenergy.kaggle_integration` | Packaging du bundle, validation sécurité, allowlist ciblée des figures/résumés vérifiés | `collect_code_bundle`, `package_code_bundle`, `validate_notebook` ; tests `7 passed` |
| `coenergy.utils.environment` | Collecte d'environnement | Importé dans notebook section 3 |

## 2. Modification contrôlée de l'intégration

- `src/coenergy/kaggle_integration.py` a été étendu avec une **allowlist ciblée** `CURATED_BUNDLE_PREFIXES`/`CURATED_BUNDLE_FILES` pour inclure dans le bundle privé :
  - les figures et catalogues `reports/kaggle/figures/` uniquement ;
  - les résumés vérifiés strictement nécessaires au notebook (`final_validation_report.json`, `final_comparison.json`, `global_project_audit.json`, `scientific_audit.json`, `mission2_complete_metrics.json`, `mission2_provenance_audit.json`, `mission2_complete_manifest.json`, `campaign_report.json` p29 v2, `optuna_feasibility_report.json`, `gates_g01_g15.json`, `authorization_status.json`, `evaluation_summary.json` M4) ;
  - les métadonnées `data/manifests/dataset_manifest.json` et `data/processed/normalization.json`.
- Les interdits existants sont conservés : `Batchs/`, `reports/kaggle/raw` hors fichiers autorisés, `checkpoints/`, `mlruns/`, `*.pt`, `*.parquet`, `.db`, secrets et noms interdits restent refusés par `_is_forbidden`.
- Vérification : `pytest -q tests/test_kaggle_integration.py` → **7 passed** ; dry-run bundle `test_batches_accessed=false`, `network_accessed=false` ; bundle final : aucun fichier interdit détecté.

## 3. Scripts ajoutés (réutilisables)

- `scripts/build_kaggle_visualizations.py` : génère les 38 figures et catalogues depuis sources vérifiées + batch 1 développement + features batch 1 ; aucune campagne SHAP/Captum ni entraînement.
- `scripts/verify_kaggle_final_notebook.py` : vérifie les 21 sections, exécution kernel, imports `coenergy`, absence de chemins locaux/secrets/références finales ; produit `kaggle_notebook_validation.json`.

## 4. Limites

- `scripts/sync_kaggle_workspace.py` valide encore les notebooks historiques M3/M4 lors du dry-run ; le notebook final est validé par le script dédié `verify_kaggle_final_notebook.py` (21/21, `PASS`).
- Aucune modification du module de garde `final_test_guard.py`, du verrou P13, des splits ou des manifestes de release.
