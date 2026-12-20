# Rapport de structure du dépôt GitHub — Phase D

- **Date** : 2026-12-20
- **Statut** : `PASS_WITH_WARNINGS`

## 1. Structure contrôlée

- Packages source : `src/coenergy/` (data, features, models, training, evaluation, explainability, uncertainty, quality, utils).
- Configuration : `configs/` (modèles, protocole gelé, splits, releases, qualité, MLflow, explicabilité, tuning).
- Scripts : `scripts/` (CLI, vérifications, release, notebooks, Mission 2, explicabilité, Kaggle).
- Tests : `tests/` (68 fichiers de test environ, suite enregistrée 530 tests).
- Documentation : `docs/` + index courts ajoutés (`evaluation.md`, `error_analysis.md`, `explainability.md`, `limitations_and_perspectives.md`, `reports/README.md`).
- Notebooks : assessment final (16 sections, kernel Jupyter réel), release M4, notebooks modèles et préparation historique.
- Rapports : `docs/reports/` (finalisation, release, maintenance, préparation, github_preparation), `reports/` (synthèses et preuves; brut Kaggle exclu).

## 2. Décisions de périmètre

- `livrable/` : conservé hors dépôt Git principal (décision `OUTSIDE`), ignoré par `.gitignore`, non supprimé.
- `reports/kaggle/raw/` : preuves brutes volumineuses exclues du dépôt Git ; les rapports synthétiques `reports/final/`, `reports/finalization/`, `reports/release/`, `reports/analysis/`, `reports/mission2/`, `reports/tuning/` restent publiables dans un dépôt privé.
- `sys`, `.~lock*`, prédictions/résidus CSV volumineux ignorés par règles ciblées.
- Aucun fichier suivi supprimé ; aucun dossier déplacé.

## 3. Documentation manquante — créée ou proposée

Créés (index courts, sans duplication des résultats) :

- `docs/evaluation.md` → méthodologie, validation interne, comparaison, MLflow, audits.
- `docs/error_analysis.md` → diagnostics, `HLC_mit`, Mission 2, calibration/résidus.
- `docs/explainability.md` → adaptateurs Captum/SHAP, p29 v1/v2, limites.
- `docs/limitations_and_perspectives.md` → limites, gouvernance, perspectives.
- `docs/reports/README.md` → index de tous les rapports.

Propositions non créées volontairement (pas de responsables/adresses/licence inventés) :

- `CONTRIBUTING.md`, `SECURITY.md`, `CODEOWNERS`, templates d'issues/PR, `.editorconfig` : propositions à valider par un humain ; ne pas inventer de mainteneurs ni de politique de divulgation.
- Métadonnées GitHub proposées (non appliquées ; visibilité privée inchangée) :
  - Description : `Multivariate thermal parameter identification using time-series deep learning, physics-constrained regression, and reproducible ML experimentation.`
  - Topics : `machine-learning`, `deep-learning`, `pytorch`, `time-series`, `thermal-modeling`, `building-energy`, `regression`, `mlflow`, `explainable-ai`, `scientific-machine-learning`.

## 4. Risques de structure

- Le dépôt Git reste sale par rapport aux nouveaux livrables (aucun staging/commit autorisé) ; un staging explicite est nécessaire pour publier l'état préparé.
- Dossiers de rapports historiques et d'index coexistent avec des preuves brutes exclues ; ne pas déplacer les originaux.
- Les notebooks modèles/préparation ne sont pas réexécutés dans cette phase ; seuls les notebooks finaux disposent de preuves d'exécution récentes.
