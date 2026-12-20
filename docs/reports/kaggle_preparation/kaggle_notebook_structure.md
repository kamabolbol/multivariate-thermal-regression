# Structure du notebook scientifique Kaggle final — Phase D

- **Date** : 2026-12-20
- **Fichier** : `notebooks/coenergy_kaggle_final.ipynb`
- **SHA-256** : `078bd964d322c2a0e0fa1aacc45626c30fc59a404730965bb34c626dc9400743`
- **Taille** : 7 792 162 octets ; 43 cellules (22 markdown dont titre + 21 titres numérotés, 21 code)
- **Exécution locale** : `COMPLETED` — 21/21 cellules code, 0 erreur, 2,971 s, véritable kernel `ipykernel` (`python3`) dans `.venv` ; **aucune exécution Kaggle réelle revendiquée**.
- **Validation** : `kaggle_notebook_validation.json` → `overall_status=PASS`, `failures=[]`, 21/21 sections, 7 imports `coenergy`, 0 chemin local, 0 secret, 0 référence finale.

## 1. Table des 21 sections

| # | Section | Contenu et sources principales | Figures affichées |
|---:|---|---|---|
| 1 | Présentation du projet | Contexte, périmètre, unités, avertissement test final | setup |
| 2 | Objectifs scientifiques | Table des objectifs et preuves | — |
| 3 | Environnement et reproductibilité | Versions locales, ressources, profil `kaggle_v001.yaml` | — |
| 4 | Chargement sécurisé des données de développement | Split `internal_v001` 1–28, verrou P13 `test_access_authorized=false`, manifeste dataset | — |
| 5 | Exploration statistique | Statistiques cibles depuis résumé vérifié M4 140 000 lignes | EXPL-01, EXPL-02 |
| 6 | Analyse temporelle et thermique | Séries batch 1 développement, sollicitation PRBS, profils chauffage | TEMP-01, TEMP-02, TEMP-03 |
| 7 | Feature engineering | Contrat `features_30_v002` via `coenergy.features.schema` | FEAT-02, FEAT-03 |
| 8 | Normalisation | Normalisation train-only, hash, cibles non normalisées | FEAT-01 |
| 9 | Architectures M0–M5 | Registre `load_registry`, métadonnées, paramètres vérifiés | — |
| 10 | Historiques d'entraînement | M1–M5 authentiques ; **M0 « Historique indisponible »** | TRAIN-01, TRAIN-02 |
| 11 | Comparaison des modèles | MAE par cible, éligibilité false, descriptif | COMP-01..COMP-05 |
| 12 | Analyse des prédictions | Métriques M4, positivité, échantillon déterministe | PRED-01 |
| 13 | Analyse des résidus | Convention `r = prédit − réel`, résumés vérifiés | PRED-02, PRED-03, PRED-04 |
| 14 | Mission 2 | Analyses A–J, provenance 52 PASS/1 WARNING, figures M4 réutilisées | M2-M4-01..06 |
| 15 | Cohérence physique | Identité HLC tolérance `1e-3`, positivité M4 | PHYS-01..03 |
| 16 | Explainability SHAP/Captum | p29 v2 : 27 tentatives, 24 succès, 3 échecs `shap_deep`, limites | EXPLAI-01..03 |
| 17 | Optuna et optimisation | `BLOCKED_GPU_QUOTA_AND_BUDGET`, `ABANDONED_OUT_OF_SCOPE`, aucune étude réelle | — |
| 18 | Dashboard global | Runs vérifiés, gates G01–G15, release bloquée | DASH-01 |
| 19 | Limites et perspectives | Limites scientifiques, M0/SHAP/Optuna/final, unités | — |
| 20 | Conclusions | Tableau des 6 modèles vérifiés, non éligibilité, validation indépendante absente | — |
| 21 | Manifeste des figures et livrables | Catalogue 38 figures, SHA-256, non-générées documentées | — |

## 2. Choix de portabilité

- Bootstrap de racine code : `COENERGY_CODE_ROOT`, cwd/parents local, puis `/kaggle/input` (bundle privé `coenergy_code`) ; ajout de `src/` à `sys.path` avant import `coenergy`.
- Aucun chemin local absolu, aucun secret, aucun accès `Batchs/` dans le notebook ; les figures temporelles sont lues depuis le catalogue/PNG généré en Phase E.
- Données résumées : `notebook_summary_tables.json` (catalogué et inclus dans le bundle) pour éviter de charger les CSV volumineux sur Kaggle ; le notebook reste exécutable localement et dans le bundle isolé.

## 3. Limites

- Exécution locale confirmée ; l'exécution Kaggle réelle sera documentée séparément après publication privée du bundle et lancement du kernel.
- Aucune courbe M0, aucun résultat `shap_deep`, aucune figure Optuna, aucune figure finale 35–40.
