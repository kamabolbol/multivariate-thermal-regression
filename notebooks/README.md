# Notebooks CoEnergy

## 1. Notebooks finaux (protocole de release M4)

| Notebook | Rôle | Exécution |
|---|---|---|
| `notebooks/assessment_coenergy_final.ipynb` | Assessment scientifique unique en **16 sections** : introduction, données, EDA, modélisation physique, prétraitement, méthodologie, architectures M0–M5, entraînement, comparaison interne, robustesse/diagnostics, Mission 2, explicabilité, test final indépendant, discussion, conclusion, reproductibilité. Le test final est explicitement `BLOCKED` / `NOT_EXECUTED`. | Exécuté de haut en bas avec un **véritable kernel Jupyter** `ipykernel` (`python3`) dans l'environnement UV via `scripts/execute_notebook_kernel.py` : 16/16 cellules code, 0 erreur, 6 figures PNG. Voir `docs/reports/finalization/assessment_notebook_execution_report.json` et `assessment_notebook_verification.json` (`overall_status=PASS`). |
| `notebooks/release/coenergy_m4_final_test_kaggle.ipynb` | Notebook Kaggle de release M4 distinct : artefacts gelés, hashes, environnement, provenance, attente du déclenchement, refus de toute inférence 35–40 sans autorisation, plan final préspécifié. | Exécuté avec un **véritable kernel Jupyter** `ipykernel` en mode bloqué, 6/6 cellules code, 0 erreur ; statut idempotent `reports/release/coenergy_m4_release_v001/kaggle_release_blocked_status.json`. Voir `docs/reports/release/release_notebook_execution_report.json`. |
| `notebooks/coenergy_kaggle_final.ipynb` | Notebook scientifique Kaggle final en **21 sections** : présentation, objectifs, environnement, chargement sécurisé, EDA, temporel, features, normalisation, architectures M0–M5, historiques, comparaison, prédictions, résidus, Mission 2, physique, explicabilité, Optuna, dashboard, limites, conclusions, manifeste. Aucun accès 35–40 ; M0 historique indisponible ; Optuna non exécuté. | Exécuté localement avec un **véritable kernel Jupyter** `ipykernel` : **21/21 cellules code, 0 erreur** ; utilise 32 figures du catalogue `reports/kaggle/figures/` (38 figures). Validation : `docs/reports/kaggle_preparation/kaggle_notebook_validation.json` (`PASS`). **Aucune exécution Kaggle réelle revendiquée.** |

- Les notebooks finaux importent les fonctions métier depuis `src/coenergy/`, n'utilisent pas de chemins absolus et ne contiennent ni `TODO` ni `RUN_ID_TO_FILL`.
- `assessment_coenergy_final.ipynb` produit six figures PNG réelles dans `reports/finalization/assessment_figures/` (existence, taille et SHA-256 contrôlés).
- **Aucun résultat final 35–40 n'est simulé.** Le statut d'intégration reste `REPORT_INTEGRATION_BLOCKED` tant que le test indépendant n'est pas réellement exécuté.

## 2. Notebooks de modèles (archives d'exécution Kaggle)

- `notebooks/coenergy_m0_baseline_kaggle.ipynb` (M0)
- `notebooks/coenergy_m1_mlp_kaggle.ipynb` (M1)
- `notebooks/coenergy_m2_cnn1d_kaggle.ipynb` (M2)
- `notebooks/coenergy_gru_kaggle.ipynb` (M3)
- `notebooks/coenergy_cnn1d_gru_kaggle.ipynb` (M4)
- `notebooks/coenergy_lstm_kaggle.ipynb` (M5)
- `notebooks/coenergy_explainability_kaggle.ipynb` (explicabilité)

## 3. Notebooks de préparation historiques (`notebooks/kaggle_preparation/`)

Séquences 00 à 15 : environnement Kaggle, audit/EDA, pipeline données, expériences GRU/CNN1D-GRU, évaluation, identifiabilité, explicabilité Captum/SHAP, Optuna, multi-seeds, deep ensembles, calibration/résidus, rapport final de comparaison (13), reproductibilité/soumission (14), Mission 2 (15). Les notebooks 09–12 et 14 ne constituent pas des résultats exécutés dans la finalisation (Optuna `ABANDONED_OUT_OF_SCOPE`, multi-seeds/Deep Ensemble non exécutés).

## 4. Exécution (environnement UV avec véritable kernel Jupyter)

La stack Jupyter est provisionnée dans `.venv` via le groupe `notebook` (`ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`, `jupyter-client 8.10.0`, `jupyter-core 5.9.1`). Le kernel `python3` (`Python 3 (ipykernel)`) est détecté par `uv run python -m jupyter kernelspec list`.

Exécution réelle de haut en bas avec le kernel Jupyter (sorties et `execution_count` réécrits atomiquement, rapport JSON v2) :

```bash
uv run python scripts/execute_notebook_kernel.py \
  --notebook notebooks/assessment_coenergy_final.ipynb \
  --report docs/reports/finalization/assessment_notebook_execution_report.json
uv run python scripts/execute_notebook_kernel.py \
  --notebook notebooks/release/coenergy_m4_final_test_kaggle.ipynb \
  --report docs/reports/release/release_notebook_execution_report.json
uv run python scripts/verify_assessment_notebook.py
```

- Le notebook d'assessment sauvegarde explicitement ses 6 figures en PNG (`reports/finalization/assessment_figures/`), contrôlées par `verify_assessment_notebook.py` ; les cellules n'utilisent ni magics ni widgets.
- Le runner historique `scripts/execute_notebook.py` (Python sans kernel Jupyter) est conservé uniquement pour rejouer le notebook 13 et sa preuve historique (`docs/reports/finalization/notebook_execution_report.md`). Il n'est plus utilisé pour les notebooks finaux.

## 5. Règles

- Ne jamais accéder à `Batchs/` ni aux batches 35–40 sans autorisation officielle valide et mécanisme de déverrouillage testé.
- Ne pas réentraîner, recalibrer, régler un seuil post-hoc, changer de seed ou installer de paquet via un notebook.
- Ne pas écraser les archives historiques (`reports/kaggle/raw/`).
