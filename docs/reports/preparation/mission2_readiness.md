# Préparation Mission 2 — préparation finalisation

- **Date** : 2026-12-19
- **Objet** : modèle d'erreur et analyse de sollicitation sur split interne 1–28.
- **Ne pas confondre** : la **Mission 2** est l'analyse sur les prédictions du modèle **M3 GRU** (`6a1a9827…`) ; le **modèle M2** est le CNN1D (`229e22fc…`).

## 1. Code et contrat disponibles

- `src/coenergy/evaluation/mission2.py` : validation de clé composite `(batch_id, row)`, calcul des résidus/erreurs absolues, contrôle de cohérence physique `HLC = HLC_mit + HLC_ext`, caractéristiques par ligne (`series_row_features`, `solicitation_row_features`), assemblage de table, séparation par batches (fit ≤ 22, évaluation ≥ 23), modèles d'erreur par cible (`mean_baseline`, `ridge`, `hist_gradient_boosting`) pour `abs_error` et `signed_residual`, synthèse descriptive et rendu Markdown.
- `scripts/run_mission2_analysis.py` : CLI avec mode `--dry-run` par défaut et mode `--execute` ; garde-fous explicites sur batches 1–28 (`test_batches_accessed=false`), refus des batches 35–40, prise en charge de `--predictions-row-origin validation_sequence` ou `local_row`.
- Tests : `tests/test_mission2_error_model.py` (5 tests présents dans la suite).
- Notebook associé : `notebooks/kaggle_preparation/15_coenergy_mission2_error_analysis.ipynb` (non exécuté ici).

## 2. Résultats réels déjà produits (p23_mission2_v6)

- **Statut d'exécution** : `EXECUTED_REAL_INTERNAL_SPLIT`, kernel Kaggle `boulbebabouchelliga/coenergy-mission2-error-analysis-v1` version 6, `COMPLETE`.
- **Split** : `internal_v001`, hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; `source_batches=1–28`.
- **Prédictions source** : dataset `boulbebabouchelliga/coenergy-m3-v4-artifacts-v1`, `validation_predictions.csv` SHA-256 `276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564` — **M3 GRU**, run `6a1a98273fd647479506680ffdc408e9`, checkpoint `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8`.
- **Table analytique** : `140000 × 44`, 0 valeur manquante, 0 doublon de clé, 5 000 lignes par batch sur 1–28. SHA-256 `82ee3bffd49c9e5256f7b9d3d4d1d4ff49c276f2ede657e36f384dac9b9a7926`.
- **Cohérence physique** : écart max prédictions `1.526e-05` ; résidus signés `pred - true` ; `abs_error = |residual|`.
- **Modèles d'erreur** : fit sur batches 1–22 (110 000 lignes), évaluation sur batches 23–28 (30 000 lignes), pour 6 cibles × 2 types (`abs_error`, `signed_residual`) × 3 modèles.
- **Limites** : descriptif uniquement (`causal_claim=false`), pas de généralisation au test, 29–34 non utilisés (`historical_29_34_used_for_selection=false`), `test_batches_accessed=false`.

## 3. Correction documentaire de provenance

Une correction documentaire a déjà été portée dans `reports/mission2/README.md` et `reports/mission2/mission2_analytic_table_schema.json` (non modifiés davantage ici) : l'attribution antérieure erronée à M4 (`381c3194…` / `0b228228…`) contredisait le plan d'exécution, le hash des prédictions et le dataset M3 v4 réellement consommés. L'attribution correcte est **M3 GRU** (`6a1a9827…` / `c59f0cea…`). Les sorties Kaggle hachées `mission2_report.json/.md` n'ont pas été modifiées ; leurs hashes sont `7157bc9c…` et `36205a33…`.

Anomalie documentaire connue : `mission2_report.json` contient un champ `outputs.report_json.sha256` auto-référentiel (`57578733…`) qui ne peut pas correspondre au fichier final une fois ce champ inclus ; le résumé Kaggle p23 (`kaggle_mission2_summary.json`) atteste le bon hash final `7157bc9c…`. Ne pas « corriger » ce fichier historique.

## 4. Point d'attention clé : sémantique de la clé `(batch_id, row)`

- Le CSV `validation_predictions.csv` utilise `row` comme **index séquentiel global de validation** (`0..139999`, 5 000 lignes par batch dans l'ordre des batches 1–28).
- La table analytique Mission 2 a été construite avec `predictions_row_origin = validation_sequence` : le script mappe chaque index séquentiel vers la **ligne locale du batch** définie par le manifeste `internal_v001` (valeurs 0–49 999 par batch). Exemple : position 0 → batch 1, `row` table = 5, alors que le CSV prédictions a `row = 0`.
- Conséquence : **ne pas joindre directement** la table analytique au CSV `validation_predictions.csv` sur `(batch_id, row)` ; une jointure directe testée laisse 134 977 lignes non appariées sur 140 000 et des différences de prédiction. Pour reproduire la jointure, utiliser l'ordre séquentiel/les offsets de validation ou recalculer le mapping via `scripts/run_mission2_analysis.py` (mode `validation_sequence`). Les valeurs `true_*`/`pred_*` de la table sont bien identiques positionnellement au CSV M3 (écart max 0.0).
- Les features sont extraites des séries brutes locales et de la sollicitation du batch via le même mapping de lignes ; la table est auto-cohérente en clé `(batch_id, row)` (batch local).

## 5. Préparation à la finalisation

- Le code et les actifs Mission 2 sont prêts pour réutilisation/traçabilité ; aucune réexécution de Mission 2 n'est requise ni autorisée dans cette préparation.
- Avant toute exploitation aval, documenter explicitement la sémantique `row` ci-dessus et la convention `residual = pred - true`.
- Ne pas lancer Optuna (statut **ABANDONED_OUT_OF_SCOPE**), ne pas réentraîner, ne pas accéder aux batches 35–40.
- Le tableau de décision final (notebook 13) reste dépendant de la sélection humaine et du verrou.
