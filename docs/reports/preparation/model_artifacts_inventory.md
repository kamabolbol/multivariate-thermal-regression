# Inventaire des artefacts de modèles — préparation finalisation

- **Date** : 2026-12-19
- **Périmètre** : runs internes M0–M5 sur `internal_v001` (batches 1–28), plus run M3 seed 43.
- **Distinction importante** : le **modèle M2** est le CNN1D (`p27_m2_cnn1d_v1`) ; la **Mission 2** est l'analyse d'erreur sur les prédictions du modèle **M3 GRU** (`p23_mission2_v6`). Ne pas confondre les deux.
- **Batches 35–40** : aucun accès. Tous les manifestes inventoriés déclarent `test_used=false` et le split hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`.

## 1. Synthèse des runs vérifiés

| Modèle | Paquet Kaggle | Run ID | Manifests | Meilleur checkpoint (`best_model.pt`) SHA-256 | Taille | MAE HLC | R² HLC | Statut |
|---|---|---|---:|---|---:|---:|---:|---|
| M0 MeanBaseline | `p25_m0_v2` | `5e5bfd62a8b4432eaba8b047656ee783` | 2 | aucun (baseline sans checkpoint) | — | 35.19836655 | -1.0586e-06 | VERIFIED |
| M1 MLP | `p28_m1_v2` | `39d01d12caed4b8f98d56cd0841e1875` | 2 | `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` | 131 278 | 29.81792480 | 0.25681471 | VERIFIED |
| M2 CNN1D | `p27_m2_cnn1d_v1` | `229e22fcdfa246c2b6e0b52cab2a1cca` | 2 | `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` | 523 529 | 25.83890788 | 0.44047060 | VERIFIED |
| M3 GRU (seed 42) | `p15_m3_v4_complete` | `6a1a98273fd647479506680ffdc408e9` | 2 | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` | 239 109 | 21.67046085 | 0.60069265 | VERIFIED |
| M3 GRU (seed 43) | `p30_m3_seed43_v1` | `43ec0e631baf488dab0b684094dc774b` | 2 | `44a37951c14701d8c850b1aa76e056e9284c2c14c6334dcd897dcc8a44abf567` | 239 813 | 21.15836349 | 0.62148709 | VERIFIED |
| M4 CNN-GRU | `p16_m4_cnngru_v1` | `381c3194a2ab4888a0fabe1de1938e45` | 2 | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` | 318 014 | 20.86894105 | 0.63188878 | VERIFIED |
| M5 LSTM | `p17_m5_lstm_v1` | `d3cb2752452940199829214975909c57` | 2 | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` | 291 525 | 21.29369163 | 0.61623118 | VERIFIED |

Chaque run M1–M5 possède également un `last_model.pt` (et M0 aucun checkpoint). Les copies dans `coenergy_runs/reports/<run>/`, `coenergy_runs/mlartifacts/<run>/artifacts/reports/` et `coenergy_runs/checkpoints/<run>/` (selon le run) ont des SHA-256 identiques pour un même checkpoint. Les manifests déclarent `contract_model_id` (M0…M5), `seed` (42 ; 43 pour `p30`), `training_completed=true`, `verification_status=VERIFIED`.

## 2. Prédictions de validation internes (140 000 lignes, 14 colonnes)

| Modèle | Run | CSV prédictions SHA-256 | Taille | Fichier |
|---|---|---|---:|---|
| M0 | `5e5bfd62…` | `15a8b6adc8b7da6bf7e5ce4f7c50ccf26d3270ae883b8bb5460db7ceba6922fb` | 24 671 257 | `p25_m0_v2/…/validation_predictions.csv` |
| M1 | `39d01d12…` | `3fa3592504520beba0d08d58d671844abea6b2aa9b44b42f414242e8ac212112` | 24 717 355 | `p28_m1_v2/…/validation_predictions.csv` |
| M2 CNN1D | `229e22fc…` | `4e7cdbc8cf090e1e1f46b2028f01b8998b4336d53a4b1fae1bd08bc71e53284f` | 24 716 399 | `p27_m2_cnn1d_v1/…/validation_predictions.csv` |
| M3 (seed 42) | `6a1a9827…` | `276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564` | 24 717 232 | `p15_m3_v4_complete/…/validation_predictions.csv` |
| M3 (seed 43) | `43ec0e63…` | `c20608a1823c341f9d75332a26e29b1a77da0acd87487c5896a1f221db048bb8` | 24 717 428 | `p30_m3_seed43_v1/…/validation_predictions.csv` |
| M4 | `381c3194…` | `72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b` | 24 717 155 | `p16_m4_cnngru_v1/…/validation_predictions.csv` |
| M5 | `d3cb2752…` | `96ab0f2ed2fb95eafab7135ceb550d87548dd8df3a471c0989fe6499d01362e7` | 24 717 495 | `p17_m5_lstm_v1/…/validation_predictions.csv` |

Format : `batch_id,row`, puis `true_<cible>`, `pred_<cible>` pour les 6 cibles ; `row` y est l'index séquentiel global de validation (`0..139999`). Voir l'avertissement de jointure dans `mission2_readiness.md`.

## 3. Métriques et comparaison finale déjà produites

`reports/final_comparison/final_comparison.md` et `final_comparison.json` (non modifiés) comparent M0–M5 sur M3 seed 42 :

| Candidat | Split | Éligible sélection | MAE HLC | RMSE HLC | R² HLC | NMBE HLC |
|---|---|---|---:|---:|---:|---:|
| M0 | internal_validation_1_28 | False | 35.1984 | 42.9827 | -1.05861e-06 | -0.0202284 |
| M1 | internal_validation_1_28 | False | 29.8179 | 37.0546 | 0.256815 | 0.750316 |
| M2 | internal_validation_1_28 | False | 25.8389 | 32.1518 | 0.440471 | 0.611838 |
| M3 | internal_validation_1_28 | False | 21.6705 | 27.1611 | 0.600693 | 0.383859 |
| M4 | internal_validation_1_28 | False | 20.8689 | 26.0785 | 0.631889 | 0.229242 |
| M5 | internal_validation_1_28 | False | 21.2937 | 26.6274 | 0.616231 | 0.466738 |

La comparaison est descriptive, sans score global unique ; `test_used=false`, `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`. Aucun candidat n'est désigné dans le verrou (`selected_candidate=null`).

## 4. Artéfacts locaux hors campagne Kaggle

Le répertoire racine `checkpoints/` contient des checkpoints locaux plus anciens (notamment `checkpoints/M1_MLP_seed42/…`, `checkpoints/coenergy_runs/…` et `series_normalization.json`) ainsi que des fichiers de `reports/explainability/…` ; ils n'ont pas été modifiés et ne remplacent pas les preuves Kaggle ci-dessus. Le fichier `sys` et `mlflow.db` préexistants n'ont pas été touchés.

## 5. Limites et reports

- Aucun run de test 35–40, aucun réentraînement, aucune nouvelle campagne GPU n'a été lancé.
- M3 seed 43 est présent et vérifié mais n'est pas inclus dans la comparaison finale seed 42 ; ne pas l'agréger sans décision explicite.
- Optuna reste **ABANDONED_OUT_OF_SCOPE** : aucune étude/trials n'est présentée comme résultat.
