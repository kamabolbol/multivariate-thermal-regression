# Rapport Captum réel — sensibilités des modèles

- Généré le : `2026-12-18T21:14:23+00:00`
- Campagne : `p5_real_models_m3_m4_m5_v001`
- Split : `/tmp/coenergy_runtime/coenergy/configs/splits/internal_v001.json`
- Hash manifeste : `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`
- Taille d'échantillon : `8` — seed `42`
- Restriction : batches 1–28 uniquement ; `test_batches_accessed=false` ; `historical_29_34_used_for_selection=false` ; aucune conclusion causale.
- Note HLC : `HLC = HLC_mit + HLC_ext`; l'attribution de HLC est dérivée, non indépendante.

## Méthodes exécutées

| Modèle | Clé | Méthode | Statut | Durée (s) | Run | Erreur (extrait) |
|---|---|---|---:|---:|---|---|
| M3_GRU | `gru` | `integrated_gradients` | FAILED | 25.46 | `p5_real_models_m3_m4_m5_v001__M3_GRU__integrated_gradients` | Traceback (most recent call last): |
| M3_GRU | `gru` | `occlusion` | SUCCEEDED | 28.10 | `p5_real_models_m3_m4_m5_v001__M3_GRU__occlusion` |  |
| M3_GRU | `gru` | `feature_ablation` | SUCCEEDED | 46.91 | `p5_real_models_m3_m4_m5_v001__M3_GRU__feature_ablation` |  |
| M3_GRU | `gru` | `permutation` | SUCCEEDED | 42.99 | `p5_real_models_m3_m4_m5_v001__M3_GRU__permutation` |  |
| M4_CNNGru | `cnn_gru` | `integrated_gradients` | FAILED | 25.73 | `p5_real_models_m3_m4_m5_v001__M4_CNNGru__integrated_gradients` | Traceback (most recent call last): |
| M4_CNNGru | `cnn_gru` | `occlusion` | SUCCEEDED | 28.68 | `p5_real_models_m3_m4_m5_v001__M4_CNNGru__occlusion` |  |
| M4_CNNGru | `cnn_gru` | `feature_ablation` | SUCCEEDED | 52.09 | `p5_real_models_m3_m4_m5_v001__M4_CNNGru__feature_ablation` |  |
| M4_CNNGru | `cnn_gru` | `permutation` | SUCCEEDED | 45.62 | `p5_real_models_m3_m4_m5_v001__M4_CNNGru__permutation` |  |
| M5_LSTM | `lstm` | `integrated_gradients` | FAILED | 25.40 | `p5_real_models_m3_m4_m5_v001__M5_LSTM__integrated_gradients` | Traceback (most recent call last): |
| M5_LSTM | `lstm` | `occlusion` | SUCCEEDED | 28.18 | `p5_real_models_m3_m4_m5_v001__M5_LSTM__occlusion` |  |
| M5_LSTM | `lstm` | `feature_ablation` | SUCCEEDED | 46.93 | `p5_real_models_m3_m4_m5_v001__M5_LSTM__feature_ablation` |  |
| M5_LSTM | `lstm` | `permutation` | SUCCEEDED | 43.81 | `p5_real_models_m3_m4_m5_v001__M5_LSTM__permutation` |  |

## Synthèse par cible (moyenne des |attributions| par canal)

| Modèle | Méthode | Cible | |T_int| moyen | |U| moyen | Part T_int | Part U | Pic T_int (fenêtre) | Pic U (fenêtre) |
|---|---|---|---:|---:|---:|---:|---|---|
| M3_GRU | `feature_ablation` | `HLC` | 32.8111 | 27.1891 | 0.5468 | 0.4532 | 10–20 | 10–20 |
| M3_GRU | `feature_ablation` | `HLC_mit` | 11.0667 | 9.00138 | 0.5515 | 0.4485 | 10–20 | 10–20 |
| M3_GRU | `feature_ablation` | `HLC_ext` | 23.3418 | 20.2514 | 0.5354 | 0.4646 | 10–20 | 10–20 |
| M3_GRU | `feature_ablation` | `tau_b` | 24.4865 | 19.5382 | 0.5562 | 0.4438 | 0–10 | 20–30 |
| M3_GRU | `feature_ablation` | `tau_n` | 4.76923 | 3.9803 | 0.5451 | 0.4549 | 10–20 | 10–20 |
| M3_GRU | `feature_ablation` | `tau_inf` | 22.1559 | 17.6553 | 0.5565 | 0.4435 | 0–10 | 20–30 |
| M3_GRU | `occlusion` | `HLC` | 46.5942 | 46.5942 | 0.5000 | 0.5000 | 90–100 | 90–100 |
| M3_GRU | `occlusion` | `HLC_mit` | 14.7871 | 14.7871 | 0.5000 | 0.5000 | 90–100 | 90–100 |
| M3_GRU | `occlusion` | `HLC_ext` | 36.6895 | 36.6895 | 0.5000 | 0.5000 | 90–100 | 90–100 |
| M3_GRU | `occlusion` | `tau_b` | 43.8326 | 43.8326 | 0.5000 | 0.5000 | 90–100 | 90–100 |
| M3_GRU | `occlusion` | `tau_n` | 6.92346 | 6.92346 | 0.5000 | 0.5000 | 100–110 | 100–110 |
| M3_GRU | `occlusion` | `tau_inf` | 39.8579 | 39.8579 | 0.5000 | 0.5000 | 90–100 | 90–100 |
| M3_GRU | `permutation` | `HLC` | 22.891 | 18.7354 | 0.5499 | 0.4501 | 10–20 | 30–40 |
| M3_GRU | `permutation` | `HLC_mit` | 8.0283 | 6.436 | 0.5550 | 0.4450 | 10–20 | 10–20 |
| M3_GRU | `permutation` | `HLC_ext` | 16.6472 | 13.8321 | 0.5462 | 0.4538 | 20–30 | 20–30 |
| M3_GRU | `permutation` | `tau_b` | 17.7681 | 13.5825 | 0.5668 | 0.4332 | 10–20 | 20–30 |
| M3_GRU | `permutation` | `tau_n` | 3.48557 | 2.95904 | 0.5409 | 0.4591 | 10–20 | 20–30 |
| M3_GRU | `permutation` | `tau_inf` | 16.0841 | 12.3163 | 0.5663 | 0.4337 | 10–20 | 20–30 |
| M4_CNNGru | `feature_ablation` | `HLC` | 22.3777 | 20.5372 | 0.5214 | 0.4786 | 200–210 | 20–30 |
| M4_CNNGru | `feature_ablation` | `HLC_mit` | 11.0879 | 9.98964 | 0.5261 | 0.4739 | 20–30 | 20–30 |
| M4_CNNGru | `feature_ablation` | `HLC_ext` | 16.3272 | 14.576 | 0.5283 | 0.4717 | 0–10 | 200–210 |
| M4_CNNGru | `feature_ablation` | `tau_b` | 18.4539 | 16.1915 | 0.5327 | 0.4673 | 20–30 | 20–30 |
| M4_CNNGru | `feature_ablation` | `tau_n` | 3.4905 | 2.84764 | 0.5507 | 0.4493 | 0–10 | 20–30 |
| M4_CNNGru | `feature_ablation` | `tau_inf` | 16.9321 | 14.778 | 0.5340 | 0.4660 | 20–30 | 20–30 |
| M4_CNNGru | `occlusion` | `HLC` | 39.2094 | 39.2094 | 0.5000 | 0.5000 | 20–30 | 20–30 |
| M4_CNNGru | `occlusion` | `HLC_mit` | 12.6179 | 12.6179 | 0.5000 | 0.5000 | 0–10 | 0–10 |
| M4_CNNGru | `occlusion` | `HLC_ext` | 30.9635 | 30.9635 | 0.5000 | 0.5000 | 90–100 | 90–100 |
| M4_CNNGru | `occlusion` | `tau_b` | 36.0565 | 36.0565 | 0.5000 | 0.5000 | 20–30 | 20–30 |
| M4_CNNGru | `occlusion` | `tau_n` | 5.98023 | 5.98023 | 0.5000 | 0.5000 | 20–30 | 20–30 |
| M4_CNNGru | `occlusion` | `tau_inf` | 33.0548 | 33.0548 | 0.5000 | 0.5000 | 20–30 | 20–30 |
| M4_CNNGru | `permutation` | `HLC` | 17.431 | 16.7083 | 0.5106 | 0.4894 | 200–210 | 20–30 |
| M4_CNNGru | `permutation` | `HLC_mit` | 8.86788 | 7.8975 | 0.5289 | 0.4711 | 0–10 | 0–10 |
| M4_CNNGru | `permutation` | `HLC_ext` | 12.165 | 12.0075 | 0.5033 | 0.4967 | 200–210 | 20–30 |
| M4_CNNGru | `permutation` | `tau_b` | 14.3861 | 13.4873 | 0.5161 | 0.4839 | 200–210 | 10–20 |
| M4_CNNGru | `permutation` | `tau_n` | 2.74993 | 2.38322 | 0.5357 | 0.4643 | 0–10 | 20–30 |
| M4_CNNGru | `permutation` | `tau_inf` | 13.2216 | 12.2927 | 0.5182 | 0.4818 | 200–210 | 10–20 |
| M5_LSTM | `feature_ablation` | `HLC` | 30.047 | 24.7237 | 0.5486 | 0.4514 | 10–20 | 10–20 |
| M5_LSTM | `feature_ablation` | `HLC_mit` | 13.7499 | 10.2336 | 0.5733 | 0.4267 | 10–20 | 20–30 |
| M5_LSTM | `feature_ablation` | `HLC_ext` | 20.9435 | 17.8916 | 0.5393 | 0.4607 | 10–20 | 10–20 |
| M5_LSTM | `feature_ablation` | `tau_b` | 20.0913 | 16.289 | 0.5523 | 0.4477 | 10–20 | 20–30 |
| M5_LSTM | `feature_ablation` | `tau_n` | 5.98168 | 5.57548 | 0.5176 | 0.4824 | 40–50 | 10–20 |
| M5_LSTM | `feature_ablation` | `tau_inf` | 18.3673 | 14.8701 | 0.5526 | 0.4474 | 10–20 | 20–30 |
| M5_LSTM | `occlusion` | `HLC` | 43.0146 | 43.0146 | 0.5000 | 0.5000 | 10–20 | 10–20 |
| M5_LSTM | `occlusion` | `HLC_mit` | 20.3353 | 20.3353 | 0.5000 | 0.5000 | 60–70 | 60–70 |
| M5_LSTM | `occlusion` | `HLC_ext` | 28.4707 | 28.4707 | 0.5000 | 0.5000 | 10–20 | 10–20 |
| M5_LSTM | `occlusion` | `tau_b` | 27.4819 | 27.4819 | 0.5000 | 0.5000 | 10–20 | 10–20 |
| M5_LSTM | `occlusion` | `tau_n` | 7.25343 | 7.25343 | 0.5000 | 0.5000 | 30–40 | 30–40 |
| M5_LSTM | `occlusion` | `tau_inf` | 25.1309 | 25.1309 | 0.5000 | 0.5000 | 10–20 | 10–20 |
| M5_LSTM | `permutation` | `HLC` | 25.0979 | 19.3498 | 0.5647 | 0.4353 | 20–30 | 20–30 |
| M5_LSTM | `permutation` | `HLC_mit` | 11.1156 | 8.04848 | 0.5800 | 0.4200 | 10–20 | 20–30 |
| M5_LSTM | `permutation` | `HLC_ext` | 16.6025 | 13.5528 | 0.5506 | 0.4494 | 20–30 | 20–30 |
| M5_LSTM | `permutation` | `tau_b` | 15.0567 | 12.9628 | 0.5374 | 0.4626 | 10–20 | 20–30 |
| M5_LSTM | `permutation` | `tau_n` | 4.79239 | 4.11612 | 0.5380 | 0.4620 | 50–60 | 20–30 |
| M5_LSTM | `permutation` | `tau_inf` | 13.7223 | 11.8659 | 0.5363 | 0.4637 | 10–20 | 20–30 |

## Stabilité (même configuration, seed identique)

| Modèle | Méthode | Max diff absolue | Exactement identique | Cibles |
|---|---|---:|---|---|
| M3_GRU | `integrated_gradients` | None | None | 0 |
| M5_LSTM | `integrated_gradients` | None | None | 0 |

## Limites

- Les méthodes Captum et SHAP mesurent des notions différentes de sensibilité ; leur comparaison est exploratoire et non causale.
- L'échantillon est volontairement réduit pour le budget Kaggle ; il ne représente pas une estimation de population.
- Les valeurs sont des sensibilités du modèle entraîné sur le split interne `internal_v001` (batches 1–28), pas des relations physiques causales.
- Échecs documentés sans valeurs synthétiques : M3_GRU/input_gradients, M3_GRU/integrated_gradients, M3_GRU/shap_deep, M3_GRU/shap_gradient, M4_CNNGru/input_gradients, M4_CNNGru/integrated_gradients, M4_CNNGru/shap_deep, M4_CNNGru/shap_gradient, M5_LSTM/input_gradients, M5_LSTM/integrated_gradients, M5_LSTM/shap_deep, M5_LSTM/shap_gradient.
