# Rapport calibration et résidus — P9

- Généré le : 2026-12-18T21:01:37+00:00
- Run : `reports/kaggle/raw/p25_m0_v2/output/coenergy_runs/reports/5e5bfd62a8b4432eaba8b047656ee783`
- Convention : `r = pred - true`
- Calibration post-hoc : disabled_by_default : aucun calibrateur post-hoc n'est ajusté sur le jeu rapporté ; protocole séparé requis avant toute activation.
- Aucun accès aux batches 35–40 ; aucun artefact historique modifié.

## Métriques par cible

| Cible | Unité | MAE | RMSE | R² | Biais | NMBE (%) | Pente OLS | Ordonnée |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HLC | W/K | 35.1984 | 42.9827 | -1.05861e-06 | 0.0442243 | -0.0202284 | -5.545e-16 | 218.669 |
| HLC_mit | W/K | 22.3655 | 27.2404 | -9.19866e-07 | -0.0261261 | 0.0246341 | 2.65396e-16 | 106.031 |
| HLC_ext | W/K | 28.6299 | 33.2458 | -4.47778e-06 | 0.0703504 | -0.0624959 | 4.10494e-18 | 112.639 |
| tau_b | h | 27.92 | 35.5379 | -2.29106e-07 | -0.0170103 | 0.0118425 | 2.60787e-16 | 143.62 |
| tau_n | h | 7.50484 | 9.50421 | -8.56191e-09 | 0.00087943 | -0.00207475 | -7.7017e-17 | 42.3882 |
| tau_inf | h | 25.7581 | 32.8093 | -4.74321e-08 | -0.00714551 | 0.00549146 | -1.63677e-16 | 130.113 |

## Limites

- Les statistiques sont descriptives et ne prouvent ni causalité ni identifiabilité.
- Aucun calibrateur post-hoc n'est ajusté sur les données rapportées.
- Si `batch_id` est absent, aucune conclusion par batch n'est produite.
