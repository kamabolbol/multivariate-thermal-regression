# Rapport calibration et résidus — P9

- Généré le : 2026-12-18T21:00:57+00:00
- Run : `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45`
- Convention : `r = pred - true`
- Calibration post-hoc : disabled_by_default : aucun calibrateur post-hoc n'est ajusté sur le jeu rapporté ; protocole séparé requis avant toute activation.
- Aucun accès aux batches 35–40 ; aucun artefact historique modifié.

## Métriques par cible

| Cible | Unité | MAE | RMSE | R² | Biais | NMBE (%) | Pente OLS | Ordonnée |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HLC | W/K | 20.8689 | 26.0785 | 0.631889 | -0.501181 | 0.229242 | 0.629554 | 80.4876 |
| HLC_mit | W/K | 19.5296 | 24.2393 | 0.208203 | -0.812839 | 0.766418 | 0.202471 | 83.7706 |
| HLC_ext | W/K | 7.06287 | 9.80363 | 0.913043 | 0.311658 | -0.276862 | 0.906668 | 10.8179 |
| tau_b | h | 17.0009 | 22.332 | 0.605114 | -0.915389 | 0.637293 | 0.589061 | 58.1106 |
| tau_n | h | 4.76896 | 6.19542 | 0.575078 | -0.185148 | 0.436801 | 0.559044 | 18.5058 |
| tau_inf | h | 15.784 | 20.7184 | 0.601235 | -0.842716 | 0.647644 | 0.584532 | 53.2181 |

## Limites

- Les statistiques sont descriptives et ne prouvent ni causalité ni identifiabilité.
- Aucun calibrateur post-hoc n'est ajusté sur les données rapportées.
- Si `batch_id` est absent, aucune conclusion par batch n'est produite.
