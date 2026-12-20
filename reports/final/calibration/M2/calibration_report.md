# Rapport calibration et résidus — P9

- Généré le : 2026-12-19T07:56:15+00:00
- Run : `reports/kaggle/raw/p27_m2_cnn1d_v1/output/coenergy_runs/reports/229e22fcdfa246c2b6e0b52cab2a1cca`
- Convention : `r = pred - true`
- Calibration post-hoc : disabled_by_default : aucun calibrateur post-hoc n'est ajusté sur le jeu rapporté ; protocole séparé requis avant toute activation.
- Aucun accès aux batches 35–40 ; aucun artefact historique modifié.

## Métriques par cible

| Cible | Unité | MAE | RMSE | R² | Biais | NMBE (%) | Pente OLS | Ordonnée |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HLC | W/K | 25.8389 | 32.1518 | 0.440471 | -1.33763 | 0.611838 | 0.428712 | 123.56 |
| HLC_mit | W/K | 21.2509 | 26.1178 | 0.0807191 | -1.40162 | 1.32157 | 0.0809258 | 96.0724 |
| HLC_ext | W/K | 12.7945 | 17.0442 | 0.737165 | 0.0639857 | -0.0568417 | 0.714811 | 32.1672 |
| tau_b | h | 19.9673 | 25.9227 | 0.467922 | -1.08064 | 0.752344 | 0.441287 | 79.1713 |
| tau_n | h | 5.43748 | 7.04852 | 0.449998 | -0.211803 | 0.499685 | 0.434072 | 23.7764 |
| tau_inf | h | 18.443 | 23.9305 | 0.468001 | -0.961713 | 0.739095 | 0.442385 | 71.5954 |

## Limites

- Les statistiques sont descriptives et ne prouvent ni causalité ni identifiabilité.
- Aucun calibrateur post-hoc n'est ajusté sur les données rapportées.
- Si `batch_id` est absent, aucune conclusion par batch n'est produite.
