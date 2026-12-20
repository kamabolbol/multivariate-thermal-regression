# Rapport calibration et résidus — P9

- Généré le : 2026-12-18T21:00:46+00:00
- Run : `reports/kaggle/raw/p28_m1_v2/output/coenergy_runs/reports/39d01d12caed4b8f98d56cd0841e1875`
- Convention : `r = pred - true`
- Calibration post-hoc : disabled_by_default : aucun calibrateur post-hoc n'est ajusté sur le jeu rapporté ; protocole séparé requis avant toute activation.
- Aucun accès aux batches 35–40 ; aucun artefact historique modifié.

## Métriques par cible

| Cible | Unité | MAE | RMSE | R² | Biais | NMBE (%) | Pente OLS | Ordonnée |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HLC | W/K | 29.8179 | 37.0546 | 0.256815 | -1.64038 | 0.750316 | 0.260856 | 159.955 |
| HLC_mit | W/K | 21.4361 | 26.3259 | 0.0660147 | -1.24942 | 1.17807 | 0.0689459 | 97.4952 |
| HLC_ext | W/K | 19.0545 | 24.3412 | 0.46394 | -0.390954 | 0.347304 | 0.464831 | 59.8521 |
| tau_b | h | 21.8959 | 28.5509 | 0.354559 | -1.606 | 1.1181 | 0.34703 | 92.1846 |
| tau_n | h | 5.93869 | 7.76146 | 0.333108 | -0.364679 | 0.860348 | 0.329772 | 28.0445 |
| tau_inf | h | 20.1386 | 26.259 | 0.359438 | -1.44086 | 1.10733 | 0.351857 | 82.8958 |

## Limites

- Les statistiques sont descriptives et ne prouvent ni causalité ni identifiabilité.
- Aucun calibrateur post-hoc n'est ajusté sur les données rapportées.
- Si `batch_id` est absent, aucune conclusion par batch n'est produite.
