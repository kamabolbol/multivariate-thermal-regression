# Rapport calibration et résidus — P9

- Généré le : 2026-12-18T21:01:03+00:00
- Run : `reports/kaggle/raw/p17_m5_lstm_v1/output/coenergy_runs/reports/d3cb2752452940199829214975909c57`
- Convention : `r = pred - true`
- Calibration post-hoc : disabled_by_default : aucun calibrateur post-hoc n'est ajusté sur le jeu rapporté ; protocole séparé requis avant toute activation.
- Aucun accès aux batches 35–40 ; aucun artefact historique modifié.

## Métriques par cible

| Cible | Unité | MAE | RMSE | R² | Biais | NMBE (%) | Pente OLS | Ordonnée |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HLC | W/K | 21.2937 | 26.6274 | 0.616231 | -1.02041 | 0.466738 | 0.616962 | 82.7213 |
| HLC_mit | W/K | 19.9457 | 24.6874 | 0.178655 | -1.11218 | 1.04866 | 0.174624 | 86.4246 |
| HLC_ext | W/K | 8.04799 | 10.9408 | 0.891701 | 0.0917744 | -0.0815279 | 0.891123 | 12.3479 |
| tau_b | h | 17.4135 | 22.8368 | 0.587059 | -0.543711 | 0.378531 | 0.575851 | 60.3798 |
| tau_n | h | 4.87135 | 6.32628 | 0.556938 | -0.17523 | 0.413402 | 0.543868 | 19.159 |
| tau_inf | h | 16.1699 | 21.1923 | 0.582785 | -0.521244 | 0.400586 | 0.570849 | 55.3201 |

## Limites

- Les statistiques sont descriptives et ne prouvent ni causalité ni identifiabilité.
- Aucun calibrateur post-hoc n'est ajusté sur les données rapportées.
- Si `batch_id` est absent, aucune conclusion par batch n'est produite.
