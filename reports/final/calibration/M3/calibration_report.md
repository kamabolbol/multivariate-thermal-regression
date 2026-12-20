# Rapport calibration et résidus — P9

- Généré le : 2026-12-18T21:00:51+00:00
- Run : `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/reports/6a1a98273fd647479506680ffdc408e9`
- Convention : `r = pred - true`
- Calibration post-hoc : disabled_by_default : aucun calibrateur post-hoc n'est ajusté sur le jeu rapporté ; protocole séparé requis avant toute activation.
- Aucun accès aux batches 35–40 ; aucun artefact historique modifié.

## Métriques par cible

| Cible | Unité | MAE | RMSE | R² | Biais | NMBE (%) | Pente OLS | Ordonnée |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HLC | W/K | 21.6705 | 27.1611 | 0.600693 | -0.839211 | 0.383859 | 0.598604 | 86.916 |
| HLC_mit | W/K | 19.9969 | 24.7421 | 0.175012 | -1.01993 | 0.961686 | 0.173868 | 86.597 |
| HLC_ext | W/K | 8.87598 | 12.2254 | 0.864776 | 0.180723 | -0.160545 | 0.860125 | 15.9262 |
| tau_b | h | 17.4798 | 22.955 | 0.582776 | -0.720542 | 0.501641 | 0.568739 | 61.2245 |
| tau_n | h | 4.94294 | 6.42012 | 0.543696 | -0.175434 | 0.413883 | 0.531634 | 19.6773 |
| tau_inf | h | 16.2203 | 21.2891 | 0.578964 | -0.669479 | 0.514507 | 0.564743 | 55.9664 |

## Limites

- Les statistiques sont descriptives et ne prouvent ni causalité ni identifiabilité.
- Aucun calibrateur post-hoc n'est ajusté sur les données rapportées.
- Si `batch_id` est absent, aucune conclusion par batch n'est produite.
