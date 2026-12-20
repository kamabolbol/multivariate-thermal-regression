# Mission 2 — Modèle d'erreur et analyse de sollicitation

- Statut d'exécution : `EXECUTED_REAL_INTERNAL_SPLIT`
- Split : validation interne `internal_v001` (batches 1–28 uniquement).
- Batches 29–34 exclus de l'ajustement et de l'évaluation ; batches 35–40 jamais accédés.
- Les corrélations et importances sont descriptives, sans conclusion causale.

## Table analytique

- Lignes : `140000` ; clé composite `(batch_id, row)` validée sans doublon.
- Erreur max de cohérence HLC : `1.526000005469541e-05`.
- Caractéristiques : `T_int_mean, T_int_std, T_int_min, T_int_max, T_int_last, T_int_range, T_int_mean_abs_diff, U_mean, U_std, U_min, U_max, U_last, U_range, U_mean_abs_diff, max_power_wat, prbs_min_duration_hours, prbs_max_duration_hours, prbs_probability_on`.

## Modèles d'erreur (séparation par batches)

- Ajustement : batches [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (110000 lignes) ; évaluation : batches [23, 24, 25, 26, 27, 28] (30000 lignes).

| Cible | Type | Modèle | MAE | RMSE | R² |
|---|---|---|---:|---:|---:|
| HLC | abs_error | mean_baseline | 13.0525 | 16.4413 | -2.44357e-06 |
| HLC | abs_error | ridge | 12.8135 | 16.1321 | 0.0372612 |
| HLC | abs_error | hist_gradient_boosting | 12.8071 | 16.1283 | 0.0377046 |
| HLC | signed_residual | mean_baseline | 21.7207 | 27.2041 | -8.1027e-07 |
| HLC | signed_residual | ridge | 21.7167 | 27.2014 | 0.000198956 |
| HLC | signed_residual | hist_gradient_boosting | 21.714 | 27.2043 | -1.72789e-05 |
| HLC_mit | abs_error | mean_baseline | 11.8231 | 14.6746 | -2.40041e-06 |
| HLC_mit | abs_error | ridge | 11.7132 | 14.5705 | 0.0141391 |
| HLC_mit | abs_error | hist_gradient_boosting | 11.713 | 14.5657 | 0.0147884 |
| HLC_mit | signed_residual | mean_baseline | 20.0609 | 24.7946 | -9.63587e-06 |
| HLC_mit | signed_residual | ridge | 20.0576 | 24.7967 | -0.000180254 |
| HLC_mit | signed_residual | hist_gradient_boosting | 20.0747 | 24.8049 | -0.00083778 |
| HLC_ext | abs_error | mean_baseline | 5.93395 | 8.37382 | -6.85052e-06 |
| HLC_ext | abs_error | ridge | 5.4492 | 7.42878 | 0.212971 |
| HLC_ext | abs_error | hist_gradient_boosting | 5.37035 | 7.31403 | 0.237099 |
| HLC_ext | signed_residual | mean_baseline | 8.89047 | 12.2132 | -1.84635e-05 |
| HLC_ext | signed_residual | ridge | 8.88651 | 12.2067 | 0.00104476 |
| HLC_ext | signed_residual | hist_gradient_boosting | 8.87143 | 12.1819 | 0.00510599 |
| tau_b | abs_error | mean_baseline | 11.1342 | 14.7223 | -1.53268e-05 |
| tau_b | abs_error | ridge | 10.9054 | 14.4571 | 0.0356841 |
| tau_b | abs_error | hist_gradient_boosting | 10.7606 | 14.302 | 0.0562737 |
| tau_b | signed_residual | mean_baseline | 17.4693 | 22.8089 | -4.85921e-06 |
| tau_b | signed_residual | ridge | 17.475 | 22.8039 | 0.00043323 |
| tau_b | signed_residual | hist_gradient_boosting | 17.4693 | 22.7945 | 0.00125279 |
| tau_n | abs_error | mean_baseline | 3.12249 | 4.08566 | -3.57268e-05 |
| tau_n | abs_error | ridge | 3.0782 | 4.03336 | 0.0254059 |
| tau_n | abs_error | hist_gradient_boosting | 3.05978 | 4.00818 | 0.0375343 |
| tau_n | signed_residual | mean_baseline | 4.93001 | 6.39553 | -1.02724e-06 |
| tau_n | signed_residual | ridge | 4.93109 | 6.39315 | 0.000743885 |
| tau_n | signed_residual | hist_gradient_boosting | 4.93144 | 6.39502 | 0.000158321 |
| tau_inf | abs_error | mean_baseline | 10.3331 | 13.6538 | -6.62086e-06 |
| tau_inf | abs_error | ridge | 10.0989 | 13.3905 | 0.0381863 |
| tau_inf | abs_error | hist_gradient_boosting | 9.96139 | 13.2329 | 0.0606898 |
| tau_inf | signed_residual | mean_baseline | 16.2262 | 21.1713 | -3.38891e-06 |
| tau_inf | signed_residual | ridge | 16.2346 | 21.1661 | 0.000481262 |
| tau_inf | signed_residual | hist_gradient_boosting | 16.2273 | 21.1634 | 0.000740304 |

## Limites

- Analyse limitée au split interne 1–28 (validation row_random) ; aucune généralisation au test.
- Séparation du modèle d'erreur par batches internes (fit <= 22, eval >= 23), sans réentraîner le modèle thermique.
- Corrélations et coefficients sont descriptifs, sans interprétation causale.
- Les batches 29–34 ne sont pas utilisés ; les batches 35–40 ne sont jamais accédés.
- DuckDB non requis : pandas/NumPy/SciPy suffisent à cette échelle (140000 lignes, 18 caractéristiques).
