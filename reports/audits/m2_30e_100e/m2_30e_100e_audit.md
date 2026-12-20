# Audit lecture seule — runs M2 30E / 100E

- Généré le : 2026-12-16T12:57:04+00:00
- Convention résidu : `r = pred - true` ; `bias = mean(pred - true)` ; `NMBE = 100·sum(true - pred)/sum(true)`.
- Aucune écriture MLflow, aucun accès aux batches 35–40.

| Run | Checks | Échecs | Statut | Source |
|---|---:|---:|---|---|
| `4c078872c82a4a88bf669e44cb1bb0d0` | 4 | 0 | PASS | historical_summary |
| `022435c8b8564a3bb0b87a97a19da6d4` | 10 | 0 | PASS | local_artifacts |

## `4c078872c82a4a88bf669e44cb1bb0d0`

- Commit (résumé F1) : `ab14dcc51427ed6374972b1a311636c158f40479`
- **Provenance** : statistiques F1 auditées depuis le résumé d'analyse historique `reports/m2_scientific_analysis/tables/analysis_summary.json` ; les artefacts directs de ce run ne sont pas présents localement et n'ont pas été inventés.

- [PASS] `reference_audit_no_failed_checks`
- [PASS] `reference_identity_run_id`
- [PASS] `reference_lineage_commit_sha40`
- [PASS] `reference_residual_convention_documented`

## `022435c8b8564a3bb0b87a97a19da6d4`

- Commit : `5c13eaaa83340767e27a3540ea0ca04d2742a0e4`
- Lignes CSV auditées : 300000
- **Provenance** : artefacts locaux validés en lecture seule et diagnostics fins recalculés en P0 (distincts de M2-30E/F1).

- [PASS] `local_artifacts_present`
- [PASS] `required_66_metrics_finite`
- [PASS] `normalization_payload_and_hash`
- [PASS] `lineage_commit_sha40`
- [PASS] `summary_test_used_false`
- [PASS] `summary_hlc_consistency_ok`
- [PASS] `summary_evaluation_ok`
- [PASS] `residual_convention_pred_minus_true`
- [PASS] `predictions_positive`
- [PASS] `hlc_reconstruction_csv`

## Comparaison des métriques (M2-30E -> M2-100E)

- Métriques communes : 60
- Écart absolu maximal : 43.2764 (`max_abs_error_HLC`)

Cette comparaison est **descriptive et mono-seed** ; elle ne constitue pas une preuve de supériorité ni une validation indépendante.

## Statistiques fines recalculées M2-100E

| Cible | R² | MAE | Pente OLS | Var prédite/réelle |
|---|---:|---:|---:|---:|
| HLC | 0.479007 | 24.9674 | 0.460775 | 0.442054 |
| HLC_mit | 0.0877731 | 21.2235 | 0.0865899 | 0.0840299 |
| HLC_ext | 0.78076 | 11.4304 | 0.752239 | 0.723714 |
| tau_b | 0.491564 | 19.4629 | 0.460941 | 0.429302 |
| tau_n | 0.465433 | 5.35415 | 0.44276 | 0.419422 |
| tau_inf | 0.489684 | 18.0096 | 0.460467 | 0.430253 |

Source : `validation_predictions.csv` de M2-100E (validation 29–34, **descriptive historique**), convention `r = pred - true`.
