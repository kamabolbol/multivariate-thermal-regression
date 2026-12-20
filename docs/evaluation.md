# Évaluation CoEnergy — index court

> Index de navigation. Les résultats détaillés et preuves restent dans les rapports canoniques existants ; aucun résultat n'est dupliqué ici.

## Documents canoniques

- Méthodologie, métriques et règles de sélection : [`scientific_methodology.md`](scientific_methodology.md)
- Modèles et performances internes : [`model_card.md`](model_card.md)
- Registre des expériences et preuves archiviées : [`experiment_registry.md`](experiment_registry.md)
- Reproductibilité et environnement : [`reproducibility.md`](reproducibility.md)

## Rapports de preuve

- Validation interne des runs M0–M5 (`6/6 VERIFIED`) : [`reports/final/final_validation_report.md`](../reports/final/final_validation_report.md)
- Comparaison descriptive par cible M0–M5 : [`reports/final_comparison/final_comparison.md`](../reports/final_comparison/final_comparison.md)
- Validation SQLite MLflow (`6/6` runs vérifiés) : [`reports/final/mlflow_sqlite_validation_report.md`](../reports/final/mlflow_sqlite_validation_report.md)
- Audit scientifique et limites : [`reports/finalization/scientific_audit.md`](reports/finalization/scientific_audit.md)
- Réconciliation de l'identité historique M4 (G05) : [`reports/finalization/m4_identity_reconciliation.md`](reports/finalization/m4_identity_reconciliation.md)
- Audit d'architecture M4 : [`reports/finalization/m4_architecture_verification.md`](reports/finalization/m4_architecture_verification.md)
- Notebook d'assessment final (16 sections, kernel Jupyter réel) : [`notebooks/assessment_coenergy_final.ipynb`](../notebooks/assessment_coenergy_final.ipynb)

## Statut de lecture

- Les métriques M0–M5 disponibles sont **internes** (validation 1–28, 140 000 lignes) et **descriptives** ; tous les candidats sont `eligible_for_selection=false`.
- Le test indépendant 35–40 est **non exécuté et verrouillé** (`BLOCKED` / `NOT_EXECUTED_BLOCKED`) ; release M4 `BLOCKED`, autorisation `NOT_GRANTED`.
- Voir [`reports/release/gates_g01_g15.md`](reports/release/gates_g01_g15.md), [`reports/release/authorization_status.md`](reports/release/authorization_status.md) et [`reports/release/final_test_report_m4.md`](reports/release/final_test_report_m4.md).
