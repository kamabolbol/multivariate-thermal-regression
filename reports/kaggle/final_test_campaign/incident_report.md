# Rapport d'incident et de reprise — campagne M0–M5

- **Date UTC** : 2026-12-20T14:22:10+00:00
- **Campagne** : `coenergy_final_test_m0_m5_campaign_v001`
- **Incident** : `bool_json_serialization_run1`

## Ce qui s'est passé

Le premier passage du notebook a exécuté l'inférence réelle complète en **un seul passage** : 6 batches vérifiés (35–40), 300 000 lignes, six modèles M0–M5, prédictions CSV/Parquet, tables, 25 figures PNG/PDF, rapports, vérification indépendante `PASS`, sans entraînement ni sélection. Le notebook a ensuite échoué à la section 15 sur une assertion booléenne, car le sérialiseur JSON avait converti `True/False` en `1/0` (`isinstance(value, int)` testé avant `bool`).

## Correction et absence de nouvel accès aux données

1. Correction de l'ordre `bool` avant `int` dans `_sanitize_json`.
2. Régénération des rapports/manifestes depuis les prédictions déjà sauvegardées ; **aucun nouvel accès aux batches 35–40**, lease unique déjà consommé et inchangé.
3. Métriques recalculées identiques au rapport initial : écart max `0.0` ; écart CSV↔Parquet max `4.999947122996673e-10.`.
4. Notebook rendu reprenable/idempotent : si le lease est consommé et les sorties complètes présentes, il recharge les sorties réelles sans rappeler l'accès test.
5. Second passage avec véritable kernel Jupyter : **18/18 cellules code OK, 0 erreur**, `8.052 s`, `2026-12-20T14:21:29+00:00`, sans nouvel accès aux batches.

## Preuves

- Notebook run1 partiel conservé : `docs/reports/final_test_campaign/notebook_run1_inference_complete.ipynb` (SHA-256 `c0d0691ac0b5042b0ba21a3ccb7bb5a480997df593f5bd8f4c06fc7e852a6eb8`).
- Notebook final exécuté : `notebooks/release/coenergy_final_test_campaign_m0_m5_kaggle.ipynb` (SHA-256 `ceadb2d452d6a1817d7ea4605a63d216728d3d29bc87c44ad4e763f7db5007a3`).
- Rapport d'exécution : `notebooks/release/../docs/reports/final_test_campaign/notebook_execution_report.json` (copié dans `reports/kaggle/final_test_campaign/`, SHA-256 `147bc1f9baa213e2c52749d824b4483fcd44c1083316eff2726121949c652214`).
- Journal d'accès unique : `reports/kaggle/final_test_campaign/access_journal.jsonl` ; lease : `access_lease.json`.

## Intégrité scientifique

Aucune prédiction, métrique, donnée, architecture ou configuration n'a été modifiée ; aucun réentraînement ni sélection n'a eu lieu.
