# Synthèse finale — campagne indépendante M0–M5 (batches 35–40)

- **Date UTC** : 2026-12-20T14:22:10+00:00
- **Campagne** : `coenergy_final_test_m0_m5_campaign_v001`
- **Notebook** : `CoEnergy — Final Independent Test Campaign — M0-M5` (18 sections, privé cible Kaggle)
- **Verdicts** : `AUDIT_COMPLETE`, `AUTHORIZATION_RECORDED`, `TEST_DATA_ACCESS_GRANTED`, `CAMPAIGN_EXECUTED`, `RESULTS_VERIFIED`, `CAMPAIGN_DOCUMENTED`.

## Livrables principaux

- Notebook exécuté avec véritable kernel Jupyter : `notebooks/release/coenergy_final_test_campaign_m0_m5_kaggle.ipynb` (SHA-256 `ceadb2d452d6a1817d7ea4605a63d216728d3d29bc87c44ad4e763f7db5007a3`, 18/18 cellules OK, 0 erreur).
- Rapport scientifique : `reports/kaggle/final_test_campaign/report.md` et `report.json`.
- Prédictions : `reports/kaggle/final_test_campaign/predictions/M*_predictions.csv` et `.parquet`.
- Tables : `reports/kaggle/final_test_campaign/tables/*.csv` (7 tables).
- Figures : `reports/kaggle/final_test_campaign/figures/` (25 figures PNG + PDF, manifeste `figure_manifest.json`).
- Manifestes : `artifact_manifest.json`, `data_manifest.json`, `execution_journal.json/.md`, `reproducibility_report.json/.md`, `notebook_execution_report.json`.
- Incident/reprise transparent : `docs/reports/final_test_campaign/incident_report.md` et copie campagne.

## Données et intégrité

- Dataset final privé `boulbebabouchelliga/coenergy-final-test` : exactement 6 batches (35–40), 300 000 lignes, SHA-256 vérifiés avant chargement ; ouverture unique journalisée (`access_lease.json`, `access_journal.jsonl`).
- Aucun entraînement, fine-tuning, recalibrage, réglage, sélection post-test, modification/filtrage/remplacement des données.
- Contrôles physiques : positivité 100 % sur les 6 cibles et 6 modèles ; identité `HLC = HLC_mit + HLC_ext` écart max `1.52587890625e-05 W/K` (< tolérance `0.001 W/K`) ; 0 NaN/Inf ; 0 doublon `(batch_id,row)`.
- Vérification indépendante depuis prédictions sauvegardées : `PASS`, écart max recalcul métriques `0.0`, écart CSV↔Parquet `4.999947122996673e-10`.
- Aucun gagnant officiel proclamé ; comparaisons descriptives par cible uniquement.

## Autorisation et gates

- Autorisation humaine explicite enregistrée : `configs/authorizations/final_test_campaign_m0_m5_v001.json` (SHA-256 `fac99b424956831dccc04ed4e72667b8c2e9ac83838fd02d19f3bd9270c875c6`), sans signature cryptographique inventée.
- Mécanisme P14 : `P14_ACCESS_IMPLEMENTED=true`, refus par défaut, testé (refus sans autorisation, acceptation avec enregistrement valide, refus altération, lease unique).
- Rapport historique G01–G15 release M4 conservé inchangé (`{'BLOCKED': 1, 'FAIL': 1, 'NOT_EXECUTED': 1, 'PASS': 11, 'PASS_WITH_WARNINGS': 1}`, `BLOCKED`) ; évaluation campagne dédiée dans `gates_campaign_assessment.json`.
- Aucune publication Git (staging/commit/push) effectuée.

## Genèse documentaire

Le premier passage notebook avait déjà exécuté l'inférence unique réelle complète et réussi la vérification indépendante ; une erreur de sérialisation booléenne JSON a fait échouer une assertion de la section 15. Les rapports ont été régénérés depuis les prédictions sauvegardées sans nouvel accès aux batches (écart métriques `0.0`), puis le notebook a été rejoué en mode reprise/idempotent (18/18 cellules OK). Détails complets : `docs/reports/final_test_campaign/incident_report.md`.

## Limites

- Exécution locale (GPU RTX 3050, `.venv`) sur la copie du dataset final préparée pour Kaggle ; aucune exécution distante ni upload privé Kaggle n'est revendiqué sans autorisation distincte.
- Split interne `row_random` : l'indépendance physique des simulations n'est pas garantie par la clé `(batch_id,row)`.
- HLC = somme des composantes : l'attribution d'erreur entre composantes n'est pas indépendante.
- Les métriques sont descriptives ; aucun seuil de performance officiel ni sélection officielle de modèle n'est prononcé.
- Les sorties `/kaggle/working` resteraient éphémères ; preuves canoniques conservées localement.
