# Addendum protocolaire H6 — réplication distante unique Kaggle

- **Identifiant** : `coenergy_final_protocol_h6_kaggle_addendum_v1`
- **Date UTC** : `2026-12-20T14:30:31+00:00`
- **Protocole de référence** : `coenergy_final_v001` (verrou P13 inchangé `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`)
- **Autorisation associée** : `coenergy_final_test_m0_m5_kaggle_v001`
- **Statut** : `APPROVED_AND_RECORDED_FOR_SINGLE_REMOTE_PASS`

## Objet

Le protocole `coenergy_final_v001` exige un passage unique et une sortie unique. La passe locale `coenergy_final_test_m0_m5_v001` a déjà consommé son lease (`CONSUMED_SINGLE_PASS`, `2026-12-20T14:18:50+00:00`) et ne satisfait pas l'exigence H6 d'exécution réellement Kaggle. Le présent addendum autorise, à titre exceptionnel et traçable, **une seconde passe unique exclusivement dans l'environnement Kaggle**, distincte de la passe locale, sur décision humaine explicite.

## Règles de la passe distante H6

1. **Périmètre exact** : batches 35–40 uniquement ; modèles M0–M5 gelés uniquement ; dataset privé `boulbebabouchelliga/coenergy-final-test` ; bundle code privé `boulbebabouchelliga/coenergy-h6-code-m0-m5-v1` ; notebook privé `notebooks/release/coenergy_h6_kaggle_final_campaign_m0_m5.ipynb`.
2. **Single-pass distant** : un seul chargement des six batches dans un nouveau lease et un nouveau journal situés sous `/kaggle/working/coenergy_final_test_campaign_kaggle_h6/` ; aucun nouvel accès autorisé après consommation de ce lease distant.
3. **Préservation de l'historique local** : le lease local `reports/kaggle/final_test_campaign/access_lease.json` reste `CONSUMED_SINGLE_PASS` ; le journal local, les prédictions, métriques, figures, rapports et manifestes historiques locaux ne sont ni modifiés, ni écrasés, ni réinitialisés.
4. **Inférence seule** : aucun entraînement, fine-tuning, tuning, recalibrage, sélection de seuil/modèle post-test, aucune modification des données, aucun filtrage/remplacement des batches.
5. **Artefacts gelés** : checkpoints, configs, normalizers et contrats M0–M5 identiques à la cohorte préenregistrée et à la passe locale ; mêmes cibles, unités, métriques et contrôles physiques (positivité, `HLC = HLC_mit + HLC_ext`, NaN/Inf, unicité des lignes).
6. **Journalisation et preuve Kaggle** : conserver logs Kaggle, environnement logiciel, GPU, versions, hashes, lease et journal distants ; les sorties sont archivées séparément dans `reports/kaggle/final_test_campaign_kaggle_h6/` après téléchargement.
7. **Comparaison local/Kaggle** : comparer MAE, RMSE, R² par modèle/cible/batch, positivité, identité HLC, NaN/Inf et cohérence des prédictions ; toute différence est expliquée sans modifier artificiellement les résultats.
8. **Confidentialité** : aucune publication de données brutes de test ni de prédictions sensibles ; dépôt et datasets privés uniquement ; aucun commit/push GitHub automatique.
9. **Absence de sélection** : aucun gagnant officiel n'est proclamé après observation du test.

## Portée de l'addendum

Cet addendum ne modifie ni le verrou P13, ni le split interne, ni les manifestes historiques, ni les résultats locaux. Il autorise uniquement l'exécution distante unique décrite ci-dessus sous l'autorisation `coenergy_final_test_m0_m5_kaggle_v001`.
