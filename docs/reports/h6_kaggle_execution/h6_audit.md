# H6 — Audit préalable et verdict

- **Date UTC** : 2026-12-20T14:27:46+00:00
- **Verdict** : **`WAITING_AUTHORIZATION`**
- **Exécution distante Kaggle** : **non effectuée — aucune lecture des batches 35–40 pendant cet audit.**

## 1. Constat P14 / G07, journal et lease

- Mécanisme P14/G07 implémenté, refus par défaut, lease à passage unique.
- Autorisation locale existante : `coenergy_final_test_m0_m5_v001` (SHA-256 `3dd05c45ee0eb68f9d4bf06e1cb2027eac53b47172c6f32c9500ba9dd4dd9fce`), `scope.single_pass=true`, opération autorisée `load_batches_35_40_once`.
- Lease local : **`CONSUMED_SINGLE_PASS`**, consommé le `2026-12-20T14:18:50+00:00`.
- Journal local : `reports/kaggle/final_test_campaign/access_journal.jsonl` (SHA-256 `3dd05c45ee0eb68f9d4bf06e1cb2027eac53b47172c6f32c9500ba9dd4dd9fce`) : 6 batches 35–40 ouverts une fois, session fermée.
- L’exécution locale déjà réalisée ne satisfait pas H6 et ne peut pas être présentée comme une exécution Kaggle.

## 2. Réplication distante prévue par le protocole

Aucune clause du protocole `coenergy_final_v001` n’autorise une seconde passe distante après consommation du lease local. Le protocole exige **un seul passage** et une sortie unique. Une exécution Kaggle des batches 35–40 serait donc une **nouvelle passe** et nécessite :

1. une **nouvelle autorisation humaine explicite distincte** (identifiant dédié `coenergy_final_test_m0_m5_kaggle_v001`, approbateur, date UTC, portée, engagement) ;
2. un **addendum documenté** au protocole autorisant une réplication distante unique séparée, avec **nouveau lease** et **nouveau journal** distincts, sans réinitialiser ni modifier le lease local ;
3. l’enregistrement de l’autorisation dans le bundle Kaggle avant toute exécution.

## 3. Préparation Kaggle effectuée sans accès test

- Dataset test privé : `boulbebabouchelliga/coenergy-final-test`, statut Kaggle `ready` ; **aucun accès** depuis cet audit.
- Bundle code privé préparé localement : `reports/kaggle/h6_kaggle_preparation/code_bundle/` (code package, configs verrouillés, cohorte, checkpoints M0–M5, normalizers vérifiés, référence métriques locale ; **aucune donnée brute de test**).
- Manifeste bundle : SHA-256 `102971977c33e12947b6936cd0f371e21f1f2eadc49800e421dd0cbc49946e11` ; dataset code cible `boulbebabouchelliga/coenergy-h6-code-m0-m5-v1` (**non uploadé**).
- Notebook Kaggle privé préparé : `notebooks/release/coenergy_h6_kaggle_final_campaign_m0_m5.ipynb` (SHA-256 `3dd05c45ee0eb68f9d4bf06e1cb2027eac53b47172c6f32c9500ba9dd4dd9fce`), bloqué par défaut sans autorisation H6, avec lease/sortie dédiés `/kaggle/working/coenergy_final_test_campaign_kaggle_h6/`.
- Autorisation H6 enregistrée ; contrôles pré-exécution PASS ; aucun upload Kaggle ni exécution distante encore effectués.

## 4. Décision requise

Voir la demande formelle : `docs/reports/h6_kaggle_execution/h6_kaggle_authorization_request.md` / `.json`.

**Autorisation enregistrée et contrôles PASS ; prochaine étape : upload privé du bundle code puis exécution unique du notebook Kaggle. Aucune nouvelle lecture locale des batches 35–40.**
