# Demande formelle d'autorisation H6 — exécution distante Kaggle

- **Identifiant de demande** : `coenergy_final_test_m0_m5_kaggle_h6_v001_request`
- **Date UTC** : `2026-12-20T14:27:46+00:00`
- **Statut** : **`SUBMITTED_WAITING_HUMAN_AUTHORIZATION`**
- **Autorisation demandée** : `coenergy_final_test_m0_m5_kaggle_v001` (distincte de l’autorisation locale déjà consommée)
- **Verdict actuel H6** : **`WAITING_AUTHORIZATION`** — aucune exécution distante ni lecture de batches 35–40.

## 1. Motif

L’exécution locale a déjà consommé le lease unique de l’autorisation `coenergy_final_test_m0_m5_v001` (`CONSUMED_SINGLE_PASS`, `2026-12-20T14:18:50+00:00`). H6 exige une exécution **réellement Kaggle**. Le protocole P14 v001 ne prévoit aucune réplication distante post-consommation ; une nouvelle autorisation humaine explicite et un addendum protocole pour une **seconde passe unique distante séparée** sont nécessaires.

## 2. Autorisation demandée (champs à approuver par le responsable humain)

- **Approbateur** (rôle, identité) : `À COMPLÉTER`
- **Date UTC d’approbation** : `À COMPLÉTER`
- **Déclaration explicite** : `À COMPLÉTER`
- **Canal / signature** : `À COMPLÉTER` — aucune signature n’est inventée ni revendiquée par la présente demande.

## 3. Périmètre exact demandé

- **Batches** : 35, 36, 37, 38, 39, 40 (exactement 6 batches, une seule passe distante).
- **Modèles** : M0–M5 gelés (run IDs, checkpoints, configs, normalizers ci-dessous).
- **Environnement** : notebook/kernel Kaggle privé avec GPU, dataset privé `boulbebabouchelliga/coenergy-final-test` attaché.
- **Bundle code privé** : `boulbebabouchelliga/coenergy-h6-code-m0-m5-v1` (code/configs/checkpoints/normalizers uniquement ; **aucune donnée brute de test**), manifeste SHA-256 `102971977c33e12947b6936cd0f371e21f1f2eadc49800e421dd0cbc49946e11`.
- **Nouveau lease/sortie** : `/kaggle/working/coenergy_final_test_campaign_kaggle_h6/` — le lease local reste consommé et inchangé.
- **Autorisé après approbation** : upload du bundle code privé, création/exécution du notebook Kaggle privé préparé, inférence unique M0–M5, métriques/contrôles/figures/manifestes/comparaison local-Kaggle, conservation des logs Kaggle et infos GPU.
- **Interdits** : entraînement, fine-tuning, tuning, recalibrage, sélection post-test, publication de données brutes de test, réutilisation/réinitialisation du lease local, modification des résultats historiques, fabrication de logs Kaggle.

## 4. Références gelées

- Verrou P13 : `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`
- Cohorte préenregistrée : `e3994a31f4f1cee6a1f4d2bf94ac9b4858d3e0aeefdf73086f240a815c362f7d`
- Dataset final : `boulbebabouchelliga/coenergy-final-test` (privé), 6 fichiers, `597617772` octets, bundle manifestes `c822947d6ab6d70e3f9ae5d6421157fccdd4d45e29a83087cdf6e9552985f384`
- Rapport local de référence : `reports/kaggle/final_test_campaign/report.json` (SHA-256 `3dd05c45ee0eb68f9d4bf06e1cb2027eac53b47172c6f32c9500ba9dd4dd9fce`)
- Notebook H6 préparé (bloqué par défaut) : `notebooks/release/coenergy_h6_kaggle_final_campaign_m0_m5.ipynb` (SHA-256 `3dd05c45ee0eb68f9d4bf06e1cb2027eac53b47172c6f32c9500ba9dd4dd9fce`)

### Modèles gelés M0–M5

| Modèle | Nom | Run ID | Config SHA-256 | Normalizer SHA-256 | Checkpoint SHA-256 |
|---|---|---|---|---|---|
| M0 | M0_MeanBaseline | `5e5bfd62a8b4432eaba8b047656ee783` | `8f7a519ba2dc27300d09aa6086dc503544250c27d97b08f0729724164c3bd3d5` | `cddb4fe291578a14617bd6740141f542638b4a235fa4c4f23a2c22008be300a5` | `n/a` |
| M1 | M1_MLP | `39d01d12caed4b8f98d56cd0841e1875` | `2ba465bcad5954d14556561ebdc0c8ec27ed91cfef85ce9c560f3220d0d76ee1` | `76d01fc0fced977edf379773a8f802ccdc834f1e21152d2c7d89c6202b5ef00d` | `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` |
| M2 | M2_CNN1D | `229e22fcdfa246c2b6e0b52cab2a1cca` | `829fcbd0adc31b8a75952d25cbe23340f79a9a8a2dfac3f7d502060acbf5962f` | `f53bd8ccb0403f61257b0cdbd4e6cc64b900181127a249de35aec9365355ece5` | `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` |
| M3 | M3_GRU | `6a1a98273fd647479506680ffdc408e9` | `070e683e59846bbcb6dbbabee6b201ee42b186f860aced214f9f87a4fe9c0b89` | `81d0030b50a04fb491014349f78111ea5358855b59100269932fe5120f37883c` | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` |
| M4 | M4_CNNGru | `381c3194a2ab4888a0fabe1de1938e45` | `ba9a52e1df211d4fd077b1d0fe6c754fd0cfddbf0a5a07819c2e1a31dc2e33e6` | `729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029` | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` |
| M5 | M5_LSTM | `d3cb2752452940199829214975909c57` | `2b00fb2b239f338fa4ae1ffc16b7f644274439692bddd32c33b645e57d4fcaf6` | `729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029` | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` |
## 5. Conditions avant tout accès distant au test

1. Compléter et approuver les champs de l’approbateur ci-dessus.
2. Créer l’enregistrement hashé `configs/authorizations/final_test_campaign_m0_m5_kaggle_v001.json` avec état actif et périmètre exact.
3. Ajouter cet enregistrement au bundle code privé et régénérer son manifeste (nouvelle version).
4. Vérifier que le lease local historique est inchangé et que le lease distant est absent.
5. Uploader le bundle code privé et exécuter le notebook privé Kaggle.

**Tant que ces conditions ne sont pas satisfaites : arrêt strict, aucune lecture des batches 35–40, aucun déclenchement distant.**


---

## Décision enregistrée le 2026-12-20T14:30:31+00:00

- **Décision** : `APPROVED`
- **Canal** : conversation ChatGPT
- **Message** : « oui autoriseeeerrrr »
- **Identité légale** : non fournie / non inventée
- **Signature cryptographique** : aucune
- **Addendum** : `docs/protocols/h6_kaggle_protocol_addendum.md` (SHA-256 `3dd05c45ee0eb68f9d4bf06e1cb2027eac53b47172c6f32c9500ba9dd4dd9fce`)
- **Autorisation active** : `configs/authorizations/final_test_campaign_m0_m5_kaggle_v001.json` (incluse dans le bundle code H6 mis à jour).
