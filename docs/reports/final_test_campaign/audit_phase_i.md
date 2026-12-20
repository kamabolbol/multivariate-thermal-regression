# Audit préalable Phase I — campagne indépendante M0–M5

- **Date UTC** : 2026-12-20T14:16:15+00:00
- **Verdict** : `AUDIT_COMPLETE`
- **Portée** : audit sans ouverture, listage, lecture ni hash des fichiers `.pt` 35–40.
- **Dataset final** : `boulbebabouchelliga/coenergy-final-test` (6 fichiers, 597617772 octets déclarés)
- **Verrou P13** : `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`, `test_access_authorized=false`, `selected_candidate=null`
- **Cohorte** : `coenergy_internal_m0_m5_benchmark_v1` (`e3994a31f4f1cee6a1f4d2bf94ac9b4858d3e0aeefdf73086f240a815c362f7d`)

## Autorisation humaine

- Enregistrement : `configs/authorizations/final_test_campaign_m0_m5_v001.json` (SHA-256 `fac99b424956831dccc04ed4e72667b8c2e9ac83838fd02d19f3bd9270c875c6`)
- Identifiant : `coenergy_final_test_m0_m5_v001`
- Date UTC : `2026-12-20T14:11:43+00:00`
- Approbateur : `project_owner` — instruction utilisateur explicite dans la session OpenCode
- Signature cryptographique : aucune inventée ni revendiquée.
- Manifeste test (bundle canonique) : `c822947d6ab6d70e3f9ae5d6421157fccdd4d45e29a83087cdf6e9552985f384`

## Mécanisme P14 / G07

- `P14_ACCESS_IMPLEMENTED = True`
- `P14_STATUS = authorized_access_available_single_pass_locked_by_default`
- Refus par défaut sans enregistrement : `True`
- Accès réel : `authorized_final_test_session` avec validation des hashes, journalisation horodatée et lease à passage unique.

## Modèles M0–M5

| Modèle | Run ID | Config SHA-256 | Normalizer SHA-256 | Checkpoint SHA-256 | Statut |
|---|---|---|---|---|---|
| M0 M0_MeanBaseline | `5e5bfd62a8b4432eaba8b047656ee783` | `8f7a519ba2dc27300d09aa6086dc503544250c27d97b08f0729724164c3bd3d5` | `cddb4fe291578a14617bd6740141f542638b4a235fa4c4f23a2c22008be300a5` | `n/a` | PASS |
| M1 M1_MLP | `39d01d12caed4b8f98d56cd0841e1875` | `2ba465bcad5954d14556561ebdc0c8ec27ed91cfef85ce9c560f3220d0d76ee1` | `76d01fc0fced977edf379773a8f802ccdc834f1e21152d2c7d89c6202b5ef00d` | `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` | PASS |
| M2 M2_CNN1D | `229e22fcdfa246c2b6e0b52cab2a1cca` | `829fcbd0adc31b8a75952d25cbe23340f79a9a8a2dfac3f7d502060acbf5962f` | `f53bd8ccb0403f61257b0cdbd4e6cc64b900181127a249de35aec9365355ece5` | `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` | PASS |
| M3 M3_GRU | `6a1a98273fd647479506680ffdc408e9` | `070e683e59846bbcb6dbbabee6b201ee42b186f860aced214f9f87a4fe9c0b89` | `81d0030b50a04fb491014349f78111ea5358855b59100269932fe5120f37883c` | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` | PASS |
| M4 M4_CNNGru | `381c3194a2ab4888a0fabe1de1938e45` | `ba9a52e1df211d4fd077b1d0fe6c754fd0cfddbf0a5a07819c2e1a31dc2e33e6` | `729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029` | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` | PASS |
| M5 M5_LSTM | `d3cb2752452940199829214975909c57` | `2b00fb2b239f338fa4ae1ffc16b7f644274439692bddd32c33b645e57d4fcaf6` | `729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029` | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` | PASS |

## Dataset final et manifestes

| Fichier manifeste | SHA-256 |
|---|---|
| `manifests/SHA256SUMS` | `96e360acd3433f1688ce0cc7bdd60902fa769a07ed1ac221691ab3af9f1a2262` |
| `manifests/dataset-metadata.json` | `80e36feb594eade14bdf350d1a26bdefbeb06d0ebf1149962c0a3384d9cb62a0` |
| `manifests/split.json` | `031af325db5082100f663b2e6f4da3dc995a839dd3abce60374c1e07b82ab576` |

- Volume déclaré : `597617772` octets ; fichiers : `6`.
- Identité privée du dataset : `isPrivate=True`.

## Gates historiques et évaluation campagne

- Le rapport G01–G15 de la release M4 reste inchangé : `{"PASS": 11, "PASS_WITH_WARNINGS": 1, "FAIL": 1, "BLOCKED": 1, "NOT_EXECUTED": 1}`.
- G05 historique reste `PASS_WITH_WARNINGS` (release M4 v001), non converti en PASS ; il ne bloque pas le benchmark M0–M5 préenregistré qui utilise le contrat vérifié de cohorte.
- G07 : `PASS` après implémentation et tests du mécanisme officiel P14.
- G10 : `AUTHORIZATION_RECORDED` pour le benchmark M0–M5 (l'ancienne autorisation conditionnelle de release M4 reste `NOT_GRANTED`).
- G15 : en attente d'exécution réelle puis vérification indépendante.

## Environnement

- Python `3.12.15`, PyTorch `2.6.0+cu124`, device `cuda`, GPU `NVIDIA GeForce RTX 3050 6GB Laptop GPU`.
- CPU : 13th Gen Intel(R) Core(TM) i7-13620H (16 threads), RAM 7.466 GiB.
- Git : branche `experiment/m2-cnn1d-kaggle`, commit `bf6c7639e2a21b76572eb3235427cfd37c4d5c24`, arbre modifié `True`.

JSON structuré : `docs/reports/final_test_campaign/audit_phase_i.json`.
