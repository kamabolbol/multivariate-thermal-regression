# Rapport de reproductibilité — campagne indépendante M0–M5

- **Campagne** : `coenergy_final_test_m0_m5_campaign_v001`
- **Date UTC** : 2026-12-20T14:20:59+00:00
- **Protocole** : `coenergy_final_v001`
- **Autorisation** : `coenergy_final_test_m0_m5_v001` (SHA-256 enregistrement `fac99b424956831dccc04ed4e72667b8c2e9ac83838fd02d19f3bd9270c875c6`)
- **Verrou P13** : `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`
- **Cohorte** : `e3994a31f4f1cee6a1f4d2bf94ac9b4858d3e0aeefdf73086f240a815c362f7d`

## Environnement et matériel

- Python `3.12.15`, plateforme `Linux-7.2.15+kali-amd64-x86_64-with-glibc2.43`
- Device `cuda` — GPU : `NVIDIA GeForce RTX 3050 6GB Laptop GPU` — VRAM 6.219 Go
- CPU : 13th Gen Intel(R) Core(TM) i7-13620H (16 threads) — RAM 7.466 GiB
- Versions : `{"torch": "2.6.0+cu124", "numpy": "1.26.4", "pandas": "3.0.6", "pyarrow": "18.1.0", "scikit-learn": "1.9.1", "scipy": "1.17.1", "matplotlib": "3.11.2", "seaborn": "0.13.2"}`
- Git : branche `experiment/m2-cnn1d-kaggle`, commit `bf6c7639e2a21b76572eb3235427cfd37c4d5c24`, arbre modifié `True` (52 entrées)

## Données

- Dataset : `boulbebabouchelliga/coenergy-final-test` (6 fichiers, 597617772 octets)
- Manifestes : `{"manifests/SHA256SUMS": "96e360acd3433f1688ce0cc7bdd60902fa769a07ed1ac221691ab3af9f1a2262", "manifests/dataset-metadata.json": "80e36feb594eade14bdf350d1a26bdefbeb06d0ebf1149962c0a3384d9cb62a0", "manifests/split.json": "031af325db5082100f663b2e6f4da3dc995a839dd3abce60374c1e07b82ab576"}`
- Ouverture unique journalisée : `access_lease.json` + `access_journal.jsonl`
- Aucune mutation, aucun filtrage, aucun remplacement des batches.

## Modèles

- M0 : run `5e5bfd62a8b4432eaba8b047656ee783`, config `8f7a519ba2dc27300d09aa6086dc503544250c27d97b08f0729724164c3bd3d5`, checkpoint `n/a`, normalizer `cddb4fe291578a14617bd6740141f542638b4a235fa4c4f23a2c22008be300a5`
- M1 : run `39d01d12caed4b8f98d56cd0841e1875`, config `2ba465bcad5954d14556561ebdc0c8ec27ed91cfef85ce9c560f3220d0d76ee1`, checkpoint `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c`, normalizer `76d01fc0fced977edf379773a8f802ccdc834f1e21152d2c7d89c6202b5ef00d`
- M2 : run `229e22fcdfa246c2b6e0b52cab2a1cca`, config `829fcbd0adc31b8a75952d25cbe23340f79a9a8a2dfac3f7d502060acbf5962f`, checkpoint `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549`, normalizer `f53bd8ccb0403f61257b0cdbd4e6cc64b900181127a249de35aec9365355ece5`
- M3 : run `6a1a98273fd647479506680ffdc408e9`, config `070e683e59846bbcb6dbbabee6b201ee42b186f860aced214f9f87a4fe9c0b89`, checkpoint `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8`, normalizer `81d0030b50a04fb491014349f78111ea5358855b59100269932fe5120f37883c`
- M4 : run `381c3194a2ab4888a0fabe1de1938e45`, config `ba9a52e1df211d4fd077b1d0fe6c754fd0cfddbf0a5a07819c2e1a31dc2e33e6`, checkpoint `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72`, normalizer `729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029`
- M5 : run `d3cb2752452940199829214975909c57`, config `2b00fb2b239f338fa4ae1ffc16b7f644274439692bddd32c33b645e57d4fcaf6`, checkpoint `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370`, normalizer `729465ef750f90573a5350fdc155c6a73f816b9b64441aac7c62144868d2e029`

## Protocole d'exécution

- Un seul passage sur les batches 35–40 ; inférence `eval()` sous `torch.no_grad()` ; aucun entraînement, fine-tuning, recalibrage, réglage ou sélection.
- Mêmes observations et même ordre `(batch_id, row)` pour les six modèles.
- Métriques calculées en unités physiques, NaN conservés ; vérification indépendante depuis les fichiers sauvegardés : `PASS`.
- Seed figures : 42. Notebook exécuté par `nbclient` + `ipykernel` (kernel `python3`).
- Sorties complètes et hashes : `artifact_manifest.json`.

## Limites

- Exécution locale sur le dataset final préparé pour Kaggle ; aucune exécution distante Kaggle n'est revendiquée.
- Les sorties Kaggle `/kaggle/working` sont éphémères ; les preuves canoniques restent dans `reports/kaggle/final_test_campaign/`.


## Exécution du notebook et incident documenté

- Exécution réelle avec véritable kernel Jupyter : `COMPLETED`, 18/18 cellules code OK, 0 erreur, `8.052 s`, `2026-12-20T14:21:29+00:00`.
- SHA-256 notebook : `ceadb2d452d6a1817d7ea4605a63d216728d3d29bc87c44ad4e763f7db5007a3` ; SHA-256 rapport d'exécution : `147bc1f9baa213e2c52749d824b4483fcd44c1083316eff2726121949c652214`.
- Incident de sérialisation booléenne au premier passage après inférence complète : corrigé sans nouvel accès aux batches ni modification des métriques/prédictions ; détails dans `incident_report.md`.
- Aucun upload ou exécution distante Kaggle effectué ; métadonnées privées préparées dans `kaggle_private_notebook_metadata.json`.
