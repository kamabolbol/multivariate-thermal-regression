# Inventaire des nouveaux runs et tentatives — CoEnergy

- Généré le : `2026-12-19T08:42:56+00:00`
- Verrou : sha256 `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` — `selected_candidate=null`.
- Batches 1–28 uniquement ; `historical_29_34_used_for_selection=false` ; batches 35–40 jamais accédés.
- **M0 et M1 : entraînement local CPU (sans GPU)** conformément à la consigne ; **M2–M5 : exécutions Kaggle GPU (Tesla T4)**.

## 1. Runs internes réels vérifiés (seed 42, split internal_v001)

| Modèle | Run ID | Contexte / Device | Preuves | Kernel (version) | Statut | Durée entraînement (s) | Best epoch | Best val loss | Checkpoint sha256 |
|---|---|---|---|---|---|---:|---:|---:|---|
| M0 (M0_MeanBaseline) | `5e5bfd62a8b4432eaba8b047656ee783` | local_cpu / cpu | `reports/kaggle/raw/p25_m0_v2` | `boulbebabouchelliga/coenergy-m0-mean-baseline-kaggle-v1` (v2) | VERIFIED | 73.497765329 | None | None | `None` |
| M1 (M1_MLP) | `39d01d12caed4b8f98d56cd0841e1875` | local_cpu / cpu | `reports/kaggle/raw/p28_m1_v2` | `boulbebabouchelliga/coenergy-m1-mlp-kaggle-v1` (v2) | VERIFIED | 883.4097174110001 | 100 | 1.2288085520608085 | `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` |
| M2 (M2_CNN1D) | `229e22fcdfa246c2b6e0b52cab2a1cca` | kaggle_gpu / cuda | `reports/kaggle/raw/p27_m2_cnn1d_v1` | `boulbebabouchelliga/coenergy-m2-cnn1d-kaggle-v1` (v1) | VERIFIED | 7604.019563117 | 83 | 1.00758843194076 | `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` |
| M3 (M3_GRU) | `6a1a98273fd647479506680ffdc408e9` | kaggle_gpu / cuda | `reports/kaggle/raw/p15_m3_v4_complete` | `boulbebabouchelliga/coenergy-m3-gru-kaggle-v2` (v4) | VERIFIED | 9395.935619740001 | 98 | 0.8031288111652647 | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` |
| M4 (M4_CNNGru) | `381c3194a2ab4888a0fabe1de1938e45` | kaggle_gpu / cuda | `reports/kaggle/raw/p16_m4_cnngru_v1` | `boulbebabouchelliga/coenergy-m4-cnngru-kaggle-v1` (v1) | VERIFIED | 10665.230401728 | 95 | 0.7505161259446825 | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` |
| M5 (M5_LSTM) | `d3cb2752452940199829214975909c57` | kaggle_gpu / cuda | `reports/kaggle/raw/p17_m5_lstm_v1` | `boulbebabouchelliga/coenergy-m5-lstm-kaggle-v1` (v1) | VERIFIED | 9544.107049101001 | 98 | 0.7841099004438945 | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` |

## 2. Autres exécutions réelles Kaggle

| Type | Preuve | Kernel | Version | Statut |
|---|---|---|---:|---|
| preflight | `reports/kaggle/raw/p00_coenergy-p00-kaggle-preflight_final` | `boulbebabouchelliga/coenergy-p00-kaggle-preflight` | 2 | EXECUTED_AND_VERIFIED |
| pipeline | `reports/kaggle/raw/p02_coenergy-p02-kaggle-pipeline_final` | `boulbebabouchelliga/coenergy-p02-kaggle-pipeline` | 4 | EXECUTED_AND_VERIFIED |
| mission2 | `reports/kaggle/raw/p23_mission2_v6` | `boulbebabouchelliga/coenergy-mission2-error-analysis-v1` | 6 | EXECUTED_AND_VERIFIED |
| explainability | `reports/kaggle/raw/p29_explainability_v1` | `boulbebabouchelliga/coenergy-explainability-kaggle-v1` | 1 | EXECUTED_WITH_PARTIAL_FAILURES |
| explainability | `reports/kaggle/raw/p29_explainability_v2` | `boulbebabouchelliga/coenergy-explainability-kaggle-v1` | 2 | EXECUTED_WITH_PARTIAL_FAILURES |

## 3. Tentatives échouées / remplacées (aucun résultat scientifique retenu)

| Preuve | Kernel | Version | Type | Raison |
|---|---|---:|---|---|
| `reports/kaggle/raw/p02_coenergy-p02-kaggle-pipeline_v3` | `boulbebabouchelliga/coenergy-p02-kaggle-pipeline` | 3 | pipeline | bundle code incomplet sans configs/data.yaml ; corrigé en v4 |
| `reports/kaggle/raw/p15_m3_v3_missing_mlflow_config_running.log` | `boulbebabouchelliga/coenergy-m3-gru-kaggle-v2` | 3 | M3 | configuration MLflow introuvable ; corrigé en v4 |
| `reports/kaggle/raw/p15_m3_v4_complete/../p15_m3_superseded_missing_mlflow_config_v3.log` | `boulbebabouchelliga/coenergy-m3-gru-kaggle-v2` | 3 | M3 | log historique conservé |
| `reports/kaggle/raw/p18_mission2_v1` | `boulbebabouchelliga/coenergy-mission2-error-analysis-v1` | 1 | mission2 | SyntaxError dans le notebook ; corrigé v2 |
| `reports/kaggle/raw/p19_mission2_v2` | `boulbebabouchelliga/coenergy-mission2-error-analysis-v1` | 2 | mission2 | TypeError JSON CompletedProcess ; corrigé v3 |
| `reports/kaggle/raw/p20_mission2_v3` | `boulbebabouchelliga/coenergy-mission2-error-analysis-v1` | 3 | mission2 | RuntimeError analyse Mission 2 ; corrigé v4 |
| `reports/kaggle/raw/p21_mission2_v4` | `boulbebabouchelliga/coenergy-mission2-error-analysis-v1` | 4 | mission2 | RuntimeError analyse Mission 2 ; corrigé v5 |
| `reports/kaggle/raw/p22_mission2_v5` | `boulbebabouchelliga/coenergy-mission2-error-analysis-v1` | 5 | mission2 | RuntimeError analyse Mission 2 ; corrigé v6 |
| `reports/kaggle/raw/p24_m0_v1` | `boulbebabouchelliga/coenergy-m0-mean-baseline-kaggle-v1` | 1 | M0 | MLflow LOGGED FAILED (publication PARTIALLY_VERIFIED) ; corrigé v2 |
| `reports/kaggle/raw/p26_m1_v1` | `boulbebabouchelliga/coenergy-m1-mlp-kaggle-v1` | 1 | M1 | Artefact obligatoire absent data_manifest.json/feature_schema.json ; corrigé v2 |

## 4. Phases non exécutées / bloquées (état au moment de ce rapport)

- Optuna réel (BLOCKED quota GPU)
- Multi-seeds seeds 43/44 (BLOCKED quota GPU)
- Deep Ensemble (dépend multi-seeds)
- Réentraînement final / validation indépendante test (BLOCKED verrou protocole + quota)

## 5. Hashes clés des runs vérifiés

### M0 — `5e5bfd62a8b4432eaba8b047656ee783`

- Preuves : `reports/kaggle/raw/p25_m0_v2` ; contexte `local_cpu` (cpu).
- summary `054780c3ddbc94ff2ffa5e23eeebf61183f4b7121792172ffdc0b912e56d611b` ; evaluation_summary `1a94b102124a86f0565495b7004506dc3e6c0ef2adce6ea7f2d18761f5c3f203` ; publication_report `bd80e9effff9b40586479e755973d516efc3d49f37daa928c613695f3131147e` ; metrics `ba7fb90289a2f0264457b44c65567d0e3d8cbd7259c02ad43aee93cc68646c54` ; manifest `cb47ff2fb94346a8aac7d5934d8f421b4502c069368cfc993e5e45b525e1b0a6`.
- validation_predictions `15a8b6adc8b7da6bf7e5ce4f7c50ccf26d3270ae883b8bb5460db7ceba6922fb` ; validation_residuals `56ad69d7ccb4d7acfd2ada2153fac08d54a923efb5c3b352e863f84cb2b05cdc` ; mlflow.db `46fea509f5ed73261334a5852ba44b56c0e78a87f3b1025096c0ef6030590cd7`.

### M1 — `39d01d12caed4b8f98d56cd0841e1875`

- Preuves : `reports/kaggle/raw/p28_m1_v2` ; contexte `local_cpu` (cpu).
- summary `85af99c6466039042047957c941012e1190a5451da30523a608a63a1a29c95e9` ; evaluation_summary `6339e2a9167316b4898c9239f5b723ee9c5fd0d12089296a6653adfaae1e7e7b` ; publication_report `676dba6470ff5475db60a894341b00e0cccb486e658d31240ca0cb7e39ccf6b7` ; metrics `51bbd0f33f6e2281bb5e4f330a72a47554e24a2c4db9510ca4e16dce637d0497` ; manifest `89eb58b0d3df046e9bb4f722ac8e068138742b9ee5f1b392dd0ab83970448a4a`.
- validation_predictions `3fa3592504520beba0d08d58d671844abea6b2aa9b44b42f414242e8ac212112` ; validation_residuals `c3321ccd43fe3c92ac1f73b0f3345032c86dd0088cc5af477cb413bfda3608c5` ; mlflow.db `4ed6043d37f281a92c4a90e77dbf9c36e077b4375e3641a0120b2a496efe0243`.

### M2 — `229e22fcdfa246c2b6e0b52cab2a1cca`

- Preuves : `reports/kaggle/raw/p27_m2_cnn1d_v1` ; contexte `kaggle_gpu` (cuda).
- summary `908866f9776ad07314b567e27499338acae38a65758f74418be2ad4a05af2fb5` ; evaluation_summary `5c4181869c8562af2842f17321e154e4858514838c99bcf0d5b46abd3f4e268f` ; publication_report `a0c83be7de886925dfcc3d9bbe6db1a735cfb34a1947c959bad0e87ea9bc67f9` ; metrics `3ef6d793656651b565e4a6f114aa4b79b3bbbd124bee772ebe59525ae72596b3` ; manifest `42b8f728229a46bbd5d9c7be2ae6841c61c43228a3665a61e5de54f72d19177d`.
- validation_predictions `4e7cdbc8cf090e1e1f46b2028f01b8998b4336d53a4b1fae1bd08bc71e53284f` ; validation_residuals `a1a7f1857dc88c5fc468ba0d54ca0c8b467f5e1f2c08a3e5b1cea96d71e05fa7` ; mlflow.db `a614a9cef18d01194de560a9a8aefb91177c1c89d8ef5d7bd681faf315a6060c`.

### M3 — `6a1a98273fd647479506680ffdc408e9`

- Preuves : `reports/kaggle/raw/p15_m3_v4_complete` ; contexte `kaggle_gpu` (cuda).
- summary `92ddf072cdca108fedd89034abd43f7fceaa08a6fd7b53aec79db17c9a9e50d8` ; evaluation_summary `1deac293db6998dceddf82e3a3d942a760e11e01e6bb615b9efb515f52521f90` ; publication_report `9fc03b0d36f9eca9f601f35e8590046df22b45718b4bf98ec0824af02f597c4e` ; metrics `adbf3b9baf7cb4c6362a042a188d00eb64518526a9bf554fd8dedd6b29f75b58` ; manifest `d334377d837465866edd9510c03ac1e493f31b01a21d1b12272d987f661b66a1`.
- validation_predictions `276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564` ; validation_residuals `7bcb750c1b970f2efce64553d79da5d87d1fde90a51c6fd0e108dc11e3ced8e0` ; mlflow.db `629246b25212a6c239c17f229b3556b9e9a18a397b8eba918cb1c41b2cbd2b0d`.

### M4 — `381c3194a2ab4888a0fabe1de1938e45`

- Preuves : `reports/kaggle/raw/p16_m4_cnngru_v1` ; contexte `kaggle_gpu` (cuda).
- summary `361aae6cf9e66b47b3b0ba4e8a257c574b76428939e0c42eff12544a4d0f766e` ; evaluation_summary `4b15a30a40e5fff66fc35eb94875f5da12c363b10a706c8c3f5f31e2998258b0` ; publication_report `812dbc868dbdd521a83f2fefce6ff27b45773f8a0fbf073d4a31a9f699b2a9b0` ; metrics `276b354d334e913280808988f6439330c08ecc4b83e006bc659944d29c6ebb54` ; manifest `da823766a63cf568f18b84fc8f1762248423bf90617b52c783ea628b05ea38b9`.
- validation_predictions `72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b` ; validation_residuals `b206fdef9e61678532db13b50f26701a0304b251daf65c183680c6bfaf2ff13b` ; mlflow.db `abd3532b7b73e6051c8233a11fe9005e4613e82c6be45dfddfbcc9446cf04995`.

### M5 — `d3cb2752452940199829214975909c57`

- Preuves : `reports/kaggle/raw/p17_m5_lstm_v1` ; contexte `kaggle_gpu` (cuda).
- summary `40172f9aa92ad0f1854873e803b1f240b767677bf98f6a7f6931e752dd40062a` ; evaluation_summary `ed4c045c447a053f5ac299d1ca900406cf8e3aa09a5702dfc2b23dbd93029f1e` ; publication_report `1c7ba71fb9cf76697d8855158528668af997d03b2727b19f94053612c468726c` ; metrics `4f7f38b9cb10f21294bac13f46e723e22e28ebd08b9ab5927a4946da9b02f08c` ; manifest `fdd9238846d8fb915e23271766857fa86253a46d8f06ecde0c249b6d88ffc3e2`.
- validation_predictions `96ab0f2ed2fb95eafab7135ceb550d87548dd8df3a471c0989fe6499d01362e7` ; validation_residuals `c14ac4e29759b5adc772922be6addd89264b67ab29e77cda93f1a3a92837fbf1` ; mlflow.db `a5e5a8ae8c22cb36269d54cc4f8efb537e7c3068ea26ecbac7c81e638cd942b8`.

## 6. Limites

- Les runs historiques 29–34 et les checkpoints locaux préexistants ne sont ni modifiés ni utilisés pour la sélection.
- Les batches 35–40 (final-test) ne sont jamais attachés ni accédés.
- execution_count du notebook exécuté n’est pas récupérable par l’API CLI Kaggle ; preuves compensatoires : logs, sorties, bases SQLite et hashes.
- M0/M1 : aucun GPU consommé ; M2 conserve la coquille de boîtier `notebook=coenergy_m4_cnn1d_gru_kaggle` sans réécriture rétroactive.
- Les campagnes Optuna réelles et le réentraînement final restent bloqués par le budget/quota et le verrou de protocole.
