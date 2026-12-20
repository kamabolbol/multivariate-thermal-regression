# Validation finale des artefacts — runs internes M0–M5 (split internal_v001, batches 1–28)

- Généré le : `2026-12-19T08:04:42+00:00`
- Périmètre : validation interne 1–28 uniquement ; batches 35–40 jamais accédés ; `test_used=false`.
- Verrou : `configs/final_protocol.lock.json` sha256 `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` (inchangé).
- Split : sha256 fichier `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6`, hash manifeste `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`, normalisation `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28`.
- Résultat : **6/6 VERIFIED**.

| Modèle | Run ID | Statut | Prédis. recalculées (delta max) | HLC préd. cohérence max | Positivité | SQLite | Publication |
|---|---|---|---:|---:|---|---|---|
| M0 (M0_MeanBaseline) | `5e5bfd62a8b4432eaba8b047656ee783` | **VERIFIED** | 8.23e-10 | 0 | True | ok/FINISHED | VERIFIED/COMPLETED |
| M1 (M1_MLP) | `39d01d12caed4b8f98d56cd0841e1875` | **VERIFIED** | 7.19e-10 | 1.53e-05 | True | ok/FINISHED | VERIFIED/COMPLETED |
| M2 (M2_CNN1D) | `229e22fcdfa246c2b6e0b52cab2a1cca` | **VERIFIED** | 6.41e-10 | 1.53e-05 | True | ok/FINISHED | VERIFIED/COMPLETED |
| M3 (M3_GRU) | `6a1a98273fd647479506680ffdc408e9` | **VERIFIED** | 7.89e-10 | 1.53e-05 | True | ok/FINISHED | VERIFIED/COMPLETED |
| M4 (M4_CNNGru) | `381c3194a2ab4888a0fabe1de1938e45` | **VERIFIED** | 7.9e-10 | 1.53e-05 | True | ok/FINISHED | VERIFIED/COMPLETED |
| M5 (M5_LSTM) | `d3cb2752452940199829214975909c57` | **VERIFIED** | 7.83e-10 | 1.53e-05 | True | ok/FINISHED | VERIFIED/COMPLETED |

## Métriques principales par cible

| Modèle | Cible | MAE | RMSE | R² | NMBE | Bias |
|---|---|---:|---:|---:|---:|---:|
| M0 | HLC | 35.1984 | 42.9827 | -1.05861e-06 | -0.0202284 | 0.0442243 |
| M0 | HLC_mit | 22.3655 | 27.2404 | -9.19866e-07 | 0.0246341 | -0.0261261 |
| M0 | HLC_ext | 28.6299 | 33.2458 | -4.47778e-06 | -0.0624959 | 0.0703504 |
| M0 | tau_b | 27.92 | 35.5379 | -2.29106e-07 | 0.0118425 | -0.0170103 |
| M0 | tau_n | 7.50484 | 9.50421 | -8.56191e-09 | -0.00207475 | 0.00087943 |
| M0 | tau_inf | 25.7581 | 32.8093 | -4.74321e-08 | 0.00549146 | -0.00714551 |
| M1 | HLC | 29.8179 | 37.0546 | 0.256815 | 0.750316 | -1.64038 |
| M1 | HLC_mit | 21.4361 | 26.3259 | 0.0660147 | 1.17807 | -1.24942 |
| M1 | HLC_ext | 19.0545 | 24.3412 | 0.46394 | 0.347304 | -0.390954 |
| M1 | tau_b | 21.8959 | 28.5509 | 0.354559 | 1.1181 | -1.606 |
| M1 | tau_n | 5.93869 | 7.76146 | 0.333108 | 0.860348 | -0.364679 |
| M1 | tau_inf | 20.1386 | 26.259 | 0.359438 | 1.10733 | -1.44086 |
| M2 | HLC | 25.8389 | 32.1518 | 0.440471 | 0.611838 | -1.33763 |
| M2 | HLC_mit | 21.2509 | 26.1178 | 0.0807191 | 1.32157 | -1.40162 |
| M2 | HLC_ext | 12.7945 | 17.0442 | 0.737165 | -0.0568417 | 0.0639857 |
| M2 | tau_b | 19.9673 | 25.9227 | 0.467922 | 0.752344 | -1.08064 |
| M2 | tau_n | 5.43748 | 7.04852 | 0.449998 | 0.499685 | -0.211803 |
| M2 | tau_inf | 18.443 | 23.9305 | 0.468001 | 0.739095 | -0.961713 |
| M3 | HLC | 21.6705 | 27.1611 | 0.600693 | 0.383859 | -0.839211 |
| M3 | HLC_mit | 19.9969 | 24.7421 | 0.175012 | 0.961686 | -1.01993 |
| M3 | HLC_ext | 8.87598 | 12.2254 | 0.864776 | -0.160545 | 0.180723 |
| M3 | tau_b | 17.4798 | 22.955 | 0.582776 | 0.501641 | -0.720542 |
| M3 | tau_n | 4.94294 | 6.42012 | 0.543696 | 0.413883 | -0.175434 |
| M3 | tau_inf | 16.2203 | 21.2891 | 0.578964 | 0.514507 | -0.669479 |
| M4 | HLC | 20.8689 | 26.0785 | 0.631889 | 0.229242 | -0.501181 |
| M4 | HLC_mit | 19.5296 | 24.2393 | 0.208203 | 0.766418 | -0.812839 |
| M4 | HLC_ext | 7.06287 | 9.80363 | 0.913043 | -0.276862 | 0.311658 |
| M4 | tau_b | 17.0009 | 22.332 | 0.605114 | 0.637293 | -0.915389 |
| M4 | tau_n | 4.76896 | 6.19542 | 0.575078 | 0.436801 | -0.185148 |
| M4 | tau_inf | 15.784 | 20.7184 | 0.601235 | 0.647644 | -0.842716 |
| M5 | HLC | 21.2937 | 26.6274 | 0.616231 | 0.466738 | -1.02041 |
| M5 | HLC_mit | 19.9457 | 24.6874 | 0.178655 | 1.04866 | -1.11218 |
| M5 | HLC_ext | 8.04799 | 10.9408 | 0.891701 | -0.0815279 | 0.0917744 |
| M5 | tau_b | 17.4135 | 22.8368 | 0.587059 | 0.378531 | -0.543711 |
| M5 | tau_n | 4.87135 | 6.32628 | 0.556938 | 0.413402 | -0.17523 |
| M5 | tau_inf | 16.1699 | 21.1923 | 0.582785 | 0.400586 | -0.521244 |

## Détail des contrôles par run

### M0 — `5e5bfd62a8b4432eaba8b047656ee783` — VERIFIED

- Contrôles réussis : 41/41 ; échecs : `[]`.
- Preuves : `reports/kaggle/raw/p25_m0_v2` ; summary sha256 `054780c3ddbc94ff2ffa5e23eeebf61183f4b7121792172ffdc0b912e56d611b`.
- `metrics.json` sha256 `ba7fb90289a2f0264457b44c65567d0e3d8cbd7259c02ad43aee93cc68646c54` ; `artifact_manifest.json` sha256 `cb47ff2fb94346a8aac7d5934d8f421b4502c069368cfc993e5e45b525e1b0a6` ; `validation_predictions.csv` sha256 `15a8b6adc8b7da6bf7e5ce4f7c50ccf26d3270ae883b8bb5460db7ceba6922fb`.
- Checkpoint `best_model.pt` sha256 `None` ; `evaluation_summary.json` sha256 `1a94b102124a86f0565495b7004506dc3e6c0ef2adce6ea7f2d18761f5c3f203`.
- SQLite `reports/kaggle/raw/p25_m0_v2/output/coenergy_runs/mlflow.db` sha256 `46fea509f5ed73261334a5852ba44b56c0e78a87f3b1025096c0ef6030590cd7` — intégrité `ok`.
- Évaluation : `best_epoch=None`, `best_val_loss=None`, `n_rows=140000`, `n_metrics=66`, `test_used=False`.
- Contexte d'entraînement : `local_cpu` (device `cpu`) — M0/M1 : entraînement CPU sans GPU, classé local conformément à la consigne ; preuves archivées sous reports/kaggle/raw.
- Checkpoint : {'kind': 'none_expected_mean_baseline'}.

### M1 — `39d01d12caed4b8f98d56cd0841e1875` — VERIFIED

- Contrôles réussis : 42/42 ; échecs : `[]`.
- Preuves : `reports/kaggle/raw/p28_m1_v2` ; summary sha256 `85af99c6466039042047957c941012e1190a5451da30523a608a63a1a29c95e9`.
- `metrics.json` sha256 `51bbd0f33f6e2281bb5e4f330a72a47554e24a2c4db9510ca4e16dce637d0497` ; `artifact_manifest.json` sha256 `89eb58b0d3df046e9bb4f722ac8e068138742b9ee5f1b392dd0ab83970448a4a` ; `validation_predictions.csv` sha256 `3fa3592504520beba0d08d58d671844abea6b2aa9b44b42f414242e8ac212112`.
- Checkpoint `best_model.pt` sha256 `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` ; `evaluation_summary.json` sha256 `6339e2a9167316b4898c9239f5b723ee9c5fd0d12089296a6653adfaae1e7e7b`.
- SQLite `reports/kaggle/raw/p28_m1_v2/output/coenergy_runs/mlflow.db` sha256 `4ed6043d37f281a92c4a90e77dbf9c36e077b4375e3641a0120b2a496efe0243` — intégrité `ok`.
- Évaluation : `best_epoch=100`, `best_val_loss=1.2288085520608085`, `n_rows=140000`, `n_metrics=66`, `test_used=False`.
- Contexte d'entraînement : `local_cpu` (device `cpu`) — M0/M1 : entraînement CPU sans GPU, classé local conformément à la consigne ; preuves archivées sous reports/kaggle/raw.
- Checkpoint : {'kind': 'neural', 'best_model_sha256': '38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c'}.

### M2 — `229e22fcdfa246c2b6e0b52cab2a1cca` — VERIFIED

- Contrôles réussis : 42/42 ; échecs : `[]`.
- Preuves : `reports/kaggle/raw/p27_m2_cnn1d_v1` ; summary sha256 `908866f9776ad07314b567e27499338acae38a65758f74418be2ad4a05af2fb5`.
- `metrics.json` sha256 `3ef6d793656651b565e4a6f114aa4b79b3bbbd124bee772ebe59525ae72596b3` ; `artifact_manifest.json` sha256 `42b8f728229a46bbd5d9c7be2ae6841c61c43228a3665a61e5de54f72d19177d` ; `validation_predictions.csv` sha256 `4e7cdbc8cf090e1e1f46b2028f01b8998b4336d53a4b1fae1bd08bc71e53284f`.
- Checkpoint `best_model.pt` sha256 `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` ; `evaluation_summary.json` sha256 `5c4181869c8562af2842f17321e154e4858514838c99bcf0d5b46abd3f4e268f`.
- SQLite `reports/kaggle/raw/p27_m2_cnn1d_v1/output/coenergy_runs/mlflow.db` sha256 `a614a9cef18d01194de560a9a8aefb91177c1c89d8ef5d7bd681faf315a6060c` — intégrité `ok`.
- Évaluation : `best_epoch=83`, `best_val_loss=1.00758843194076`, `n_rows=140000`, `n_metrics=66`, `test_used=False`.
- Contexte d'entraînement : `kaggle_gpu` (device `cuda`) — Entraînement Kaggle avec accélération GPU (Tesla T4) sur split interne 1–28.
- Checkpoint : {'kind': 'neural', 'best_model_sha256': '921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549'}.

### M3 — `6a1a98273fd647479506680ffdc408e9` — VERIFIED

- Contrôles réussis : 42/42 ; échecs : `[]`.
- Preuves : `reports/kaggle/raw/p15_m3_v4_complete` ; summary sha256 `92ddf072cdca108fedd89034abd43f7fceaa08a6fd7b53aec79db17c9a9e50d8`.
- `metrics.json` sha256 `adbf3b9baf7cb4c6362a042a188d00eb64518526a9bf554fd8dedd6b29f75b58` ; `artifact_manifest.json` sha256 `d334377d837465866edd9510c03ac1e493f31b01a21d1b12272d987f661b66a1` ; `validation_predictions.csv` sha256 `276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564`.
- Checkpoint `best_model.pt` sha256 `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` ; `evaluation_summary.json` sha256 `1deac293db6998dceddf82e3a3d942a760e11e01e6bb615b9efb515f52521f90`.
- SQLite `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/mlflow.db` sha256 `629246b25212a6c239c17f229b3556b9e9a18a397b8eba918cb1c41b2cbd2b0d` — intégrité `ok`.
- Évaluation : `best_epoch=98`, `best_val_loss=0.8031288111652647`, `n_rows=140000`, `n_metrics=66`, `test_used=False`.
- Contexte d'entraînement : `kaggle_gpu` (device `cuda`) — Entraînement Kaggle avec accélération GPU (Tesla T4) sur split interne 1–28.
- Checkpoint : {'kind': 'neural', 'best_model_sha256': 'c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8'}.

### M4 — `381c3194a2ab4888a0fabe1de1938e45` — VERIFIED

- Contrôles réussis : 42/42 ; échecs : `[]`.
- Preuves : `reports/kaggle/raw/p16_m4_cnngru_v1` ; summary sha256 `361aae6cf9e66b47b3b0ba4e8a257c574b76428939e0c42eff12544a4d0f766e`.
- `metrics.json` sha256 `276b354d334e913280808988f6439330c08ecc4b83e006bc659944d29c6ebb54` ; `artifact_manifest.json` sha256 `da823766a63cf568f18b84fc8f1762248423bf90617b52c783ea628b05ea38b9` ; `validation_predictions.csv` sha256 `72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b`.
- Checkpoint `best_model.pt` sha256 `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` ; `evaluation_summary.json` sha256 `4b15a30a40e5fff66fc35eb94875f5da12c363b10a706c8c3f5f31e2998258b0`.
- SQLite `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/mlflow.db` sha256 `abd3532b7b73e6051c8233a11fe9005e4613e82c6be45dfddfbcc9446cf04995` — intégrité `ok`.
- Évaluation : `best_epoch=95`, `best_val_loss=0.7505161259446825`, `n_rows=140000`, `n_metrics=66`, `test_used=False`.
- Contexte d'entraînement : `kaggle_gpu` (device `cuda`) — Entraînement Kaggle avec accélération GPU (Tesla T4) sur split interne 1–28.
- Checkpoint : {'kind': 'neural', 'best_model_sha256': '0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72'}.

### M5 — `d3cb2752452940199829214975909c57` — VERIFIED

- Contrôles réussis : 42/42 ; échecs : `[]`.
- Preuves : `reports/kaggle/raw/p17_m5_lstm_v1` ; summary sha256 `40172f9aa92ad0f1854873e803b1f240b767677bf98f6a7f6931e752dd40062a`.
- `metrics.json` sha256 `4f7f38b9cb10f21294bac13f46e723e22e28ebd08b9ab5927a4946da9b02f08c` ; `artifact_manifest.json` sha256 `fdd9238846d8fb915e23271766857fa86253a46d8f06ecde0c249b6d88ffc3e2` ; `validation_predictions.csv` sha256 `96ab0f2ed2fb95eafab7135ceb550d87548dd8df3a471c0989fe6499d01362e7`.
- Checkpoint `best_model.pt` sha256 `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` ; `evaluation_summary.json` sha256 `ed4c045c447a053f5ac299d1ca900406cf8e3aa09a5702dfc2b23dbd93029f1e`.
- SQLite `reports/kaggle/raw/p17_m5_lstm_v1/output/coenergy_runs/mlflow.db` sha256 `a5e5a8ae8c22cb36269d54cc4f8efb537e7c3068ea26ecbac7c81e638cd942b8` — intégrité `ok`.
- Évaluation : `best_epoch=98`, `best_val_loss=0.7841099004438945`, `n_rows=140000`, `n_metrics=66`, `test_used=False`.
- Contexte d'entraînement : `kaggle_gpu` (device `cuda`) — Entraînement Kaggle avec accélération GPU (Tesla T4) sur split interne 1–28.
- Checkpoint : {'kind': 'neural', 'best_model_sha256': '3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370'}.

## Limites

- Aucun accès aux batches 35–40 ni au test final.
- Batches 29–34 non utilisés pour ces validations.
- Les métriques sont recalculées depuis validation_predictions.csv ; le recalage post-hoc reste désactivé.
- Les seeds 43/44 multi-seeds sont suivis séparément dans les rapports multi-seeds.

## Notes de méthode

- M0 (mean baseline) n'a ni checkpoint neuronal ni champ `evaluation_ok`/`test_used` dans son `evaluation_summary.json` : la validation vérifie son schéma dédié (`coenergy_m0_evaluation_summary_v1`), `test_batches_used=false`, `hlc_consistency.ok=true` et le manifeste de 6 artefacts ; `validation_predictions.csv` et `validation_residuals.csv` sont présents et recomputés indépendamment.
- M1 publie un hash de normalisation combiné (cibles + 30 features, `12a1a29b0646bf0348c2faab82e9bd26a2f8684980f737ed3ed321006b1454de`) lié au split via `metadata.split_manifest_hash=36c8e01d…` ; ses cibles normalisées sont identiques à M0/M2–M5 (`db16ab5c…`). Ses checkpoints best/last sont dans `reports/` et `mlartifacts/`, sans doublon racine `checkpoints/`.
- M0/M1 sont classés **entraînement local CPU (sans GPU)** conformément à la consigne ; M2–M5 sont des exécutions Kaggle GPU (Tesla T4).
- M2 : le boîtier d'exécution contient la coquille `notebook=coenergy_m4_cnn1d_gru_kaggle` ; le run, le contrat `cnn1d` et les métriques sont bien M2 (documenté sans réécriture rétroactive).
