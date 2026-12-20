# Rapport de validation MLflow SQLite — CoEnergy

- Généré le : `2026-12-19T08:42:56+00:00`
- Backend : `sqlite` (base `mlflow.db`, artefacts disque `mlartifacts/`)
- Verrou : `configs/final_protocol.lock.json` sha256 `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`
- Invariants : `selected_candidate=None`, `candidate_run_ids=[]`, `release_run_ids=[]`, `test_access_authorized=False`, `historical_29_34_for_selection=false`, `human_approval_required=True`.
- Split : `internal_v001`, hash manifeste `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`, batches 1–28 uniquement.
- `test_used=false` ; aucun batch 29–34 pour sélection ; batches 35–40 jamais accédés.
- Classification : **M0/M1 = local CPU sans GPU** (consigne) ; **M2–M5 = Kaggle GPU Tesla T4**.

## 1. Préflight MLflow SQLite (p00 v2)

- Preuve : `reports/kaggle/raw/p00_coenergy-p00-kaggle-preflight_final/output/coenergy_runs/mlflow_preflight_report.json` (sha256 `4eb648938d80ea995bcaa5aa386d23ba349e949f03ec13f6cea77e4b513fc506`)
- `ok=True` ; backend `{'allow_file_store': True, 'backend': 'sqlite', 'tracking_uri': 'sqlite:////kaggle/working/coenergy_runs/mlflow_preflight.db'}` ; version MLflow `3.18.1`.
- Base préflight sha256 `2b1ddb61a0e7d443385ca9101235ae4b0e4690f86db2f8ef5aa85a63056f69b6` ; `historical_runs_modified=False` ; `test_used=False`.
- Checks (13) : `{'artifact_retrieved': True, 'artifact_sha256_match': True, 'backend_sqlite_configured': True, 'close_failure_isolated': True, 'experiment_created': True, 'experiment_relookup': True, 'experiment_resumed': True, 'interrupted_run_recorded': True, 'metric_retrieved': True, 'param_retrieved': True, 'run_finished': True, 'start_failure_isolated': True, 'tag_retrieved': True}`
- Échecs : [].

## 2. Runs réels vérifiés (6/6)

| Modèle | Run ID | Contexte | Statut publication | Run SQLite | Base sha256 | Intégrité | Métriques | Dernières | Paramètres | Tags | test_used | Statut validation |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| M0 (M0_MeanBaseline) | `5e5bfd62a8b4432eaba8b047656ee783` | local_cpu | VERIFIED / COMPLETED | FINISHED | `46fea509f5ed73261334a5852ba44b56c0e78a87f3b1025096c0ef6030590cd7` | ok | 66 | 66 | 24 | 36 | False | VERIFIED |
| M1 (M1_MLP) | `39d01d12caed4b8f98d56cd0841e1875` | local_cpu | VERIFIED / COMPLETED | FINISHED | `4ed6043d37f281a92c4a90e77dbf9c36e077b4375e3641a0120b2a496efe0243` | ok | 2679 | 105 | 61 | 43 | False | VERIFIED |
| M2 (M2_CNN1D) | `229e22fcdfa246c2b6e0b52cab2a1cca` | kaggle_gpu | VERIFIED / COMPLETED | FINISHED | `a614a9cef18d01194de560a9a8aefb91177c1c89d8ef5d7bd681faf315a6060c` | ok | 2552 | 108 | 63 | 46 | False | VERIFIED |
| M3 (M3_GRU) | `6a1a98273fd647479506680ffdc408e9` | kaggle_gpu | VERIFIED / COMPLETED | FINISHED | `629246b25212a6c239c17f229b3556b9e9a18a397b8eba918cb1c41b2cbd2b0d` | ok | 2682 | 108 | 63 | 46 | False | VERIFIED |
| M4 (M4_CNNGru) | `381c3194a2ab4888a0fabe1de1938e45` | kaggle_gpu | VERIFIED / COMPLETED | FINISHED | `abd3532b7b73e6051c8233a11fe9005e4613e82c6be45dfddfbcc9446cf04995` | ok | 2682 | 108 | 63 | 46 | False | VERIFIED |
| M5 (M5_LSTM) | `d3cb2752452940199829214975909c57` | kaggle_gpu | VERIFIED / COMPLETED | FINISHED | `a5e5a8ae8c22cb36269d54cc4f8efb537e7c3068ea26ecbac7c81e638cd942b8` | ok | 2682 | 108 | 63 | 46 | False | VERIFIED |

## 3. Détail par run

### M0 — `5e5bfd62a8b4432eaba8b047656ee783`

- Preuves : `reports/kaggle/raw/p25_m0_v2` ; résumé `reports/kaggle/raw/p25_m0_v2/output/kaggle_m0_execution_summary.json` sha256 `054780c3ddbc94ff2ffa5e23eeebf61183f4b7121792172ffdc0b912e56d611b`.
- Publication : `verification_status=VERIFIED`, `mlflow_status=COMPLETED`, `failure_count=0`.
- Stades : `{'TRAINING_COMPLETED': 'COMPLETED', 'ARTIFACTS_WRITTEN': 'COMPLETED', 'ARTIFACTS_VERIFIED': 'COMPLETED', 'MLFLOW_LOGGED': 'COMPLETED', 'PUBLICATION_COMPLETED': 'COMPLETED'}` ; omissions `[{'path': 'git_diff.patch', 'reason': 'snapshot_manifest_without_git_history'}]`.
- Évaluation : `evaluation_ok=True`, `n_rows=140000`, `n_metrics=66`, `nan_metrics=[]`, `test_used=False`, `device=cpu`.
- Split hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; normalisation `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` ; `historical_29_34_used_for_selection=False`.
- Entraînement : `epochs_run=None`, `best_epoch=None`, `best_val_loss=None`, `elapsed_seconds=73.497765329`.
- SQLite : `reports/kaggle/raw/p25_m0_v2/output/coenergy_runs/mlflow.db` (1056768 octets), sha256 `46fea509f5ed73261334a5852ba44b56c0e78a87f3b1025096c0ef6030590cd7` (identique au résumé: True), intégrité `ok`, tables `71`, expériences `[{'experiment_id': 0, 'name': 'Default'}, {'experiment_id': 1, 'name': 'CoEnergy-M0-MeanBaseline'}]`.
- Run SQLite : `[{'run_uuid': '5e5bfd62a8b4432eaba8b047656ee783', 'name': 'M0_MeanBaseline_internal_v001_seed42', 'status': 'FINISHED', 'lifecycle_stage': 'active', 'metrics_rows': 66, 'latest_metrics_count': 66, 'params_count': 24, 'tags_count': 36, 'test_used_tag': 'false'}]`.
- Contexte : `local_cpu`. Échecs de contrôle : `[]`.

### M1 — `39d01d12caed4b8f98d56cd0841e1875`

- Preuves : `reports/kaggle/raw/p28_m1_v2` ; résumé `reports/kaggle/raw/p28_m1_v2/output/kaggle_m1_execution_summary.json` sha256 `85af99c6466039042047957c941012e1190a5451da30523a608a63a1a29c95e9`.
- Publication : `verification_status=VERIFIED`, `mlflow_status=COMPLETED`, `failure_count=0`.
- Stades : `{'TRAINING_COMPLETED': 'COMPLETED', 'ARTIFACTS_WRITTEN': 'COMPLETED', 'ARTIFACTS_VERIFIED': 'COMPLETED', 'MLFLOW_LOGGED': 'COMPLETED', 'PUBLICATION_COMPLETED': 'COMPLETED'}` ; omissions `[{'path': 'git_diff.patch', 'reason': 'snapshot_manifest_without_git_history'}]`.
- Évaluation : `evaluation_ok=True`, `n_rows=140000`, `n_metrics=66`, `nan_metrics=[]`, `test_used=False`, `device=cpu`.
- Split hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; normalisation `12a1a29b0646bf0348c2faab82e9bd26a2f8684980f737ed3ed321006b1454de` ; `historical_29_34_used_for_selection=False`.
- Entraînement : `epochs_run=100`, `best_epoch=100`, `best_val_loss=1.2288085520608085`, `elapsed_seconds=883.4097174110001`.
- SQLite : `reports/kaggle/raw/p28_m1_v2/output/coenergy_runs/mlflow.db` (1843200 octets), sha256 `4ed6043d37f281a92c4a90e77dbf9c36e077b4375e3641a0120b2a496efe0243` (identique au résumé: True), intégrité `ok`, tables `71`, expériences `[{'experiment_id': 0, 'name': 'Default'}, {'experiment_id': 1, 'name': 'CoEnergy-M1-MLP'}]`.
- Run SQLite : `[{'run_uuid': '39d01d12caed4b8f98d56cd0841e1875', 'name': 'M1_MLP_internal_v001_seed42', 'status': 'FINISHED', 'lifecycle_stage': 'active', 'metrics_rows': 2679, 'latest_metrics_count': 105, 'params_count': 61, 'tags_count': 43, 'test_used_tag': 'false'}]`.
- Contexte : `local_cpu`. Échecs de contrôle : `[]`.

### M2 — `229e22fcdfa246c2b6e0b52cab2a1cca`

- Preuves : `reports/kaggle/raw/p27_m2_cnn1d_v1` ; résumé `reports/kaggle/raw/p27_m2_cnn1d_v1/output/kaggle_m2_execution_summary.json` sha256 `908866f9776ad07314b567e27499338acae38a65758f74418be2ad4a05af2fb5`.
- Publication : `verification_status=VERIFIED`, `mlflow_status=COMPLETED`, `failure_count=0`.
- Stades : `{'TRAINING_COMPLETED': 'COMPLETED', 'ARTIFACTS_WRITTEN': 'COMPLETED', 'ARTIFACTS_VERIFIED': 'COMPLETED', 'MLFLOW_LOGGED': 'COMPLETED', 'PUBLICATION_COMPLETED': 'COMPLETED'}` ; omissions `[{'path': 'git_diff.patch', 'reason': 'snapshot_manifest_without_git_history'}]`.
- Évaluation : `evaluation_ok=True`, `n_rows=140000`, `n_metrics=66`, `nan_metrics=[]`, `test_used=False`, `device=cuda`.
- Split hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; normalisation `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` ; `historical_29_34_used_for_selection=False`.
- Entraînement : `epochs_run=95`, `best_epoch=83`, `best_val_loss=1.00758843194076`, `elapsed_seconds=7604.019563117`.
- SQLite : `reports/kaggle/raw/p27_m2_cnn1d_v1/output/coenergy_runs/mlflow.db` (1810432 octets), sha256 `a614a9cef18d01194de560a9a8aefb91177c1c89d8ef5d7bd681faf315a6060c` (identique au résumé: True), intégrité `ok`, tables `71`, expériences `[{'experiment_id': 0, 'name': 'Default'}, {'experiment_id': 1, 'name': 'CoEnergy-M2-CNN1D'}]`.
- Run SQLite : `[{'run_uuid': '229e22fcdfa246c2b6e0b52cab2a1cca', 'name': 'M2_CNN1D_internal_v001_seed42', 'status': 'FINISHED', 'lifecycle_stage': 'active', 'metrics_rows': 2552, 'latest_metrics_count': 108, 'params_count': 63, 'tags_count': 46, 'test_used_tag': 'false'}]`.
- Contexte : `kaggle_gpu`. Échecs de contrôle : `[]`.

### M3 — `6a1a98273fd647479506680ffdc408e9`

- Preuves : `reports/kaggle/raw/p15_m3_v4_complete` ; résumé `reports/kaggle/raw/p15_m3_v4_complete/output/kaggle_m3_execution_summary.json` sha256 `92ddf072cdca108fedd89034abd43f7fceaa08a6fd7b53aec79db17c9a9e50d8`.
- Publication : `verification_status=VERIFIED`, `mlflow_status=COMPLETED`, `failure_count=0`.
- Stades : `{'TRAINING_COMPLETED': 'COMPLETED', 'ARTIFACTS_WRITTEN': 'COMPLETED', 'ARTIFACTS_VERIFIED': 'COMPLETED', 'MLFLOW_LOGGED': 'COMPLETED', 'PUBLICATION_COMPLETED': 'COMPLETED'}` ; omissions `[{'path': 'git_diff.patch', 'reason': 'snapshot_manifest_without_git_history'}]`.
- Évaluation : `evaluation_ok=True`, `n_rows=140000`, `n_metrics=66`, `nan_metrics=[]`, `test_used=False`, `device=cuda`.
- Split hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; normalisation `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` ; `historical_29_34_used_for_selection=False`.
- Entraînement : `epochs_run=100`, `best_epoch=98`, `best_val_loss=0.8031288111652647`, `elapsed_seconds=9395.935619740001`.
- SQLite : `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/mlflow.db` (1851392 octets), sha256 `629246b25212a6c239c17f229b3556b9e9a18a397b8eba918cb1c41b2cbd2b0d` (identique au résumé: True), intégrité `ok`, tables `71`, expériences `[{'experiment_id': 0, 'name': 'Default'}, {'experiment_id': 1, 'name': 'CoEnergy-M3-GRU'}]`.
- Run SQLite : `[{'run_uuid': '6a1a98273fd647479506680ffdc408e9', 'name': 'M3_GRU_internal_v001_seed42', 'status': 'FINISHED', 'lifecycle_stage': 'active', 'metrics_rows': 2682, 'latest_metrics_count': 108, 'params_count': 63, 'tags_count': 46, 'test_used_tag': 'false'}]`.
- Contexte : `kaggle_gpu`. Échecs de contrôle : `[]`.

### M4 — `381c3194a2ab4888a0fabe1de1938e45`

- Preuves : `reports/kaggle/raw/p16_m4_cnngru_v1` ; résumé `reports/kaggle/raw/p16_m4_cnngru_v1/output/kaggle_m4_execution_summary.json` sha256 `361aae6cf9e66b47b3b0ba4e8a257c574b76428939e0c42eff12544a4d0f766e`.
- Publication : `verification_status=VERIFIED`, `mlflow_status=COMPLETED`, `failure_count=0`.
- Stades : `{'TRAINING_COMPLETED': 'COMPLETED', 'ARTIFACTS_WRITTEN': 'COMPLETED', 'ARTIFACTS_VERIFIED': 'COMPLETED', 'MLFLOW_LOGGED': 'COMPLETED', 'PUBLICATION_COMPLETED': 'COMPLETED'}` ; omissions `[{'path': 'git_diff.patch', 'reason': 'snapshot_manifest_without_git_history'}]`.
- Évaluation : `evaluation_ok=True`, `n_rows=140000`, `n_metrics=66`, `nan_metrics=[]`, `test_used=False`, `device=cuda`.
- Split hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; normalisation `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` ; `historical_29_34_used_for_selection=False`.
- Entraînement : `epochs_run=100`, `best_epoch=95`, `best_val_loss=0.7505161259446825`, `elapsed_seconds=10665.230401728`.
- SQLite : `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/mlflow.db` (1863680 octets), sha256 `abd3532b7b73e6051c8233a11fe9005e4613e82c6be45dfddfbcc9446cf04995` (identique au résumé: True), intégrité `ok`, tables `71`, expériences `[{'experiment_id': 0, 'name': 'Default'}, {'experiment_id': 1, 'name': 'CoEnergy-M4-CNNGru'}]`.
- Run SQLite : `[{'run_uuid': '381c3194a2ab4888a0fabe1de1938e45', 'name': 'M4_CNNGru_internal_v001_seed42', 'status': 'FINISHED', 'lifecycle_stage': 'active', 'metrics_rows': 2682, 'latest_metrics_count': 108, 'params_count': 63, 'tags_count': 46, 'test_used_tag': 'false'}]`.
- Contexte : `kaggle_gpu`. Échecs de contrôle : `[]`.

### M5 — `d3cb2752452940199829214975909c57`

- Preuves : `reports/kaggle/raw/p17_m5_lstm_v1` ; résumé `reports/kaggle/raw/p17_m5_lstm_v1/output/kaggle_m5_execution_summary.json` sha256 `40172f9aa92ad0f1854873e803b1f240b767677bf98f6a7f6931e752dd40062a`.
- Publication : `verification_status=VERIFIED`, `mlflow_status=COMPLETED`, `failure_count=0`.
- Stades : `{'TRAINING_COMPLETED': 'COMPLETED', 'ARTIFACTS_WRITTEN': 'COMPLETED', 'ARTIFACTS_VERIFIED': 'COMPLETED', 'MLFLOW_LOGGED': 'COMPLETED', 'PUBLICATION_COMPLETED': 'COMPLETED'}` ; omissions `[{'path': 'git_diff.patch', 'reason': 'snapshot_manifest_without_git_history'}]`.
- Évaluation : `evaluation_ok=True`, `n_rows=140000`, `n_metrics=66`, `nan_metrics=[]`, `test_used=False`, `device=cuda`.
- Split hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; normalisation `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` ; `historical_29_34_used_for_selection=False`.
- Entraînement : `epochs_run=100`, `best_epoch=98`, `best_val_loss=0.7841099004438945`, `elapsed_seconds=9544.107049101001`.
- SQLite : `reports/kaggle/raw/p17_m5_lstm_v1/output/coenergy_runs/mlflow.db` (1859584 octets), sha256 `a5e5a8ae8c22cb36269d54cc4f8efb537e7c3068ea26ecbac7c81e638cd942b8` (identique au résumé: True), intégrité `ok`, tables `71`, expériences `[{'experiment_id': 0, 'name': 'Default'}, {'experiment_id': 1, 'name': 'CoEnergy-M5-LSTM'}]`.
- Run SQLite : `[{'run_uuid': 'd3cb2752452940199829214975909c57', 'name': 'M5_LSTM_internal_v001_seed42', 'status': 'FINISHED', 'lifecycle_stage': 'active', 'metrics_rows': 2682, 'latest_metrics_count': 108, 'params_count': 63, 'tags_count': 46, 'test_used_tag': 'false'}]`.
- Contexte : `kaggle_gpu`. Échecs de contrôle : `[]`.

## 4. Échecs historiques documentés

- **p15_m3_v3** (boulbebabouchelliga/coenergy-m3-gru-kaggle-v2 v3) — kernel `COMPLETE`, publication `FAILED_MLFLOW_SQLITE_PUBLICATION` : configuration MLflow introuvable (/tmp/coenergy_runtime/coenergy/configs/data.yaml) ; solution: bundle code v5+/v12+ avec configs/mlflow.yaml et runs repoussés v4 ; preuves `['reports/kaggle/raw/p15_m3_v3_missing_mlflow_config_running.log', 'reports/kaggle/raw/p15_m3_superseded_missing_mlflow_config_v3.log']` ; résultat scientifique retenu : False.
- **p24_m0_v1** (boulbebabouchelliga/coenergy-m0-mean-baseline-kaggle-v1 v1) — kernel `ERROR`, publication `PARTIALLY_VERIFIED / MLFLOW_LOGGED FAILED` : échec MLflow non bloquant (start_model_run) pendant la publication ; run M0 v2 relancé avec bundle corrigé ; preuves `['reports/kaggle/raw/p24_m0_v1/kernel.log', 'reports/kaggle/raw/p24_m0_v1/status.log']` ; résultat scientifique retenu : False.
- **p26_m1_v1** (boulbebabouchelliga/coenergy-m1-mlp-kaggle-v1 v1) — kernel `ERROR`, publication `TRAINING_FAILED_ARTIFACTS_CONTRACT` : Artefact obligatoire absent : data_manifest.json.; feature_schema.json. (contrat M1 corrigé ensuite) ; M1 v2 relancé ; preuves `['reports/kaggle/raw/p26_m1_v1/kernel.log', 'reports/kaggle/raw/p26_m1_v1/status.log']` ; résultat scientifique retenu : False.

## 5. Limites

- Aucun accès aux batches 35–40 ni au test final ; aucun batch 29–34 utilisé pour sélection, tuning ou calibration.
- M0/M1 : entraînement CPU local (hors GPU), preuves archivées sous p25_m0_v2 / p28_m1_v2 ; M2–M5 : Kaggle GPU Tesla T4.
- La validation vérifie les bases SQLite et les artefacts récupérés ; execution_count du notebook exécuté non récupérable via CLI Kaggle (exécution prouvée par logs, sorties, rapports et SQLite).
- M2 conserve la coquille de boîtier `notebook=coenergy_m4_cnn1d_gru_kaggle` sans réécriture rétroactive.

## 6. Conclusion

- 6/6 runs `VERIFIED` sur la base du SQLite, de la publication et des artefacts récupérés (M0 local CPU, M1 local CPU, M2–M5 Kaggle GPU).
