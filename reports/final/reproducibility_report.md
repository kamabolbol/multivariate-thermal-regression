# Rapport de reproductibilité — CoEnergy

- Généré le : `2026-12-19T08:31:14+00:00`
- Branche : `experiment/m2-cnn1d-kaggle` ; HEAD au moment du rapport : `5c13eaaa83340767e27a3540ea0ca04d2742a0e4` (arbre de travail sale avant commit ciblé ; voir `reports/final/git_commit_report.md`).
- Périmètre : split interne `internal_v001` (batches 1–28), runs M0–M5, Mission 2 et explicabilité p29 ; batches 35–40 jamais accédés.

## 1. Environnement local

- Python `3.12.15`, plateforme `Linux-7.2.15+kali-amd64-x86_64-with-glibc2.43`.
- CPU : 13th Gen Intel(R) Core(TM) i7-13620H (16 threads) ; RAM : `7 828 528 KiB` ; disque libre observé : `234145210368` octets.
- GPU local : NVIDIA GeForce RTX 3050 6GB Laptop GPU (6144 MiB, non utilisés pour simuler Kaggle) — **non utilisé pour simuler Kaggle**.
- Versions : torch `2.6.0+cu124`, mlflow `3.18.1`, pandas `3.0.6`, scipy `1.17.1`, scikit-learn `1.9.1`, pytest `9.2.0`, ruff `0.17.6`, captum `0.8.0`, shap `0.47.0`, optuna `4.2.0`, uv `0.13.4`.

## 2. Environnements Kaggle archivés

- **M0/M1** : attribution retenue `local_cpu` (entraînement CPU sans GPU) conformément à la correction utilisateur. Les preuves archivées p25/p28 montrent des kernels Kaggle CPU (`enable_gpu=false`, `machine_shape=None`, 4 vCPU, ~33,66 GB RAM, ~20,96 GB disque, Python 3.13.18, torch 2.11.0+cpu) et le sous-processus d’exécution indique `cuda_available=false`, `device=cpu`. Aucun GPU Kaggle ne leur est imputé.
- **M2–M5** : Kaggle réel, GPU Tesla T4 15,6 GB VRAM, 4 vCPU, Python 3.12.3, torch 2.6.0+cu124, CUDA 12.4, numpy 1.26.4, captum 0.8.0, shap 0.47.0.
- **p29 v1** : environnement de kernel distinct (Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, numpy 2.1.3, shap 0.54.1) — documenté sans être confondu avec les entraînements.

## 3. Protocole gelé et split

- Verrou `configs/final_protocol.lock.json` sha256 `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` ; `selected_candidate=null`, `candidate_run_ids=[]`, `release_run_ids=[]`, `test_access_authorized=false`, `historical_29_34_for_selection=false`, `human_approval_required=true`.
- `scripts/check_final_protocol.py` : `ok=True`, `mlflow_accessed=False` (preuve `reports/final/protocol_check_final.json` sha256 `c6eb9ef3a02570daa27770765f5f588a20d2274580703825540d1fe6fc57d9ea`).
- Split `configs/splits/internal_v001.json` sha256 `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6` ; hash manifeste `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; `row_random` seed 42 90/10 ; `1260000` lignes train / `140000` lignes validation ; batches 1–28 ; `test_batches_accessed=false`.
- Normalisation train-only hash `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` ; empreinte dataset `577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917` ; batch 1 forme `(50000, 2, 240)`.
- Limite : clé `(batch_id,row)` opérationnelle, pas un identifiant scientifique officiel ; hypothèse d’indépendance des simulations documentée.

## 4. Configurations et hashes

| Fichier | SHA-256 |
|---|---|
| `configs/final_protocol.lock.json` | `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` |
| `configs/splits/internal_v001.json` | `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6` |
| `configs/model_registry.toml` | `81cd6e8000e087edc7c28cc37659d893df008b44d41c67921cc6c958e94e6fda` |
| `configs/model_registry_extensions/m5_lstm.toml` | `f65fe7f406c5690876ae328a8be30816a73a9617072936d63a214d6333bc29d6` |
| `configs/models/m0_mean_baseline_internal_v001.yaml` | `8f7a519ba2dc27300d09aa6086dc503544250c27d97b08f0729724164c3bd3d5` |
| `configs/models/m1_mlp_internal_v001.yaml` | `2ba465bcad5954d14556561ebdc0c8ec27ed91cfef85ce9c560f3220d0d76ee1` |
| `configs/models/m2_cnn1d_internal_v001.yaml` | `829fcbd0adc31b8a75952d25cbe23340f79a9a8a2dfac3f7d502060acbf5962f` |
| `configs/models/m2_cnn1d.yaml` | `6e648e51af291c541c767bf0f391d7143dcdad0c3c161eba5f096c1bbe266edb` |
| `configs/models/m2_cnn1d_100e.yaml` | `49d42c09b877197ff291d5455884a7c710c45005fc17bd57101143b4dcb74180` |
| `configs/models/m3_gru.yaml` | `070e683e59846bbcb6dbbabee6b201ee42b186f860aced214f9f87a4fe9c0b89` |
| `configs/models/m4_cnn_gru.yaml` | `ba9a52e1df211d4fd077b1d0fe6c754fd0cfddbf0a5a07819c2e1a31dc2e33e6` |
| `configs/models/m5_lstm.yaml` | `2b00fb2b239f338fa4ae1ffc16b7f644274439692bddd32c33b645e57d4fcaf6` |
| `configs/protocols/multiseed_v001.yaml` | `632392289e3281843abcf49e5de29e98e65df4ecd2c0f5767664c513bb978ac6` |
| `configs/protocols/deep_ensemble_v001.yaml` | `4c4f0dd9acec90b3d1b55b496b08dbd08b9455bb784183db0150a9ee14f45344` |
| `configs/protocols/hypotheses_v001.yaml` | `2796cae290a19addfe92fedd58dce6dae1b3c45c7e9c0b810e7ee11d49c1b646` |
| `configs/protocols/physics_informed_v001.yaml` | `b7667da7f6adffc0fc5ca235172cd6d337f26989dd339268935457756f6fdf0d` |
| `configs/explainability/p5_real_models_v001.yaml` | `82417835b81726c445d1d9959e829b0cd056f85130bfab7d87a1415bfb736759` |
| `configs/tuning/gru_v001.yaml` | `0b8be74bf0a2bab13524744b79491cc10a2918a8328e22183058ef5d954c8b83` |
| `configs/tuning/cnn_gru_v001.yaml` | `c9015af15601f2038aaa79e4c834d9fa806c9f7619dd0949830f27a6e287ef0b` |
| `configs/execution/local_v001.yaml` | `f10172d6898e64d7367c227f97aff3640654affbdaeab55094a112c41a82f437` |
| `configs/execution/kaggle_v001.yaml` | `2391162c604e97f11eee3966fef19d5cf2e683efa10de22603e32945d159777b` |
| `configs/mlflow.yaml` | `d47508fd6e11dbf8d6ec07b7a69cdadae94c6aa3ed58b16da91f1481e1187784` |
| `pyproject.toml` | `d2fff7cca5654fc53428b835d69e8500260eb9341a501125bc805cddb2495c37` |
| `uv.lock` | `65e221d12df896039b6788714b46f4938e4ae85745924d758143affac08ab92d` |
| `.python-version` | `7b55f8e67b5623c4bef3fa691288da9437d79d3aba156de48d481db32ac7d16d` |
| `docs/protocols/coenergy_final_protocol.md` | `bb8c1dbb775cf73218dc942ba9518677a1d5b5f494ef378e0de6be2b8d3aeb41` |
| `docs/decisions/physics_informed_decision_v001.md` | `f1dc557cb93b2739fc4f6991b36593f9fb9033a4a380fd3f3835c8069a2d271b` |

## 5. Graines et déterminisme

- Graine configurée : `42` ; protocole multi-seeds : `[42, 43, 44]`.
- Mécanisme : coenergy.training.seeding.seed_everything : PYTHONHASHSEED, random, NumPy, PyTorch CPU/CUDA, cudnn.deterministic=True, benchmark=False, use_deterministic_algorithms(True, warn_only=True), CUBLAS_WORKSPACE_CONFIG=:4096:8.
- Limites : Le déterminisme strict sur GPU n’est jamais garanti à 100 %. ; L’état RNG interne du générateur de dataset n’est pas restauré à l’identique lors d’une reprise ; la graine configurée est réappliquée.

## 6. Runs et artefacts vérifiés

| Modèle | Run ID | Contexte / device | Config | Best epoch | Best val loss | Durée (s) | Checkpoint best | SQLite mlflow.db | Source |
|---|---|---|---|---:|---:|---:|---|---|---|
| M0 (M0_MeanBaseline) | `5e5bfd62a8b4432eaba8b047656ee783` | {'model_key': 'mean_baseline', 'training_location': 'local_cpu', 'classification_note': 'M0/M1 : entraînement CPU sans GPU, classé local conformément à la consigne ; preuves archivées sous reports/kaggle/raw.', 'device': 'cpu'} / — | `configs/models/m0_mean_baseline_internal_v001.yaml` | — | — | 73.4978 | `—` | `46fea509f5ed73261334a5852ba44b56c0e78a87f3b1025096c0ef6030590cd7` | `reports/kaggle/raw/p25_m0_v2` |
| M1 (M1_MLP) | `39d01d12caed4b8f98d56cd0841e1875` | {'model_key': 'mlp', 'training_location': 'local_cpu', 'classification_note': 'M0/M1 : entraînement CPU sans GPU, classé local conformément à la consigne ; preuves archivées sous reports/kaggle/raw.', 'device': 'cpu'} / cpu | `configs/models/m1_mlp_internal_v001.yaml` | 100 | 1.22881 | 883.41 | `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` | `4ed6043d37f281a92c4a90e77dbf9c36e077b4375e3641a0120b2a496efe0243` | `reports/kaggle/raw/p28_m1_v2` |
| M2 (M2_CNN1D) | `229e22fcdfa246c2b6e0b52cab2a1cca` | {'model_key': 'cnn1d', 'training_location': 'kaggle_gpu', 'classification_note': 'Entraînement Kaggle avec accélération GPU (Tesla T4) sur split interne 1–28.', 'device': 'cuda'} / cuda | `configs/models/m2_cnn1d_internal_v001.yaml` | 83 | 1.00759 | 7604.02 | `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` | `a614a9cef18d01194de560a9a8aefb91177c1c89d8ef5d7bd681faf315a6060c` | `reports/kaggle/raw/p27_m2_cnn1d_v1` |
| M3 (M3_GRU) | `6a1a98273fd647479506680ffdc408e9` | {'model_key': 'gru', 'training_location': 'kaggle_gpu', 'classification_note': 'Entraînement Kaggle avec accélération GPU (Tesla T4) sur split interne 1–28.', 'device': 'cuda'} / cuda | `configs/models/m3_gru.yaml` | 98 | 0.803129 | 9395.94 | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` | `629246b25212a6c239c17f229b3556b9e9a18a397b8eba918cb1c41b2cbd2b0d` | `reports/kaggle/raw/p15_m3_v4_complete` |
| M4 (M4_CNNGru) | `381c3194a2ab4888a0fabe1de1938e45` | {'model_key': 'cnn_gru', 'training_location': 'kaggle_gpu', 'classification_note': 'Entraînement Kaggle avec accélération GPU (Tesla T4) sur split interne 1–28.', 'device': 'cuda'} / cuda | `configs/models/m4_cnn_gru.yaml` | 95 | 0.750516 | 10665.2 | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` | `abd3532b7b73e6051c8233a11fe9005e4613e82c6be45dfddfbcc9446cf04995` | `reports/kaggle/raw/p16_m4_cnngru_v1` |
| M5 (M5_LSTM) | `d3cb2752452940199829214975909c57` | {'model_key': 'lstm', 'training_location': 'kaggle_gpu', 'classification_note': 'Entraînement Kaggle avec accélération GPU (Tesla T4) sur split interne 1–28.', 'device': 'cuda'} / cuda | `configs/models/m5_lstm.yaml` | 98 | 0.78411 | 9544.11 | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` | `a5e5a8ae8c22cb36269d54cc4f8efb537e7c3068ea26ecbac7c81e638cd942b8` | `reports/kaggle/raw/p17_m5_lstm_v1` |

- Validation indépendante : **6/6 VERIFIED** (`reports/final/final_validation_report.json`, sha256 `eb167987d1f08f24464a24a4c208ad925071b07e0bd96321ab52ad6eda064857`) ; métriques recalculées depuis `validation_predictions.csv`, deltas max ≤ ~8,3e-10.
- Contrats : artefacts obligatoires, manifeste, publication et SQLite contrôlés ; M0 sans checkpoint neuronal ; M1–M5 avec checkpoint best (et last pour M1–M5) ; M2 coquille de boîtier `coenergy_m4_cnn1d_gru_kaggle` documentée.
- MLflow : backend `sqlite` (`mlflow.db`) et artefacts `mlartifacts/` ; préflight p00 v2 `ok=true`, base préflight sha256 `2b1ddb61…` ; 6/6 bases SQLite intègres (`reports/final/mlflow_sqlite_validation_report.json`).

## 7. Tests, lint et validation statique

- Pytest final JUnit `reports/final/junit_mission_2026-12-19_final.xml` sha256 `13c4bd088ba27a92923f7dd5c96c93517a3cb03ecf296c068783f32361a930fd` : **504 tests, 0 échec, 0 erreur, 0 ignoré**, durée `224.028` s.
- JUnit pré-Ruff `reports/final/junit_mission_2026-12-19.xml` (504 passed, 368,729 s) et copie `_pre_ruff_fix` conservés sans écrasement.
- Ruff `.venv/bin/ruff check src tests scripts` : `All checks passed!` (preuve `reports/final/ruff_check_final.txt` sha256 `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18`).
- Validation statique des notebooks : **28/28 valides** (23 notebooks projet + 5 variantes), 162 cellules de code, 0 sortie embarquée, 0 `execution_count` non nul, 0 référence aux batches 35–40 ; preuves `reports/audits/kaggle_notebooks/static_validation_mission_2026-12-19.{json,md}`.
- Protocole : `scripts/check_final_protocol.py` ok=true, `mlflow_accessed=false`.

## 8. Commandes de reproduction

```bash
.venv/bin/python -m pytest -q --junitxml=reports/final/junit_mission_2026-12-19_final.xml
.venv/bin/ruff check src tests scripts
.venv/bin/python scripts/check_final_protocol.py --lock configs/final_protocol.lock.json
```

## 9. Limites et preuves

- Aucun accès aux batches 35–40 ni au test final ; test_access_authorized=false.
- Batches 29–34 exclus de l’entraînement, du tuning, de la sélection et de la calibration ; seules des références descriptives historiques séparées existent.
- Le notebook exécuté (__notebook__.ipynb avec sorties) n’est pas exposé par l’API CLI Kaggle : execution_count=null dans kernels pull ; preuves compensatoires : logs, sorties/output, rapports, SQLite et hashes.
- Les preuves M0/M1 archivées montrent des kernels Kaggle CPU sans GPU ; attribution retenue local_cpu sans imputation GPU.
- M2 conserve la coquille de boîtier notebook=coenergy_m4_cnn1d_gru_kaggle sans réécriture rétroactive ; le run est bien M2.
- Optuna réelle bloquée (coût ≈1 002,15 h GPU vs quota) ; multi-seeds partiellement lancé (M3 seed43 en cours au relevé) ; Deep Ensemble et réentraînement final bloqués.
- Explicabilité p29 v1 partielle (15 succès / 12 échecs) ; p29 v2 CPU en cours ; aucune attribution interprétée comme causalité.
- Déterminisme strict non garanti sur GPU ; reprise ne restaure pas l’état RNG du générateur de dataset.

## 10. Fichiers de preuve (SHA-256)

| Fichier | SHA-256 |
|---|---|
| `reports/final/final_validation_report.json` | `eb167987d1f08f24464a24a4c208ad925071b07e0bd96321ab52ad6eda064857` |
| `reports/final/final_validation_report.md` | `f3d851babbb52fe15701d9f9f61c0cbe77efc4490be9afbcb2841cb0ecd287f3` |
| `reports/final/mlflow_sqlite_validation_report.json` | `79496d6e2299a016a1edb65e2bef76157056e22c809bfbd6aa057ac9c30404b3` |
| `reports/final/mlflow_sqlite_validation_report.md` | `b62c74b5051f16be28d6d7ec3176a0e78bc2ae18d6cc6526d509f54b00eabfa7` |
| `reports/final/new_runs_inventory.json` | `cbceff8c61f918783946cdf1a7e911db0c04b883042f82c51daf2ab80ec11a0e` |
| `reports/final/new_runs_inventory.md` | `63a74bfd431885d87c7d3dcd6889cfd437d7ca7474fd562b8bb8e32ffc91178a` |
| `reports/final/protocol_check_final.json` | `c6eb9ef3a02570daa27770765f5f588a20d2274580703825540d1fe6fc57d9ea` |
| `reports/final/pytest_final.log` | `50b85ca36faafa03cff6bde57c0eedcd9b7276465c93a9b56d63917498826814` |
| `reports/final/ruff_check_final.txt` | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
| `reports/final/junit_mission_2026-12-19_final.xml` | `13c4bd088ba27a92923f7dd5c96c93517a3cb03ecf296c068783f32361a930fd` |
| `reports/audits/kaggle_notebooks/static_validation_mission_2026-12-19.json` | `37e186116e78dcef202006d2b89d09b1450431ced1cc38db4da163615c23f8f4` |
| `reports/audits/kaggle_notebooks/static_validation_mission_2026-12-19.md` | `51e19413aa38a3650c25ef3e2d5050fe1f8244a5e86588da90e268513f3e69ff` |
| `reports/kaggle/execution_inventory.json` | `19af1d0eaa351ab44284b45f39aea4f7f183d3b73390a0a7fe8a662b3f65dccb` |
| `reports/kaggle/kaggle_execution_report.md` | `b3b722f820b8ac4d2fc49922228e3f2c9abbdf27347749a850c40d863f97d0cc` |
| `reports/final_comparison/final_comparison.json` | `ffa9786dfec78049858142e1e07a0364d4dde44ad67e27704d1bb27f447f7ca8` |
| `reports/final_comparison/final_comparison.md` | `c1a17bb597f486af9158ca296d4af1a65e50e32e24d90a40bd527d18447c004b` |
| `reports/mission2/mission2_report.json` | `7157bc9caca33f06efaac415e0f92336956de08b2286d499ddf995a51b6e77ee` |
| `reports/mission2/mission2_report.md` | `36205a331a4374b37cabb8573f869cc5ed5c47cec2f256a3523fd7407ae92c67` |
| `reports/explainability/p5_real_models_m3_m4_m5_v001/kaggle_explainability_summary.json` | `edb63855925b6ae4fdcf365ebdc32f23e3a2eb801f8b758924e7ba8dbdee2191` |
| `reports/tuning/optuna_feasibility_report.json` | `48899959969974ca4713d50a12d51bcbc2cff03e3a4eef0e2464ecc1fe72e37f` |
| `reports/final/multiseed_and_retraining_block_report.json` | `64ec1a77ab1df56e8bdf3dbcec2b8811078d44106c51b99edaf6cc416b52dd84` |
