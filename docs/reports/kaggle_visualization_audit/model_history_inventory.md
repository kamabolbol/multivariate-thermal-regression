# Inventaire des historiques d'entraînement M0–M5 — Phase A

- **Date** : 2026-12-20
- **Périmètre** : lecture seule des preuves archivées internes ; aucun accès `Batchs/` ni batches 35–40 ; aucune courbe reconstruite à partir d'une métrique finale.
- **Statut global** : `WARNING` — historiques complets M1–M5, **historique M0 indisponible**, et divergence d'environnement archivé M0/M1 à documenter.

## 1. Synthèse par modèle

| Modèle | Run ID MLflow (archive) | Split | Époques config / exécutées | Best epoch | Best val loss | Train loss epoch 1 → finale | Val loss epoch 1 → finale | Durée | Historique par époque | Courbe PNG | Checkpoint SHA-256 |
|---|---|---|---:|---:|---:|---|---|---:|---|---|---|
| **M0** `MeanBaseline` | `5e5bfd62a8b4432eaba8b047656ee783` | interne 1–28 | 1 / 1 (baseline) | n/a | n/a | indisponible | indisponible | `execution_seconds=100.22` | **INDISPONIBLE** (`MISSING_DATA`) | **ABSENTE** | aucun (0 paramètre) |
| **M1** `MLP` | `39d01d12caed4b8f98d56cd0841e1875` | interne 1–28 | 100 / 100 | 100 | `1.22880855` | `1.53621829` → `1.23030276` | `1.49925354` → `1.22880855` | `execution_seconds=1029.16` ; moyenne `8.82 s/epoch` | 100 lignes (`training_history.csv`) | oui (`training_curves.png`) | `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` |
| **M2** `CNN1D` | `229e22fcdfa246c2b6e0b52cab2a1cca` | interne 1–28 | 100 / 95 | 83 | `1.00758843` | `1.56980730` → `1.02230838` | `1.55469035` → `1.00916921` | `train_seconds=7720.98` ; moyenne `79.96 s/epoch` | 95 lignes (`training_history.csv`) | oui | `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` |
| **M3** `GRU` | `6a1a98273fd647479506680ffdc408e9` | interne 1–28 | 100 / 100 | 98 | `0.80312881` | `1.61133103` → `0.80468138` | `1.51475961` → `0.80596314` | `train_seconds=9500.52` ; moyenne `93.87 s/epoch` | 100 lignes | oui | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` |
| **M4** `CNNGru` | `381c3194a2ab4888a0fabe1de1938e45` | interne 1–28 | 100 / 100 | 95 | `0.75051613` | `1.57181747` → `0.76018247` | `1.49910636` → `0.75478660` | `train_seconds=10794.85` ; moyenne `106.56 s/epoch` | 100 lignes | oui | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` |
| **M5** `LSTM` | `d3cb2752452940199829214975909c57` | interne 1–28 | 100 / 100 | 98 | `0.78410990` | `1.64186073` → `0.78619119` | `1.62684151` → `0.79032963` | `train_seconds=9673.44` ; moyenne `95.35 s/epoch` | 100 lignes | oui | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` |

## 2. Chemins et disponibilité des historiques

| Modèle | `training_history.csv` (run vérifié) | Lignes / colonnes | `training_curves.png` | MLflow `metrics` (archive) |
|---|---|---:|---|---|
| M0 | absent | 0 | absent | **66 métriques finales à step=0** (pas d'historique par époque) |
| M1 | `reports/kaggle/raw/p28_m1_v2/output/coenergy_runs/reports/39d01d12caed4b8f98d56cd0841e1875/training_history.csv` | 100 / 30 | présent, mandatory=VERIFIED | 2 679 lignes, 105 clés, steps 0–100 |
| M2 | `reports/kaggle/raw/p27_m2_cnn1d_v1/output/coenergy_runs/reports/229e22fcdfa246c2b6e0b52cab2a1cca/training_history.csv` | 95 / 30 | présent, mandatory=VERIFIED | 2 552 lignes, 108 clés, steps 0–95 |
| M3 | `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/reports/6a1a98273fd647479506680ffdc408e9/training_history.csv` | 100 / 30 | présent, mandatory=VERIFIED | 2 682 lignes, 108 clés, steps 0–100 |
| M4 | `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45/training_history.csv` | 100 / 30 | présent, mandatory=VERIFIED | 2 682 lignes, 108 clés, steps 0–100 |
| M5 | `reports/kaggle/raw/p17_m5_lstm_v1/output/coenergy_runs/reports/d3cb2752452940199829214975909c57/training_history.csv` | 100 / 30 | présent, mandatory=VERIFIED | 2 682 lignes, 108 clés, steps 0–100 |

Colonnes communes de `training_history.csv` : `epoch`, `train_loss`, `val_loss`, `grad_norm`, `lr`, `epoch_seconds`, `n_train_rows`, `best_epoch`, `best_val_loss`, `patience_counter`, `mae/rmse/r2_*` pour les 6 cibles.

## 3. Environnements archivés et provenance

| Modèle | Source d'exécution archivée | Python | PyTorch | CUDA / GPU | Remarque |
|---|---|---|---|---|---|
| M0 | `output/kaggle_m0_execution_summary.json` ; `data_root=/kaggle/input/datasets/boulbebabouchelliga/coenergy-development` | 3.13.18 | 2.11.0+cpu | `cuda_available=false` | **Divergence de libellé** : `final_validation_report` classe M0 `local_cpu`, mais l'archive montre une exécution type kernel Kaggle CPU ; ne pas présenter comme GPU. |
| M1 | `output/kaggle_m1_execution_summary.json` ; même `data_root` | 3.13.18 | 2.11.0+cpu | `cuda_available=false` | Même divergence de libellé `local_cpu` vs archive Kaggle CPU. |
| M2 | `output/kaggle_m2_execution_summary.json` | 3.12.3 | 2.6.0+cu124 | CUDA 12.4 / Tesla T4 15,6 Go | Environnement GPU Kaggle. Note : champ `notebook=coenergy_m4_cnn1d_gru_kaggle` dans l'archive M2 (coquille de boîtier historique documentée). |
| M3 | `output/kaggle_m3_execution_summary.json` | 3.12.3 | 2.6.0+cu124 | CUDA 12.4 / Tesla T4 15,6 Go | GPU Kaggle. |
| M4 | `output/kaggle_m4_execution_summary.json` | 3.12.3 | 2.6.0+cu124 | CUDA 12.4 / Tesla T4 15,6 Go | GPU Kaggle ; candidat M4 gelé `v001`, release `BLOCKED`. |
| M5 | `output/kaggle_m5_execution_summary.json` | 3.12.3 | 2.6.0+cu124 | CUDA 12.4 / Tesla T4 15,6 Go | GPU Kaggle. |

## 4. Vérifications et limites

- Les 6 runs sont `6/6 VERIFIED` dans `reports/final/final_validation_report.json` (41 contrôles M0, 42 contrôles M1–M5 ; recalcul des métriques, physique, absence de test).
- Les checkpoints M1–M5 existent et sont hachés ; M0 n'a pas de checkpoint (0 paramètre, baseline de moyennes).
- Les historiques M1–M5 sont complets et suffisent à tracer les courbes train/val loss et les métriques par époque. **M0 n'a pas d'historique par époque** : toute courbe M0 serait une fabrication et doit être marquée « Historique indisponible ».
- Les métriques finales M0–M5 contiennent 66 métriques de validation (`metrics.json` 74 clés pour M1–M5 avec métriques extra) ; les métriques MLflow par époque M1–M5 permettent de recouper les courbes.
- Les batches 29–34 ne sont pas utilisés par ces historiques internes 1–28 ; le test 35–40 n'est pas accédé.
