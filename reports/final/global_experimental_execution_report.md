# Rapport global d’exécution expérimentale — CoEnergy (Phases A–N)

- Généré le : `2026-12-19T08:31:14+00:00`
- Branche : `experiment/m2-cnn1d-kaggle` ; HEAD avant commit ciblé : `5c13eaaa83340767e27a3540ea0ca04d2742a0e4`.
- Statut global : `PARTIALLY_VERIFIED_WITH_BLOCKED_PHASES` — statuts de phases : BLOCKED=2, NOT_EXECUTED=1, PARTIALLY_VERIFIED=1, VERIFIED=10.
- **Verrou protocole** : `configs/final_protocol.lock.json` SHA-256 `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` — `selected_candidate=null`, `candidate_run_ids=[]`, `release_run_ids=[]`, `test_access_authorized=false`, `historical_29_34_for_selection=false`, `human_approval_required=true`.
- **Périmètre** : split interne `configs/splits/internal_v001.json` (batches 1–28) uniquement ; batches 35–40 / test final jamais accédés ; batches 29–34 historiques non utilisés pour sélection.
- **Aucun meilleur modèle déclaré** ; tous candidats `eligible_for_selection=false`.

## Synthèse des phases

| Phase | Titre | Statut | Blocages / décisions clés |
|---|---|---|---|
| A | Cadrage, verrou de protocole et préservation Git | `VERIFIED` | Aucune modification de protocole ; gel conservé tel quel. |
| B | Remédiation MLflow/SQLite, préflight p00 v2 et pipeline données p02 v4 | `VERIFIED` | v13 bundle incomplet – corrigé en v14/v15 via --dir-mode zip |
| C | Configuration, registre, implémentation M0–M5 et contrats d’artefacts | `VERIFIED` | M5 en extension de registre sans modifier le registre de base gelé. |
| D | Exécution réelle des entraînements M0–M5 | `VERIFIED` | M0 v1 et M1 v1 échouées (tags protégés / artefacts absents) – remplacées par v2 ; M3 v3 config MLflow manquante – remplacée par v4 |
| E | Validation indépendante, MLflow SQLite et inventaire des nouveaux runs | `VERIFIED` | Aucun run incomplet accepté ; M0/M1 sans checkpoint neuronal. |
| F | Comparaison descriptive, calibration et résidus | `VERIFIED` | Aucun R² global unique ; aucun « meilleur modèle » déclaré ; sélection humaine requise. |
| G | Tuning Optuna (Phase G) | `BLOCKED` | BLOCKED_GPU_QUOTA_AND_BUDGET : coût ≈33× quota ; aucun tuning réel possible sans changement de budget/protocole et décision humaine. |
| H | Multi-seeds, Deep Ensemble et réentraînement final (Phase H) | `BLOCKED` | M3 seed44/M4 seed43–44 non exécutés (limite 2 sessions GPU simultanées / budget) ; Deep Ensemble NOT_EXECUTED_BLOCKED ; Réentraînement final BLOCKED_PROTOCOL_LOCK_NO_TUNING_SELECTION |
| I | Explicabilité Captum et SHAP (Phase I) | `PARTIALLY_VERIFIED` | 12/27 échecs v1 (gradients récurrents, shap_deep background) ; Stabilité M3/M5 non démontrée ; Anomalies numériques SHAP non interprétées ; p29 v2 non terminée au moment du rapport |
| J | Mission 2 — analyse des erreurs réelle | `VERIFIED` | Attribution M3 corrigée ; causal_claim=false ; aucun accès test. |
| K | Rapport scientifique (Phase K) | `VERIFIED` | Aucun classement valant sélection ; tous candidats non éligibles. |
| L | Diagnostics scientifiques et rapport de reproductibilité | `VERIFIED` | Aucune contrainte physique supplémentaire validée ; séparation stricte des références historiques. |
| M | Tests, Ruff, validation statique des notebooks et contrôle protocole (Phase M) | `VERIFIED` | Ne pas présenter les 486/502 tests historiques comme résultats de cette mission ; utiliser uniquement le nouveau JUnit final. |
| N | Audit Git, staging ciblé et commit (Phase N) | `NOT_EXECUTED` | Aucun git add . ; aucun reset --hard/clean/amend ; aucun push forcé ; rapport d’état Git restant fourni. |

## Détail par phase

### Phase A — Cadrage, verrou de protocole et préservation Git

**Statut** : `VERIFIED`

**Objectif** : Fixer le périmètre (split interne 1–28 uniquement), le verrou humain et les interdictions (batches 35–40, 29–34 pour sélection, secrets, réécriture d'historique).

**Actions** :
- Vérification et conservation de `configs/final_protocol.lock.json` (SHA-256 7c4224b6…): selected_candidate=null, candidate_run_ids=[], release_run_ids=[], test_access_authorized=false, historical_29_34_for_selection=false, human_approval_required=true.
- Vérification du split `configs/splits/internal_v001.json` (SHA-256 f25df013…, manifeste c3f6d56e…, normalisation db16ab5c…).
- Lecture des preuves archivées et distinction stricte local_cpu (M0/M1) / Kaggle GPU (M2–M5) / historique 29–34 / aucun test final.

**Fichiers** : `configs/final_protocol.lock.json`, `configs/splits/internal_v001.json`, `docs/protocols/coenergy_final_protocol.md`, `docs/decisions/physics_informed_decision_v001.md`

**Commandes** : `scripts/check_final_protocol.py --lock configs/final_protocol.lock.json`

**Résultats** :
- Verrou intact, split intact ; contrôle protocole ok=true, mlflow_accessed=false ; aucune entrée Git réinitialisée.

**Preuves** : `reports/final/protocol_check_final.json`

**Hashes SHA-256** :
- `configs/final_protocol.lock.json` : `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`
- `configs/splits/internal_v001.json` : `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6`
- `docs/protocols/coenergy_final_protocol.md` : `bb8c1dbb775cf73218dc942ba9518677a1d5b5f494ef378e0de6be2b8d3aeb41`
- `docs/decisions/physics_informed_decision_v001.md` : `f1dc557cb93b2739fc4f6991b36593f9fb9033a4a380fd3f3835c8069a2d271b`

**Durée** : vérifications ponctuelles — **Ressources** : CPU local, lecture seule

**Décisions** :
- Aucune modification de protocole ; gel conservé tel quel.

### Phase B — Remédiation MLflow/SQLite, préflight p00 v2 et pipeline données p02 v4

**Statut** : `VERIFIED`

**Objectif** : Fiabiliser MLflow/SQLite, vérifier l'environnement Kaggle réel et reconstruire le pipeline de données interne 1–28.

**Actions** :
- Remédiation MLflow : backend `sqlite:///…/mlflow.db`, artefacts disque `mlartifacts/` ; préflight p00 v2 `ok=true`, `backend=sqlite`, `test_used=false`, `historical_runs_modified=false`.
- Pipeline p02 v4 : empreinte dataset 577b8fa1…, batch1 forme (50000,2,240), normalisation train-only, split interne 1–28.
- Bundle code Kaggle privé v15 vérifié (187 fichiers, manifeste d7b05f67…) après incident v13 incomplet.

**Fichiers** : `configs/mlflow.yaml`, `src/coenergy/tracking.py`, `scripts/mlflow_preflight.py`, `reports/kaggle/raw/p00_coenergy-p00-kaggle-preflight_final/`, `reports/kaggle/raw/p02_coenergy-p02-kaggle-pipeline_final/`

**Commandes** : `kaggle kernels push/status/logs/output (kernels p00 v2, p02 v4)`

**Résultats** :
- p00 v2 COMPLETE/VERIFIED (mlflow_preflight.db SHA-256 2b1ddb61…)
- p02 v4 COMPLETE/VERIFIED (fingerprint 577b8fa1…, test_batches_accessed=false)

**Preuves** : `reports/kaggle/raw/p00_coenergy-p00-kaggle-preflight_final/output/kaggle_preflight_report.json`, `reports/kaggle/quota_observation_2026-12-19.json`

**Hashes SHA-256** :
- `reports/kaggle/raw/p00_coenergy-p00-kaggle-preflight_final/output/kaggle_preflight_report.json` : `567f201c88330bcd38c88d5b12a445175363045b4e087264a29e81d358f52285`
- `reports/kaggle/raw/p02_coenergy-p02-kaggle-pipeline_final/output/kaggle_pipeline_report.json` : `41aa9eee8bbcd303bab6b3dd267ec4d36105cf7a3c0e013bc0fc61c7ad1e0760`

**Durée** : préflight ~105 s ; pipeline ~173,9 s (Kaggles) — **Ressources** : Kaggle T4 / 4 vCPU / ~33,7 GB RAM

**Blocages** :
- v13 bundle incomplet – corrigé en v14/v15 via --dir-mode zip

**Décisions** :
- SQLite + mlartifacts/ retenus comme store de référence.

### Phase C — Configuration, registre, implémentation M0–M5 et contrats d’artefacts

**Statut** : `VERIFIED`

**Objectif** : Définir et implémenter les six modèles et les contrats d'artefacts/publication reproductibles sur le split interne.

**Actions** :
- Configs M0–M5 : normalisation train-only, AdamW lr 0.001 wd 1e-4, 100 epochs, patience 12, grad clip 1.0, ReduceLROnPlateau 0.5/3, SmoothL1 beta 1.0, poids HLC 1/Hb 1/CDT 2.
- Architectures : M0 moyenne ; M1 MLP 30→64→32 ; M2 CNN1D [32,64,128] kernels [7,5,3] ; M3 GRU hidden 64 ; M4 CNN1D [32] kernel [5] + GRU hidden 64 ; M5 LSTM hidden 64 via extension registre (régistre de base inchangé sha 81cd6e80…).
- Contrats d'artefacts v2, publication MLflow, garde-fou test final, dataloader NTC/NCT et normalisation persistée avec hash.

**Fichiers** : `configs/models/m0_mean_baseline_internal_v001.yaml`, `configs/models/m1_mlp_internal_v001.yaml`, `configs/models/m2_cnn1d_internal_v001.yaml`, `configs/models/m3_gru.yaml`, `configs/models/m4_cnn_gru.yaml`, `configs/models/m5_lstm.yaml`, `configs/model_registry_extensions/m5_lstm.toml`, `src/coenergy/models/`, `src/coenergy/training/`

**Commandes** : `pytest` ; `Ruff`

**Résultats** :
- Code M0–M5 et contrats validés par la suite de tests (504 passed) et Ruff All checks passed.

**Preuves** : `reports/final/junit_mission_2026-12-19_final.xml`, `reports/final/ruff_check_final.txt`

**Hashes SHA-256** :
- `configs/models/m0_mean_baseline_internal_v001.yaml` : `8f7a519ba2dc27300d09aa6086dc503544250c27d97b08f0729724164c3bd3d5`
- `configs/models/m1_mlp_internal_v001.yaml` : `2ba465bcad5954d14556561ebdc0c8ec27ed91cfef85ce9c560f3220d0d76ee1`
- `configs/models/m2_cnn1d_internal_v001.yaml` : `829fcbd0adc31b8a75952d25cbe23340f79a9a8a2dfac3f7d502060acbf5962f`
- `configs/models/m3_gru.yaml` : `070e683e59846bbcb6dbbabee6b201ee42b186f860aced214f9f87a4fe9c0b89`
- `configs/models/m4_cnn_gru.yaml` : `ba9a52e1df211d4fd077b1d0fe6c754fd0cfddbf0a5a07819c2e1a31dc2e33e6`
- `configs/models/m5_lstm.yaml` : `2b00fb2b239f338fa4ae1ffc16b7f644274439692bddd32c33b645e57d4fcaf6`
- `configs/model_registry_extensions/m5_lstm.toml` : `f65fe7f406c5690876ae328a8be30816a73a9617072936d63a214d6333bc29d6`
- `configs/model_registry.toml` : `81cd6e8000e087edc7c28cc37659d893df008b44d41c67921cc6c958e94e6fda`

**Durée** : phase de développement — **Ressources** : CPU local

**Décisions** :
- M5 en extension de registre sans modifier le registre de base gelé.

### Phase D — Exécution réelle des entraînements M0–M5

**Statut** : `VERIFIED`

**Objectif** : Exécuter réellement les six runs sur le split interne 1–28 et archiver logs, sorties, checkpoints et bases SQLite.

**Actions** :
- M0 v2 (p25) et M1 v2 (p28) : attribution retenue local_cpu (CPU sans GPU) conformément à la correction utilisateur ; preuves archivées montrant des kernels Kaggle CPU et device=cpu.
- M2 v1 (p27), M3 v4 (p15), M4 v1 (p16), M5 v1 (p17) : exécutions Kaggle réelles GPU Tesla T4.
- Téléchargement des sorties, logs, SQLite et artefacts ; archivage sous reports/kaggle/raw/.

**Fichiers** : `reports/kaggle/raw/p25_m0_v2/`, `reports/kaggle/raw/p28_m1_v2/`, `reports/kaggle/raw/p27_m2_cnn1d_v1/`, `reports/kaggle/raw/p15_m3_v4_complete/`, `reports/kaggle/raw/p16_m4_cnngru_v1/`, `reports/kaggle/raw/p17_m5_lstm_v1/`

**Commandes** : `kaggle kernels push/status/logs/output` ; `python /tmp/opencode/verify_all_runs.py`

**Résultats** :
- 6/6 runs COMPLETE ; checkpoints et prédictions archivés ; coquille M2 de boîtier notebook=coenergy_m4_cnn1d_gru_kaggle documentée sans réécriture rétroactive.

| Modèle | Run ID | Contexte | Best epoch | Best val loss | Durée (s) | Checkpoint best sha256 |
|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | local_cpu | None | None | 73.497765329 | — |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | local_cpu | 100 | 1.2288085520608085 | 883.4097174110001 | 38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | kaggle_gpu | 83 | 1.00758843194076 | 7604.019563117 | 921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549 |
| M3 | 6a1a98273fd647479506680ffdc408e9 | kaggle_gpu | 98 | 0.8031288111652647 | 9395.935619740001 | c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8 |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | kaggle_gpu | 95 | 0.7505161259446825 | 10665.230401728 | 0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72 |
| M5 | d3cb2752452940199829214975909c57 | kaggle_gpu | 98 | 0.7841099004438945 | 9544.107049101001 | 3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370 |

**Preuves** : `reports/kaggle/execution_inventory.json`, `reports/final/new_runs_inventory.json`

**Hashes SHA-256** :
- `reports/kaggle/execution_inventory.json` : `19af1d0eaa351ab44284b45f39aea4f7f183d3b73390a0a7fe8a662b3f65dccb`
- `reports/final/new_runs_inventory.json` : `cbceff8c61f918783946cdf1a7e911db0c04b883042f82c51daf2ab80ec11a0e`

**Durée** : M0 73,50 s ; M1 883,41 s ; M2 7604,02 s ; M3 9395,94 s ; M4 10665,23 s ; M5 9544,11 s — **Ressources** : M0/M1 CPU sans GPU ; M2–M5 Tesla T4 15,6 GB / 4 vCPU / ~33,7 GB RAM

**Blocages** :
- M0 v1 et M1 v1 échouées (tags protégés / artefacts absents) – remplacées par v2
- M3 v3 config MLflow manquante – remplacée par v4

**Décisions** :
- Conserver les échecs et coquilles dans les rapports ; aucun résultat non vérifié présenté comme valide.

### Phase E — Validation indépendante, MLflow SQLite et inventaire des nouveaux runs

**Statut** : `VERIFIED`

**Objectif** : Vérifier indépendamment prédictions, métriques, identité physique, hashes, SQLite et publication pour M0–M5.

**Actions** :
- Recalcul des 66 métriques par run depuis validation_predictions.csv ; contrôles positivité, cohérence HLC, manifeste, publication, hashes, SQLite.
- Validation des bases MLflow SQLite (backend sqlite, artefacts mlartifacts/) et inventaire des 6 runs.

**Fichiers** : `reports/final/final_validation_report.{json,md}`, `reports/final/mlflow_sqlite_validation_report.{json,md}`, `reports/final/new_runs_inventory.{json,md}`

**Commandes** : `python /tmp/opencode/verify_all_runs.py`

**Résultats** :
- 6/6 VERIFIED, 0 échec ; delta max métriques ≤ 8,3e-10 ; identité HLC max 1,526e-05 ; mlflow_sqlite.sha256_matches_summary=True 6/6.

**Preuves** : `reports/final/final_validation_report.json`, `reports/final/mlflow_sqlite_validation_report.json`, `reports/final/new_runs_inventory.json`

**Hashes SHA-256** :
- `reports/final/final_validation_report.json` : `eb167987d1f08f24464a24a4c208ad925071b07e0bd96321ab52ad6eda064857`
- `reports/final/mlflow_sqlite_validation_report.json` : `79496d6e2299a016a1edb65e2bef76157056e22c809bfbd6aa057ac9c30404b3`
- `reports/final/new_runs_inventory.json` : `cbceff8c61f918783946cdf1a7e911db0c04b883042f82c51daf2ab80ec11a0e`

**Durée** : validation post-exécution — **Ressources** : CPU local

**Décisions** :
- Aucun run incomplet accepté ; M0/M1 sans checkpoint neuronal.

### Phase F — Comparaison descriptive, calibration et résidus

**Statut** : `VERIFIED`

**Objectif** : Produire une comparaison descriptive M0–M5 sans score global ni sélection, et des analyses de résidus/calibration sur validation interne.

**Actions** :
- Génération de `final_comparison` en mode `--descriptive-only --execute` (candidats split interne 1–28, tous non éligibles).
- Analyse calibration/résidus M0–M5 : queues, déciles, pente OLS, décomposition de variance HLC_mit/HLC_ext/2cov ; figures.

**Fichiers** : `reports/final_comparison/final_comparison.{json,md}`, `reports/final_comparison/candidates_m0_m5_seed42.json`, `reports/final/calibration/M*/`, `reports/final/figures/`

**Commandes** : `scripts/build_final_comparison.py --descriptive-only --execute` ; `scripts/report_residual_calibration.py`

**Résultats** :
- Comparaison descriptive produite ; 6/6 candidats eligible_for_selection=false ; calibration/résidus complets (aucun calibrateur post-hoc ajusté).

**Preuves** : `reports/final_comparison/final_comparison.json`, `reports/final/calibration/M4/calibration_summary.json`

**Hashes SHA-256** :
- `reports/final_comparison/final_comparison.json` : `ffa9786dfec78049858142e1e07a0364d4dde44ad67e27704d1bb27f447f7ca8`
- `reports/final/calibration/M0/calibration_summary.json` : `ed5480d7c403dc5030b6ba56b849434a4163ce3fbdddecad17ff733fe9beaa50`
- `reports/final/calibration/M1/calibration_summary.json` : `7d19f500e92534de50850d2ae98c59a40334b30d52f4efa9660004987947330a`
- `reports/final/calibration/M2/calibration_summary.json` : `7ecb7477d5897a9ba3dd0a266a5de23298966948fc0376e6a994e8aca08701b6`
- `reports/final/calibration/M3/calibration_summary.json` : `0713bfd1815d9e7675ee79bf8d416a35a9ff35af704cf338eb268488dd3dafa7`
- `reports/final/calibration/M4/calibration_summary.json` : `7b41a6ce0279619e01463e2aa782c3069a1cd58d7d1acaa9ac89f71659b1ad5a`
- `reports/final/calibration/M5/calibration_summary.json` : `e6d01a5af2864030e0345ac0ffae391fbdccdf5c63dd048d6f0d655530bd1a03`

**Durée** : analyse locale — **Ressources** : CPU local, lecture des prédictions archivées

**Décisions** :
- Aucun R² global unique ; aucun « meilleur modèle » déclaré ; sélection humaine requise.

### Phase G — Tuning Optuna (Phase G)

**Statut** : `BLOCKED`

**Objectif** : Exécuter une étude Optuna réelle (20 trials × 6 cibles × 5 folds × 30 epochs, M3/M4) sur le split interne.

**Actions** :
- Chiffrage du coût à partir des epochs mesurées ; relevé quota Kaggle ; dry-run des plans ; décision de non-exécution faute de quota.
- Aucun pilote non conforme lancé, aucune base Optuna créée.

**Fichiers** : `configs/tuning/gru_v001.yaml`, `configs/tuning/cnn_gru_v001.yaml`, `reports/tuning/optuna_feasibility_report.{json,md}`, `reports/tuning/optuna_*_plan_dry_run.json`

**Commandes** : `scripts/run_optuna_study.py --dry-run` ; `kaggle quota`

**Résultats** :
- Statut BLOCKED_GPU_QUOTA_AND_BUDGET ; coût complet 1002.151 h GPU (M3 469.355 h + M4 532.796 h) vs quota 30 h / solde 29,68 h.
- Ratio ≈ 33,4× plafond / 33,8× solde ; même 1 trial × 1 cible coûte ~3,91 h (M3) ou ~4,44 h (M4).

**Preuves** : `reports/tuning/optuna_feasibility_report.json`, `reports/kaggle/quota_observation_2026-12-19.json`

**Hashes SHA-256** :
- `reports/tuning/optuna_feasibility_report.json` : `48899959969974ca4713d50a12d51bcbc2cff03e3a4eef0e2464ecc1fe72e37f`
- `reports/kaggle/quota_observation_2026-12-19.json` : `a3efd25b2d753f9767b7cc8ca962f3bba05b06094c9df2309ffb17cc609dba47`

**Durée** : chiffrage/analyse locale — **Ressources** : aucun GPU consommé par Phase G

**Blocages** :
- BLOCKED_GPU_QUOTA_AND_BUDGET : coût ≈33× quota ; aucun tuning réel possible sans changement de budget/protocole et décision humaine.

**Décisions** :
- Aucun run Optuna partiel non conforme ; blocage documenté avec preuves de quota.

### Phase H — Multi-seeds, Deep Ensemble et réentraînement final (Phase H)

**Statut** : `BLOCKED`

**Objectif** : Évaluer la dispersion inter-seeds (42/43/44), les ensembles profonds et le réentraînement final.

**Actions** :
- Préparation et dry-run des plans multi-seeds ; push M3 seed43 (kernel coenergy-m3-gru-seed43-kaggle-v1 v1) ; push M4 seed43 refusé par l’API Kaggle (Maximum batch GPU session count of 2 reached.) ; M3 seed44 et M4 seed44 non poussés.
- Deep Ensemble : bloqué faute de prédictions multi-seeds vérifiées ; réentraînement final bloqué par verrou (selected_candidate=null, test_access_authorized=false, pas de tuning).

**Fichiers** : `configs/protocols/multiseed_v001.yaml`, `configs/protocols/deep_ensemble_v001.yaml`, `reports/final/multiseed_and_retraining_block_report.{json,md}`, `reports/kaggle/raw/p30_m3_seed43_v1/`

**Commandes** : `kaggle kernels push/status (M3 seed43)` ; `kaggle quota`

**Résultats** :
- M3 seed43 statut kernel courant : boulbebabouchelliga/coenergy-m3-gru-seed43-kaggle-v1 has status "KernelWorkerStatus.RUNNING" ; aucun résultat multi-seed vérifié (`multi_seed_metrics_available=false`).
- Quota GPU ré-interrogé 2026-12-19T08:12:05Z : 0,32 h utilisé / 29,68 h restant / 30,00 h total (refresh 2026-12-26T00:00:00Z).

**Preuves** : `reports/final/multiseed_and_retraining_block_report.json`, `reports/kaggle/quota_observation_2026-12-19.json`, `reports/kaggle/raw/p30_m3_seed43_v1/status.log`

**Hashes SHA-256** :
- `reports/final/multiseed_and_retraining_block_report.json` : `64ec1a77ab1df56e8bdf3dbcec2b8811078d44106c51b99edaf6cc416b52dd84`
- `reports/kaggle/quota_observation_2026-12-19.json` : `a3efd25b2d753f9767b7cc8ca962f3bba05b06094c9df2309ffb17cc609dba47`

**Durée** : M3 seed43 en cours (~2,6 h estimées) — **Ressources** : M3 seed43 : Tesla T4 ; échecs de push sans kernel créé

**Blocages** :
- M3 seed44/M4 seed43–44 non exécutés (limite 2 sessions GPU simultanées / budget)
- Deep Ensemble NOT_EXECUTED_BLOCKED
- Réentraînement final BLOCKED_PROTOCOL_LOCK_NO_TUNING_SELECTION

**Décisions** :
- Aucun résultat seed43 déclaré avant récupération et hachage ; aucun membre d’ensemble artificiel.

### Phase I — Explicabilité Captum et SHAP (Phase I)

**Statut** : `PARTIALLY_VERIFIED`

**Objectif** : Exécuter une campagne d'explicabilité réelle (Captum/SHAP) sur M3/M4/M5 et évaluer la stabilité des attributions.

**Actions** :
- Campagne p29 v1 réelle (`p5_real_models_m3_m4_m5_v001`, sample 8, seed 42, fenêtre 10, 6 cibles, 9 méthodes × 3 modèles = 27 tentatives).
- 15 succès / 12 échecs : gradients Captum et shap_gradient échouent (cudnn RNN backward in training mode), shap_deep échoue (background requis) ; stabilité M3/M5 FAILED.
- Relance p29 v2 (notebook patché device=cpu, push version 2) : statut courant boulbebabouchelliga/coenergy-explainability-kaggle-v1/2 has status "KernelWorkerStatus.RUNNING" ; résultats non confirmés avant récupération/hachage.

**Fichiers** : `configs/explainability/p5_real_models_v001.yaml`, `reports/explainability/p5_real_models_m3_m4_m5_v001/`, `reports/kaggle/raw/p29_explainability_v1/`, `reports/kaggle/raw/p29_explainability_v2/`

**Commandes** : `python scripts/run_explainability_campaign.py … --device cpu --execute` ; `kaggle kernels push/status (p29 v1, v2)`

**Résultats** :
- v1 COMPLETE avec 15 succès / 12 échecs ; 851 fichiers inventoriés ; anomalies numériques shap_kernel M3 tau_n (~1,93e14) et M5 HLC_mit (~5,18e14) signalées.
- v2 statut courant : boulbebabouchelliga/coenergy-explainability-kaggle-v1/2 has status "KernelWorkerStatus.RUNNING" (aucun résultat v2 déclaré).

**Preuves** : `reports/explainability/p5_real_models_m3_m4_m5_v001/kaggle_explainability_summary.json`

**Hashes SHA-256** :
- `reports/explainability/p5_real_models_m3_m4_m5_v001/kaggle_explainability_summary.json` : `edb63855925b6ae4fdcf365ebdc32f23e3a2eb801f8b758924e7ba8dbdee2191`

**Durée** : p29 v1 964,49 s ; p29 v2 en cours (CPU, timeout 7200 s) — **Ressources** : p29 v1 Tesla T4 (environnement torch 2.11/cuda 13) ; p29 v2 CPU

**Blocages** :
- 12/27 échecs v1 (gradients récurrents, shap_deep background)
- Stabilité M3/M5 non démontrée
- Anomalies numériques SHAP non interprétées
- p29 v2 non terminée au moment du rapport

**Décisions** :
- Conserver les 12 échecs sans les masquer ; aucune conclusion causale ; attendre vérification v2.

### Phase J — Mission 2 — analyse des erreurs réelle

**Statut** : `VERIFIED`

**Objectif** : Réaliser une analyse d'erreurs réelle sur table analytique 140 000 lignes issues des prédictions M3, avec correction d'attribution.

**Actions** :
- Correction des échecs v1–v5 puis exécution réelle v6 (kernel coenergy-mission2-error-analysis-v1 v6) : table 140 000 × 44, clé (batch_id,row), fit 1–22 / eval 23–28, modèles mean_baseline/ridge/hist_gradient_boosting.
- Correction d'attribution : modèle analysé M3 GRU (run 6a1a9827…, checkpoint c59f0ce…), pas M4 ; README et schéma corrigés, sorties Kaggle hachées non modifiées.

**Fichiers** : `reports/mission2/`, `reports/kaggle/raw/p23_mission2_v6/`, `scripts/run_mission2_analysis.py`

**Commandes** : `kaggle kernels push/status/logs/output (p23 v6)`

**Résultats** :
- v6 COMPLETE (MISSION2_RC 0, 63,84 s) ; 0 doublon/manquant ; cohérence HLC max 1,526e-05 ; HGB abs_error HLC MAE 12,8071/R² 0,0377 ; HLC_ext MAE 5,3704/R² 0,2371.
- Échecs historiques v1–v5 conservés dans les rapports.

**Preuves** : `reports/mission2/mission2_report.json`, `reports/mission2/mission2_report.md`

**Hashes SHA-256** :
- `reports/mission2/mission2_report.json` : `7157bc9caca33f06efaac415e0f92336956de08b2286d499ddf995a51b6e77ee`
- `reports/mission2/mission2_report.md` : `36205a331a4374b37cabb8573f869cc5ed5c47cec2f256a3523fd7407ae92c67`

**Durée** : 63,84 s (v6) — **Ressources** : Kaggle kernel (CPU/GPU non requis)

**Décisions** :
- Attribution M3 corrigée ; causal_claim=false ; aucun accès test.

### Phase K — Rapport scientifique (Phase K)

**Statut** : `VERIFIED`

**Objectif** : Rédiger le rapport scientifique en 22 sections obligatoires avec traçabilité split/run et sans mélange des périmètres.

**Actions** :
- Rédaction de `reports/final/scientific_report.{md,json}` en 22 sections : objectif, protocole, données/limites, architectures, paramètres, environnement, entraînement, reproductibilité, résultats par cible, comparaison, multi-seeds, tuning, validation physique, résidus/calibration, Captum, SHAP, Mission 2, limites, risques, recommandations, inventaire, décisions de sélection.
- Chaque tableau identifie le split et le run source ; aucun meilleur modèle déclaré.

**Fichiers** : `reports/final/scientific_report.md`, `reports/final/scientific_report.json`

**Commandes** : `python /tmp/opencode/build_scientific_report.py`

**Résultats** :
- Rapport 22 sections généré, toutes sources JSON hachées ; limites et blocages explicites.

**Preuves** : `reports/final/scientific_report.json`, `reports/final/scientific_report.md`

**Hashes SHA-256** :
- `reports/final/scientific_report.json` : `546f978afbaed7116499940cb6ebb5bf7c205e3a8c0ad32888fe5b9fde4cb796`
- `reports/final/scientific_report.md` : `c732ff2c501c08504de485af0389d618d4513a420d9848ee4b518e51218bffec`

**Durée** : rédaction locale — **Ressources** : CPU local

**Décisions** :
- Aucun classement valant sélection ; tous candidats non éligibles.

### Phase L — Diagnostics scientifiques et rapport de reproductibilité

**Statut** : `VERIFIED`

**Objectif** : Documenter les hypothèses falsifiables, l'analyse HLC_mit et la reproductibilité complète de la mission.

**Actions** :
- Hypothèses H1–H5 documentées (`science_diagnostic`) ; H5 tranchée `decided_no_extra_constraint` ; analyse HLC_mit séparée de toute référence historique.
- Rapport de reproductibilité : environnements, seeds, split/normalisation, configurations, artefacts, SQLite, tests, Ruff, validation statique, protocole, limites.

**Fichiers** : `reports/analysis/science_diagnostic.{json,md}`, `reports/analysis/hlc_mit_analysis.{json,md}`, `reports/final/reproducibility_report.{json,md}`

**Commandes** : `scripts/build_science_diagnostic.py` ; `scripts/analyze_hlc_mit.py` ; `python /tmp/opencode/build_repro_report.py`

**Résultats** :
- 5 hypothèses documentées ; aucune conclusion causale ; rapport de reproductibilité complet.

**Preuves** : `reports/analysis/science_diagnostic.json`, `reports/analysis/hlc_mit_analysis.json`, `reports/final/reproducibility_report.json`

**Hashes SHA-256** :
- `reports/analysis/science_diagnostic.json` : `8a358617f42ad7ee1b866cbdc45ce22b4b93968d63a480cb12f3135feaec8834`
- `reports/analysis/hlc_mit_analysis.json` : `2c2b186819b344cbde57be749575be7b0b028a91ab2bc13a318c1e2947f8d4fd`
- `reports/final/reproducibility_report.json` : `60f99650b38d788987e7db9664f5175c3d1ac49d76e865277c4337743c10b9a2`

**Durée** : analyse locale — **Ressources** : CPU local

**Décisions** :
- Aucune contrainte physique supplémentaire validée ; séparation stricte des références historiques.

### Phase M — Tests, Ruff, validation statique des notebooks et contrôle protocole (Phase M)

**Statut** : `VERIFIED`

**Objectif** : Relancer la suite complète pertinente, le lint et les validations statiques sans écraser les preuves antérieures.

**Actions** :
- Ruff `src tests scripts` corrigé jusqu'à 0 erreur (29 corrections manuelles + --fix sûr).
- Pytest complet avec nouveau JUnit sans écraser les anciens ; validation statique 28/28 notebooks ; contrôle protocole.

**Fichiers** : `reports/final/junit_mission_2026-12-19_final.xml`, `reports/final/ruff_check_final.txt`, `reports/final/protocol_check_final.json`, `reports/audits/kaggle_notebooks/static_validation_mission_2026-12-19.{json,md}`

**Commandes** : `.venv/bin/ruff check src tests scripts` ; `.venv/bin/python -m pytest -q --junitxml=reports/final/junit_mission_2026-12-19_final.xml` ; `.venv/bin/python scripts/check_final_protocol.py --lock configs/final_protocol.lock.json`

**Résultats** :
- Ruff All checks passed! ; Pytest 504 passed, 0 échec/erreur/ignoré (224,04 s) ; JUnit final sha 13c4bd08… ; JUnit antérieurs conservés.
- Validation statique 28/28 valides (23 notebooks projet + 5 variantes), 162 cellules, 0 sortie embarquée, 0 execution_count non nul, 0 référence batches 35–40.
- Protocole ok=true, mlflow_accessed=false.

**Preuves** : `reports/final/junit_mission_2026-12-19_final.xml`, `reports/final/ruff_check_final.txt`, `reports/final/protocol_check_final.json`, `reports/audits/kaggle_notebooks/static_validation_mission_2026-12-19.json`

**Hashes SHA-256** :
- `reports/final/junit_mission_2026-12-19_final.xml` : `13c4bd088ba27a92923f7dd5c96c93517a3cb03ecf296c068783f32361a930fd`
- `reports/final/ruff_check_final.txt` : `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18`
- `reports/final/protocol_check_final.json` : `c6eb9ef3a02570daa27770765f5f588a20d2274580703825540d1fe6fc57d9ea`
- `reports/audits/kaggle_notebooks/static_validation_mission_2026-12-19.json` : `37e186116e78dcef202006d2b89d09b1450431ced1cc38db4da163615c23f8f4`

**Durée** : pytest 224,04 s ; Ruff et validation statique ponctuels — **Ressources** : CPU local

**Décisions** :
- Ne pas présenter les 486/502 tests historiques comme résultats de cette mission ; utiliser uniquement le nouveau JUnit final.

### Phase N — Audit Git, staging ciblé et commit (Phase N)

**Statut** : `NOT_EXECUTED`

**Objectif** : Auditer les modifications, exclure les preuves volumineuses/binaires/secrets et créer un commit ciblé sans push forcé.

**Actions** :
- Audit des 25 fichiers suivis modifiés et des non-suivis hors reports/kaggle/raw (316 Mo exclus) ; staging explicite fichier par fichier ; vérification du diff stagé et absence de secrets.
- Exclusion de reports/kaggle/raw, binaires lourds (.pt/.parquet/.db/.log), rapports de runs hexadécimaux, archives .patch non revues.
- Commit ciblé sur la branche experiment/m2-cnn1d-kaggle, sans push.

**Fichiers** : `reports/final/git_commit_report.{md,json}`

**Commandes** : `git status --porcelain -uall` ; `git add <liste explicite>` ; `git diff --cached --stat` ; `git commit -m "…"`

**Résultats** :
- Commit ciblé à effectuer après examen du staging ; voir `reports/final/git_commit_report.{md,json}`.

**Durée** : audit/staging — **Ressources** : CPU local

**Décisions** :
- Aucun git add . ; aucun reset --hard/clean/amend ; aucun push forcé ; rapport d’état Git restant fourni.

## Inventaire des nouveaux runs M0–M5

| Modèle | Nom | Run ID | Contexte | Device | Statut | Config | Preuves | SQLite mlflow.db sha256 | Checkpoint best sha256 |
|---|---|---|---|---|---|---|---|---|---|
| M0 | M0_MeanBaseline | `5e5bfd62a8b4432eaba8b047656ee783` | local_cpu | cpu | `VERIFIED` | `configs/models/m0_mean_baseline_internal_v001.yaml` | `reports/kaggle/raw/p25_m0_v2` | `46fea509f5ed73261334a5852ba44b56c0e78a87f3b1025096c0ef6030590cd7` | `None` |
| M1 | M1_MLP | `39d01d12caed4b8f98d56cd0841e1875` | local_cpu | cpu | `VERIFIED` | `configs/models/m1_mlp_internal_v001.yaml` | `reports/kaggle/raw/p28_m1_v2` | `4ed6043d37f281a92c4a90e77dbf9c36e077b4375e3641a0120b2a496efe0243` | `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` |
| M2 | M2_CNN1D | `229e22fcdfa246c2b6e0b52cab2a1cca` | kaggle_gpu | cuda | `VERIFIED` | `configs/models/m2_cnn1d_internal_v001.yaml` | `reports/kaggle/raw/p27_m2_cnn1d_v1` | `a614a9cef18d01194de560a9a8aefb91177c1c89d8ef5d7bd681faf315a6060c` | `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` |
| M3 | M3_GRU | `6a1a98273fd647479506680ffdc408e9` | kaggle_gpu | cuda | `VERIFIED` | `configs/models/m3_gru.yaml` | `reports/kaggle/raw/p15_m3_v4_complete` | `629246b25212a6c239c17f229b3556b9e9a18a397b8eba918cb1c41b2cbd2b0d` | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` |
| M4 | M4_CNNGru | `381c3194a2ab4888a0fabe1de1938e45` | kaggle_gpu | cuda | `VERIFIED` | `configs/models/m4_cnn_gru.yaml` | `reports/kaggle/raw/p16_m4_cnngru_v1` | `abd3532b7b73e6051c8233a11fe9005e4613e82c6be45dfddfbcc9446cf04995` | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` |
| M5 | M5_LSTM | `d3cb2752452940199829214975909c57` | kaggle_gpu | cuda | `VERIFIED` | `configs/models/m5_lstm.yaml` | `reports/kaggle/raw/p17_m5_lstm_v1` | `a5e5a8ae8c22cb36269d54cc4f8efb537e7c3068ea26ecbac7c81e638cd942b8` | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` |

## Validation MLflow SQLite et protocole

- Validation SQLite : `reports/final/mlflow_sqlite_validation_report.{json,md}` — backend sqlite, artefacts `mlartifacts/`, 6/6 runs intègres, préflight p00 v2 sha `2b1ddb61…`, `test_used=false`, `historical_runs_modified=false`.
- Validation indépendante : `reports/final/final_validation_report.{json,md}` — 6/6 VERIFIED, delta métriques max ≤ 8,3e-10, identité HLC max 1,526e-05.
- Inventaire nouveaux runs : `reports/final/new_runs_inventory.{json,md}`.

## Explicabilité Captum/SHAP et Mission 2

- Captum/SHAP p29 v1 : 15/27 succès, 12/27 échecs (gradients récurrents cudnn training mode, shap_deep background requis), stabilité M3/M5 FAILED, anomalies numériques shap_kernel signalées ; p29 v2 statut courant `boulbebabouchelliga/coenergy-explainability-kaggle-v1/2 has status "KernelWorkerStatus.RUNNING"` ; preuves `reports/explainability/p5_real_models_m3_m4_m5_v001/`.
- Mission 2 v6 : 140 000 × 44, fit 1–22 / eval 23–28, HGB abs_error HLC MAE 12,8071 / R² 0,0377 ; modèle analysé M3 GRU (run 6a1a9827…), correction d’attribution appliquée ; preuves `reports/mission2/`.

## Comparatif, reproductibilité, validation finale et commit

- Comparatif descriptif M0–M5 : `reports/final_comparison/final_comparison.{json,md}` ; 6/6 candidats non éligibles.
- Rapport de reproductibilité : `reports/final/reproducibility_report.{json,md}`.
- Rapport scientifique Phase K (22 sections) : `reports/final/scientific_report.{json,md}`.
- Rapport de commit Phase N : `reports/final/git_commit_report.{json,md}` (à générer après commit).

## Blocages globaux

- Phase G Optuna : BLOCKED_GPU_QUOTA_AND_BUDGET (~1 002 h GPU vs 29,68 h restantes).
- Phase H multi-seeds : M3 seed43 en cours ; M3 seed44/M4 seed43–44 non exécutés (limite sessions/budget) ; Deep Ensemble et réentraînement final bloqués.
- Phase I explicabilité : v1 partielle (15/27, stabilité M3/M5 FAILED) ; v2 encore en cours ; anomalies numériques SHAP non interprétées.
- Test final batches 35–40 : jamais accédé, test_access_authorized=false.

## Limites

- Aucun résultat de test final/externe ; résultats descriptifs sur validation interne 1–28 uniquement.
- Notebook exécuté __notebook__.ipynb non récupérable via CLI Kaggle (execution_count=null) ; preuves compensatoires logs/sorties/SQLite/hashes.
- Batches 29–34 historiques non utilisés pour sélection/calibration.
- M0/M1 classés local_cpu selon la correction utilisateur ; preuves archivées montrant des kernels Kaggle CPU conservées sans falsification.
- M2 conserve la coquille de boîtier coenergy_m4_cnn1d_gru_kaggle sans réécriture rétroactive.

## Preuves (SHA-256)

| Fichier | SHA-256 |
|---|---|
| `configs/final_protocol.lock.json` | `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` |
| `configs/splits/internal_v001.json` | `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6` |
| `reports/kaggle/raw/p02_coenergy-p02-kaggle-pipeline_final/output/kaggle_pipeline_report.json` | `41aa9eee8bbcd303bab6b3dd267ec4d36105cf7a3c0e013bc0fc61c7ad1e0760` |
| `reports/final/final_validation_report.json` | `eb167987d1f08f24464a24a4c208ad925071b07e0bd96321ab52ad6eda064857` |
| `reports/final/final_validation_report.md` | `f3d851babbb52fe15701d9f9f61c0cbe77efc4490be9afbcb2841cb0ecd287f3` |
| `reports/final/mlflow_sqlite_validation_report.json` | `79496d6e2299a016a1edb65e2bef76157056e22c809bfbd6aa057ac9c30404b3` |
| `reports/final/new_runs_inventory.json` | `cbceff8c61f918783946cdf1a7e911db0c04b883042f82c51daf2ab80ec11a0e` |
| `reports/final_comparison/final_comparison.json` | `ffa9786dfec78049858142e1e07a0364d4dde44ad67e27704d1bb27f447f7ca8` |
| `reports/final/calibration/M0/calibration_summary.json` | `ed5480d7c403dc5030b6ba56b849434a4163ce3fbdddecad17ff733fe9beaa50` |
| `reports/final/calibration/M1/calibration_summary.json` | `7d19f500e92534de50850d2ae98c59a40334b30d52f4efa9660004987947330a` |
| `reports/final/calibration/M2/calibration_summary.json` | `7ecb7477d5897a9ba3dd0a266a5de23298966948fc0376e6a994e8aca08701b6` |
| `reports/final/calibration/M3/calibration_summary.json` | `0713bfd1815d9e7675ee79bf8d416a35a9ff35af704cf338eb268488dd3dafa7` |
| `reports/final/calibration/M4/calibration_summary.json` | `7b41a6ce0279619e01463e2aa782c3069a1cd58d7d1acaa9ac89f71659b1ad5a` |
| `reports/final/calibration/M5/calibration_summary.json` | `e6d01a5af2864030e0345ac0ffae391fbdccdf5c63dd048d6f0d655530bd1a03` |
| `reports/mission2/mission2_report.json` | `7157bc9caca33f06efaac415e0f92336956de08b2286d499ddf995a51b6e77ee` |
| `reports/mission2/mission2_report.md` | `36205a331a4374b37cabb8573f869cc5ed5c47cec2f256a3523fd7407ae92c67` |
| `reports/explainability/p5_real_models_m3_m4_m5_v001/kaggle_explainability_summary.json` | `edb63855925b6ae4fdcf365ebdc32f23e3a2eb801f8b758924e7ba8dbdee2191` |
| `reports/tuning/optuna_feasibility_report.json` | `48899959969974ca4713d50a12d51bcbc2cff03e3a4eef0e2464ecc1fe72e37f` |
| `reports/final/multiseed_and_retraining_block_report.json` | `64ec1a77ab1df56e8bdf3dbcec2b8811078d44106c51b99edaf6cc416b52dd84` |
| `reports/kaggle/quota_observation_2026-12-19.json` | `a3efd25b2d753f9767b7cc8ca962f3bba05b06094c9df2309ffb17cc609dba47` |
| `reports/final/reproducibility_report.json` | `60f99650b38d788987e7db9664f5175c3d1ac49d76e865277c4337743c10b9a2` |
| `reports/final/scientific_report.json` | `546f978afbaed7116499940cb6ebb5bf7c205e3a8c0ad32888fe5b9fde4cb796` |
| `reports/final/scientific_report.md` | `c732ff2c501c08504de485af0389d618d4513a420d9848ee4b518e51218bffec` |
| `reports/final/junit_mission_2026-12-19_final.xml` | `13c4bd088ba27a92923f7dd5c96c93517a3cb03ecf296c068783f32361a930fd` |
| `reports/final/ruff_check_final.txt` | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
| `reports/final/protocol_check_final.json` | `c6eb9ef3a02570daa27770765f5f588a20d2274580703825540d1fe6fc57d9ea` |
| `reports/audits/kaggle_notebooks/static_validation_mission_2026-12-19.json` | `37e186116e78dcef202006d2b89d09b1450431ced1cc38db4da163615c23f8f4` |
| `reports/analysis/science_diagnostic.json` | `8a358617f42ad7ee1b866cbdc45ce22b4b93968d63a480cb12f3135feaec8834` |
| `reports/analysis/hlc_mit_analysis.json` | `2c2b186819b344cbde57be749575be7b0b028a91ab2bc13a318c1e2947f8d4fd` |
| `reports/kaggle/execution_inventory.json` | `19af1d0eaa351ab44284b45f39aea4f7f183d3b73390a0a7fe8a662b3f65dccb` |
| `reports/kaggle/kaggle_execution_report.md` | `b3b722f820b8ac4d2fc49922228e3f2c9abbdf27347749a850c40d863f97d0cc` |
