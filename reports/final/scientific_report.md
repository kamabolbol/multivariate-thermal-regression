# Rapport scientifique — CoEnergy (M0–M5, validation interne, explicabilité, Mission 2)

- Généré le : `2026-12-19T08:31:14+00:00`
- Périmètre : Split interne internal_v001 (batches 1–28) uniquement ; aucun accès aux batches 35–40 ni au test final ; batches 29–34 historiques non utilisés pour sélection.
- Verrou protocole : `configs/final_protocol.lock.json` SHA-256 `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` ; `selected_candidate=null`, `candidate_run_ids=[]`, `release_run_ids=[]`, `test_access_authorized=false`, `historical_29_34_for_selection=false`, `human_approval_required=true`.
- **Aucun meilleur modèle n'est déclaré** : tous les candidats sont `eligible_for_selection=false` ; comparaison strictement descriptive.
- Source des métriques : `reports/final/final_validation_report.json` (recalcul indépendant depuis `validation_predictions.csv`).

## Sommaire

1. Objectif et périmètre
2. Protocole expérimental gelé
3. Données, split et limites
4. Architectures M0–M5
5. Paramètres d'entraînement et d'évaluation
6. Environnement d'exécution
7. Entraînement et sélection de checkpoint
8. Reproductibilité et intégrité
9. Résultats par cible
10. Comparaison descriptive M0–M5
11. Multi-seeds (Phase H)
12. Tuning Optuna (Phase G)
13. Validation physique
14. Résidus et calibration descriptive
15. Explicabilité Captum réelle
16. Explicabilité SHAP réelle
17. Mission 2 — analyse des erreurs
18. Limites
19. Risques
20. Recommandations
21. Inventaire des artefacts et preuves
22. Décisions de sélection

## 1. Objectif et périmètre

- Évaluer de façon reproductible six modèles CoEnergy (M0 baseline moyenne, M1 MLP, M2 CNN1D, M3 GRU, M4 CNN1D-GRU, M5 LSTM) sur la prédiction conjointe de six cibles thermiques : HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf.
- Campagne strictement limitée au split interne 1–28 (validation interne) ; aucun accès aux batches 35–40 ni au test final ; batches 29–34 historiques jamais utilisés pour entraînement, tuning, sélection ou calibration.
- Cette phase produit un rapport scientifique descriptif, la validation indépendante M0–M5, les analyses de résidus/calibration, l'explicabilité Captum/SHAP réelle, Mission 2 et les constats de blocage Optuna/multi-seeds/réentraînement.
- Aucun meilleur modèle n'est déclaré : tous les candidats sont marqués non éligibles à la sélection (`eligible_for_selection=false`), la décision finale exige une revue humaine et le verrou reste non modifié.

## 2. Protocole expérimental gelé

- Verrou `configs/final_protocol.lock.json` SHA-256 `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` ; champs conservés : `selected_candidate=null`, `candidate_run_ids=[]`, `release_run_ids=[]`, `test_access_authorized=false`, `historical_29_34_for_selection=false`, `human_approval_required=true`.
- Contrôle `scripts/check_final_protocol.py` : `ok=true`, `mlflow_accessed=false` (preuve `reports/final/protocol_check_final.json`, SHA-256 `c6eb9ef3a02570daa27770765f5f588a20d2274580703825540d1fe6fc57d9ea`).
- Sélection de checkpoint uniquement sur la loss de validation interne ; aucun ajustement post-hoc sur la validation rapportée (`posthoc_calibration_policy=disabled_by_default`).
- Toute extrapolation causale est interdite (`causal_claim=false`) ; les attributions Captum/SHAP mesurent des sensibilités du modèle, pas des mécanismes physiques.
- Invariants préservés : positivité des sorties via softplus et reconstruction structurelle `HLC = HLC_mit + HLC_ext`.

## 3. Données, split et limites

- Dataset `boulbebabouchelliga/coenergy-development` (version 1) ; séries canoniques `(B, 2, 240)` pour T_int et U ; empreinte dataset `577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917`.
- Split `configs/splits/internal_v001.json` SHA-256 `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6` ; hash manifeste `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` ; stratégie `row_random` seed `42` ; `1260000` lignes train / `140000` lignes validation (5 000 lignes × 28 batches en validation) ; `test_batches_accessed=False`.
- Normalisation standard ajustée train-only (`ddof=0`, `epsilon=1e-8`), hash `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` ; aucun paramètre normalisation issu de la validation.
- Limites : clé de jointure opérationnelle `(batch_id,row)` non identifiant scientifique officiel ; hypothèse d'indépendance des simulations documentée ; pas de métadonnées famille/bâtiment/scénario ; aucune donnée synthétique utilisée dans cette campagne.
- Batches 29–34 : uniquement références historiques descriptives séparées (ancien manifeste `e7c64725…`) ; jamais utilisés pour l'entraînement, la sélection, le tuning ou la calibration M0–M5.

## 4. Architectures M0–M5

- M0 (`mean_baseline`) : moyenne par cible apprise sur le train interne, aucune capacité neuronale, aucun checkpoint.
- M1 (`mlp`) : 30 features extraites des séries brutes (T_int/U), couches 30→64→32, têtes Hb(2)/CDT(3), softplus, HLC reconstruit.
- M2 (`cnn1d`) : entrée NCT `(B,2,240)`, convolutions 1D canaux `[32,64,128]`, noyaux `[7,5,3]`, paddings `[3,2,1]`, pooling `[2,2,null]`, ReLU, dropout 0, 6 sorties.
- M3 (`gru`) : entrée NTC `(B,240,2)`, GRU mono-couche `hidden_size=64`, dropout 0, 6 sorties.
- M4 (`cnn_gru`) : entrée NCT, CNN1D `[32]` noyau `[5]` padding 2 puis transposition `(B,F,T)→(B,T,F)`, GRU `hidden_size=64` mono-couche, 6 sorties.
- M5 (`lstm`) : entrée NTC, LSTM mono-couche `hidden_size=64`, dropout 0, `bidirectional=false`, 6 sorties ; extension via `configs/model_registry_extensions/m5_lstm.toml`, registre de base inchangé.
- Toutes architectures M1–M5 : `output_dim=6`, `hb_dim=2`, `cdt_dim=3`, activation softplus, reconstruction `HLC = HLC_mit + HLC_ext`.

## 5. Paramètres d'entraînement et d'évaluation

- Seed 42 ; AdamW `lr=0.001`, `weight_decay=1e-4` ; 100 epochs, patience 12 ; `grad_clip=1.0` ; ReduceLROnPlateau factor 0.5 patience 3.
- Perte SmoothL1 (`beta=1.0`) avec poids `HLC:1`, `Hb:1`, `CDT:2` ; mode déterministe activé (`deterministic=true`).
- Batch size 128 pour M0/M2–M5 ; 512 pour M1 ; évaluation sur 140 000 lignes de validation interne (28 batches × 5 000).
- 66 métriques par run (MAE/RMSE/R²/NMBE/biais/quantiles par cible + contrôles physiques) ; évaluation complète avec reconstruction HLC.
- Sélection du checkpoint au minimum de la loss de validation ; aucun réglage d'hyperparamètre sur la validation.

## 6. Environnement d'exécution

- Local : Python 3.12.15, CPU i7-13620H 16 threads, RAM 7 828 528 KiB, disque libre observé ~234 GB, torch 2.6.0+cu124, MLflow 3.18.1, pandas 3.0.6, scipy 1.17.1, scikit-learn 1.9.1, pytest 9.2.0, ruff 0.17.6 ; GPU local RTX 3050 6 GB non utilisé pour simuler Kaggle.
- M0 et M1 : attribution retenue `local_cpu` (entraînement CPU sans GPU) conformément à la correction utilisateur ; preuves archivées p25/p28 montrant des kernels CPU (`enable_gpu=false`, `machine_shape=None`, 4 vCPU, ~33,7 GB RAM, Python 3.13.18, torch 2.11.0+cpu) conservées sans falsification ; sous-processus `device=cpu`, `cuda_available=false`.
- M2–M5 : exécutions réelles Kaggle GPU Tesla T4 15,6 GB VRAM, 4 vCPU, Python 3.12.3, torch 2.6.0+cu124, CUDA 12.4, numpy 1.26.4, captum 0.8.0, shap 0.47.0.
- p29 v1 explicabilité : environnement de kernel distinct (Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, Tesla T4, numpy 2.1.3, shap 0.54.1), d'où l'anomalie de reproductibilité croisée signalée ; p29 v2 relancée en device CPU pour les gradients.
- Aucun résultat Kaggle n'est simulé par le GPU local.

## 7. Entraînement et sélection de checkpoint

- Tous les runs M0–M5 sont terminés, publiés MLflow/SQLite et validés indépendamment : 6/6 `VERIFIED` (voir section 21).
- Aucun résultat de test final n'existe ; tous les chiffres portent sur la validation interne 1–28.

| Modèle | Run ID | Contexte | Device | Epochs | Best epoch | Best val loss | Durée (s) | Split source |
|---|---|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | local_cpu | cpu | — | — | — | 73.4978 | internal_validation_1_28 (batches 1–28 ; row_random 90/10 seed 42 ; manifeste c3f6d56e…) |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | local_cpu | cpu | 100 | 100 | 1.2288086 | 883.41 | internal_validation_1_28 (batches 1–28 ; row_random 90/10 seed 42 ; manifeste c3f6d56e…) |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | kaggle_gpu | cuda | 95 | 83 | 1.0075884 | 7604.02 | internal_validation_1_28 (batches 1–28 ; row_random 90/10 seed 42 ; manifeste c3f6d56e…) |
| M3 | 6a1a98273fd647479506680ffdc408e9 | kaggle_gpu | cuda | 100 | 98 | 0.80312881 | 9395.94 | internal_validation_1_28 (batches 1–28 ; row_random 90/10 seed 42 ; manifeste c3f6d56e…) |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | kaggle_gpu | cuda | 100 | 95 | 0.75051613 | 10665.2 | internal_validation_1_28 (batches 1–28 ; row_random 90/10 seed 42 ; manifeste c3f6d56e…) |
| M5 | d3cb2752452940199829214975909c57 | kaggle_gpu | cuda | 100 | 98 | 0.7841099 | 9544.11 | internal_validation_1_28 (batches 1–28 ; row_random 90/10 seed 42 ; manifeste c3f6d56e…) |

*M0 n'a pas d'epochs/checkpoint neuronal (baseline moyenne, elapsed 73,4978 s). M2 a subi un arrêt précoce (early_stopped=true, epoch 83) ; M1/M3/M4/M5 ont couru 100 epochs.*

## 8. Reproductibilité et intégrité

- SQLite MLflow `mlflow.db` + artefacts disque `mlartifacts/` : préflight p00 v2 `ok=true`, base préflight SHA-256 `2b1ddb61a0e7d443385ca9101235ae4b0e4690f86db2f8ef5aa85a63056f69b6`, `test_used=false`, `historical_runs_modified=false` ; 6/6 bases SQLite des runs intègres.
- Validation indépendante : recalcul des 66 métriques depuis `validation_predictions.csv` pour chaque run (delta max ≤ 8,3e-10), contrôle positivité, cohérence HLC, hashes des artefacts, manifestes et publication.
- Tests : JUnit final `reports/final/junit_mission_2026-12-19_final.xml` SHA-256 `13c4bd088ba27a92923f7dd5c96c93517a3cb03ecf296c068783f32361a930fd` (504 passed, 0 échec/erreur/ignoré) ; Ruff `All checks passed!` ; validation statique 28/28 notebooks valides, 162 cellules, 0 sortie embarquée, 0 `execution_count` non nul, 0 référence littérale aux batches 35–40.
- Déterminisme : seed 42, `cudnn.deterministic=True`, `use_deterministic_algorithms(True, warn_only=True)` ; non garanti à 100 % sur GPU. La reprise (M3/M4/M5) réapplique la graine configurée sans restaurer l'état RNG interne du générateur de dataset.
- Limite API Kaggle : `kernels pull` renvoie `execution_count=null` et sans sorties ; le notebook exécuté `__notebook__.ipynb` n'est pas récupérable via la CLI standard, preuves compensatoires = logs complets, sorties/output, rapports, SQLite, hashes et `KernelWorkerStatus.COMPLETE`.
- Rapport de reproductibilité détaillé : `reports/final/reproducibility_report.{json,md}` (JSON SHA-256 `60f99650b38d788987e7db9664f5175c3d1ac49d76e865277c4337743c10b9a2`).

## 9. Résultats par cible

- Métriques recalculées sur la validation interne 1–28 (140 000 lignes) ; convention `r = pred - true`, `bias = mean(r)`, `NMBE = 100 * sum(true - pred) / sum(true)` (positif = sous-estimation).
- Chaque ligne est tracée par son run source ; aucune métrique n'est agrégée en score global unique.

### Table 9a — métriques HLC (W/K) par modèle sur split interne 1–28

| Modèle | Run source | Split | MAE | RMSE | R² | NMBE (%) | Biais |
|---|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | internal_validation_1_28 | 35.2 | 42.98 | -1.059e-06 | -0.02023 | 0.04422 |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | internal_validation_1_28 | 29.82 | 37.05 | 0.2568 | 0.7503 | -1.64 |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | internal_validation_1_28 | 25.84 | 32.15 | 0.4405 | 0.6118 | -1.338 |
| M3 | 6a1a98273fd647479506680ffdc408e9 | internal_validation_1_28 | 21.67 | 27.16 | 0.6007 | 0.3839 | -0.8392 |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | internal_validation_1_28 | 20.87 | 26.08 | 0.6319 | 0.2292 | -0.5012 |
| M5 | d3cb2752452940199829214975909c57 | internal_validation_1_28 | 21.29 | 26.63 | 0.6162 | 0.4667 | -1.02 |

### Table 9b — R² par cible (split interne 1–28, runs M0–M5)

| Modèle | Run source | Split | HLC | HLC_mit | HLC_ext | tau_b | tau_n | tau_inf |
|---|---|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | internal_validation_1_28 | -1.059e-06 | -9.199e-07 | -4.478e-06 | -2.291e-07 | -8.562e-09 | -4.743e-08 |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | internal_validation_1_28 | 0.2568 | 0.06601 | 0.4639 | 0.3546 | 0.3331 | 0.3594 |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | internal_validation_1_28 | 0.4405 | 0.08072 | 0.7372 | 0.4679 | 0.45 | 0.468 |
| M3 | 6a1a98273fd647479506680ffdc408e9 | internal_validation_1_28 | 0.6007 | 0.175 | 0.8648 | 0.5828 | 0.5437 | 0.579 |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | internal_validation_1_28 | 0.6319 | 0.2082 | 0.913 | 0.6051 | 0.5751 | 0.6012 |
| M5 | d3cb2752452940199829214975909c57 | internal_validation_1_28 | 0.6162 | 0.1787 | 0.8917 | 0.5871 | 0.5569 | 0.5828 |

### Table 9c — MAE par cible (unités : W/K pour HLC*, h pour tau_*)

| Modèle | Run source | Split | HLC | HLC_mit | HLC_ext | tau_b | tau_n | tau_inf |
|---|---|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | internal_validation_1_28 | 35.2 | 22.37 | 28.63 | 27.92 | 7.505 | 25.76 |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | internal_validation_1_28 | 29.82 | 21.44 | 19.05 | 21.9 | 5.939 | 20.14 |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | internal_validation_1_28 | 25.84 | 21.25 | 12.79 | 19.97 | 5.437 | 18.44 |
| M3 | 6a1a98273fd647479506680ffdc408e9 | internal_validation_1_28 | 21.67 | 20 | 8.876 | 17.48 | 4.943 | 16.22 |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | internal_validation_1_28 | 20.87 | 19.53 | 7.063 | 17 | 4.769 | 15.78 |
| M5 | d3cb2752452940199829214975909c57 | internal_validation_1_28 | 21.29 | 19.95 | 8.048 | 17.41 | 4.871 | 16.17 |

## 10. Comparaison descriptive M0–M5

- Comparaison strictement descriptive (`descriptive_only=true`), sans R² global unique ; tous les candidats `eligible_for_selection=false` (motif `declared_descriptive_only`), aucun classement ne vaut sélection.
- Constat descriptif borné au split interne et au seed 42 : M4 présente les valeurs les plus basses de MAE/RMSE HLC et les R² HLC/HLC_ext les plus élevés parmi M0–M5 ; M3 suit ; M0 est la référence sans capacité ; ces écarts ne sont pas une preuve de supériorité hors split ni une sélection.
- HLC_mit reste la cible la plus difficile pour tous les modèles (R² ≈ 0,07–0,21) alors que HLC_ext est mieux appris (R² ≈ 0,46–0,91) ; la dynamique HLC globale (R² ≈ 0,26–0,63) reflète surtout HLC_ext.
- Aucun modèle n'est déclaré « meilleur modèle » : décision de sélection différée à une revue humaine après tuning/multi-seeds et autorisation explicite.

| Modèle | Run source | Split | MAE HLC | RMSE HLC | R² HLC | MAE HLC_mit | R² HLC_mit | MAE HLC_ext | R² HLC_ext | Éligible sélection |
|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | internal_validation_1_28 | 35.2 | 42.98 | -1.059e-06 | 22.37 | -9.199e-07 | 28.63 | -4.478e-06 | non |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | internal_validation_1_28 | 29.82 | 37.05 | 0.2568 | 21.44 | 0.06601 | 19.05 | 0.4639 | non |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | internal_validation_1_28 | 25.84 | 32.15 | 0.4405 | 21.25 | 0.08072 | 12.79 | 0.7372 | non |
| M3 | 6a1a98273fd647479506680ffdc408e9 | internal_validation_1_28 | 21.67 | 27.16 | 0.6007 | 20 | 0.175 | 8.876 | 0.8648 | non |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | internal_validation_1_28 | 20.87 | 26.08 | 0.6319 | 19.53 | 0.2082 | 7.063 | 0.913 | non |
| M5 | d3cb2752452940199829214975909c57 | internal_validation_1_28 | 21.29 | 26.63 | 0.6162 | 19.95 | 0.1787 | 8.048 | 0.8917 | non |

## 11. Multi-seeds (Phase H)

- Statut : `PARTIALLY_EXECUTED_GPU_RUNNING_AND_QUOTA_BLOCKED` ; aucun résultat multi-seed vérifié (`multi_seed_metrics_available=false`).
- Protocole prévu : seeds 42, 43, 44 pour M3 GRU et M4 CNN1D-GRU (6 runs, ~16,72 h GPU estimées ; ~24,67 h si M5 inclus) ; seed 42 déjà vérifié pour M3/M4/M5.
- Quota GPU ré-interrogé le 2026-12-19T08:12:05+00:00 : 0,32 h utilisé / 29,68 h restant / 30,00 h total (refresh 2026-12-26T00:00:00+00:00) ; TPU 0,00 h / 20,00 h (preuve `reports/kaggle/quota_observation_2026-12-19.json`, SHA-256 `a3efd25b2d753f9767b7cc8ca962f3bba05b06094c9df2309ffb17cc609dba47`).
- M3 seed43 : kernel `boulbebabouchelliga/coenergy-m3-gru-seed43-kaggle-v1` v1, preuves sous `reports/kaggle/raw/p30_m3_seed43_v1/` — en cours d'exécution (`KernelWorkerStatus.RUNNING`) au moment de la rédaction ; aucun résultat déclaré avant récupération/hachage/vérification.
- M3 seed44 : non poussé ; M4 seed43 : push refusé par l'API (`Maximum batch GPU session count of 2 reached.`) ; M4 seed44 : non poussé. Deep Ensemble : `NOT_EXECUTED_BLOCKED` (dépend de prédictions multi-seeds non produites).
- Réentraînement final et validation indépendante finale : `BLOCKED_PROTOCOL_LOCK_NO_TUNING_SELECTION` (verrou `selected_candidate=null`, `test_access_authorized=false`, pas de tuning/sélection).

## 12. Tuning Optuna (Phase G)

- Statut : `BLOCKED_GPU_QUOTA_AND_BUDGET` — aucune étude Optuna réelle lancée, aucune base Optuna créée, aucun run partiel non conforme exécuté.
- Coût complet mesuré : 1002.151 h GPU (20 trials × 6 cibles × 5 folds × 30 epochs ; M3 ≈ 469.355 h + M4 ≈ 532.796 h), basé sur les epochs moyennes mesurées M3 93,87 s et M4 106,56 s.
- Rapport au quota : ≈ 33,4× le plafond de 30 h / ≈ 33,8× le solde de 29,68 h ; le renouvellement du quota ne rend pas l'étude complète compatible.
- Même un pilote minimal (1 trial × 1 cible = 5 folds × 30 epochs = 150 epochs) coûte ≈ 3.911 h (M3) / ≈ 4.44 h (M4), sans produire de configuration sélectionnable.
- Décision : `BLOCKED_GPU_QUOTA_AND_BUDGET` ; aucun résultat de tuning n'est revendiqué.

## 13. Validation physique

- Contraintes structurelles contrôlées sur les prédictions des 140 000 lignes : positivité (softplus) et identité `HLC = HLC_mit + HLC_ext`.
- Tous les runs M0–M5 : `positivity_ok=true` (100 % des prédictions strictement positives pour les six cibles).
- Écart maximal d'identité HLC prédite `1,526e-05` W/K (précision float32) pour M1–M5 ; `0.0` pour M0. Écart max des vérités HLC `2,2889e-05` W/K, identique tous modèles (même jeu de validation).
- Aucune contrainte physique supplémentaire n'est validée ou ajoutée : hypothèse H5 tranchée `decided_no_extra_constraint` (aucune modification de perte ou d'architecture en P12 sans proposition écrite et décision humaine).

| Modèle | Run source | Split | Positivité | Écart max identité HLC prédite | min pred HLC_mit | min pred HLC_ext |
|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | internal_validation_1_28 | True | 0 | 106 | 112.6 |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | internal_validation_1_28 | True | 1.526e-05 | 65.1 | 22.05 |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | internal_validation_1_28 | True | 1.526e-05 | 61.06 | 2.159 |
| M3 | 6a1a98273fd647479506680ffdc408e9 | internal_validation_1_28 | True | 1.526e-05 | 54.02 | 34.28 |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | internal_validation_1_28 | True | 1.526e-05 | 64.29 | 45.36 |
| M5 | d3cb2752452940199829214975909c57 | internal_validation_1_28 | True | 1.526e-05 | 59.62 | 26.12 |

## 14. Résidus et calibration descriptive

- Analyse descriptive sur la validation interne 1–28 ; aucun calibrateur post-hoc ajusté sur le jeu rapporté.
- Queues : les 1 % et 5 % des erreurs absolues HLC les plus grandes concentrent respectivement ≈ 6,5–9,1 % et ≈ 23,7–28,6 % de l'erreur quadratique HLC (M0 plus favorable sur ce critère de queue, mais avec une erreur de base bien plus élevée).
- Décomposition descriptive de la variance résiduelle HLC : la part associée à HLC_mit est majoritaire pour les modèles neuronaux (M1 0,5046 ; M2 0,6591 ; M3 0,8292 ; M4 0,8633 ; M5 0,8591), alors que HLC_ext domine pour M0 (0,5983) ; ce n'est pas une preuve d'identifiabilité ni de causalité.
- Pente OLS prédiction~vérité HLC : M0 ≈ 0 ; M1 0,2609 ; M2 0,4287 ; M3 0,5986 ; M4 0,6296 ; M5 0,6170 — régression vers la moyenne persistante, plus marquée sur HLC_mit.
- Fichiers : `reports/final/calibration/M*/calibration_summary.json` et `calibration_report.md` ; figures `reports/final/figures/` et `calibration_curves.png`.

### Table 14a — queues et calibration (split interne 1–28)

| Modèle | Run source | Split | P95 |err| HLC | P99 |err| HLC | Part err.² HLC (1 %) | Part err.² HLC (5 %) | Pente OLS HLC |
|---|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | internal_validation_1_28 | 81.32 | 100.3 | 0.06547 | 0.2374 | -5.545e-16 |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | internal_validation_1_28 | 71.9 | 92.33 | 0.07691 | 0.2647 | 0.2609 |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | internal_validation_1_28 | 62.21 | 81.87 | 0.08363 | 0.2733 | 0.4287 |
| M3 | 6a1a98273fd647479506680ffdc408e9 | internal_validation_1_28 | 53.02 | 70.86 | 0.09031 | 0.2859 | 0.5986 |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | internal_validation_1_28 | 50.76 | 67.35 | 0.08774 | 0.2809 | 0.6296 |
| M5 | d3cb2752452940199829214975909c57 | internal_validation_1_28 | 51.84 | 68.64 | 0.08691 | 0.2801 | 0.617 |

### Table 14b — décomposition descriptive de la variance résiduelle HLC

| Modèle | Run source | Split | Var résid HLC | Part HLC_mit | Part HLC_ext | Part 2cov | Identité max abs |
|---|---|---|---|---|---|---|---|
| M0 | 5e5bfd62a8b4432eaba8b047656ee783 | internal_validation_1_28 | 1848 | 0.4016 | 0.5983 | 0.0001066 | 0 |
| M1 | 39d01d12caed4b8f98d56cd0841e1875 | internal_validation_1_28 | 1370 | 0.5046 | 0.4323 | 0.06314 | 1.526e-05 |
| M2 | 229e22fcdfa246c2b6e0b52cab2a1cca | internal_validation_1_28 | 1032 | 0.6591 | 0.2815 | 0.05937 | 1.526e-05 |
| M3 | 6a1a98273fd647479506680ffdc408e9 | internal_validation_1_28 | 737 | 0.8292 | 0.2027 | -0.03194 | 1.526e-05 |
| M4 | 381c3194a2ab4888a0fabe1de1938e45 | internal_validation_1_28 | 679.8 | 0.8633 | 0.1412 | -0.004498 | 1.526e-05 |
| M5 | d3cb2752452940199829214975909c57 | internal_validation_1_28 | 708 | 0.8591 | 0.1691 | -0.02818 | 1.526e-05 |

## 15. Explicabilité Captum réelle

- Campagne `p5_real_models_m3_m4_m5_v001` (`configs/explainability/p5_real_models_v001.yaml`), sample 8, seed 42, fenêtre 10, 6 cibles, 3 modèles (M3/M4/M5), 9 méthodes × 3 = 27 tentatives ; contraintes `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`, `causal_claim=false`.
- Résultat réel v1 : 15/27 succès, 12/27 échecs (durée 964,49 s). Méthodes Captum : `occlusion`, `feature_ablation`, `permutation` réussissent pour M3/M4/M5 ; `input_gradients` et `integrated_gradients` échouent sur `RuntimeError: cudnn RNN backward can only be called in training mode` (modèle récurrent forcé en `eval()`).
- Stabilité intégrée : M3 et M5 `FAILED` (`run principal ou run de stabilité indisponible`) ; aucune stabilité démontrée.
- Preuves : `reports/explainability/p5_real_models_m3_m4_m5_v001/` (75 fichiers, ~4,2 Mo, sans duplication des stores binaires) ; résumé `kaggle_explainability_summary.json` SHA-256 `edb63855925b6ae4fdcf365ebdc32f23e3a2eb801f8b758924e7ba8dbdee2191` ; rapport campagne `reports/kaggle/raw/p29_explainability_v1/output/explainability/reports/campaign_report.json`.
- Retentative v2 (notebook patché `--device cpu`, kernel `coenergy-explainability-kaggle-v1` v2) : statut en cours au moment de la rédaction ; aucun résultat v2 n'est confirmé avant récupération et hachage. Les 12 échecs v1 restent documentés sans les masquer.

## 16. Explicabilité SHAP réelle

- Méthodes SHAP dans la même campagne p29 v1 : `shap_permutation` et `shap_kernel` réussissent pour M3/M4/M5 (6 succès) ; `shap_gradient` échoue sur le même `RuntimeError: cudnn RNN backward can only be called in training mode` pour les 3 modèles ; `shap_deep` échoue sur `ExplanationContractError: background requis pour shap_deep.` pour les 3 modèles.
- Anomalies numériques réelles à signaler sans interprétation physique : `M3_GRU shap_kernel tau_n` moyenne |attribution| ≈ 1,93e14 ; `M5_LSTM shap_kernel HLC_mit` ≈ 5,18e14 ; valeurs non interprétées comme faits physiques.
- HLC = HLC_mit + HLC_ext : l'attribution HLC est dérivée, non indépendante.
- SHAP ne fournit aucune preuve de causalité (`causal_claim=false`). La relance v2 CPU doit être vérifiée avant toute conclusion sur la stabilité ou les gradients.

## 17. Mission 2 — analyse des erreurs

- Mission 2 v6 réelle (`coenergy-mission2-error-analysis-v1` v6), statut `COMPLETE` (`MISSION2_RC 0`, 63,84 s), table analytique 140 000 lignes × 44 colonnes, clé `(batch_id,row)`, 0 doublon, 0 manquant.
- Modèle analysé : **M3 GRU** (run `6a1a98273fd647479506680ffdc408e9`, checkpoint `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8`) — correction d'attribution appliquée (l'ancienne mention M4 dans README/schéma était erronée ; sorties Kaggle hachées non modifiées).
- Plan : fit batches 1–22 (110 000 lignes), eval batches 23–28 (30 000 lignes) ; `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`, `causal_claim=false` ; cohérence HLC max `1.526000005469541e-05`.
- Résultats modèles d'erreur (HGB, eval 23–28) : erreur absolue HLC MAE 12,8071 / R² 0,0377 ; HLC_mit MAE 11,7130 / R² 0,0148 ; HLC_ext MAE 5,3704 / R² 0,2371 ; tau_b MAE 10,7606 / R² 0,0563 ; tau_n MAE 3,0598 / R² 0,0375 ; tau_inf MAE 9,9614 / R² 0,0607. Les features de sollicitation (T_int/U) expliquent peu la variance de l'erreur absolue : R² faibles.
- Corrélations descriptives : `T_int_mean` vs |err| HLC_ext = 0,1974 ; `U_mean` vs |err| HLC_ext = -0,1713 ; les quintiles extrêmes de T_int ont des erreurs absolues HLC plus élevées (Q0 22,16 / Q4 24,04) et HLC_ext (Q0 8,38 / Q4 12,31).
- Preuves : `reports/mission2/mission2_report.json` SHA-256 `7157bc9caca33f06efaac415e0f92336956de08b2286d499ddf995a51b6e77ee` ; parquet `82ee3bff…` ; rapport MD `reports/mission2/mission2_report.md` SHA-256 `36205a331a4374b37cabb8573f869cc5ed5c47cec2f256a3523fd7407ae92c67`.

## 18. Limites

- Aucun accès aux batches 35–40 ni au test final (verrou `test_access_authorized=false`) : les résultats ne sont pas des performances de généralisation hors split interne.
- Split unique interne 1–28, seed 42 : pas de variance inter-seeds démontrée (multi-seeds bloqué/en cours).
- Batches 29–34 strictement historiques/descriptifs, manifeste différent, non utilisés pour sélection/calibration.
- HLC_mit reste faiblement expliqué (R² ≈ 0,07–0,21) ; la dynamique HLC dépend surtout de HLC_ext.
- Tuning Optuna non exécuté faute de quota GPU (~1 002 h vs 29,68 h restantes) ; aucun réentraînement final ni Deep Ensemble.
- Explicabilité p29 v1 partielle (15/27 succès), gradients récurrents en échec, stabilité M3/M5 non démontrée, anomalies numériques SHAP signalées ; v2 en cours non encore vérifiée.
- Environnements hétérogènes (kernels Kaggle CPU M0/M1, GPU T4 M2–M5, p29 v1 Python 3.13/torch 2.11) ; notebook exécuté `__notebook__.ipynb` non récupérable via l'API CLI (`execution_count=null`).
- Clé `(batch_id,row)` opérationnelle non identifiant scientifique officiel ; hypothèse d'indépendance des simulations ; aucune métadonnée famille/bâtiment/scénario.
- Déterminisme strict non garanti sur GPU ; reprise ne restaure pas l'état RNG du générateur de dataset.

## 19. Risques

- Risque de surinterprétation d'un classement descriptif seed 42 malgré l'absence de tuning/multi-seeds/sélection : mitigation = `eligible_for_selection=false` et interdiction de déclarer un meilleur modèle.
- Risque de fuite de données via 29–34 ou 35–40 : mitigation = verrou protocole, contrôles `test_used=false`, validation statique 28/28 sans référence 35–40, audit des sorties.
- Risque de biais de normalisation : mitigé par ajustement train-only et hash de normalisation vérifié.
- Risque de fausse confiance dans les attributions explicatives (cudnn/eval, anomalies numériques, environnements différents, HLC dérivé) : mitigation = `causal_claim=false`, anomalies documentées, aucune interprétation causale.
- Risque de dépassement du quota GPU (Optuna ≈ 33× le quota) : mitigation = arrêt des campagnes coûteuses, relevé de quota archivé, aucune soumission non conforme.
- Risque de perte d'intégrité des artefacts MLflow après crash : mitigé par SQLite + `mlartifacts/`, manifestes, hashes, contrôle publication et validation indépendante 6/6.
- Risque de dérive de reproductibilité GPU : documenté (déterminisme non absolu, reprise partielle de RNG).

## 20. Recommandations

- Conserver le verrou jusqu'à revue humaine ; ne pas définir `selected_candidate` sur la seule comparaison descriptive.
- Finaliser/verifier M3 seed43 lorsqu'il est `COMPLETE` (logs, sorties, hashes, métriques recalculées) avant toute affirmation multi-seeds ; planifier M3 seed44/M4 seeds43–44 si le budget et la limite de sessions GPU le permettent, ou documenter le blocage budgétaire.
- Relancer/verifier p29 v2 CPU et comparer aux 12 échecs v1 sans réécrire v1 ; investiguer les anomalies numériques SHAP kernel avant toute publication d'attribution.
- Réduire ou réviser le budget Optuna (moins de trials/folds/epochs, éventuellement M3 seul) avec proposition écrite et nouvelle décision humaine, jamais sous le verrou actuel.
- Explorer les causes de la faiblesse HLC_mit (représentations, perte, normalisation des cibles) sur validation interne uniquement, avec folds disjoints.
- Préserver les preuves et hashes ; ne jamais exécuter le test final 35–40 avant autorisation explicite et nouveau gel de protocole.
- Améliorer l'export Kaggle (`__notebook__.ipynb`) ou documenter durablement la limite `execution_count=null` ; conserver les JUnit et logs sans écrasement.

## 21. Inventaire des artefacts et preuves

- Validation indépendante M0–M5 : 6/6 `VERIFIED`, 0 échec ; métriques recalculées depuis prédictions ; deltas max ≤ 8,3e-10 ; identité HLC max 1,526e-05.
- Inventaire nouveaux runs : 6 runs M0–M5 ; MLflow SQLite validé 6/6 ; preuves archivées sous `reports/kaggle/raw/`.
- Validation statique notebooks : 28/28 valides (23 notebooks projet + 5 variantes), 162 cellules de code, 0 sortie embarquée, 0 `execution_count` non nul, 0 référence batches 35–40.
- Tests : 504 passed (JUnit final conservé ; JUnit pré-Ruff conservés) ; Ruff `All checks passed!` ; protocole `ok=true`.
- Nouveaux runs M0–M5 (sources) : M0 `5e5bfd62a8b4432eaba8b047656ee783` (local_cpu) ; M1 `39d01d12caed4b8f98d56cd0841e1875` (local_cpu) ; M2 `229e22fcdfa246c2b6e0b52cab2a1cca` (kaggle_gpu) ; M3 `6a1a98273fd647479506680ffdc408e9` (kaggle_gpu) ; M4 `381c3194a2ab4888a0fabe1de1938e45` (kaggle_gpu) ; M5 `d3cb2752452940199829214975909c57` (kaggle_gpu).

| Fichier de preuve | SHA-256 |
|---|---|
| `final_validation_report.json` | `eb167987d1f08f24464a24a4c208ad925071b07e0bd96321ab52ad6eda064857` |
| `final_validation_report.md` | `f3d851babbb52fe15701d9f9f61c0cbe77efc4490be9afbcb2841cb0ecd287f3` |
| `mlflow_sqlite_validation_report.json` | `79496d6e2299a016a1edb65e2bef76157056e22c809bfbd6aa057ac9c30404b3` |
| `new_runs_inventory.json` | `cbceff8c61f918783946cdf1a7e911db0c04b883042f82c51daf2ab80ec11a0e` |
| `final_comparison.json` | `ffa9786dfec78049858142e1e07a0364d4dde44ad67e27704d1bb27f447f7ca8` |
| `final_comparison.md` | `c1a17bb597f486af9158ca296d4af1a65e50e32e24d90a40bd527d18447c004b` |
| `mission2_report.json` | `7157bc9caca33f06efaac415e0f92336956de08b2286d499ddf995a51b6e77ee` |
| `mission2_report.md` | `36205a331a4374b37cabb8573f869cc5ed5c47cec2f256a3523fd7407ae92c67` |
| `kaggle_explainability_summary.json` | `edb63855925b6ae4fdcf365ebdc32f23e3a2eb801f8b758924e7ba8dbdee2191` |
| `optuna_feasibility_report.json` | `48899959969974ca4713d50a12d51bcbc2cff03e3a4eef0e2464ecc1fe72e37f` |
| `multiseed_and_retraining_block_report.json` | `64ec1a77ab1df56e8bdf3dbcec2b8811078d44106c51b99edaf6cc416b52dd84` |
| `science_diagnostic.json` | `8a358617f42ad7ee1b866cbdc45ce22b4b93968d63a480cb12f3135feaec8834` |
| `hlc_mit_analysis.json` | `2c2b186819b344cbde57be749575be7b0b028a91ab2bc13a318c1e2947f8d4fd` |
| `reproducibility_report.json` | `60f99650b38d788987e7db9664f5175c3d1ac49d76e865277c4337743c10b9a2` |
| `junit_mission_2026-12-19_final.xml` | `13c4bd088ba27a92923f7dd5c96c93517a3cb03ecf296c068783f32361a930fd` |
| `protocol_check_final.json` | `c6eb9ef3a02570daa27770765f5f588a20d2274580703825540d1fe6fc57d9ea` |
| `static_validation_mission_2026-12-19.json` | `37e186116e78dcef202006d2b89d09b1450431ced1cc38db4da163615c23f8f4` |
| `quota_observation_2026-12-19.json` | `a3efd25b2d753f9767b7cc8ca962f3bba05b06094c9df2309ffb17cc609dba47` |
| `calibration/M0/calibration_summary.json` | `ed5480d7c403dc5030b6ba56b849434a4163ce3fbdddecad17ff733fe9beaa50` |
| `calibration/M1/calibration_summary.json` | `7d19f500e92534de50850d2ae98c59a40334b30d52f4efa9660004987947330a` |
| `calibration/M2/calibration_summary.json` | `7ecb7477d5897a9ba3dd0a266a5de23298966948fc0376e6a994e8aca08701b6` |
| `calibration/M3/calibration_summary.json` | `0713bfd1815d9e7675ee79bf8d416a35a9ff35af704cf338eb268488dd3dafa7` |
| `calibration/M4/calibration_summary.json` | `7b41a6ce0279619e01463e2aa782c3069a1cd58d7d1acaa9ac89f71659b1ad5a` |
| `calibration/M5/calibration_summary.json` | `e6d01a5af2864030e0345ac0ffae391fbdccdf5c63dd048d6f0d655530bd1a03` |

## 22. Décisions de sélection

- Aucune sélection effectuée : `selected_candidate=null`, `candidate_run_ids=[]`, `release_run_ids=[]`, `test_access_authorized=false`, `human_approval_required=true`.
- Tous les candidats M0–M5 sont `eligible_for_selection=false` (comparaison `descriptive_only=true`, motif `declared_descriptive_only`).
- Le constat descriptif selon lequel M4 présente les meilleures métriques HLC sur la validation interne seed 42 n'est pas une décision de sélection : absence de multi-seeds vérifié, de tuning, de validation externe et d'autorisation humaine.
- Décisions de blocage : Optuna `BLOCKED_GPU_QUOTA_AND_BUDGET` ; Deep Ensemble `NOT_EXECUTED_BLOCKED` ; réentraînement final `BLOCKED_PROTOCOL_LOCK_NO_TUNING_SELECTION` ; multi-seeds `PARTIALLY_EXECUTED_GPU_RUNNING_AND_QUOTA_BLOCKED`.
- Prochaine étape soumise à décision humaine : examiner les preuves, statuer sur le budget/renouvellement du protocole et autoriser ou non la suite (multi-seeds, tuning réduit, test final).

