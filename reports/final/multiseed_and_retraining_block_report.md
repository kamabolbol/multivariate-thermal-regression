# Blocages multi-seeds, Deep Ensemble, réentraînement final et validation indépendante interne

- Généré le : `2026-12-19T08:12:53+00:00`
- Statut global : **PARTIALLY_EXECUTED_GPU_RUNNING_AND_QUOTA_BLOCKED** ; aucun résultat fabriqué.

## Multi-seeds (P10)

- Config : `configs/protocols/multiseed_v001.yaml` sha256 `632392289e3281843abcf49e5de29e98e65df4ecd2c0f5767664c513bb978ac6` — plan dry-run : `reports/tuning/multiseed_plan_dry_run.json`.
- Portée prévue : 6 runs (M3 GRU et M4 CNN1D-GRU, seeds 42/43/44) sur validation interne 1–28 uniquement ; les runs seed42 existent et sont vérifiés (M3, M4, M5).
- Coût mesuré : M3 `2,61` h/run, M4 `2,96` h/run ; total 6 runs ≈ **16,72 h GPU** (≈ 24,67 h si M5 inclus) ; 4 runs restants ≈ 11,15 h.

| Run | Statut | Kernel | Preuve / note |
|---|---|---|---|
| M3_GRU seed43 | **RUNNING** | `boulbebabouchelliga/coenergy-m3-gru-seed43-kaggle-v1` v1 | `reports/kaggle/raw/p30_m3_seed43_v1` ; résultats non encore récupérés/vérifiés |
| M3_GRU seed44 | NOT_PUSHED | — | bundle préparé `/tmp/opencode/kernel_m3_seed44` |
| M4_CNNGru seed43 | PUSH_REFUSED_BY_KAGGLE | — | API Kaggle : `Maximum batch GPU session count of 2 reached.` ; aucun kernel créé |
| M4_CNNGru seed44 | NOT_PUSHED | — | bundle préparé `/tmp/opencode/kernel_m4_seed44` |

- Quota au relevé `2026-12-19T08:12:05+00:00` : GPU utilisé `0.32 h`, restant `29.68 h`, plafond `30.00 h`, rafraîchissement `2026-12-26T00:00:00+00:00` (preuves `reports/kaggle/quota_observation_2026-12-19.json`).
- Décision : aucun résultat multi-seed supplémentaire déclaré tant que les sorties p30 ne sont pas récupérées, hachées et vérifiées ; aucun kernel M4 seed43 créé.

## Deep Ensemble (P11)

- Config : `configs/protocols/deep_ensemble_v001.yaml` sha256 `4c4f0dd9acec90b3d1b55b496b08dbd08b9455bb784183db0150a9ee14f45344`.
- Dépend des prédictions multi-seeds seed42/43/44 : seuls les seed42 sont vérifiés et seed43 est en cours → **NOT_EXECUTED_BLOCKED** ; aucun membre synthétique.

## Réentraînement final et validation indépendante interne (Phase H)

- Statut : **BLOCKED_PROTOCOL_LOCK_NO_TUNING_SELECTION**.
- Verrou protocole : `selected_candidate=null`, `candidate_run_ids=[]`, `release_run_ids=[]`, `test_access_authorized=false`, `historical_29_34_for_selection=false`, `human_approval_required=true`.
- Aucune étude Optuna exécutée → aucune configuration finale sélectionnée ; le réentraînement final ne peut pas être déclaré.
- À la place : validation indépendante des artefacts/prédictions internes 1–28 (recalcul de métriques, contrôles physiques, calibration descriptive, Mission 2) sans jamais accéder aux batches 35–40 ; cette validation interne n’est pas un test final.
