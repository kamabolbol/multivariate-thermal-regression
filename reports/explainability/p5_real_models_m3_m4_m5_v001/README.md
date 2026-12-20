# Archivage explicabilité — campagne `p5_real_models_m3_m4_m5_v001` (v1)

- Source primaire : `reports/kaggle/raw/p29_explainability_v1/output/`.
- Copie d'archive : rapports JSON/MD, résumés par méthode, CSV d'attribution, figures PNG, configs et résumé d'exécution. Les gros *stores* binaires (`stores/`, 3,5 Mo) ne sont pas dupliqués ici ; ils restent dans la preuve source.
- Split : `internal_v001`, batches 1–28 uniquement, `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`, `causal_claim=false`.
- Résultat v1 réel : 27 tentatives, 15 succès (`occlusion`, `feature_ablation`, `permutation`, `shap_permutation`, `shap_kernel` × M3/M4/M5), 12 échecs réels :
  - `input_gradients`, `integrated_gradients`, `shap_gradient` : `RuntimeError: cudnn RNN backward can only be called in training mode` ;
  - `shap_deep` : `ExplanationContractError: background requis pour shap_deep.`
- Stabilité M3/M5 : `FAILED` faute de run principal/stabilité correspondant (méthode `integrated_gradients` en échec).
- Anomalies numériques à ne pas interpréter : `M3_GRU shap_kernel tau_n` moyenne |attribution| ≈ 1,93e14 et `M5_LSTM shap_kernel HLC_mit` ≈ 5,18e14.
- Une relance v2 (notebook patché `--device cpu`, kernel version 2) est suivie dans `reports/kaggle/raw/p29_explainability_v2/` ; ses résultats ne remplacent pas les échecs v1.
