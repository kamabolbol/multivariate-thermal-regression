# Inventaire explicabilité Captum/SHAP — préparation finalisation

- **Date** : 2026-12-19
- **Source de référence** : `reports/kaggle/raw/p29_explainability_v2/output/explainability/` (paquet Kaggle `p29_explainability_v2`, 1 420 fichiers, 7,9 Mo).
- **Campagne** : `p5_real_models_m3_m4_m5_v001`, schéma `coenergy_explainability_campaign_report_v1`, générée le `2026-12-19T08:31:44+00:00`.
- **Garde-fous confirmés** : split `internal_v001` hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`, `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`, `causal_claim=false`, device `cpu`.

## 1. Configuration et modèles couverts

- `seed=42`, `window_size=10`, `sample_size=8`, 6 cibles (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`).
- Environnement de campagne déclaré : Python 3.12.3, Linux x86_64, `captum 0.8.0`, `shap 0.47.0`, `torch 2.6.0+cu124`, `numpy 1.26.4`, `matplotlib 3.11.2`.
- Checkpoints consommés (SHA-256) :

| Modèle | Checkpoint SHA-256 | Méthodes tentées |
|---|---|---|
| M3_GRU | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` | 9 |
| M4_CNNGru | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` | 9 |
| M5_LSTM | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` | 9 |

## 2. Résultats par modèle et méthode

- **27 tentatives** : **24 SUCCEEDED**, **3 FAILED** (`n_attempts=27`, `n_succeeded=24`, `n_failed=3`).
- Méthodes **réussies** sur les 3 modèles (8 × 3 = 24) :
  `input_gradients`, `integrated_gradients`, `occlusion`, `feature_ablation`, `permutation`, `shap_gradient`, `shap_permutation`, `shap_kernel`.
- Méthode **échouée** sur les 3 modèles : `shap_deep`.
  - Erreur réelle : `coenergy.explainability.contracts.ExplanationContractError: background requis pour shap_deep.`
  - Cause : contrat d'adaptateur exigeant un `background` non fourni dans les configurations de campagne ; **ce n'est pas** un package `shap` manquant (0.47.0 installé).
  - Aucun résultat `shap_deep` n'est inventé ; absence à conserver dans les limites de la publication/explicabilité.
- **Stabilité** : 2 tentatives de stabilité `integrated_gradients` (M3_GRU et M5_LSTM) toutes deux `SUCCEEDED` ; comparaison `compared=true`, `exact_equal=true`, `max_abs_diff=0.0`, détails présents.

## 3. Fichiers et volumes

Sous `reports/kaggle/raw/p29_explainability_v2/output/explainability/reports/` :

- `campaign_report.json` (126 338 octets) et `campaign_report.md` (19 595 octets) ;
- `attribution_summary.csv` (224 364 octets) : en-tête `model_label, model_key, method, target, sample_index, batch_id, row, T_int_sum, U_sum, T_int_abs_sum, U_abs_sum, T_int_abs_mean, U_abs_mean, max_abs, mean_abs`, **1 152 lignes** de données ;
- 24 fichiers `method_summaries/<MODEL>__<method>.json` ;
- `captum_report.json` (648 251 octets), `captum_report.md` (10 440 octets) ;
- `shap_report.json` (504 487 octets), `shap_report.md` (8 683 octets).

Autres fichiers du paquet : `output/kaggle_explainability_summary.json` (18 766 octets), `output/kaggle_explainability_environment.json`, `output/explainability_artifacts_inventory.json`, log `coenergy-explainability-kaggle-v1.log`, magasins `stores/…` par modèle/méthode.

Hashes déclarés dans `report_hashes` (JSON de campagne, avant comparaison par SHA-256 fichier non refaite ici) :

| Fichier | SHA-256 déclaré | Taille |
|---|---|---:|
| `reports/attribution_summary.csv` | `3e9e2debb24bd558b6dcaae7dd24324fc0662b7e94ea0ff7e12fe416b1beaf77` | 224 364 |
| `reports/campaign_report.md` | `727538f3a6c6c4989bd26cf89a0438e20fd202e2092cf95ea9bd17ee7b1aab14` | 19 595 |
| `reports/captum_report.json` | `4b1f94f630829f62099b10d1a79345deb04097810414467032a7e19ceb32d594` | 648 251 |
| `reports/captum_report.md` | `52a005538bb58a5c548adf293e42d365d59a49579e28746d0ee39c3974ab4031` | 10 440 |
| `reports/shap_report.json` | `20fde0446e3270840a05793336b598b92e53cb4da17639acce59017a1225378e` | 504 487 |
| `reports/shap_report.md` | `f4c7393a89d3b5c79946431b46201e29719e8c23d9bd3a82bf85cc1341a63e35` | 8 683 |

Le paquet `p29_explainability_v1` (861 fichiers, 6,0 Mo) et le dossier documentaire `reports/explainability/p5_real_models_m3_m4_m5_v001/` préexistent ; ils n'ont pas été modifiés. La référence pour la finalisation est `p29_explainability_v2`.

## 4. Points d'attention pour la finalisation

1. **`shap_deep` indisponible** sur les 3 modèles (background manquant) : à mentionner comme limite ou à corriger hors préparation si requis.
2. Les méthodes ne sont pas des preuves causales ; libellé descriptif uniquement (`causal_claim=false`).
3. Ne pas relancer de campagne GPU/Captum/SHAP sans autorisation du PROMPT MAÎTRE.
4. Les attributions `HLC` sont dérivées de `HLC = HLC_mit + HLC_ext` (note de campagne à rappeler).
