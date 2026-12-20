<div class="cover">
<p class="cover-kicker">CoEnergy — Mesurer pour mieux rénover</p>
<h1 class="cover-title">Rapport scientifique illustré<br/>Identification de paramètres thermiques par séries temporelles et apprentissage profond</h1>
<p class="cover-subtitle">Résultats internes vérifiés M0–M5, Mission 2, explicabilité Captum/SHAP et limites</p>
<p class="cover-meta">Phase G2/G3 — 20 décembre 2026<br/>Dépôt CoEnergy — branche <code>experiment/m2-cnn1d-kaggle</code><br/>Document généré à partir des archives vérifiées — version préliminaire scientifique</p>
</div>

# Résumé exécutif

Ce rapport rassemble et interprète **38 figures scientifiques** issues du dépôt CoEnergy : distributions, séries temporelles de développement, features, courbes d'entraînement M1–M5, comparaison descriptive M0–M5, prédictions/résidus, cohérence physique, Mission 2 (M4 et M3 v6), explicabilité p29 v2 et tableau de bord. **Aucun résultat de test indépendant 35–40 n'a été ouvert, calculé ou utilisé.**

- Les six modèles M0–M5 sont **implémentés, instanciables, entraînés et vérifiés** sur le split interne `internal_v001` (batches 1–28, 140 000 lignes de validation interne ; 6/6 runs `VERIFIED`).
- **M4 CNNGru** présente les meilleures valeurs descriptives internes sur les six cibles (ex. MAE HLC `20.869` W/K, R² HLC `0.632`), sans aucune sélection officielle : tous les candidats restent `eligible_for_selection=false`.
- Les contraintes physiques sont respectées sur la validation interne : positivité 100 %, identité `HLC = HLC_mit + HLC_ext` avec écart maximal M4 `1.526e-05 W/K` pour une tolérance de `1e-3 W/K`.
- Les cibles les plus difficiles sont `HLC_mit` (R² interne M4 `0.208`) et les constantes de temps ; `HLC_ext` est la mieux reconstruite (R² `0.913`).
- **Mission 2** fournit des analyses descriptives A–J (140 000 lignes × 44 colonnes), avec `causal_claim=false` ; **SHAP/Captum** p29 v2 totalise 27 tentatives, 24 succès et 3 échecs `shap_deep` documentés ; **Optuna** n'a pas été exécuté (`BLOCKED_GPU_QUOTA_AND_BUDGET` / `Aucune étude Optuna réelle lancée : coût mesuré incompatible avec le quota GPU disponible ; aucun run partiel non conforme au protocole.`).
- **Limites majeures** : historique M0 indisponible, test indépendant non exécuté (`NOT_EXECUTED_BLOCKED`), release M4 `BLOCKED`, autorisation `NOT_GRANTED`, divergence de provenance M0/M1, colinéarité des features, protocoles 1–28 / 29–34 / 35–40 strictement séparés.

**Statut de lecture** : résultats internes descriptifs uniquement ; aucune validation scientifique indépendante n'est établie.

[TOC]

# Chapitre 1 — Présentation scientifique

CoEnergy vise à identifier des paramètres thermiques d'un bâtiment à partir de séries temporelles issues de simulations. Les entrées sont `indoor_temperature` (`T_int`, °C) et `indoor_U` (`U`, W), sur **240 pas temporels** de 120 s (fenêtre de 8 h). Les sorties sont six paramètres physiques : `HLC`, `HLC_mit`, `HLC_ext` (W/K) et `tau_b`, `tau_n`, `tau_inf` (constantes de temps, en **heures** selon la convention du dépôt).

La contrainte structurelle est `HLC = HLC_mit + HLC_ext`, imposée par construction (reconstruction à partir des deux composantes). Les sorties doivent être positives : M1–M5 utilisent Softplus avec plancher numérique ; M0 (`MeanBaseline`) retourne des buffers de moyennes positives **sans Softplus**. Les unités et conventions ne sont jamais converties silencieusement.

**Objectifs** : comparer six architectures M0–M5 sur un protocole interne unique et vérifiable, analyser les erreurs et l'identifiabilité, distinguer cohérence physique et précision prédictive, et préparer une future campagne indépendante sans l'ouvrir.

**Limites de l'identification à partir de simulations** : les simulations ne sont pas des mesures réelles de bâtiments ; le split interne `row_random` ne garantit pas l'indépendance entre scénarios ; la colinéarité des sollicitations et la reconstruction algébrique de HLC limitent l'attribution individualisée des erreurs ; aucune conclusion causale n'est autorisée.

# Chapitre 2 — Données et protocoles

| Protocole | Batches | Rôle | Statut dans ce rapport |
|---|---|---|---|
| Développement / interné | 1–28 | Entraînement et validation interne (`internal_v001`, seed 42, 1 260 000 train / 140 000 validation, normalisation train-only) | Source principale des résultats internes |
| Historique descriptif | 29–34 | Analyses historiques distinctes (ex. `reports/m2_scientific_analysis`, 300 000 lignes) | **Non mélangé** avec 1–28 ; signalé séparément |
| Test indépendant | 35–40 | Test final verrouillé (`coenergy-final-test`) | **Non ouvert, non exécuté, non calculé** |

Le split interne est `configs/splits/internal_v001.json` (SHA `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6`), hash manifeste `c3f6d56e…`, normalisation train-only `db16ab5c…` sur les batches 1–28. Les batches 29–34 ne sont jamais utilisés pour la sélection interne. Les batches 35–40 n'ont pas été listés, lus ou chargés.

**Différences de protocole** : `configs/data.yaml` conserve des ids historiques 29–34 ; le protocole de travail est `internal_v001` (1–28). Les analyses `reports/m2_scientific_analysis` portent sur 29–34 et ne sont **pas** fusionnées avec les résultats internes 1–28. La future campagne 35–40 fera l'objet d'un protocole distinct en Phase G1/H/I et n'est pas exécutée ici.

# Chapitre 3 — Exploration des données

Données de validation interne M4 (140 000 lignes, batches 1–28) :

| Cible | Unité | Moyenne | Écart-type | Min | Médiane | Max |
|---|---|---:|---:|---:|---:|---:|
| HLC | W/K | 218.625 | 42.9828 | 93.4599 | 218.3175 | 365.8345 |
| HLC_mit | W/K | 106.0568 | 27.2404 | 43.4919 | 103.4093 | 198.1557 |
| HLC_ext | W/K | 112.5682 | 33.2458 | 37.0639 | 112.5026 | 185.4219 |
| tau_b | h | 143.637 | 35.5381 | 59.0998 | 137.9952 | 369.2679 |
| tau_n | h | 42.3873 | 9.5042 | 19.1017 | 40.8377 | 98.758 |
| tau_inf | h | 130.1204 | 32.8094 | 53.9675 | 124.9312 | 347.4012 |

### Figure EXPL-01 — Distributions des six cibles (validation interne 1–28)

![Figure EXPL-01 — Distributions des six cibles (validation interne 1–28)](../../../reports/kaggle/figures/01_data_exploration/fig_01_target_distributions_internal.png)

**Question scientifique :** Quelles sont les distributions et échelles des six paramètres thermiques cibles ?  
**Description :** Six panneaux d'histogrammes/densités des cibles de validation interne M4 (HLC/HLC_mit/HLC_ext en W/K ; tau_b/tau_n/tau_inf en h), n=140 000 lignes, batches 1–28.  
**Observations :** Les cibles sont réparties autour de leurs moyennes internes : HLC ≈ 218.625 W/K, HLC_mit ≈ 106.0568 W/K, HLC_ext ≈ 112.5682 W/K ; tau_b ≈ 143.637 h, tau_n ≈ 42.3873 h, tau_inf ≈ 130.1204 h. Les distributions sont unimodales, approximativement symétriques avec des queues.  
**Interprétation scientifique :** Les cibles couvrent plusieurs ordres de grandeur ; HLC est la somme des composantes, tau_n est la plus concentrée.  
**Implications :** Les métriques doivent être interprétées par cible et en unités physiques ; une standardisation globale masquerait les échelles très différentes entre HLC et tau_n.  
**Limites :** Population de validation interne 1–28 uniquement ; aucune extrapolation à la distribution du test 35–40 non ouvert.  
**Provenance :** `reports/kaggle/figures/01_data_exploration/fig_01_target_distributions_internal.png` — SHA-256 `022e7c0579e86806fe856336c78187a5d48d1c63e643b3578f35b5779f0f1f01` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28, split internal_v001, 140 000 lignes ; aucun accès 35–40.


### Figure EXPL-02 — Boxplots des cibles par batch (interne 1–28)

![Figure EXPL-02 — Boxplots des cibles par batch (interne 1–28)](../../../reports/kaggle/figures/01_data_exploration/fig_02_target_boxplots_by_batch.png)

**Question scientifique :** La distribution des cibles varie-t-elle entre les batches de validation interne ?  
**Description :** Boxplots des six cibles par batch de validation interne (1–28), points extrêmes masqués pour la lisibilité.  
**Observations :** Les médianes par batch restent proches de la médiane globale pour les six cibles ; les dispersions intra-batch dominent les écarts entre médianes.  
**Interprétation scientifique :** Les médianes inter-batch sont proches ; les dispersions restent bornées sur le split interne.  
**Implications :** Les comparaisons par batch futures devront tout de même rapporter moyenne et dispersion ; une faible variabilité interne ne garantit pas l'absence de décalage sur 35–40.  
**Limites :** Les batches 29–34 (protocole historique distinct) et 35–40 ne sont pas représentés ; outliers masqués.  
**Provenance :** `reports/kaggle/figures/01_data_exploration/fig_02_target_boxplots_by_batch.png` — SHA-256 `1e719f49ebd80a05c71177505be57ba28a62998b8e66a33fd288c8f537da62c5` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28.


Les distributions sont unimodales et les médianes inter-batchs sont stables ; les queues et valeurs extrêmes justifient le suivi de quantiles p90/p95/p99 et de l'erreur maximale dans la future campagne. Ces constats sont **descriptifs et internes**.

# Chapitre 4 — Analyse temporelle

### Figure TEMP-01 — Séries T_int et U — exemples du batch de développement 1

![Figure TEMP-01 — Séries T_int et U — exemples du batch de développement 1](../../../reports/kaggle/figures/02_temporal_analysis/fig_01_temporal_t_int_u_batch1.png)

**Question scientifique :** À quoi ressemblent les séries temporelles d'entrée sur une fenêtre de 8 h ?  
**Description :** Trois exemples de séries temporelles T_int (°C) et U (W) sur 240 pas de 120 s (8 h), batch de développement 1 (1–28).  
**Observations :** Les séries présentent des variations continues de T_int et des épisodes de chauffage U avec des transitions marquées ; l'amplitude varie selon la simulation.  
**Interprétation scientifique :** Les profils montrent des séries de 240 pas (8 h) avec des transitoires thermiques et des sollicitations de chauffage.  
**Implications :** Les architectures séquentielles (M2–M5) exploitent directement cette dynamique ; les modèles tabulaires M1 la résument en 30 features.  
**Limites :** Trois simulations illustratives du seul batch 1 ; ne démontre pas la diversité complète ni la généralisation.  
**Provenance :** `reports/kaggle/figures/02_temporal_analysis/fig_01_temporal_t_int_u_batch1.png` — SHA-256 `03b5425befd1f66f6d99306b64b968f74fa98a58c246bb007efda98e37a9df6b` — statut `GENERATED_VALIDATED` — protocole : Batch de développement 1 (1–28) ; aucun batch 29–34/35–40 chargé.


### Figure TEMP-02 — Distribution des paramètres de sollicitation PRBS — batch 1

![Figure TEMP-02 — Distribution des paramètres de sollicitation PRBS — batch 1](../../../reports/kaggle/figures/02_temporal_analysis/fig_02_solicitation_prbs_parameters_batch1.png)

**Question scientifique :** Comment varient les paramètres actifs de sollicitation (puissance max, durées PRBS, probabilité) ?  
**Description :** Histogrammes des paramètres de sollicitation du batch 1 (max_power_wat, prbs_min_duration_hours, prbs_max_duration_hours, prbs_probability_on).  
**Observations :** Les paramètres de sollicitation balaient plusieurs valeurs avec des distributions non triviales ; les durées PRBS et la probabilité d'activation varient entre simulations.  
**Interprétation scientifique :** Les paramètres PRBS et de puissance balaient plusieurs régimes de sollicitation dans le batch de développement.  
**Implications :** Les futures analyses de robustesse devront vérifier si les conclusions tiennent sur ces sous-régimes ; les paramètres de sollicitation peuvent expliquer une partie des erreurs.  
**Limites :** Un seul batch de développement ; pas de statistiques sur les batches 29–34/35–40 ; descriptif.  
**Provenance :** `reports/kaggle/figures/02_temporal_analysis/fig_02_solicitation_prbs_parameters_batch1.png` — SHA-256 `8efb69207fae5d200961555ef6c89f763cd81db6b2a584de3cf5ab04a90a461c` — statut `GENERATED_VALIDATED` — protocole : Batch 1 (1–28) ; aucun accès test.


### Figure TEMP-03 — Profils de chauffage et séquences de sollicitation — batch 1

![Figure TEMP-03 — Profils de chauffage et séquences de sollicitation — batch 1](../../../reports/kaggle/figures/02_temporal_analysis/fig_03_heating_profiles_batch1.png)

**Question scientifique :** Comment se structurent les phases de chauffage dans les séquences de développement ?  
**Description :** Quatre exemples de profils de chauffage U(t) du batch 1 avec phases actives colorées.  
**Observations :** Les séquences alternent des phases actives et des arrêts, avec des durées et motifs variables cohérents avec une sollicitation de type PRBS.  
**Interprétation scientifique :** Les séquences alternent phases actives et arrêts, cohérentes avec une sollicitation de type PRBS.  
**Implications :** Une évaluation future par sous-populations de profils (activation, durées) serait pertinente si elle est pré-enregistrée avant le test.  
**Limites :** Quatre exemples illustratifs ; aucune inférence statistique ni généralisation.  
**Provenance :** `reports/kaggle/figures/02_temporal_analysis/fig_03_heating_profiles_batch1.png` — SHA-256 `20121b6d012462b28369c73f366526b6aea09de88758aeeec81c7cbb1b487705` — statut `GENERATED_VALIDATED` — protocole : Batch 1 (1–28).


Les exemples du **batch de développement 1** (1–28) illustrent des dynamiques thermiques variées et des séquences de chauffage de type PRBS. Ils ne démontrent aucune généralisation à l'ensemble des batches ni au test 35–40.

# Chapitre 5 — Features

Le contrat `features_30_v002` comporte **30 features** : **A16** statistiques (8 × 2 canaux), **B8** temporelles (4 × 2), **C4** chauffage, **D2** physiques. La normalisation est ajustée **train-only** sur les batches 1–28 (`data/processed/normalization.json`) ; les cibles ne sont pas normalisées.

### Figure FEAT-01 — Distributions standardisées des 30 features — batch 1

![Figure FEAT-01 — Distributions standardisées des 30 features — batch 1](../../../reports/kaggle/figures/03_features/fig_01_feature_distributions_standardized.png)

**Question scientifique :** Les 30 features features_30_v002 ont-elles des distributions exploitables après normalisation train-only ?  
**Description :** Distributions des 30 features features_30_v002 standardisées avec les statistiques train-only, batch 1 de développement.  
**Observations :** Les features standardisées sont centrées autour de 0 ; certaines sont asymétriques ou discrètes (n_starts, activation_rate), d'autres présentent des queues.  
**Interprétation scientifique :** Les features standardisées sont centrées/réduites ; certaines distributions sont asymétriques ou discrètes (n_starts, activation_rate).  
**Implications :** M1 MLP reçoit ces 30 entrées ; les features discrètes/redondantes doivent être interprétées avec prudence dans les analyses d'importance.  
**Limites :** Un seul batch de développement (1–28) ; ne remplace pas une EDA sur toute la population.  
**Provenance :** `reports/kaggle/figures/03_features/fig_01_feature_distributions_standardized.png` — SHA-256 `7c8b6c7ed654f1752498b28ddf7beec788a7d974327d060dc736ad3d4d2d8b45` — statut `GENERATED_VALIDATED` — protocole : Batch de développement 1 (1–28) ; normalisation train-only 1–28.


### Figure FEAT-02 — Heatmap de corrélation des 30 features — batch 1

![Figure FEAT-02 — Heatmap de corrélation des 30 features — batch 1](../../../reports/kaggle/figures/03_features/fig_02_feature_correlation_heatmap.png)

**Question scientifique :** Quelles features sont colinéaires ou redondantes ?  
**Description :** Matrice de corrélation de Pearson 30×30 des features standardisées, batch 1.  
**Observations :** Des blocs de features sont fortement corrélés (statistiques de U, durées PRBS, features dérivées du même signal) ; certaines corrélations avoisinent 1.  
**Interprétation scientifique :** Des blocs de features très corrélés apparaissent (statistiques de U, durées PRBS), cohérents avec la colinéarité déjà documentée (rang 14/18 sur les features de sollicitation).  
**Implications :** Pour l'explicabilité et les modèles linéaires, il faut tenir compte de la redondance ; les modèles non linéaires peuvent exploiter ces corrélations sans identification causale.  
**Limites :** Corrélation linéaire descriptive sur un batch ; la corrélation n'implique pas la causalité.  
**Provenance :** `reports/kaggle/figures/03_features/fig_02_feature_correlation_heatmap.png` — SHA-256 `cb533f84c233513f727650c08e0a78b3b61213e6241a4cbbea1eae1325ba1500` — statut `GENERATED_VALIDATED` — protocole : Batch 1 (1–28), corrélation descriptive.


### Figure FEAT-03 — Corrélations features × cibles — batch 1

![Figure FEAT-03 — Corrélations features × cibles — batch 1](../../../reports/kaggle/figures/03_features/fig_03_feature_target_correlations.png)

**Question scientifique :** Quelles features sont linéairement associées aux cibles thermiques sur le développement ?  
**Description :** Heatmap des corrélations de Pearson entre les 30 features et les six cibles, batch 1.  
**Observations :** Les corrélations linéaires features–cibles sont majoritairement faibles à modérées, avec des valeurs plus marquées pour certaines composantes/cibles.  
**Interprétation scientifique :** Les corrélations linéaires sont globalement faibles à modérées, cohérentes avec la difficulté d'identification de HLC_mit.  
**Implications :** Les features prises isolément ont un pouvoir explicatif limité ; l'interprétation doit rester descriptive et non causale.  
**Limites :** Batch 1 uniquement ; corrélation linéaire ; ne capture pas les relations non linéaires.  
**Provenance :** `reports/kaggle/figures/03_features/fig_03_feature_target_correlations.png` — SHA-256 `a8a3667f309dccfc87696a91e0102d88f8ed945ecb539f2d74b94a09f468d226` — statut `GENERATED_VALIDATED` — protocole : Batch 1 (1–28), descriptif.


La colinéarité observée entre features est une limite d'interprétation et d'attribution individualisée ; elle ne démontre pas une non-identifiabilité physique intrinsèque. Corrélation n'est pas causalité.

# Chapitre 6 — Entraînement et convergence

Historiques disponibles M1–M5 (`training_history.csv`, 95–100 époques selon modèle) ; **M0 : historique d'entraînement indisponible** (66 métriques finales à step=0, aucune courbe reconstruite). Meilleures époques archivées : M1=100, M2=83 (95 époques exécutées), M3=98, M4=95, M5=98.

### Figure TRAIN-01 — Courbes train/val loss M1–M5 (M0 indisponible)

![Figure TRAIN-01 — Courbes train/val loss M1–M5 (M0 indisponible)](../../../reports/kaggle/figures/04_training/fig_01_training_loss_m1_m5.png)

**Question scientifique :** Comment les modèles M1–M5 convergent-ils sur le split interne 1–28 ?  
**Description :** Courbes train_loss et val_loss par époque pour M1–M5 ; panneau M0 explicite « Historique indisponible ».  
**Observations :** Pour M1–M5, la loss décroît puis se stabilise ; M1 et M3–M5 vont jusqu'à 100 époques, M2 s'arrête à 95 (best epoch 83) ; les meilleures époques archivées sont M1=100, M2=83, M3=98, M4=95, M5=98.  
**Interprétation scientifique :** Les pertes diminuent puis se stabilisent ; les meilleures époques sont 100, 83, 98, 95 et 98 pour M1–M5.  
**Implications :** M4 atteint la loss de validation la plus basse dans les archives ; cela reste un constat interne descriptif, pas une sélection.  
**Limites :** M0 indisponible : aucune courbe M0 fabriquée ; une seule seed (42) ; pas de validation indépendante.  
**Provenance :** `reports/kaggle/figures/04_training/fig_01_training_loss_m1_m5.png` — SHA-256 `0e7a51e24b918817eec7d6be59fb11b6ba5237f937984bb880122c85025cbd6a` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28 ; M0 : aucune courbe reconstruite.


### Figure TRAIN-02 — Historique de MAE HLC de validation par époque (M1–M5)

![Figure TRAIN-02 — Historique de MAE HLC de validation par époque (M1–M5)](../../../reports/kaggle/figures/04_training/fig_02_validation_mae_hlc_history_m1_m5.png)

**Question scientifique :** L'amélioration de la loss se traduit-elle par une baisse de la MAE HLC ?  
**Description :** MAE HLC de validation par époque pour M1–M5 ; panneau M0 « Historique indisponible ».  
**Observations :** La MAE HLC de validation diminue globalement avec les époques pour M1–M5, avec des fluctuations ; les valeurs finales se situent autour de 20–30 W/K selon le modèle.  
**Interprétation scientifique :** La MAE HLC décroît globalement avec l'entraînement mais avec des fluctuations inter-époques.  
**Implications :** Le suivi par époque justifie la sélection du checkpoint par val_loss, déjà archivée ; toute future campagne ne doit pas réentraîner.  
**Limites :** M0 indisponible ; fluctuations inter-époques ; pas de test final.  
**Provenance :** `reports/kaggle/figures/04_training/fig_02_validation_mae_hlc_history_m1_m5.png` — SHA-256 `2a3ab8aeb43bb8291a07852261f942774277f3391cadd19288bb714f7f3b7c8b` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28.


Les courbes M1–M5 montrent une convergence globale sans divergence visible ; M4 atteint la loss de validation la plus basse dans les archives. **M0 : Historique d'entraînement indisponible — aucune courbe M0 n'est produite.** Une seule seed (42) est disponible ; le déterminisme GPU strict n'est pas garanti.

# Chapitre 7 — Comparaison M0–M5

| Modèle | Nom | Architecture | Run ID | Paramètres | Historique | Checkpoint |
|---|---|---|---|---:|---|---|
| M0 | `M0_MeanBaseline` | `MeanBaseline` | `5e5bfd62a8b4432eaba8b047656ee783` | 0 | non | not_applicable |
| M1 | `M1_MLP` | `ThermalModel` | `39d01d12caed4b8f98d56cd0841e1875` | 4229 | oui | verified |
| M2 | `M2_CNN1D` | `ThermalCNN1D` | `229e22fcdfa246c2b6e0b52cab2a1cca` | 36581 | oui | verified |
| M3 | `M3_GRU` | `ThermalGRU` | `6a1a98273fd647479506680ffdc408e9` | 13381 | oui | verified |
| M4 | `M4_CNNGru` | `ThermalCNNGru` | `381c3194a2ab4888a0fabe1de1938e45` | 19557 | oui | verified |
| M5 | `M5_LSTM` | `ThermalLSTM` | `d3cb2752452940199829214975909c57` | 17733 | oui | verified |

### MAE internes par cible (unités : W/K pour HLC* ; h pour tau_*)

| Cible | M0 | M1 | M2 | M3 | M4 | M5 |
|---|---:|---:|---:|---:|---:|---:|
| HLC | 35.198 | 29.818 | 25.839 | 21.670 | 20.869 | 21.294 |
| HLC_mit | 22.366 | 21.436 | 21.251 | 19.997 | 19.530 | 19.946 |
| HLC_ext | 28.630 | 19.055 | 12.794 | 8.876 | 7.063 | 8.048 |
| tau_b | 27.920 | 21.896 | 19.967 | 17.480 | 17.001 | 17.414 |
| tau_n | 7.505 | 5.939 | 5.437 | 4.943 | 4.769 | 4.871 |
| tau_inf | 25.758 | 20.139 | 18.443 | 16.220 | 15.784 | 16.170 |

### R² internes par cible

| Cible | M0 | M1 | M2 | M3 | M4 | M5 |
|---|---:|---:|---:|---:|---:|---:|
| HLC | -0.000 | 0.257 | 0.440 | 0.601 | 0.632 | 0.616 |
| HLC_mit | -0.000 | 0.066 | 0.081 | 0.175 | 0.208 | 0.179 |
| HLC_ext | -0.000 | 0.464 | 0.737 | 0.865 | 0.913 | 0.892 |
| tau_b | -0.000 | 0.355 | 0.468 | 0.583 | 0.605 | 0.587 |
| tau_n | -0.000 | 0.333 | 0.450 | 0.544 | 0.575 | 0.557 |
| tau_inf | -0.000 | 0.359 | 0.468 | 0.579 | 0.601 | 0.583 |

### Figure COMP-01 — MAE par modèle et cible (M0–M5)

![Figure COMP-01 — MAE par modèle et cible (M0–M5)](../../../reports/kaggle/figures/05_model_comparison/fig_01_mae_heatmap.png)

**Question scientifique :** Comment les six modèles se comparent-ils sur MAE par cible en validation interne ?  
**Description :** Heatmap MAE par modèle M0–M5 et cible sur validation interne 1–28 (140 000 lignes).  
**Observations :** M4 présente les MAE descriptives les plus basses sur les six cibles ; exemples HLC : M0 35.198, M1 29.818, M2 25.839, M3 21.670, M4 20.869, M5 21.294 W/K. HLC_ext est la cible la mieux prédite.  
**Interprétation scientifique :** M4 présente les meilleures valeurs descriptives internes sur les 6 cibles ; aucune sélection officielle n'est prononcée.  
**Implications :** Classement descriptif uniquement ; tous les candidats restent non éligibles à la sélection officielle et aucun vainqueur n'est proclamé.  
**Limites :** Évaluation interne descriptive ; test 35–40 non exécuté ; protocoles d'environnement hérités variables (CPU/GPU).  
**Provenance :** `reports/kaggle/figures/05_model_comparison/fig_01_mae_heatmap.png` — SHA-256 `4bbfec35c00ec84671f954ebe4988624d39bc1b302fb67df6866b021b30c2163` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28, descriptif, tous candidats eligible_for_selection=false.


### Figure COMP-02 — RMSE par modèle et cible (M0–M5)

![Figure COMP-02 — RMSE par modèle et cible (M0–M5)](../../../reports/kaggle/figures/05_model_comparison/fig_02_rmse_heatmap.png)

**Question scientifique :** Comment les six modèles se comparent-ils sur RMSE par cible en validation interne ?  
**Description :** Heatmap RMSE par modèle et cible sur validation interne 1–28.  
**Observations :** Les RMSE suivent les tendances des MAE ; pour HLC : M4 26.079 W/K contre M0 42.983 W/K. Les queues d'erreur restent plus élevées pour HLC_mit et les constantes de temps.  
**Interprétation scientifique :** M4 présente les meilleures valeurs descriptives internes sur les 6 cibles ; aucune sélection officielle n'est prononcée.  
**Implications :** Une évaluation finale devra rapporter MAE et RMSE ensemble pour juger des erreurs extrêmes.  
**Limites :** Interne 1–28 ; RMSE n'est pas une métrique de sélection officielle ; pas de test final.  
**Provenance :** `reports/kaggle/figures/05_model_comparison/fig_02_rmse_heatmap.png` — SHA-256 `18125791a5d76286a53e496c2ae8ddf388ecbdc4500745dfbaec323ac752e8df` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28, descriptif, tous candidats eligible_for_selection=false.


### Figure COMP-03 — R² par modèle et cible (M0–M5)

![Figure COMP-03 — R² par modèle et cible (M0–M5)](../../../reports/kaggle/figures/05_model_comparison/fig_03_r2_heatmap.png)

**Question scientifique :** Comment les six modèles se comparent-ils sur R2 par cible en validation interne ?  
**Description :** Heatmap R² par modèle et cible sur validation interne 1–28 (échelle divergente centrée sur 0).  
**Observations :** R² HLC : M0 -0.000, M1 0.257, M2 0.440, M3 0.601, M4 0.632, M5 0.616. HLC_ext atteint 0.913 pour M4, alors que HLC_mit reste difficile (0.208).  
**Interprétation scientifique :** M4 présente les meilleures valeurs descriptives internes sur les 6 cibles ; aucune sélection officielle n'est prononcée.  
**Implications :** Les futures analyses devront distinguer performance globale et identifiabilité des composantes ; ne pas conclure à une non-identifiabilité physique absolue.  
**Limites :** R² interne descriptif ; le R² n'est pas un score global unique de sélection.  
**Provenance :** `reports/kaggle/figures/05_model_comparison/fig_03_r2_heatmap.png` — SHA-256 `8b269f45554744196aea0333b80bd90d438341d86c7e9c0cfd61b341b157ba8b` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28, descriptif, tous candidats eligible_for_selection=false.


### Figure COMP-04 — Nombre de paramètres des architectures M0–M5

![Figure COMP-04 — Nombre de paramètres des architectures M0–M5](../../../reports/kaggle/figures/05_model_comparison/fig_04_parameter_count.png)

**Question scientifique :** Quelle est la complexité paramétrique relative des six modèles ?  
**Description :** Diagramme du nombre de paramètres par architecture (M0–M5).  
**Observations :** M0=0, M1=4 229, M2=36 581, M3=13 381, M4=19 557, M5=17 733 paramètres entraînables.  
**Interprétation scientifique :** M0 a 0 paramètre ; M1 4 229 ; M2 36 581 ; M3 13 381 ; M4 19 557 ; M5 17 733 ; M2 est le plus lourd, M4 hybride compact.  
**Implications :** Le compromis performance/complexité est favorable à M4 sur ce benchmark interne, sans préjuger du coût d'inférence réel.  
**Limites :** Nombre de paramètres ≠ coût de calcul complet ni qualité de généralisation.  
**Provenance :** `reports/kaggle/figures/05_model_comparison/fig_04_parameter_count.png` — SHA-256 `83f2b8dccfc51cecd04abcafcdd0df5a35afd075173b4dda857d3e2dadc441f1` — statut `GENERATED_VALIDATED` — protocole : Architecture déclarée et vérifiée.


### Figure COMP-05 — Durée d'exécution rapportée M0–M5

![Figure COMP-05 — Durée d'exécution rapportée M0–M5](../../../reports/kaggle/figures/05_model_comparison/fig_05_training_duration_reported.png)

**Question scientifique :** Quels sont les temps d'exécution archivés par modèle ?  
**Description :** Durées d'exécution rapportées par modèle (execution_seconds pour M0/M1 ; train_seconds pour M2–M5).  
**Observations :** M0/M1 s'exécutent en ~100 s et ~1 029 s sur CPU ; M2–M5 nécessitent ~7 721–10 795 s sur GPU Kaggle Tesla T4 archivé.  
**Interprétation scientifique :** M0/M1 CPU sont plus rapides ; M2–M5 GPU Tesla T4 prennent ~2,1–3,0 h ; les champs sources diffèrent (execution vs train).  
**Implications :** Toute campagne future doit enregistrer séparément temps d'inférence et matériel ; ne pas comparer directement CPU/GPU sans normalisation.  
**Limites :** Sources hétérogènes (execution vs train ; CPU Kaggle vs GPU Tesla T4) ; comparaison purement indicative.  
**Provenance :** `reports/kaggle/figures/05_model_comparison/fig_05_training_duration_reported.png` — SHA-256 `6d31e0aa7d2d4d78f3d68b8802da23dbc5fbfb5fbc1b496be4c2e98e850d4f98` — statut `GENERATED_ARCHIVE_SOURCE` — protocole : Archives Kaggle/CPU-GPU ; unités et environnements différents à considérer avec prudence.


**Aucun vainqueur officiel n'est annoncé** : M4 présente les meilleures valeurs descriptives internes sur les six cibles, mais tous les candidats sont `eligible_for_selection=false` (`declared_descriptive_only`). Les valeurs proviennent du recalcul vérifié des prédictions internes (`final_comparison.json`), distinct des métriques archivées mais cohérentes. Les environnements archivés diffèrent (M0/M1 archive Kaggle CPU vs M2–M5 Kaggle GPU Tesla T4) et doivent être considérés dans toute lecture du coût.

# Chapitre 8 — Prédictions et résidus

### Figure PRED-01 — Réel vs prédit — M4 (validation interne)

![Figure PRED-01 — Réel vs prédit — M4 (validation interne)](../../../reports/kaggle/figures/06_predictions_residuals/fig_01_true_vs_pred_m4.png)

**Question scientifique :** Les prédictions M4 suivent-elles les valeurs réelles des six cibles ?  
**Description :** Scatter réel vs prédit pour M4, six cibles, échantillon déterministe de 5 000 lignes sur 140 000 (validation interne 1–28).  
**Observations :** Les points suivent globalement la diagonale, avec une dispersion plus large pour HLC_mit et les constantes de temps ; les extrêmes sont moins bien prédits.  
**Interprétation scientifique :** Les nuages suivent la diagonale mais avec dispersion, notamment pour HLC_mit et les constantes de temps.  
**Implications :** Une erreur moyenne faible ne signifie pas une prédiction fiable par simulation ; les intervalles/limites seront importants pour un usage réel.  
**Limites :** Échantillon de 5 000 lignes, M4 seul, validation interne ; pas de test indépendant.  
**Provenance :** `reports/kaggle/figures/06_predictions_residuals/fig_01_true_vs_pred_m4.png` — SHA-256 `a42be5c2dee3f1a71c891ae391bbf8cd859a4654a1213c99e5bbe74de6942cb0` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28.


### Figure PRED-02 — Distribution des résidus par cible — M4

![Figure PRED-02 — Distribution des résidus par cible — M4](../../../reports/kaggle/figures/06_predictions_residuals/fig_02_residual_distributions_m4.png)

**Question scientifique :** Les résidus M4 sont-ils centrés et quelle est leur dispersion par cible ?  
**Description :** Histogrammes des résidus (prédit − réel) par cible pour M4, 140 000 lignes de validation interne.  
**Observations :** Les résidus sont centrés autour de zéro avec des distributions approximativement symétriques et des queues ; les dispersions dépendent fortement de la cible.  
**Interprétation scientifique :** Les distributions sont approximativement centrées avec des queues et des biais modestes selon les cibles.  
**Implications :** Les analyses futures devront rapporter biais, quantiles et extrêmes par cible ; la moyenne seule masque les queues.  
**Limites :** Résidus internes 1–28 ; normalité non garantie ; pas de conclusion causale.  
**Provenance :** `reports/kaggle/figures/06_predictions_residuals/fig_02_residual_distributions_m4.png` — SHA-256 `0352615a04f969c8fd2c9ecc3cb4b407e3556c23d9e73dedc68526336e983dbb` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28 ; résidu = prédit − réel.


### Figure PRED-03 — MAE HLC par batch et par modèle

![Figure PRED-03 — MAE HLC par batch et par modèle](../../../reports/kaggle/figures/06_predictions_residuals/fig_03_batch_mae_hlc_all_models.png)

**Question scientifique :** La performance HLC est-elle stable entre les batches de validation interne ?  
**Description :** Heatmap de la MAE HLC par batch 1–28 et par modèle M0–M5.  
**Observations :** Les MAE HLC varient modérément entre batches pour chaque modèle ; la hiérarchie M4 < M3 < M5 < M2 < M1 < M0 est globalement stable.  
**Interprétation scientifique :** Les écarts inter-batchs restent limités sur le split interne ; M4/M3 dominent M0/M1 de manière cohérente.  
**Implications :** Une future évaluation par batch est indispensable ; la stabilité interne ne garantit pas la généralisation à 35–40.  
**Limites :** Moyenne globale et moyenne des batchs diffèrent ; aucun batch 29–34/35–40.  
**Provenance :** `reports/kaggle/figures/06_predictions_residuals/fig_03_batch_mae_hlc_all_models.png` — SHA-256 `dd64eee11456994efce6702083c08eeddf195a7f8258ac78ffd5a1a744232008` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28 ; MAE recalculée par batch.


### Figure PRED-04 — Biais moyen par modèle et cible

![Figure PRED-04 — Biais moyen par modèle et cible](../../../reports/kaggle/figures/06_predictions_residuals/fig_04_bias_by_target_and_model.png)

**Question scientifique :** Quels modèles présentent un biais systématique par cible ?  
**Description :** Heatmap du biais moyen (prédit − réel) par modèle et cible sur validation interne.  
**Observations :** M0 a un biais quasi nul par construction de moyenne ; M1–M5 présentent des biais variables selon les cibles, notamment sur les constantes de temps et HLC_mit.  
**Interprétation scientifique :** M0 a un biais quasi nul ; M1–M5 montrent des biais variables selon les cibles.  
**Implications :** Toute comparaison future doit inclure biais et NMBE par cible ; un biais nul n'est pas synonyme de faible erreur.  
**Limites :** Biais moyen global ; hétérogénéité et queues masquées ; interne 1–28.  
**Provenance :** `reports/kaggle/figures/06_predictions_residuals/fig_04_bias_by_target_and_model.png` — SHA-256 `c6ca3d2c088450be9579912c4b834c3eaf90c8aa46916db67504f084d28e9fa0` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28, descriptif.


Les résidus sont centrés autour de zéro avec des queues et des biais variables selon les cibles ; la convention est `r = prédit − réel`. Les MAE par batch sont stables sur 1–28 mais la moyenne globale et la moyenne des MAE par batch sont distinctes. Les extrêmes ne sont pas garantis couverts par la MAE moyenne.

# Chapitre 9 — Cohérence physique

### Figure PHYS-01 — Identité HLC = HLC_mit + HLC_ext — M4

![Figure PHYS-01 — Identité HLC = HLC_mit + HLC_ext — M4](../../../reports/kaggle/figures/07_physical_consistency/fig_01_hlc_identity_scatter_m4.png)

**Question scientifique :** L'identité physique HLC est-elle satisfaite par construction sur les prédictions M4 ?  
**Description :** Scatter HLC_pred vs HLC_mit_pred + HLC_ext_pred pour M4, échantillon 5 000, validation interne.  
**Observations :** Les points sont alignés sur la diagonale avec une précision numérique très élevée ; l'identité est construite par le modèle.  
**Interprétation scientifique :** Les points sont alignés sur la diagonale ; l'identité est structurelle et vérifiée à la tolérance du contrat.  
**Implications :** La cohérence physique ne doit pas être confondue avec la précision : un modèle peut être cohérent et imprécis sur une cible.  
**Limites :** Contrôle numérique sur prédictions internes ; ne garantit pas la qualité prédictive.  
**Provenance :** `reports/kaggle/figures/07_physical_consistency/fig_01_hlc_identity_scatter_m4.png` — SHA-256 `1dabfcf6c0833e3172a0a7a569aeceedba79d077eba3e4df02a599adadcad93b` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28.


### Figure PHYS-02 — Distribution des écarts d'identité HLC — M4

![Figure PHYS-02 — Distribution des écarts d'identité HLC — M4](../../../reports/kaggle/figures/07_physical_consistency/fig_02_hlc_identity_error_distribution_m4.png)

**Question scientifique :** Quelle est l'amplitude des écarts numériques à l'identité HLC ?  
**Description :** Distribution des écarts absolus |HLC_pred − (HLC_mit_pred + HLC_ext_pred)| pour M4, échelle log, tolérance 1e-3 W/K.  
**Observations :** Les écarts sont très concentrés vers zéro, très inférieurs à la tolérance 1e-3 W/K ; l'écart maximal rapporté pour M4 est ~1.53e-05 W/K.  
**Interprétation scientifique :** Les écarts restent très inférieurs à la tolérance du contrat (écart maximal rapporté ~1.53e-05 W/K).  
**Implications :** La contrainte physique est prête pour la future campagne ; un contrôle de fréquence de violation sera maintenu.  
**Limites :** Précision numérique ; ne mesure pas l'erreur de prédiction.  
**Provenance :** `reports/kaggle/figures/07_physical_consistency/fig_02_hlc_identity_error_distribution_m4.png` — SHA-256 `7f02fd8c5f24f18a88056f62ab77156d3435df33ff2229d1ae330d2433d09a4f` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28 ; tolérance contrat 1e-3 W/K.


### Figure PHYS-03 — Taux de prédictions positives par modèle et cible

![Figure PHYS-03 — Taux de prédictions positives par modèle et cible](../../../reports/kaggle/figures/07_physical_consistency/fig_03_positivity_rates_all_models.png)

**Question scientifique :** Les contraintes de positivité des six cibles sont-elles respectées ?  
**Description :** Heatmap des taux de prédictions positives (%) par modèle et cible, validation interne 1–28.  
**Observations :** Tous les modèles et toutes les cibles présentent 100 % de prédictions positives sur la validation interne.  
**Interprétation scientifique :** 100 % des prédictions sont positives pour tous les modèles et cibles sur la validation interne.  
**Implications :** La contrainte de positivité est respectée sur la population interne ; une surveillance reste nécessaire hors distribution.  
**Limites :** Validation interne uniquement ; ne garantit pas la positivité sur 35–40 ou des données réelles.  
**Provenance :** `reports/kaggle/figures/07_physical_consistency/fig_03_positivity_rates_all_models.png` — SHA-256 `0abd8e5a31ddf26d00f18af2122e58aaf94070d8498ad15cb1319c1498debec0` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28.


La positivité est de **100 %** sur les prédictions internes M0–M5. L'identité `HLC = HLC_mit + HLC_ext` est respectée par construction avec un écart maximal interne M4 d'environ `1.526e-05 W/K` pour une tolérance de `1e-3 W/K`. La cohérence physique ne signifie pas précision prédictive. La forte corrélation historique entre `tau_b` et `tau_inf` observée dans les analyses Mission 2 limite l'attribution individualisée mais ne démontre pas une impossibilité physique d'identification.

# Chapitre 10 — Mission 2

Mission 2 regroupe les analyses descriptives A–J sur la table analytique interne (140 000 lignes × 44 colonnes) : **M3 GRU v6** et **M4 CNNGru**. Les 12 figures sont réutilisées telles quelles depuis les campagnes validées (copies sans modification). L'analyse `reports/m2_scientific_analysis` sur les batches **29–34** est un protocole historique distinct et n'est pas fusionnée ici.

### Figure M2-M4-01 — Mission 2 (M4) — fig_01_correlations_abs_error_spearman

![Figure M2-M4-01 — Mission 2 (M4) — fig_01_correlations_abs_error_spearman](../../../reports/kaggle/figures/08_mission2/m4_fig_01_correlations_abs_error_spearman.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M4) — fig_01_correlations_abs_error_spearman — Mission 2 M4, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M4 : 648 tests de corrélation, 106 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m4_fig_01_correlations_abs_error_spearman.png` — SHA-256 `043adc4e4ed51cb590f000813aeb817e317525790eb7a5915658e67e27c35694` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M4-02 — Mission 2 (M4) — fig_02_error_matrices_6x6

![Figure M2-M4-02 — Mission 2 (M4) — fig_02_error_matrices_6x6](../../../reports/kaggle/figures/08_mission2/m4_fig_02_error_matrices_6x6.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M4) — fig_02_error_matrices_6x6 — Mission 2 M4, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M4 : 648 tests de corrélation, 106 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m4_fig_02_error_matrices_6x6.png` — SHA-256 `7bc7a5d740962de53c0111d395f9bccc2f3a00a8b9aa3b78ebb593011b93211d` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M4-03 — Mission 2 (M4) — fig_03_quintiles_T_int_mean

![Figure M2-M4-03 — Mission 2 (M4) — fig_03_quintiles_T_int_mean](../../../reports/kaggle/figures/08_mission2/m4_fig_03_quintiles_T_int_mean.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M4) — fig_03_quintiles_T_int_mean — Mission 2 M4, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M4 : 648 tests de corrélation, 106 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m4_fig_03_quintiles_T_int_mean.png` — SHA-256 `c0ceb0ccf33790ecb1317c762704978f4878fbd057481e9f0907014f3a63454d` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M4-04 — Mission 2 (M4) — fig_04_batch_relative_mae

![Figure M2-M4-04 — Mission 2 (M4) — fig_04_batch_relative_mae](../../../reports/kaggle/figures/08_mission2/m4_fig_04_batch_relative_mae.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M4) — fig_04_batch_relative_mae — Mission 2 M4, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M4 : 648 tests de corrélation, 106 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m4_fig_04_batch_relative_mae.png` — SHA-256 `990c94102c7f1f853078bbe889c4f51ea86be6b01ff31a4dc5cce7ed8c07d643` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M4-05 — Mission 2 (M4) — fig_05_pareto_batches

![Figure M2-M4-05 — Mission 2 (M4) — fig_05_pareto_batches](../../../reports/kaggle/figures/08_mission2/m4_fig_05_pareto_batches.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M4) — fig_05_pareto_batches — Mission 2 M4, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M4 : 648 tests de corrélation, 106 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m4_fig_05_pareto_batches.png` — SHA-256 `f9b42dca4b00568a7f469582cbae0ddc995cde5d88cf9c0acf0e7e33c3667c60` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M4-06 — Mission 2 (M4) — fig_06_identifiability_summary

![Figure M2-M4-06 — Mission 2 (M4) — fig_06_identifiability_summary](../../../reports/kaggle/figures/08_mission2/m4_fig_06_identifiability_summary.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M4) — fig_06_identifiability_summary — Mission 2 M4, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M4 : 648 tests de corrélation, 106 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m4_fig_06_identifiability_summary.png` — SHA-256 `6c622f0d02ae3fc7cfff4da8a0e77aaf88ea257c59bea4d1efbd80ff18774f45` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M3V6-01 — Mission 2 (M3v6) — fig_01_correlations_abs_error_spearman

![Figure M2-M3V6-01 — Mission 2 (M3v6) — fig_01_correlations_abs_error_spearman](../../../reports/kaggle/figures/08_mission2/m3v6_fig_01_correlations_abs_error_spearman.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M3v6) — fig_01_correlations_abs_error_spearman — Mission 2 M3v6, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M3v6 : 648 tests de corrélation, 104 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m3v6_fig_01_correlations_abs_error_spearman.png` — SHA-256 `8164b71ecad1160bf1f5b0d132b8cd5b5eb7276637c2ea5a63cbaef7693945a7` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M3V6-02 — Mission 2 (M3v6) — fig_02_error_matrices_6x6

![Figure M2-M3V6-02 — Mission 2 (M3v6) — fig_02_error_matrices_6x6](../../../reports/kaggle/figures/08_mission2/m3v6_fig_02_error_matrices_6x6.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M3v6) — fig_02_error_matrices_6x6 — Mission 2 M3v6, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M3v6 : 648 tests de corrélation, 104 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m3v6_fig_02_error_matrices_6x6.png` — SHA-256 `5cc8efcae5d5e3d36a26e465589e89a28b4f6b07732ef05fc4883d22eca33239` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M3V6-03 — Mission 2 (M3v6) — fig_03_quintiles_T_int_mean

![Figure M2-M3V6-03 — Mission 2 (M3v6) — fig_03_quintiles_T_int_mean](../../../reports/kaggle/figures/08_mission2/m3v6_fig_03_quintiles_T_int_mean.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M3v6) — fig_03_quintiles_T_int_mean — Mission 2 M3v6, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M3v6 : 648 tests de corrélation, 104 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m3v6_fig_03_quintiles_T_int_mean.png` — SHA-256 `ad3cdfaecaa8e090a67237f91117d3dd84886028920d9f8a10a380fa54045330` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M3V6-04 — Mission 2 (M3v6) — fig_04_batch_relative_mae

![Figure M2-M3V6-04 — Mission 2 (M3v6) — fig_04_batch_relative_mae](../../../reports/kaggle/figures/08_mission2/m3v6_fig_04_batch_relative_mae.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M3v6) — fig_04_batch_relative_mae — Mission 2 M3v6, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M3v6 : 648 tests de corrélation, 104 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m3v6_fig_04_batch_relative_mae.png` — SHA-256 `3a204dfceebe7f4c481670c8dfa8f3184d4d78b7595f496468f589a931bfc134` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M3V6-05 — Mission 2 (M3v6) — fig_05_pareto_batches

![Figure M2-M3V6-05 — Mission 2 (M3v6) — fig_05_pareto_batches](../../../reports/kaggle/figures/08_mission2/m3v6_fig_05_pareto_batches.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M3v6) — fig_05_pareto_batches — Mission 2 M3v6, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M3v6 : 648 tests de corrélation, 104 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m3v6_fig_05_pareto_batches.png` — SHA-256 `678eab5e847b89db7a0998c91cf3d8f0c9205db6c932d4ee3732fe374e41c1c3` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.

### Figure M2-M3V6-06 — Mission 2 (M3v6) — fig_06_identifiability_summary

![Figure M2-M3V6-06 — Mission 2 (M3v6) — fig_06_identifiability_summary](../../../reports/kaggle/figures/08_mission2/m3v6_fig_06_identifiability_summary.png)

**Question scientifique :** Relations entre features de sollicitation et erreurs absolues (corrélations de Spearman, tests BH).  
**Description :** Mission 2 (M3v6) — fig_06_identifiability_summary — Mission 2 M3v6, validation interne 1–28, analyses descriptives A–J.  
**Observations :** Les corrélations significatives restent faibles à modérées ; des features énergétiques/temporelles ressortent pour certaines cibles, avec multiplicité contrôlée par BH. Pour M3v6 : 648 tests de corrélation, 104 significatifs après BH.  
**Interprétation scientifique :** Les features de sollicitation peuvent moduler l'erreur, sans démontrer de causalité ; laForce des associations varie selon le modèle et la cible.  
**Implications :** À exploiter comme pistes descriptives de sous-populations, pas comme règles causales.  
**Limites :** Analyse descriptive sur 140 000 lignes internes 1–28 ; tests multiples ; 8 figures par modèle archivées. Figure réutilisée telle quelle depuis un manifeste validé.  
**Provenance :** `reports/kaggle/figures/08_mission2/m3v6_fig_06_identifiability_summary.png` — SHA-256 `0c44cc84a40a127a5f7bd7e1ee4ee385697a20222678a8c6576eb6c97628818e` — statut `REUSED_VALIDATED` — protocole : Mission 2 interne split 1–28, descriptif, causal_claim=false.


Synthèse : 648 tests de corrélation |erreur| pour M3 v6 (`104` significatifs après BH) et analyses analogues M4 ; les associations restent descriptives et faibles à modérées. Les figures de quintiles, Pareto, stabilité par batch et identifiabilité documentent la variabilité interne, sans preuve causale. `causal_claim=false`, `test_batches_accessed=false`.

# Chapitre 11 — SHAP et Captum

Campagne archivée **p29 v2** : `27` tentatives, **`24` succès**, **`3` échecs** `shap_deep` (M3/M4/M5) pour cause de `background requis pour shap_deep`, `device=cpu`, `sample_size=8`, `seed=42`, `window_size=10`. La campagne p29 v1 (15 succès / 27, échecs multiples) est historique et distincte. Aucune nouvelle campagne n'a été exécutée.

### Figure EXPLAI-01 — Importance globale moyenne par méthode et cible — p29 v2

![Figure EXPLAI-01 — Importance globale moyenne par méthode et cible — p29 v2](../../../reports/kaggle/figures/09_explainability/fig_01_global_importance_method_target.png)

**Question scientifique :** Quelles méthodes d'attribution produisent les plus fortes amplitudes moyennes par modèle et cible ?  
**Description :** Heatmaps de l'importance moyenne `mean_abs` par méthode, modèle (M3/M4/M5) et cible à partir de p29 v2 (8 échantillons).  
**Observations :** Les amplitudes varient fortement selon la méthode et la cible ; `shap_deep` est absent car 3 tentatives ont échoué ; les autres méthodes Captum/SHAP sont représentées.  
**Interprétation scientifique :** Les amplitudes varient fortement selon méthode/cible ; `shap_deep` est absent car 3 échecs (background requis).  
**Implications :** L'explicabilité doit être présentée par méthode et par cible, comme analyse descriptive de sensibilité ; elle ne doit pas être utilisée comme preuve causale.  
**Limites :** 8 échantillons, device CPU, échecs shap_deep non contournés ; attribution HLC dérivée et non indépendante.  
**Provenance :** `reports/kaggle/figures/09_explainability/fig_01_global_importance_method_target.png` — SHA-256 `8afdc348cd91335759f5e41555f9fc6c6e7cf65e4f8fed368e465556f401baaf` — statut `GENERATED_ARCHIVE_SOURCE` — protocole : Campagne p29 v2 archivée, device=cpu, sample_size=8, seed=42 ; aucune nouvelle inférence.

### Figure EXPLAI-02 — Profils temporels Integrated Gradients (HLC_mit)

![Figure EXPLAI-02 — Profils temporels Integrated Gradients (HLC_mit)](../../../reports/kaggle/figures/09_explainability/fig_02_integrated_gradients_temporal_profiles.png)

**Question scientifique :** Où les attributions Integrated Gradients se concentrent-elles dans la fenêtre temporelle pour HLC_mit ?  
**Description :** Profils temporels moyens |attribution| Integrated Gradients pour la cible HLC_mit, canaux T_int/U, modèles M3/M4/M5.  
**Observations :** Les profils montrent une concentration temporelle variable selon le modèle et le canal ; les amplitudes sont plus marquées sur certaines portions de la fenêtre de 8 h.  
**Interprétation scientifique :** Les profils montrent la localisation temporelle des attributions ; les amplitudes restent dépendantes de l'échelle et de l'échantillon.  
**Implications :** Une analyse de stabilité et de dépendance temporelle pourrait guider l'ingénierie de features, sans conclure causalement.  
**Limites :** Méthode unique (IG), 8 échantillons, photos d'archives p29 v2 ; aucune nouvelle exécution.  
**Provenance :** `reports/kaggle/figures/09_explainability/fig_02_integrated_gradients_temporal_profiles.png` — SHA-256 `ff9c7e91245bcf748b3c377d583510373860ed93163a90d68baac8ce60c2acf0` — statut `GENERATED_ARCHIVE_SOURCE` — protocole : p29 v2 archivé, device=cpu, seed=42 ; agrégation illustrative.

### Figure EXPLAI-03 — Couverture des méthodes d'explicabilité — p29 v2

![Figure EXPLAI-03 — Couverture des méthodes d'explicabilité — p29 v2](../../../reports/kaggle/figures/09_explainability/fig_03_campaign_method_coverage_status.png)

**Question scientifique :** Quelles méthodes ont réellement réussi lors de la campagne p29 v2 archivée ?  
**Description :** Barres de couverture des méthodes d'explicabilité p29 v2 : succès et échecs par méthode.  
**Observations :** 27 tentatives au total : 24 succès et 3 échecs, tous concentrés sur `shap_deep` pour M3/M4/M5 (`background requis`).  
**Interprétation scientifique :** Toutes les méthodes réussissent sauf `shap_deep` (3 échecs M3/M4/M5 dus à l'absence de background).  
**Implications :** Toute comparaison SHAP future devra fournir un background ou rester limitée aux méthodes disponibles ; aucune imputation de résultats manquants.  
**Limites :** Archives uniquement ; pas de nouvelles exécutions ; HLC dérivé ; pas de causalité.  
**Provenance :** `reports/kaggle/figures/09_explainability/fig_03_campaign_method_coverage_status.png` — SHA-256 `5c1d0c1b3f9f122cd880684d15325a1db5a12222cac5e9c2fdac7595cab6816e` — statut `GENERATED_ARCHIVE_SOURCE` — protocole : Campagne archivée : 27 tentatives, 24 succès, 3 échecs shap_deep.


Les attributions sont des sensibilités descriptives : l'attribution de `HLC` est dérivée de `HLC_mit + HLC_ext` et non indépendante ; les échelles entre méthodes ne sont pas directement comparables ; aucune preuve causale ne peut être tirée. Les échecs `shap_deep` ne sont ni masqués ni imputés.

# Chapitre 12 — Synthèse globale

### Figure DASH-01 — Dashboard global interne CoEnergy

![Figure DASH-01 — Dashboard global interne CoEnergy](../../../reports/kaggle/figures/10_global_dashboard/fig_01_global_dashboard_internal.png)

**Question scientifique :** Quel est l'état synthétique vérifié des modèles, de la physique, de la Mission 2 et des limites ?  
**Description :** Dashboard de synthèse interne : MAE/R² HLC M0–M5, complexité, statut des runs/gates et limites.  
**Observations :** M4 est le meilleur descriptif interne (MAE HLC 20.87 W/K, R² 0.632) ; M0 est la baseline ; les gates de release sont bloquées et le test final n'est pas exécuté.  
**Interprétation scientifique :** M4 est le meilleur descriptif interne (MAE HLC 20.87 W/K, R² 0.632) sans sélection officielle ; la validation indépendante reste bloquée.  
**Implications :** Le dashboard sert de synthèse pédagogique et non de preuve de généralisation ; les prochaines étapes sont la décision G05, P14/G07 et la campagne finale.  
**Limites :** Synthèse interne 1–28 ; M0 sans historique ; Optuna/SHAP Deep/final absents.  
**Provenance :** `reports/kaggle/figures/10_global_dashboard/fig_01_global_dashboard_internal.png` — SHA-256 `d4b1f5adc9c09646a8057744c8f841160eb64761e0c36d96ac68d6f12a37ffb2` — statut `GENERATED_VALIDATED` — protocole : Validation interne 1–28 uniquement ; aucun test final 35–40.


Synthèse transversale : six modèles entraînés et vérifiés, évaluation interne descriptive sur 140 000 lignes, M4 meilleur descriptif interne sans sélection officielle, contraintes physiques respectées, explicabilité partielle et Mission 2 descriptive. **Toutes les conclusions restent internes** : le test 35–40 n'est pas exécuté et la release reste `BLOCKED` (G05 `PASS_WITH_WARNINGS`, G07 `FAIL`, G10 `BLOCKED`, G15 `NOT_EXECUTED` ; autorisation `NOT_GRANTED`).

# Chapitre 13 — Limites et perspectives

**Limites scientifiques** :

- Validation interne uniquement (split `row_random` 1–28) ; aucune généralisation indépendante établie ; le test 35–40 reste verrouillé (`NOT_EXECUTED_BLOCKED`).
- Identifiabilité : `HLC_mit` difficile à prédire seul (R² interne M4 `0.208`), colinéarité forte des features de sollicitation (18 features, rang 14 dans l'analyse historique), `tau_b`/`tau_inf` corrélés ; pas de preuve de non-identifiabilité physique absolue.
- Biais et dispersion : biais variables selon les cibles ; queues d'erreur et extrêmes imparfaitement couverts par les métriques moyennes.
- Mission 2 et explicabilité descriptives, sans causalité ; 3 échecs `shap_deep` non contournés.
- Divergence de procédure : M0/M1 libellés `local_cpu` mais archives Kaggle CPU (Python 3.13.18/torch 2.11.0+cpu) ; M2 coquille de boîtier historique ; G05 `PASS_WITH_WARNINGS` sur l'identité historique M4 ; proposition v002 non activée.

**Limites techniques** :

- Historique d'entraînement M0 indisponible (aucune courbe M0 fabriquée) ; une seule seed 42 ; déterminisme GPU non garanti.
- Optuna non exécuté (`BLOCKED_GPU_QUOTA_AND_BUDGET`, `ABANDONED_OUT_OF_SCOPE`) ; multi-seeds/Deep Ensemble non exécutés ; exécution Kaggle réelle du notebook final non réalisée.
- 107 figures historiques non vérifiées par hash de figure (inventoriées et exclues du rapport) ; 12 figures Mission 2 réutilisées depuis manifestes validés ; doublons exacts conservés sans suppression.
- Aucune donnée 35–40 ni dataset final accédé ; aucune sélection officielle de release prononcée.

**Perspectives** : décision humaine sur G05, implémentation/test G07/P14, réévaluation complète G01–G15, puis campagne indépendante séparée selon `docs/reports/phase_g_preregistration/future_campaign_execution_plan.md` ; aucune modification des critères après observation.

# Chapitre 14 — Conclusion scientifique

1. **Ce que montrent réellement les expériences** : sur la validation interne 1–28, les six modèles prédisent les paramètres thermiques avec des performances variables ; M4 obtient les meilleures métriques descriptives mais aucune validation indépendante n'existe.
2. **Cibles les plus difficiles** : `HLC_mit` (R² interne M4 `0.208`) et les constantes de temps, en particulier la répartition interne/externe de HLC ; `HLC_ext` est la mieux prédite (R² `0.913`).
3. **Différences entre architectures** : M0 baseline est la plus faible ; M1 MLP améliore mais reste en retrait ; les architectures séquentielles M2–M5 améliorent HLC ; M4 CNN1D-GRU offre le meilleur compromis descriptif interne avec 19 557 paramètres.
4. **Contraintes physiques** : positivité 100 % et identité `HLC = HLC_mit + HLC_ext` respectée à la tolérance, par construction ; ce n'est pas une preuve de précision.
5. **Limites d'identifiabilité** : colinéarité forte des features, difficulté sur `HLC_mit`, corrélation `tau_b`/`tau_inf`, dépendance algébrique des erreurs HLC — limites descriptives et non preuves d'impossibilité.
6. **Explicabilité** : p29 v2 montre des différences d'attributions selon méthodes/modèles/cibles ; `shap_deep` indisponible (3 échecs) ; HLC dérivé ; aucune causalité.
7. **Expériences nécessaires** : décision humaine G05, mécanisme officiel P14/G07, réévaluation des gates, puis campagne indépendante M0–M5 pré-enregistrée sur 35–40 sans réentraînement ni sélection rétroactive ; aucune extrapolation n'est possible aujourd'hui.

# Glossaire

- **HLC** : coefficient global de déperdition thermique (W/K), reconstruit comme `HLC_mit + HLC_ext`.
- **HLC_mit / HLC_ext** : composantes interne/externe de HLC (W/K).
- **tau_b, tau_n, tau_inf** : constantes de temps (heures dans le dépôt).
- **internal_v001** : split interne row_random 90/10 seed 42 sur batches 1–28 (1 260 000 train / 140 000 validation).
- **features_30_v002** : contrat de 30 features (16 statistiques, 8 temporelles, 4 chauffage, 2 physiques).
- **MAE / RMSE / R² / NMBE / biais** : métriques internes définies dans `docs/reports/phase_g_preregistration/metric_definitions.json`.
- **Gates G01–G15** : conditions de release ; état actuel `{'PASS': 11, 'PASS_WITH_WARNINGS': 1, 'FAIL': 1, 'BLOCKED': 1, 'NOT_EXECUTED': 1}` ; release `BLOCKED`.
- **P14** : garde d'accès test ; `P14_ACCESS_IMPLEMENTED=false`, aucun accès 35–40.
- **Mission 2** : analyses descriptives A–J sur table analytique interne ; `causal_claim=false`.
- **p29 v2** : campagne d'explicabilité Captum/SHAP archivée (27 tentatives, 24 succès, 3 échecs shap_deep).

# Annexe A — Inventaire des figures et couverture

- **Figures primaires inventoriées** (tous répertoires `figures/`, `reports/`, `docs/` hors rapports Phase G) : **173** ; SHA uniques : **132** ; groupes de doublons exacts : **40** (dont copies Mission 2 et courbes individuelles ; originaux conservés).
- **Figures éligibles** : **38** ; **intégrées** : **38** ; **exclues** : **135** ; **interprétées** : **38** ; **sans interprétation parmi les intégrées** : 0.
- **Statuts d'inventaire** :

| Statut | Nombre |
|---|---:|
| `EXCLUDED` | 51 |
| `EXISTING_UNVERIFIED` | 84 |
| `GENERATED_ARCHIVE_SOURCE` | 4 |
| `GENERATED_VALIDATED` | 22 |
| `REUSED_VALIDATED` | 12 |

- **PDF compagnons** : 10 exports vectoriels associés aux PNG (même figure, non recomptés).
- **Éléments manquants/bloqués** : historique M0 `MISSING` ; `shap_deep` `BLOCKED` ; figures 35–40 `BLOCKED` ; Optuna `BLOCKED`.
- **Doublons exacts (extrait)** :

- `eaef88a52043…` : `reports/5d0dcf596daa48939b758095a3f1da72/training_curves.png`, `reports/ac2d5593d7b344c6a21a2081424ad625/training_curves.png`
- `cf0db45092f7…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M3_GRU__HLC__distribution.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M3_GRU__HLC__distribution.png`
- `74a8ae78f343…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M3_GRU__HLC__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M3_GRU__HLC__temporal_channel.png`
- `883df86482eb…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M3_GRU__HLC_ext__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M3_GRU__HLC_ext__temporal_channel.png`
- `715cb1af3538…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M3_GRU__HLC_mit__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M3_GRU__HLC_mit__temporal_channel.png`
- `312dfabe1f69…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M3_GRU__tau_b__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M3_GRU__tau_b__temporal_channel.png`
- `186dabcc8424…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M3_GRU__tau_inf__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M3_GRU__tau_inf__temporal_channel.png`
- `3b5219527d75…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M3_GRU__tau_n__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M3_GRU__tau_n__temporal_channel.png`
- `9a32c3eb869d…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M4_CNNGru__HLC__distribution.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M4_CNNGru__HLC__distribution.png`
- `89abd217286e…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M4_CNNGru__HLC__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M4_CNNGru__HLC__temporal_channel.png`
- `44b369726e12…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M4_CNNGru__HLC_ext__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M4_CNNGru__HLC_ext__temporal_channel.png`
- `05da3f349093…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M4_CNNGru__HLC_mit__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M4_CNNGru__HLC_mit__temporal_channel.png`
- `9ebfc5776962…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M4_CNNGru__tau_b__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M4_CNNGru__tau_b__temporal_channel.png`
- `76f1aade55fe…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M4_CNNGru__tau_inf__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M4_CNNGru__tau_inf__temporal_channel.png`
- `2f597122aa64…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M4_CNNGru__tau_n__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M4_CNNGru__tau_n__temporal_channel.png`
- `df4cc234af07…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M5_LSTM__HLC__distribution.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M5_LSTM__HLC__distribution.png`
- `21b30e374ce5…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M5_LSTM__HLC__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M5_LSTM__HLC__temporal_channel.png`
- `ec4fe6bd79a7…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M5_LSTM__HLC_ext__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M5_LSTM__HLC_ext__temporal_channel.png`
- `dc9752a50211…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M5_LSTM__HLC_mit__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M5_LSTM__HLC_mit__temporal_channel.png`
- `1dc88ccba29e…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M5_LSTM__tau_b__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M5_LSTM__tau_b__temporal_channel.png`
- `650c31517412…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M5_LSTM__tau_inf__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M5_LSTM__tau_inf__temporal_channel.png`
- `c1a6fc28a6b0…` : `reports/explainability/p5_real_models_m3_m4_m5_v001/plots/M5_LSTM__tau_n__temporal_channel.png`, `reports/kaggle/raw/p29_explainability_v1/output/explainability/plots/M5_LSTM__tau_n__temporal_channel.png`
- `8164b71ecad1…` : `reports/kaggle/figures/08_mission2/m3v6_fig_01_correlations_abs_error_spearman.png`, `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_01_correlations_abs_error_spearman.png`
- `5cc8efcae5d5…` : `reports/kaggle/figures/08_mission2/m3v6_fig_02_error_matrices_6x6.png`, `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_02_error_matrices_6x6.png`
- `ad3cdfaecaa8…` : `reports/kaggle/figures/08_mission2/m3v6_fig_03_quintiles_T_int_mean.png`, `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/figures/fig_03_quintiles_T_int_mean.png`

*(15 autres groupes de doublons exacts dans `figure_inventory.json`.)*

- Inventaire détaillé et interprétations : `docs/reports/scientific_figure_analysis/figure_inventory.json`, `figure_interpretation_catalog.json`.
- **Aucune figure n'a été supprimée, déplacée ou modifiée.**

# Annexe B — Sources et reproductibilité

- Source éditable : `docs/reports/scientific_figure_analysis/coenergy_scientific_results_report.md` ; PDF : `coenergy_scientific_results_report.pdf`.
- Script reproductible : `scripts/build_scientific_results_report.py`.
- Sources internes vérifiées : `reports/final/final_validation_report.json`, `reports/final_comparison/final_comparison.json`, `reports/final/mlflow_sqlite_validation_report.json`, `reports/kaggle/figures/figure_catalog.json`, `notebook_summary_tables.json`, Mission 2 M3 v6/M4, p29 v2, `configs/releases/coenergy_m4_release_v001.json`.
- Protocole de future campagne : `docs/reports/phase_g_preregistration/preregistration_protocol.md` et fichiers associés.
- **Aucun accès 35–40, aucun entraînement, aucune Optuna, aucune nouvelle campagne SHAP/Captum.**
