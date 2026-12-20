# Mission 2 A–J sur M4 CNN1D-GRU — comparaison scientifique M3 / M4

> **Portée** : analyses descriptives sur le split interne `internal_v001`
> (batches 1–28, `n = 140 000`). **Aucune validation finale indépendante** :
> les batches 35–40 n'ont jamais été lus, listés ou hachés. Tous les résultats
> restent descriptifs (`causal_claim=false`, `eligible_for_selection=false`).
> M4 n'est pas sélectionné officiellement.

---

## 1. Objectif de la comparaison

Étudier, sur les prédictions de validation interne du modèle **M4 CNN1D-GRU**,
les associations entre les 18 paramètres/caractéristiques de sollicitation et
les erreurs de prédiction des six grandeurs physiques (`HLC`, `HLC_mit`,
`HLC_ext`, `tau_b`, `tau_n`, `tau_inf`), selon la méthodologie Mission 2 A–J
déjà appliquée à **M3 GRU**, puis comparer les deux campagnes :

1. quels paramètres de sollicitation sont associés à des erreurs plus
   importantes ou plus faibles ?
2. ces relations diffèrent-elles selon les grandeurs physiques, les familles
   HLC/Hb/CDT et les compromis entre indicateurs ?

La comparaison distingue explicitement précision, sensibilité aux
sollicitations, robustesse inter-batch, biais et dispersion. Aucune conclusion
causale n'est tirée de ces analyses observationnelles.

## 2. Provenance exacte des deux runs

| Élément | M3 GRU | M4 CNN1D-GRU |
|---|---|---|
| Run MLflow | `6a1a98273fd647479506680ffdc408e9` | `381c3194a2ab4888a0fabe1de1938e45` |
| Répertoire d'artefacts | `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/reports/6a1a98273fd647479506680ffdc408e9/` | `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45/` |
| `validation_predictions.csv` SHA-256 | `276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564` | `72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b` |
| Checkpoint `best_model.pt` SHA-256 | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` |
| Statut de vérification / publication | vérifié (campagne M3 publiée) | `VERIFIED` / `PUBLICATION_COMPLETED` (`verification_issues=[]`) |
| `test_used` | `false` | `false` |
| `historical_29_34_used_for_selection` | `false` | `false` |
| Split | `internal_v001`, hash `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`, fichier SHA `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6` | identique (inchangé) |
| Normalisation | hash `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28`, `fit_on=train_only` (1 260 000 lignes) | identique (inchangé) |
| Dataset fingerprint | `577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917` | identique |
| Commit git | `5c13eaaa83340767e27a3540ea0ca04d2742a0e4` | identique |
| Campagne analytique | `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/` (manifeste SHA `fdfc4c3a0e0c53a1356316f7ba2dec27a180ab75c1acff17c000bdd8810afc7e`) | `reports/kaggle/raw/p23_mission2_m4_v001/` (manifeste SHA `6fee79a293e12b089d7e72f9c6e690aed162c1402cb8e761fccbe4875db84df7`) |
| Audit de provenance | `PASS_WITH_WARNINGS` (52 PASS, 1 WARNING) | **`PASS`** (42 PASS, 0 FAIL, 0 WARNING) |

Aucun réentraînement, aucun nouveau seed (seed 42), aucun essai GPU, aucune
modification des sorties M3 (`p23_mission2_v6`), du split `internal_v001`, du
verrou `configs/final_protocol.lock.json` ni des artefacts bruts Kaggle.
Optuna reste `ABANDONED_OUT_OF_SCOPE`.

### Artefacts M4 produits (`reports/kaggle/raw/p23_mission2_m4_v001/`)

- Table analytique : `mission2_analytic_table_m4.parquet`
  (SHA `b2a5396346360c33a4a83580db903113720f9b2519e592563020876ca391e51d`,
  140 000 × 44).
- Analyses A–J : `analysis_A_correlations.csv` … `analysis_J_recommendations.{json,md}`.
- Figures (6 PNG) : `figures/fig_01…fig_06`.
- Rapports : `mission2_complete_report.md`, `mission2_provenance_audit.{json,md}`,
  `mission2_alignment_report.json`, `mission2_complete_metrics.json`,
  `mission2_complete_manifest.json`.
- Comparaison M3/M4 : `comparison/comparison_m3_m4_*.{csv,json}` (10 fichiers),
  synthèse SHA `15d5f1cd636c7bf4a38f0b4cf39cf4f5a2b38cd6740f79b808c570b3bbb70162`.

## 3. Vérification de l'alignement des données

**Statut : `PASS`** — alignement démontré avant toute analyse M4.

- **Sémantique des clés** : dans `validation_predictions.csv` M4, `row` est un
  **index global séquentiel** `0..139 999` (28 batches × 5 000 lignes, dans
  l'ordre de la séquence de validation). Dans la table analytique M3, `row` est
  un **indice local au batch** (index de ligne d'origine dans le batch,
  borné par `0..49 999`). Une jointure naïve sur `row` aurait donc été fausse.
- **Reconstruction du mapping local → global** :
  `row_selection_from_manifest(internal_v001, "validation")` donne, par batch,
  la liste triée des lignes locales de validation ; les offsets cumulés
  reconstruisent l'index global de chaque ligne locale
  (`global_index` est une bijection sur `0..139 999`, 140 000 valeurs uniques,
  `min=0`, `max=139 999`, vérification sur table permutée).
- **Contrôles croisés** (tous PASS) :
  - 140 000 lignes de prédictions et 140 000 lignes de caractéristiques ;
  - 0 doublon `(batch_id, row)` dans chaque source, 0 ligne orpheline ;
  - 5 000 lignes par batch pour les 28 batches 1–28, 0 batch 29–40 ;
  - `batch_id` identique après alignement (0 décalage) ;
  - égalité exacte des six vérités terrain M4 vs table analytique partagée :
    **écart absolu maximal = 0.0** (tolérance `< 1e-5`) ;
  - 0 NaN / 0 valeur infinie dans la table 140 000 × 44 ;
  - identité physique `HLC_pred = HLC_mit_pred + HLC_ext_pred` :
    écart max `1.526e-05` W/K (`< 1e-3`) ; côté vérité `2.289e-05` ;
  - positivité des prédictions : `100 %` pour les six cibles (sorties softplus) ;
  - convention `residual = pred − true`, `abs_error = |residual|` vérifiée ;
  - les 18 caractéristiques de sollicitation sont reprises ligne à ligne de la
    table M3 vérifiée (mêmes lignes) et les MAE reconstruites égalent les
    métriques officielles `metrics.json` M4 (tolérance `1e-9`).

Complément : les vérités M4 de la table analytique proviennent du CSV M4 aligné
(et non recopiées de M3) après égalité démontrée ; les 18 features sont des
variables d'entrée indépendantes du modèle, identiques sur le même split.

## 4. Méthodologie commune

Méthodologie strictement identique à Mission 2 M3 (aucune nouvelle méthode) :

- **Découpage analytique** : fit sur batches 1–22 (110 000 lignes), évaluation
  sur batches 23–28 (30 000 lignes), pour les seuls diagnostics d'identifiabilité
  (Ridge `alpha=1.0` ajusté sur 1–22, évalué sur 23–28) ; il ne s'agit pas d'une
  nouvelle sélection de modèle. Batches 29–34 exclus ; 35–40 interdits.
- **A — Matrice 18 × 6** : Pearson et Spearman entre les 18 variables et les six
  erreurs absolues (et vérités/résidus signés), IC 95 %, p-values, correction
  Benjamini–Hochberg (`648` tests), seuil 0,05.
- **B — Non-linéarité** : η² sur 10 bins, information mutuelle, gain quadratique,
  p-values BH (`216` tests).
- **C — Matrices 6 × 6** : corrélations des résidus signés et erreurs absolues,
  décomposition de la variance du résidu HLC, identité physique.
- **D — Compromis** : dépendance entre cibles, fractions de discordance Q1/Q5,
  co-erreurs par batch (descriptif, pas causal).
- **E — Quintiles** : quintiles (Q1–Q5) de `T_int_mean` et `U_mean`, MAE/IC,
  contrastes Q5−Q1 Welch + BH.
- **F — Familles** : contributions HLC (1 cible), Hb (`HLC_mit`, `HLC_ext`),
  CDT (`tau_b`, `tau_n`, `tau_inf`), part de l'erreur absolue totale.
- **G — Pareto** : fronts par batch et par cellule `T_int × U` (bins quintiles),
  MAE normalisée par la MAE globale de chaque cible ; aucun classement officiel.
- **H — Robustesse inter-batch** : CV, min/max, tendance rang-batch, comparaison
  fit 1–22 vs eval 23–28, corrigés BH.
- **I — Identifiabilité** : `pred_std / true_std`, R² de prédiction, Ridge
  auxiliaire, colinéarité des 18 features, rang effectif.
- **J — Synthèse** : constats soutenus, hypothèses non démontrées,
  recommandations, limites.

## 5. Résultats M3 (rappel, split interne 1–28)

- Précision : HLC MAE 21.670 W/K, R² 0.6007, biais −0.839 ; `HLC_mit` MAE
  19.997 W/K, R² 0.1750 ; `HLC_ext` MAE 8.876 W/K, R² 0.8648 ; `tau_b` MAE
  17.480 h, R² 0.5828 ; `tau_n` MAE 4.943 h, R² 0.5437 ; `tau_inf` MAE
  16.220 h, R² 0.5790.
- Décomposition du résidu HLC : 82.9 % `HLC_mit`, 20.3 % `HLC_ext`,
  −3.2 % covariance croisée (`r = −0.039`).
- Sensibilité aux sollicitations : 104 associations `abs_error` Spearman
  significatives après BH sur 108 ; profil dominé par `HLC_ext` et les
  amplitudes de sollicitation ; contraste Q5−Q1 `T_int_mean` le plus fort pour
  `HLC_ext` (+3.930 W/K, IC [3.770, 4.089]) et pour HLC (+1.880 W/K).
- Robustesse : CV inter-batch ≤ 1.44 %, ratios max/min ≤ 1.058,
  `eval − fit` entre −0.058 et +0.026 (pas de dégradation nette 23–28).
- Identifiabilité : `HLC_mit` reste la cible la plus difficile
  (`pred_std_ratio` 0.414, R² 0.175) ; `HLC_ext` la mieux identifiée (0.925).

## 6. Résultats M4 (split interne 1–28, `n = 140 000`)

| Cible | Unité | MAE | RMSE | R² | Biais | Écart-type résidu | P95 abs | σ_pred/σ_true |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HLC | W/K | 20.8689 | 26.0785 | 0.6319 | −0.5012 | 26.074 | 50.76 | 0.792 |
| HLC_mit | W/K | 19.5296 | 24.2393 | 0.2082 | −0.8128 | 24.226 | 46.74 | 0.443 |
| HLC_ext | W/K | 7.0629 | 9.8036 | 0.9130 | +0.3117 | 9.799 | 18.81 | 0.949 |
| tau_b | h | 17.0009 | 22.3320 | 0.6051 | −0.9154 | 22.313 | 44.45 | 0.757 |
| tau_n | h | 4.7690 | 6.1954 | 0.5751 | −0.1851 | 6.193 | 12.30 | 0.737 |
| tau_inf | h | 15.7840 | 20.7184 | 0.6012 | −0.8427 | 20.701 | 41.25 | 0.753 |

- 100 % des prédictions positives ; identité HLC respectée
  (`max |HLC_pred − HLC_mit_pred − HLC_ext_pred| = 1.526e-05`).
- **A** : 648 tests, 106 associations `abs_error` Spearman significatives BH
  (dont les 104 de M3 sauf une, plus 3 spécifiques à `HLC_mit` de très faible
  amplitude). Top : `U_mean_abs_diff`–`HLC_ext` ρ = +0.2628,
  `T_int_mean_abs_diff`–`HLC_ext` ρ = +0.2583, `U_std`–`HLC_ext` ρ = +0.2225,
  `U_min`–`HLC_ext` ρ = −0.1921, `prbs_probability_on`–`HLC_ext` ρ = −0.1890.
- **B** : η² le plus élevé pour `T_int_mean_abs_diff` (0.1779) et
  `U_mean_abs_diff` (0.1680) sur `HLC_ext`, cohérent avec les corrélations ;
  information mutuelle maximale ~0.095 bit.
- **C** : décomposition du résidu HLC : **86.3 % `HLC_mit`**, 14.1 % `HLC_ext`,
  −0.4 % covariance (`r = −0.0064`) ; identité algébrique vérifiée.
- **D** : `corr(résidu HLC_mit, résidu HLC_ext) = −0.0064` ; 49.8 % des lignes ont
  `|err_HLC| < max(|err_mit|, |err_ext|)` et 74.5 % `< somme` (annulation
  arithmétique, non causale) ; paires les plus discordantes Q1/Q5 :
  `HLC_mit`/`HLC_ext` 12.0 %, `HLC_ext`/`tau_b` 11.3 %.
- **E** : gradient Q5−Q1 avec `T_int_mean` positif et significatif pour HLC
  (+1.557 W/K, IC [1.287, 1.828]), `HLC_mit` (+0.621), `HLC_ext` (+2.571),
  `tau_b` (+2.635), `tau_inf` (+2.361) ; nul pour `tau_n` (−0.007, p=0.85).
  Le contraste le plus fort porte sur `tau_b` (`T_int_mean`), devant `HLC_ext`.
- **F** : parts de l'erreur absolue totale : CDT 44.2 %, Hb 31.3 %, HLC 24.5 % ;
  `HLC_mit` contribue à elle seule 23.0 % (MAE 19.530) et `HLC_ext` 8.3 %
  (MAE 7.063).
- **G** : fronts de Pareto — batches `{4,5,6,8,11,17,20,21,22,23,28}` ;
  cellules `T_int × U` sur le front : `Q3_Q4`, `Q4_Q4`, `Q4_Q5`, `Q5_Q5`
  (compromis moyen normalisé minimal `Q5_Q5` = 0.732).
- **H** : CV inter-batch de 0.86 % (HLC) à 1.44 % (`HLC_ext`) ; ratios max/min
  de 1.040 à 1.063 ; aucune tendance significative rang-batch↔MAE après BH
  (`p_bh = 0.998`) ; `eval − fit` de −0.122 (`tau_b`) à +0.058 (`HLC_ext`).
- **I** : R² de prédiction de 0.208 (`HLC_mit`) à 0.913 (`HLC_ext`) ; Ridge
  auxiliaire linéaire `R²_eval` ≤ 0.067 (prédictibilité linéaire faible, même
  pour les deux modèles) ; colinéarité des features : rang 14/18, 2 paires
  quasi-identiques (`U_max`=`max_power_wat`, `prbs_min/max_duration_hours`),
  conditionnement ~7.9e15.
- **J** : 5 constats descriptifs soutenus, 4 hypothèses non démontrées,
  `causal_claim=false`, `test_batches_accessed=false`.

## 7. Comparaison A–J

### 7.1 Matrice métriques M3 / M4

| Cible | Indicateur | M3 | M4 | Δ (M4−M3) |
|---|---|---:|---:|---:|
| HLC | MAE (W/K) | 21.6705 | 20.8689 | −0.8015 (−3.7 %) |
| HLC | RMSE (W/K) | 27.1611 | 26.0785 | −1.0826 (−4.0 %) |
| HLC | R² | 0.6007 | 0.6319 | +0.0312 |
| HLC | Biais (W/K) | −0.8392 | −0.5012 | +0.3380 |
| HLC_mit | MAE (W/K) | 19.9969 | 19.5296 | −0.4673 (−2.3 %) |
| HLC_mit | RMSE (W/K) | 24.7421 | 24.2393 | −0.5028 (−2.0 %) |
| HLC_mit | R² | 0.1750 | 0.2082 | +0.0332 |
| HLC_mit | Biais (W/K) | −1.0199 | −0.8128 | +0.2071 |
| HLC_ext | MAE (W/K) | 8.8760 | 7.0629 | −1.8131 (−20.4 %) |
| HLC_ext | RMSE (W/K) | 12.2254 | 9.8036 | −2.4217 (−19.8 %) |
| HLC_ext | R² | 0.8648 | 0.9130 | +0.0483 |
| HLC_ext | Biais (W/K) | +0.1807 | +0.3117 | +0.1309 |
| tau_b | MAE (h) | 17.4798 | 17.0009 | −0.4789 (−2.7 %) |
| tau_b | RMSE (h) | 22.9550 | 22.3320 | −0.6229 (−2.7 %) |
| tau_b | R² | 0.5828 | 0.6051 | +0.0223 |
| tau_b | Biais (h) | −0.7205 | −0.9154 | −0.1948 |
| tau_n | MAE (h) | 4.9429 | 4.7690 | −0.1740 (−3.5 %) |
| tau_n | RMSE (h) | 6.4201 | 6.1954 | −0.2247 (−3.5 %) |
| tau_n | R² | 0.5437 | 0.5751 | +0.0314 |
| tau_n | Biais (h) | −0.1754 | −0.1851 | −0.0097 |
| tau_inf | MAE (h) | 16.2203 | 15.7840 | −0.4363 (−2.7 %) |
| tau_inf | RMSE (h) | 21.2891 | 20.7184 | −0.5707 (−2.7 %) |
| tau_inf | R² | 0.5790 | 0.6012 | +0.0223 |
| tau_inf | Biais (h) | −0.6695 | −0.8427 | −0.1732 |

Dispersion : `residual_std` M4 est légèrement plus faible pour les six cibles
(ex. `HLC_ext` 9.80 vs 12.22 ; `HLC_mit` 24.23 vs 24.72) et les P95 suivent la
même baisse, la plus marquée restant `HLC_ext` (18.8 vs 24.6).

Lecture : sur le split interne, M4 améliore **modestement mais systématiquement**
les six cibles (MAE −2,3 % à −20,4 %), avec un gain concentré sur `HLC_ext` ;
l'écart est beaucoup plus ténu pour `HLC_mit` (R² reste 0.208) et les constantes
de temps. Le biais reste négatif pour cinq cibles sur six et devient plus
négatif pour `tau_b` et `tau_inf`, plus positif pour `HLC_ext` : l'amélioration
de précision ne signifie pas homogénéité des biais.

### 7.2 Comparaison des matrices de corrélation 18 × 6 (A)

- 108 tests `abs_error` Spearman comparés deux à deux :
  corrélation des profils M3/M4 **Pearson r = 0.9929**, **Spearman ρ = 0.9946**,
  écart absolu moyen 0.0083, écart absolu maximal 0.0370.
- Associations significatives BH : M3 = 104, M4 = 106, communes = 103,
  spécifiques M3 = 1 (`T_int_last`–`tau_b`, ρ ≈ −0.006), spécifiques M4 = 3
  (`T_int_mean`/`T_int_std`/`T_int_max`–`HLC_mit`, |ρ| ≤ 0.018, amplitudes
  négligeables). Top-10 commun = 9/10.
- Même structure dominante : variables d'amplitude/gradient (`U_mean_abs_diff`,
  `T_int_mean_abs_diff`, `U_std`, `U_range`, `U_min`, plages PRBS) associées aux
  erreurs absolues de `HLC_ext`, puis HLC ; signes identiques entre M3 et M4.
- L'association la plus modifiée : `prbs_min/max_duration_hours`–`HLC_ext`
  passe de ρ = −0.1958 (M3) à −0.1588 (M4) ; `T_int_last`–`HLC_ext` de +0.0991
  à +0.0634. Aucune inversion de signe.

### 7.3 Comparaison des associations non linéaires (B)

- 216 tests par campagne. Le classement des η² est quasi identique : les cinq
  premiers concernent tous `HLC_ext` avec `T_int_mean_abs_diff`,
  `U_mean_abs_diff`, les durées PRBS min/max et `U_std`.
- η² maximaux : 0.1779 (M4) vs 0.1755 (M3) pour `T_int_mean_abs_diff` ;
  0.1680 vs 0.1655 pour `U_mean_abs_diff` ; 0.1131 vs 0.1041 pour les durées
  PRBS.
- Information mutuelle maximale : 0.0951 bit (M4) vs 0.1005 bit (M3).
- Gain quadratique `R²` maximal : 0.0373 (M4) vs 0.0414 (M3) ; la part
  strictement non linéaire reste donc marginale par rapport au signal
  monotone capté par Spearman. Les magnitudes et signatures non linéaires sont
  concordantes entre M3 et M4.

### 7.4 Matrices d'erreurs 6 × 6, compromis et décomposition (C, D)

- Décomposition du résidu HLC : part de `HLC_mit` 86.3 % (M4) vs 82.9 % (M3) ;
  `HLC_ext` 14.1 % vs 20.3 % ; covariance −0.4 % vs −3.2 %
  (`r` : −0.0064 vs −0.0390). L'erreur HLC reste donc massivement portée par
  `HLC_mit` dans les deux cas, la réduction de l'erreur `HLC_ext` rendant cette
  dominance encore plus nette.
- Fractions d'annulation arithmétique proches : `|err_HLC| < max` 49.8 % (M4)
  vs 51.4 % (M3) ; `< somme` 74.5 % vs 75.3 %.
- Paires cibles les plus discordantes Q1/Q5 : `HLC_mit`/`HLC_ext` 12.0 %,
  `HLC_ext`/`tau_b` 11.3 % (M4). Corrélations des erreurs absolues entre cibles
  (Spearman) : `tau_b`/`tau_inf` ≈ 0.96 dans les deux campagnes,
  `HLC_mit`/`tau_inf` 0.663 (M4) vs 0.609 (M3), tandis que
  `HLC_mit`/`HLC_ext` reste quasi indépendant (0.025 vs 0.018) et `tau_n` reste
  la cible la moins couplée.
- Ces dépendances décrivent des co-variations d'erreurs sur les mêmes lignes ;
  elles ne démontrent aucun compromis causal.

### 7.5 Analyse par quintiles (E)

- Gradients Q5−Q1 avec `T_int_mean` : mêmes signes et significativités dans les
  deux modèles pour les cinq cibles concernées, `tau_n` nul dans les deux cas.
- Amplitudes plus faibles avec M4 : HLC +1.557 W/K (M4) vs +1.880 (M3) ;
  `HLC_ext` +2.571 vs +3.930 ; `tau_b` +2.635 (M4, contraste le plus fort) ;
  `tau_inf` +2.361 ; `HLC_mit` +0.621.
- Le gradient `HLC_ext` diminue avec la meilleure précision globale de
  `HLC_ext`, sans disparaître : la sensibilité aux sollicitations reste réelle
  mais atténuée.
- Courbes Q1–Q5 : voir `comparison/comparison_m3_m4_quintiles.csv` et la figure
  `fig_03_quintiles_T_int_mean.png` pour M4.

### 7.6 Familles, Pareto, robustesse, identifiabilité (F, G, H, I)

- Familles (part de l'erreur absolue totale) : HLC 24.5 % (M4) vs 24.3 % (M3) ;
  Hb 31.3 % vs 32.3 % ; CDT 44.2 % vs 43.3 %. Dans Hb, `HLC_ext` voit sa part
  chuter de 9.95 % à 8.31 % tandis que `HLC_mit` passe de 22.4 % à 23.0 %.
- Pareto batches : front M3 `{1,4,6,9,11,13,17,20,23,28}`, front M4
  `{4,5,6,8,11,17,20,21,22,23,28}` ; communs `{4,6,11,17,20,23,28}`,
  **Jaccard = 0.50**. Pareto cellules `T_int×U` : fronts M3 (8 cellules) vs M4
  (4 cellules : `Q3_Q4`, `Q4_Q4`, `Q4_Q5`, `Q5_Q5`), **Jaccard = 0.50**.
  Le classement/compromis par batch change donc davantage que les métriques
  globales ; aucun de ces fronts ne constitue un classement officiel.
- Robustesse (H) : CV légèrement plus faible avec M4 pour HLC (0.86 % vs 0.91 %)
  et `tau_n` (1.01 % vs 1.04 %), légèrement plus élevé pour `HLC_mit`,
  `HLC_ext`, `tau_b`, `tau_inf` (+0.03 à +0.57 pt). Ratios max/min très proches
  (≤ 1.063 dans les deux campagnes, pas d'anomalie de batch).
  `eval − fit` : M4 présente des écarts plus marqués en valeur absolue,
  notamment `tau_b` (−0.122 vs −0.058), `tau_inf` (−0.110 vs −0.035) et
  `HLC_ext` (+0.058 vs +0.022), suggérant un léger décalage de comportement
  entre batches 1–22 et 23–28 pour M4, sans rupture.
- Identifiabilité (I) : ratios σ_pred/σ_true légèrement meilleurs pour M4 sur
  toutes les cibles (ex. `HLC_ext` 0.949 vs 0.925, `HLC_mit` 0.443 vs 0.414),
  mais `HLC_mit` reste très sous-dispersée (ratio < 0.45, R² 0.208 vs 0.175).
  Le Ridge auxiliaire linéaire donne des `R²_eval` identiques M3/M4 (mêmes
  features, cibles vraies identiques) : 0.004–0.067, confirmant une faible
  prédictibilité linéaire directe des cibles à partir des seules 18 variables
  de sollicitation, indépendamment du modèle.
- Structure de colinéarité des 18 features identique (rang 14/18, deux paires
  quasi-dupliquées), ce qui limite l'attribution individualisée de `U_max` vs
  `max_power_wat` et des durées PRBS min/max.

## 8. Résultats par famille physique

| Famille | Cibles | MAE moyenne M3 | MAE moyenne M4 | R² moyen M3 | R² moyen M4 | Part erreur abs. M3 | Part erreur abs. M4 |
|---|---|---:|---:|---:|---:|---:|---:|
| HLC | HLC | 21.670 | 20.869 | 0.601 | 0.632 | 24.3 % | 24.5 % |
| Hb | HLC_mit, HLC_ext | 14.436* | 13.296* | 0.520 | 0.561 | 32.3 % | 31.3 % |
| CDT | tau_b, tau_n, tau_inf | 12.881* | 12.518* | 0.568 | 0.594 | 43.3 % | 44.2 % |

*Moyennes hétérogènes (W/K et h) fournies à titre indicatif uniquement ; les
comparaisons valides sont cible par cible.

- **HLC** : erreur majoritairement portée par `HLC_mit` (86.3 % de la variance
  du résidu), avec un gain M4 modeste sur HLC (−3.7 % MAE) et des biais moins
  négatifs.
- **Hb** : contraste interne fort entre `HLC_ext` (bien prédite, R² 0.913,
  MAE −20.4 % avec M4) et `HLC_mit` (faiblement prédite, R² 0.208, σ_pred ≈
  0.44 σ_true). C'est la famille où M4 progresse le plus en MAE mais où
  l'asymétrie de difficulté demeure.
- **CDT** : amélioration homogène de ~2,3–3,5 % de MAE sur les trois cibles ;
  `tau_n` reste la plus précise (MAE ~4.77 h) et la moins sensible aux
  sollicitations ; `tau_b` et `tau_inf` restent corrélées aux erreurs HLC et
  portent des biais négatifs légèrement accentués avec M4.

## 9. Différences de robustesse

- **Précision** : M4 meilleur sur les six cibles (MAE/RMSE/R²), gain maximal
  `HLC_ext`.
- **Sensibilité aux sollicitations** : profil quasi identique (r = 0.993) ;
  gradients par quintile conservés avec M4 mais d'amplitude réduite, surtout
  pour `HLC_ext`.
- **Cohérence inter-batch** : CV et ratios max/min très proches ; M4 ne dégrade
  pas la stabilité globale, mais son écart `eval − fit` est plus marqué pour
  `tau_b`, `tau_inf` et `HLC_ext`, et les fronts de Pareto (batches et cellules)
  diffèrent sensiblement (Jaccard 0.50) malgré des MAE proches.
- **Biais/dispersion** : dispersion des résidus en léger repli avec M4 partout ;
  biais plus négatifs pour `tau_b` et `tau_inf`, moins négatifs pour HLC et
  `HLC_mit`, plus positifs pour `HLC_ext`.
- **Identifiabilité** : légère amélioration de la dispersion prédite pour M4,
  sans lever la faible reconstruction de `HLC_mit`.

## 10. Limites et incertitudes

- **Validation interne non indépendante** : les deux campagnes portent sur le
  même split `internal_v001` (batches 1–28, mélange aléatoire de lignes) et
  partagent la même source de caractéristiques ; les écarts reflètent le modèle,
  pas un changement de données.
- **Test final officiel** : `BLOCKED` (`test_access_authorized=false`,
  `selected_candidate=null`, `release_run_ids=[]`) ; aucun résultat présenté
  ici ne constitue un test final indépendant.
- **Incertitudes statistiques** : p-values et IC supposent l'indépendance des
  observations ; la structure par batch/familles n'est pas modélisée et les
  tests sont descriptifs (BH corrige la multiplicité, pas les dépendances).
- **Colinéarité des features** : `U_max` = `max_power_wat`,
  `prbs_min_duration_hours` = `prbs_max_duration_hours` (|r| = 1), rang 14/18 :
  les associations de ces variables sont non séparables.
- **Identifiabilité** : faible prédictibilité linéaire directe des cibles par
  les 18 features (R² Ridge ≤ 0.067) ; `HLC_mit` reste sous-dispersée.
- **Comparaison M4/M3** : M4 est comparé à partir d'artefacts vérifiés, sans
  réentraînement ; les résultats ne justifient aucune supériorité « officielle »
  et ne remplacent pas une évaluation sur test final indépendant.
- **Analyses non causales** : aucun mécanisme physique n'est démontré par ces
  co-variations ; les hypothèses H1–H4 de l'analyse J restent non testées.

## 11. Recommandations

1. Conserver M3 et M4 comme **descriptifs et non éligibles à la sélection**
   (`eligible_for_selection=false`) en attendant un protocole de test final
   autorisé et libéré.
2. Ne pas sélectionner M4 sur la seule MAE globale : le gain est inégal
   (`HLC_ext` −20 % vs `HLC_mit` −2,3 %), avec des biais plus négatifs sur
   `tau_b`/`tau_inf` et des fronts de Pareto partiellement différents.
3. Prioriser l'investigation de `HLC_mit` (R² 0.208, σ_pred/σ_true 0.44) :
   diagnostic de sous-dispersion, pertes/architecture, séparabilité
   `HLC_mit`/`HLC_ext`.
4. Traiter la colinéarité des features (dédoublonner `max_power_wat`/`U_max`
   et durées PRBS) avant toute interprétation individualisée des associations.
5. Documenter les écarts `eval − fit` plus marqués de M4 (`tau_b`, `tau_inf`,
   `HLC_ext`) dans les analyses futures, sans les interpréter causalement.
6. Réutiliser le pipeline générique
   (`src/coenergy/evaluation/mission2_models.py`, `scripts/run_mission2_m4.py`)
   pour tout futur modèle du split interne, sans modifier le code statistique
   commun.

## 12. Conclusion scientifique

Sur le split interne `internal_v001` (140 000 observations, batches 1–28),
**M4 CNN1D-GRU** améliore de façon systématique mais modérée la précision des
six cibles par rapport à **M3 GRU** (MAE −2,3 % à −20,4 %, R² +0,022 à +0,048,
gain concentré sur `HLC_ext`), sans modifier la structure des associations
entre sollicitation et erreurs (profils Spearman M3/M4 corrélés à r = 0.993,
mêmes paramètres dominants, gradients par quintile conservés mais atténués).
La hiérarchie des difficultés est inchangée : `HLC_mit` reste la cible mal
reconstruite et porte ~86 % de la variance du résidu HLC, tandis que `HLC_ext`
est la mieux prédite. La robustesse inter-batch reste comparable (CV ≤ 1.44 %),
avec toutefois des fronts de Pareto de batches et de cellules partiellement
différents et des biais/dispersion locaux légèrement décalés.

Ces résultats sont **strictement descriptifs**, propres au split interne non
indépendant, sans conclusion causale et sans sélection officielle de modèle ;
la confirmation d'une supériorité éventuelle de M4 nécessiterait une évaluation
autorisée sur test final indépendant (actuellement `BLOCKED`).
