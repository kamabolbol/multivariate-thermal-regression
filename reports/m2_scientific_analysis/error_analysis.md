# Phase F1 — Analyse exploratoire des erreurs M2 CNN1D

> Validation 29–34, 300 000 lignes ; **validation ≠ test indépendant**.
> Résidu défini par `r = prédit − réel` (positif = surestimation, négatif =
> sous-estimation). `NMBE = 100·sum(réel − prédit)/sum(réel)` (convention projet).
> Aucun réentraînement. Sources : `validation_predictions.csv`,
> `validation_residuals.csv`, `metrics.json` du run `4c078872…`.

## 1. Synthèse des métriques par cible

| Cible | Unité | MAE | RMSE | R² | Biais | NMBE (%) | Méd. résidu | Méd. abs | p95 abs | p99 abs | Max abs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HLC | W/K | 26.5433 | 32.8674 | 0.4159 | +1.2111 | -0.5538 | +3.0410 | 23.0235 | 63.2171 | 82.8056 | 153.8767 |
| HLC_mit | W/K | 21.3721 | 26.1881 | 0.0786 | -0.5955 | +0.5618 | +1.7310 | 18.9529 | 49.5647 | 64.4480 | 100.8935 |
| HLC_ext | W/K | 13.7497 | 18.1315 | 0.7022 | +1.8065 | -1.6031 | +1.7380 | 10.6070 | 37.7656 | 52.9663 | 121.4421 |
| tau_b | h | 20.3354 | 26.6147 | 0.4425 | -2.8516 | +1.9862 | -0.1980 | 16.4290 | 52.2254 | 81.3672 | 199.0617 |
| tau_n | h | 5.5114 | 7.2012 | 0.4293 | -0.7843 | +1.8500 | -0.1801 | 4.4513 | 14.1485 | 21.9812 | 52.2295 |
| tau_inf | h | 18.7730 | 24.5714 | 0.4427 | -2.6154 | +2.0106 | -0.2120 | 15.1680 | 48.2173 | 75.0691 | 180.8494 |

Les biais moyens sont faibles par rapport aux MAE (|biais| ≤ 2,85 W/K ou h,
soit ≤ 14 % du MAE) ; le problème dominant n'est pas un décalage constant mais
une **erreur de dispersion et de forme**. Les prédictions sont beaucoup moins
dispersées que les valeurs réelles :

| Cible | σ réel | σ prédit | σ_prédit / σ_réel | Var prédite / Var réelle | Pente OLS prédit ~ réel |
|---|---:|---:|---:|---:|---:|
| HLC | 43.005 | 27.542 | 0.640 | 0.410 | 0.413 |
| HLC_mit | 27.283 | 7.271 | 0.267 | 0.071 | 0.075 |
| HLC_ext | 33.224 | 27.596 | 0.831 | 0.690 | 0.698 |
| tau_b | 35.646 | 23.096 | 0.648 | 0.420 | 0.434 |
| tau_n | 9.533 | 6.066 | 0.636 | 0.405 | 0.421 |
| tau_inf | 32.914 | 21.379 | 0.650 | 0.422 | 0.435 |

Cette sous-dispersion systématique (pentes OLS 0,075 à 0,70) est le fait
marquant de l'analyse : le modèle **régresse vers la moyenne** et comprime
les extrêmes.

Figures : [01_hist_kde_true_pred.png](figures/01_hist_kde_true_pred.png),
[02_boxplots_true_pred.png](figures/02_boxplots_true_pred.png),
[03_residual_distributions.png](figures/03_residual_distributions.png),
[04_scatter_true_vs_pred.png](figures/04_scatter_true_vs_pred.png),
[05_residual_vs_true.png](figures/05_residual_vs_true.png),
[07_abs_error_cdf.png](figures/07_abs_error_cdf.png).

## 2. Distribution des erreurs et zones difficiles

### 2.1 Forme générale

- Les distributions réelles sont plus larges que les distributions prédites
  pour les six cibles.
- Les résidus sont approximativement centrés (médianes proches de 0) mais
  larges : par exemple HLC p01 = −78,45 et p99 = +70,62 W/K, soit une
  dispersion bien supérieure au biais moyen (+1,21).
- Les queues sont épaisses : 1 % des lignes les plus erronées concentrent
  3,3–4,9 % de l'erreur absolue totale et 7,4–14,3 % de l'erreur quadratique
  (`tables/error_tail_concentration.csv`). Les 5 % les plus erronées
  concentrent 13,7–17,2 % de l'erreur absolue et 25,4–36,8 % de l'erreur
  quadratique.

### 2.2 Erreurs par décile de valeur réelle

Voir [06_decile_mae_bias.png](figures/06_decile_mae_bias.png) et
[decile_errors.csv](tables/decile_errors.csv). Pour toutes les cibles, le
profil est en U : MAE minimale autour du décile 6 (valeurs médianes), erreurs
plus fortes dans les déciles extrêmes.

| Cible | Décile 1 : biais / MAE | Décile 6 : biais / MAE | Décile 10 : biais / MAE | Décile 1 : surestimation | Décile 10 : surestimation |
|---|---:|---:|---:|---:|---:|
| HLC | +42,77 / 42,82 | +0,42 / 18,42 | −48,06 / 48,39 | 100 % | 2 % |
| HLC_mit | +36,88 / 36,88 | −1,57 / 5,64 | −48,48 / 48,48 | 100 % | 0 % |
| HLC_ext | +18,64 / 19,77 | +0,83 / 9,59 | −15,98 / 19,94 | — | — |
| tau_b | +20,74 / 21,72 | +0,04 / 13,90 | −48,81 / 49,04 | — | — |
| tau_n | +5,69 / 6,13 | +0,10 / 3,67 | −13,56 / 13,57 | — | — |
| tau_inf | +18,99 / 19,96 | +0,13 / 12,81 | −44,98 / 45,22 | — | — |

Lecture : les **valeurs basses sont systématiquement surestimées** et les
**valeurs hautes systématiquement sous-estimées**. La pente de régression des
résidus sur la valeur réelle est négative pour toutes les cibles
(`corr(err, true)` entre −0,557 et −0,964), signature directe de la
régression vers la moyenne.

### 2.3 Cas les plus difficiles (HLC)

| row | batch | HLC réel | HLC prédit | résidu | erreur abs |
|---:|---:|---:|---:|---:|---:|
| 1199 | 29 | 355.075 | 201.198 | −153.877 | 153.877 |
| 118901 | 31 | 176.344 | 319.272 | +142.928 | 142.928 |
| 257367 | 34 | 315.282 | 173.088 | −142.194 | 142.194 |
| 220072 | 33 | 358.116 | 216.727 | −141.389 | 141.389 |
| 85670 | 30 | 355.561 | 215.833 | −139.728 | 139.728 |

Quatre des cinq pires cas HLC sont de grandes valeurs réelles sous-estimées de
~140–154 W/K ; le cinquième est une valeur basse fortement surestimée. Les
pires cas complets par cible sont dans `tables/worst_cases.csv`.

## 3. Focus `HLC_mit` (R² = 0,0786)

Voir [08_hlc_mit_focus.png](figures/08_hlc_mit_focus.png).

**Faits observés :**

- R² = **0,0786**, RMSE = 26,1881 W/K, MAE = 21,3721 W/K, biais = −0,5955.
- Corrélation de Pearson `r = 0,2817` (Spearman `0,2807`), cohérente avec un
  R² faible.
- La prédiction est **quasi constante** : σ_prédit = 7,271 contre σ_réel =
  27,283 (rapport 0,267 ; variance prédite = **7,1 %** de la variance réelle).
- Pente OLS `prédit ~ réel` = **0,075** ; intervalle central des prédictions
  [86,8 ; 123,0] (1–99 %) contre [57,2 ; 172,6] pour le réel.
- La corrélation entre le résidu et la valeur réelle est **−0,964** : le
  modèle ne restitue presque pas les variations de `HLC_mit`.
- Pour comparaison, une prédiction constante égale à la moyenne de validation
  (référence oracle, pas le baseline train) obtient MAE 22,423 et R² = 0.
  M2 améliore donc la MAE d'environ 1,05 W/K seulement (−4,7 %), et le M0
  baseline (moyenne train) a MAE 22,4259.
- La MAE par décile passe de 36,88 (décile 1) à 5,64 (décile 6) puis 48,48
  (décile 10), avec 100 % de surestimation dans le décile 1 et 0 % dans le
  décile 10.

**Interprétations (hypothèses, non démontrées) :**

1. La cible `HLC_mit` est peu apprise à partir des deux canaux bruts et de la
   fenêtre de 240 pas ; le modèle se replie sur une prédiction proche de la
   moyenne.
2. Une partie de l'erreur HLC provient de la mauvaise répartition entre
   composantes : la décomposition de variance du résidu HLC donne **63,5 %**
   pour `HLC_mit`, **30,2 %** pour `HLC_ext` et 6,3 % pour le terme croisé,
   avec une corrélation faible entre résidus `HLC_mit`/`HLC_ext` (0,072).
3. Le faible R² n'est pas causé par un biais moyen (−0,60 seulement) mais par
   une variance prédite insuffisante et une relation quasi nulle.

**Recommandations (F2/F3, sans modifier le protocole maintenant) :**

- analyser la prévisibilité intrinsèque de `HLC_mit` (autocorrélation,
  dépendance aux canaux d'entrée, plancher de bruit) ;
- tester des diagnostics de calibration/sous-dispersion et, dans un protocole
  séparé et pré-enregistré, des variantes de cible/architecture/loss ;
- ne pas interpréter la cohérence HLC comme une bonne estimation des
  composantes.

## 4. Synthèse et limites

- **Fait :** le modèle est globalement centré mais sous-dispersé ; les
  extrêmes sont mal restitués ; `HLC_ext` est la cible la mieux apprise
  (R² 0,702), `HLC_mit` la moins bien apprise (R² 0,079).
- **Fait :** la MAE HLC (26,54) est portée par des erreurs de forme et de
  queue, pas par un biais constant.
- **Limite :** toutes les métriques portent sur la validation 29–34 utilisée
  pour la sélection/early stopping ; elles ne constituent pas une estimation
  sur test indépendant.
- **Limite :** les analyses par décile sont descriptives et un seul seed (42)
  est disponible ; aucune inférence statistique multi-seed n'est possible.

Tables : [per_target_metrics.csv](tables/per_target_metrics.csv),
[decile_errors.csv](tables/decile_errors.csv),
[error_quantiles.csv](tables/error_quantiles.csv),
[error_tail_concentration.csv](tables/error_tail_concentration.csv),
[worst_cases.csv](tables/worst_cases.csv).
