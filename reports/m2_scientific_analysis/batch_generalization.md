# Phase F1 — Analyse par batch de validation (29–34)

> Validation 29–34, 300 000 lignes ; **pas un test indépendant**.
> Aucun réentraînement. Source : `validation_predictions.csv`, `metrics.json`,
> `evaluation_summary.json`. Figures : [09_per_batch_metrics.png](figures/09_per_batch_metrics.png),
> [10_per_batch_target_distributions.png](figures/10_per_batch_target_distributions.png),
> [11_batch_mae_stability.png](figures/11_batch_mae_stability.png).

## 1. Affectation des lignes aux batches

Le fichier `validation_predictions.csv` ne contient pas de colonne `batch_id`.
L'affectation utilisée est : **6 blocs contigus de 50 000 lignes** dans
l'ordre des batches de validation `[29, 30, 31, 32, 33, 34]` (300 000 / 6 =
50 000 ; `row` 0..299 999). Cette correspondance repose sur l'ordre
d'itération du dataset de validation et les 6 batches déclarés dans
`evaluation_summary.json` ; elle n'a pas de tag de batch indépendant dans le
CSV. C'est une limite de traçabilité à signaler (recommandation : ajouter
`batch_id` aux exports futurs).

## 2. Distribution des cibles par batch

Les distributions sont très proches d'un batch à l'autre :

| Cible | Moyenne réelle min–max | Écart-type réel min–max | Moyenne prédite min–max |
|---|---:|---:|---:|
| HLC | 218,57–218,84 | 42,92–43,11 | 219,84–219,94 |
| HLC_mit | 105,83–106,08 | 27,15–27,37 | 105,33–105,43 |
| HLC_ext | 112,58–112,77 | 33,14–33,31 | 114,42–114,56 |
| tau_b | 143,44–143,72 | 35,51–35,73 | 140,57–140,77 |
| tau_n | 42,36–42,43 | 9,49–9,56 | 41,59–41,63 |
| tau_inf | 129,97–130,20 | 32,79–32,98 | 127,33–127,51 |

Aucun batch ne présente de décalage manifeste de niveau ou de dispersion.

## 3. Performances par batch

### HLC (détail)

| Batch | MAE | RMSE | R² | Biais | σ résidus |
|---:|---:|---:|---:|---:|---:|
| 29 | 26,5932 | 32,9393 | 0,4161 | +1,0323 | 32,9231 |
| 30 | 26,4886 | 32,7722 | 0,4170 | +1,0900 | 32,7541 |
| 31 | 26,4207 | 32,7317 | 0,4197 | +1,3111 | 32,7054 |
| 32 | 26,5814 | 32,9073 | 0,4140 | +1,3131 | 32,8811 |
| 33 | 26,6018 | 32,9128 | 0,4145 | +1,2959 | 32,8873 |
| 34 | 26,5743 | 32,9405 | 0,4141 | +1,2241 | 32,9177 |

### Stabilité sur les six cibles

| Cible | MAE min–max | Étendue MAE | CV inter-batch de la MAE | R² min–max | Biais min–max |
|---|---:|---:|---:|---:|---:|
| HLC | 26,4207–26,6018 | 0,1811 | 0,25 % | 0,4140–0,4197 | +1,03 à +1,31 |
| HLC_mit | 21,2662–21,4570 | 0,1909 | 0,29 % | 0,0760–0,0818 | −0,67 à −0,50 |
| HLC_ext | 13,7106–13,8038 | 0,0932 | 0,21 % | 0,6997–0,7052 | +1,70 à +1,91 |
| tau_b | 20,2855–20,3959 | 0,1104 | 0,23 % | 0,4396–0,4459 | −2,95 à −2,74 |
| tau_n | 5,4919–5,5348 | 0,0429 | 0,24 % | 0,4269–0,4317 | −0,81 à −0,75 |
| tau_inf | 18,7171–18,8159 | 0,0988 | 0,20 % | 0,4399–0,4468 | −2,69 à −2,52 |

## 4. Conclusion

**Fait observé :** sur les six batches de validation, les performances sont
remarquablement **uniformes** (CV inter-batch de la MAE ≤ 0,29 % pour toutes
les cibles ; étendue HLC 0,18 W/K). Le batch 31 est légèrement favorable pour
HLC (MAE la plus basse 26,42, R² 0,420) et le batch 33 légèrement défavorable
(MAE 26,60), mais l'écart est très faible et ne constitue pas un comportement
qualitativement différent. Les biais par cible gardent le même signe sur tous
les batches.

**Limites :**

- Les six batches sont issus du même jeu de validation 29–34 ; cette
  uniformité ne prouve **pas** une généralisation à de nouvelles populations
  de bâtiments, à d'autres saisons ou à des conditions hors distribution.
- L'affectation par blocs contigus suppose l'ordre d'itération du dataset
  (pas de `batch_id` explicite dans le CSV).
- Les analyses sont descriptives, sans test statistique inter-batch ni
  multi-seed.

**Recommandation :** conserver le suivi par batch dans les futurs exports
(ajouter une colonne `batch_id`) et, si une évaluation de généralisation
inter-population est souhaitée, définir un protocole séparé sans jamais
utiliser les batches 35–40 avant gel du protocole.

Tables : [per_batch_metrics.csv](tables/per_batch_metrics.csv),
[per_batch_target_stats.csv](tables/per_batch_target_stats.csv),
[batch_stability_summary.csv](tables/batch_stability_summary.csv).
