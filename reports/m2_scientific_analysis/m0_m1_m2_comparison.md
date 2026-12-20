# Phase F1 — Comparaison descriptive M0 / M1 / M2

> Validation 29–34, 300 000 lignes, mêmes métriques physiques du projet.
> **Comparaison descriptive uniquement** : un seul seed par modèle, protocoles
> différents, pas d'intervalle de confiance ni de test statistique.
> **Elle ne démontre pas la supériorité scientifique de M2.**
> Aucun réentraînement ; M0/M1 non modifiés ; test final 35–40 non utilisé.
> Figure : [15_m0_m1_m2_comparison.png](figures/15_m0_m1_m2_comparison.png).
> Table : [m0_m1_m2_comparison.csv](tables/m0_m1_m2_comparison.csv).

## 1. Protocoles comparés (tels qu'enregistrés dans les artefacts)

| Élément | M0 MeanBaseline | M1 MLP | M2 CNN1D |
|---|---|---|---|
| Run | `1975f37cf7d9436094384bb64c8a1010` | `5d0dcf596daa48939b758095a3f1da72` | `4c078872c82a4a88bf669e44cb1bb0d0` |
| Modèle | moyenne train par cible | MLP sur 30 features (`features_30_v002`) | CNN1D sur séries brutes `(2, 240)` |
| Train / validation | 1–28 / 29–34 | 1–28 / 29–34 | 1–28 / 29–34 |
| Lignes validation | 300 000 | 300 000 | 300 000 |
| Normalisation | train_only | train_only | train_only |
| Seed | 42 | 42 | 42 |
| Epochs / patience / batch | sans objet | 100 / 10 / 256 | 30 max / 8 / 128 |
| Device | cuda | cuda | cuda (mono-GPU) |
| Nombre de métriques | 66 | 66 | 74 (+ positivité, résidu HLC) |
| Commit / état | non renseigné dans le résumé | `6734a17…`, dirty `True` | `ab14dcc…`, dirty `False` |
| `test_used` | false | false | false |

Les métriques sont calculées par le même module physique sur les mêmes
batches de validation ; les 66 métriques communes sont donc comparables en
définition. Les protocoles d'entraînement, les entrées et les budgets
d'epochs diffèrent fortement.

## 2. Résultats par cible

### MAE (unités physiques : W/K pour HLC*, h pour tau*)

| Cible | M0 | M1 | M2 | Écart M2−M1 | Écart relatif M2 vs M1 |
|---|---:|---:|---:|---:|---:|
| HLC | 35,1686 | 28,8067 | **26,5433** | −2,2634 | −7,86 % |
| HLC_mit | 22,4259 | 21,4221 | **21,3721** | −0,0500 | −0,23 % |
| HLC_ext | 28,5984 | 17,6130 | **13,7497** | −3,8633 | −21,94 % |
| tau_b | 27,9739 | 21,3565 | **20,3354** | −1,0211 | −4,78 % |
| tau_n | 7,5195 | 5,8032 | **5,5114** | −0,2918 | −5,03 % |
| tau_inf | 25,8072 | 19,6703 | **18,7730** | −0,8973 | −4,56 % |

### RMSE

| Cible | M0 | M1 | M2 |
|---|---:|---:|---:|
| HLC | 43,0050 | 35,8656 | **32,8674** |
| HLC_mit | 27,2827 | 26,3308 | **26,1881** |
| HLC_ext | 33,2237 | 22,8164 | **18,1315** |
| tau_b | 35,6456 | 27,8613 | **26,6147** |
| tau_n | 9,5325 | 7,5867 | **7,2012** |
| tau_inf | 32,9141 | 25,6622 | **24,5714** |

### R²

| Cible | M0 | M1 | M2 |
|---|---:|---:|---:|
| HLC | −0,0000 | 0,3045 | **0,4159** |
| HLC_mit | −0,0000 | 0,0686 | **0,0786** |
| HLC_ext | −0,0000 | 0,5284 | **0,7022** |
| tau_b | −0,0000 | 0,3891 | **0,4425** |
| tau_n | −0,0000 | 0,3666 | **0,4293** |
| tau_inf | −0,0000 | 0,3921 | **0,4427** |

## 3. Observations descriptives

- Sur cette unique exécution et ce unique split de validation, M2 présente
  des MAE et RMSE inférieurs à M1 pour les six cibles, avec un gain
  particulièrement marqué sur `HLC_ext` (−21,9 % de MAE, R² 0,702 vs 0,528) et
  plus modeste sur `HLC_mit` (−0,23 %, R² 0,0786 vs 0,0686).
- M1 avait déjà fortement amélioré M0 sur toutes les cibles ; M2 améliore M1
  de façon descriptive, mais l'écart M2−M1 reste faible sur `HLC_mit`,
  `tau_n` et `tau_inf`.
- Les deux modèles neuronaux restent limités sur `HLC_mit` (R² < 0,08), ce
  qui suggère que la difficulté de cette cible n'est pas propre à M2.

## 4. Limites de comparabilité (à ne pas ignorer)

1. **Un seul seed par modèle (42)** : aucune variance inter-seed, aucun
   intervalle de confiance, aucun test apparié possible.
2. **Protocoles différents** : M0 est une moyenne constante ; M1 est un MLP
   sur 30 features entraîné 100 epochs (patience 10, batch 256) ; M2 est un
   CNN1D sur séries brutes entraîné 30 epochs max (patience 8, batch 128).
   Les budgets et les entrées ne sont pas contrôlés de façon identique.
3. **M1** présente un `git_dirty = True` dans sa configuration d'origine et
   un commit antérieur (`6734a17…`) ; M2 est propre au commit `ab14dcc…`.
4. **Sélection sur validation** : l'early stopping et le meilleur checkpoint
   utilisent les batches 29–34 pour M1 et M2 ; les métriques ne sont pas des
   estimations sur test indépendant.
5. **Pas d'évaluation sur le test final 35–40** : aucune performance de test
   n'est disponible, et ce n'est pas l'objet de cette phase.
6. M0/M1 ne fournissent pas les 8 métriques spécifiques M2 (positivité,
   résidu HLC) ; la comparaison porte sur les 66 métriques physiques communes.

## 5. Conclusion

**Fait descriptif :** sur les 300 000 lignes de validation 29–34, le run M2
obtient de meilleures métriques que M0 et M1 sur toutes les cibles, en
particulier `HLC` (MAE 26,54 vs 28,81 pour M1) et `HLC_ext` (13,75 vs
17,61). **Limite :** ces écarts proviennent d'un seul seed et de protocoles
non identiques ; ils ne permettent pas de conclure à une supériorité
scientifique de M2. Une comparaison robuste nécessiterait un protocole
commun, plusieurs seeds, des intervalles de confiance et, après gel du
protocole seulement, une évaluation sur un jeu indépendant.
