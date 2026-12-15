# Audit scientifique — CoEnergy

> Objectif : distinguer ce qui est **mesuré**, ce qui est **testé** et ce qui est
> **revendiqué**. Aucun résultat n'est accepté sur la base d'une documentation.
> Les chiffres proviennent des artefacts de run et des rapports de features.

## 1. Question scientifique du projet

Prédire six indicateurs thermiques (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`,
`tau_n`, `tau_inf`) à partir de 30 features statistiques, temporelles, de
chauffage et physiques extraites de séries `T_int` / `U` de 240 pas.

Contraintes : split par batch (train 1–28, validation 29–34, test 35–40
verrouillé), normalisation train-only, aucune fuite du test.

## 2. Protocole observé

| Élément | Valeur | Preuve |
|---|---|---|
| Unités d'analyse | simulations (50 000 / batch) | `dataset_manifest.json` |
| Train | 28 batchs, 1 400 000 simulations | `normalization.json` |
| Validation | 6 batchs, 300 000 simulations | `evaluation_summary.json` |
| Test | 6 batchs, jamais chargés | `test_used=false` |
| Features | 30 (`features_30_v002`) | `features/schema.py` |
| Normalisation | train-only, cibles non normalisées | `normalization.json` |
| Modèles comparés | M0 moyenne, M1 MLP | runs MLflow |
| Métriques | 11 × 6 = 66 | `metrics.json` |

Le protocole est cohérent et reproductible **dans son intention**. Deux limites
majeures : le run de référence a été produit sur un arbre sale (R-03) et aucun
protocole d'acceptation scientifique n'est défini a priori (R-04).

## 3. Résultats mesurés

### 3.1 M0 vs M1 (validation, 300 000 lignes)

| Cible | MAE M0 | MAE M1 | Gain MAE | RMSE M0 | RMSE M1 | R² M1 |
|---|---:|---:|---:|---:|---:|---:|
| HLC | 35,1686 | 28,8067 | −18,1 % | 43,0050 | 35,8656 | 0,3045 |
| HLC_mit | 22,4259 | 21,4221 | −4,5 % | 27,2827 | 26,3308 | 0,0686 |
| HLC_ext | 28,5984 | 17,6130 | −38,4 % | 33,2237 | 22,8164 | 0,5284 |
| tau_b | 27,9739 | 21,3565 | −23,7 % | 35,6456 | 27,8613 | 0,3891 |
| tau_n | 7,5195 | 5,8032 | −22,8 % | 9,5325 | 7,5867 | 0,3666 |
| tau_inf | 25,8072 | 19,6703 | −23,8 % | 32,9141 | 25,6622 | 0,3921 |

M1 est systématiquement meilleur que M0. C'est un acquis réel : la chaîne
d'apprentissage fonctionne et apprend un signal non trivial.

### 3.2 Interprétation

- Le gain est **réel mais modeste** : R² entre 0,0686 et 0,5284. Pour
  `HLC_mit`, le modèle n'explique que 6,9 % de la variance.
- Les meilleurs résultats concernent `HLC_ext` et les constantes de temps
  (`tau_*`), pas `HLC_mit`.
- L'écart M0→M1 prouve que le MLP exploite une information non linéaire, mais
  ne prouve pas que cette information soit suffisante pour un usage
  industriel.

### 3.3 Cohérence physique

- Au niveau du modèle : `max_abs_error=1,53e-5`, `violation_rate=0,0`, `ok=true`.
- Au niveau des CSV sérialisés : écart max 0,001 et 8,16 % de lignes au-delà de
  1e-3, à cause de l'écriture en `:.6g` (`residuals.py:90-91`).
- Conclusion : le modèle respecte la contrainte ; c'est la **preuve sérialisée**
  qui est trop grossière. Le FAIL CQAF `ML-008/ML-009` est un faux positif
  documenté (R-06).

## 4. Valeur informationnelle des features

| Constat | Mesure | Implication |
|---|---|---|
| Corrélation linéaire max feature/cible | `|r| = 0,0892` | Très faible pouvoir explicatif linéaire |
| Paires de features redondantes | 7 paires `|r| ≥ 0,95` | Colinéarité, sans gain d'information |
| Features constantes | 0 | Bonne couverture des régimes |
| Dérive inter-batchs | `|z| max ≈ 0,014` | Distributions stables entre batchs |

L'absence de corrélation linéaire ne condamne pas le problème (le MLP capte du
non linéaire), mais elle **change la décision M2** : ajouter de la profondeur sur
les mêmes 30 features a peu de chances de produire un saut de performance. Il
faut d'abord tester des représentations plus riches (séries brutes, features
physiques dérivées) et mesurer le plafond atteignable.

## 5. Ce qui est validé, testé, seulement implémenté

| Affirmation | Statut scientifique | Justification |
|---|---|---|
| M1 apprend mieux que M0 | VALIDATED (validation) | 6/6 cibles améliorées |
| M1 généralise au test | NOT_VERIFIED | test jamais évalué |
| Les features sont informatives | PARTIELLEMENT VALIDÉ | signal non linéaire, linéaire faible |
| La contrainte physique est respectée | VALIDATED (modèle) | 1,53e-5 |
| Le run est reproductible | NOT_VERIFIED | arbre sale, GPU |
| M2 améliorera M1 | PLANNED (non démontré) | aucune hypothèse testée |
| Les seuils CQAF sont pertinents | NOT_VERIFIED | provisoires, non calibrés |

## 6. Menaces à la validité

1. **Validité interne** : un seul seed, une seule architecture, pas
   d'intervalle de confiance. Les écarts M0/M1 ne sont pas testés
   statistiquement (R-15).
2. **Validité externe** : validation issue des mêmes 40 batchs ; aucune
   évaluation test, aucun jeu externe (R-04).
3. **Validité de construit** : les 30 features sont agrégées ; elles peuvent
   manquer la dynamique fine nécessaire aux constantes de temps.
4. **Validité de conclusion** : R² faible ; annoncer « le modèle prédit les
   indicateurs » serait excessif sans nuance par cible.
5. **Reproductibilité** : run produit sur arbre sale et GPU non strictement
   déterministe (R-03, R-18).

## 7. Recommandations scientifiques

### P0 — avant toute implémentation M2

1. **Étude du plafond d'information** : mutual information, modèles non
   linéaires simples (gradient boosting) et ablations de familles de features,
   pour savoir si M1 est proche du plafond avec ces entrées.
2. **Étude multi-seed** (3–5 seeds) sur M0/M1, avec moyenne, écart-type et
   comparaison appariée par cible.
3. **Protocole d'acceptation** : définir a priori les cibles, métriques, seuils
   et la règle de décision M2 vs M1.

### P1 — construction de M2

4. Formuler une hypothèse explicite : par exemple, « les séries brutes
   contiennent la dynamique absente des agrégats », et la tester avec un modèle
   1D léger avant tout empilement CNN/GRU.
5. Comparer M2 à M1 **à budget de calcul comparable** et sur les mêmes splits.
6. Ne pas ouvrir le test 35–40 avant la décision finale ; l'utiliser une seule
   fois, avec un protocole gelé.

### P2 — consolidation

7. Analyse des résidus par batch et par régime de sollicitation (chauffage
   actif/inactif) pour identifier les zones d'échec.
8. Évaluation de l'incertitude (intervalles, calibration) avant toute promesse
   industrielle.
9. Documenter les limites par cible dans le rapport final, sans moyenne
   trompeuse.

## 8. Conclusion scientifique

Le projet a franchi une étape réelle : une baseline M0 reproductible et un M1
entraîné, mesuré sur 300 000 simulations, avec une cohérence physique vérifiée
au niveau du modèle. Mais **la preuve scientifique reste partielle** :

- performance de validation seulement, jamais de test ;
- R² faible et hétérogène, surtout sur `HLC_mit` ;
- features linéairement peu corrélées aux cibles ;
- run de référence non reconstruisible depuis un commit ;
- aucun protocole d'acceptation ni étude de robustesse.

Le niveau scientifique réel est celui d'une **preuve de faisabilité
documentée**, pas d'une validation de modèle prédictif. La préparation de M2
doit commencer par la mesure du plafond d'information, pas par l'ajout de
couches.
