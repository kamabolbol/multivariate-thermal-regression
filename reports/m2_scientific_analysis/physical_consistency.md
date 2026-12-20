# Phase F1 — Cohérence physique `HLC = HLC_mit + HLC_ext`

> Validation 29–34, 300 000 lignes ; **pas un test indépendant**.
> Source : `evaluation_summary.json`, `metrics.json`,
> `validation_predictions.csv`, `validation_residuals.csv`.
> Figure : [12_physical_constraint_residuals.png](figures/12_physical_constraint_residuals.png).

## 1. Contrôle avant sérialisation CSV

Valeurs fournies par `evaluation_summary.json` / `metrics.json` (calculées par
le pipeline sur les sorties du modèle avant arrondi CSV) :

| Indicateur | Valeur |
|---|---:|
| Résidu max `|HLC_pred − HLC_mit_pred − HLC_ext_pred|` | `1,5259e-05` |
| Résidu MAE | `4,0683e-06` |
| Tolérance | `1e-3` |
| Taux de violation (`violation_rate`) | `0,0` |
| `hlc_consistency.ok` | `true` |
| `evaluation_ok` / `nan_metrics` | `true` / `[]` |
| `pct_positive_*` (6 cibles) | 100,0 % pour les six cibles |

## 2. Contrôle indépendant sur les prédictions CSV

Le fichier `validation_predictions.csv` étant arrondi à 3 décimales, le calcul
`pred_HLC − pred_HLC_mit − pred_HLC_ext` donne :

| Indicateur (CSV arrondi) | Valeur |
|---|---:|
| Résidu max absolu | `1,000e-03` |
| Résidu moyen signé | `2,18e-07` |
| Résidu moyen absolu | `2,858e-04` |
| Écart-type | `4,569e-04` |
| p99 absolu | `1,000e-03` |
| Fraction `|r| > 1e-3` (strict, flottant) | `9,58 %` |
| Fraction `|r| > 1,001e-3` | `0,0 %` |
| Identité sur les valeurs réelles CSV (`true_HLC − true_HLC_mit − true_HLC_ext`) max | `1,000e-03` |

**Explication de l'écart entre `1,526e-05` et `1,000e-03` :** il est
entièrement dû à l'arrondi à 3 décimales du CSV. Les valeurs réelles
subissent le même arrondi et présentent le même maximum `1e-3`. Le test strict
`|r| > 1e-3` compte 9,58 % de lignes uniquement parce que `0,001` représenté
en flottant vaut `0,001000000000033…` ; au-delà de `1,001e-3`, aucune ligne
n'est en violation. Il n'y a **aucune violation physique imputable au
modèle**. Recommandation : exporter les prédictions à une précision supérieure
(ou en parquet/npz) pour éviter cette ambiguïté d'audit.

## 3. Distribution du résidu HLC

Voir [12_physical_constraint_residuals.png](figures/12_physical_constraint_residuals.png).
Sur les sorties pré-sérialisation, le résidu est numériquement nul à la
précision flottante près (max `1,53e-05`). Sur le CSV arrondi, il prend des
valeurs discrètes dans `[-1e-3, +1e-3]`, centrées autour de 0, sans structure
systématique.

## 4. Cohérence structurelle vs précision prédictive

**Fait structurel :** dans `ThermalCNN1D`, la sortie HLC est reconstruite par
somme des deux sorties de la tête `Hb` (`hlc = hb.sum(dim=1)`), chaque composante
étant positive via Softplus avec plancher. La contrainte `HLC = HLC_mit + HLC_ext`
et la positivité sont donc **garanties par construction**, indépendamment de
l'apprentissage. C'est pourquoi le résidu HLC est quasi nul et la positivité
de 100 %.

**Conséquence :** ces contrôles valident la **conformité du graphe de calcul**
et l'absence de bug de reconstruction, mais **ne mesurent pas la précision
prédictive** :

- HLC : MAE 26,54 W/K, R² 0,416 ;
- HLC_mit : R² 0,079 (prédiction quasi constante) ;
- HLC_ext : R² 0,702.

La contrainte garantit que les erreurs des composantes se somment exactement
dans l'erreur HLC (`r_HLC = r_mit + r_ext`). La décomposition de variance des
résidus montre que `HLC_mit` porte 63,5 % de la variance résiduelle HLC,
`HLC_ext` 30,2 % et le terme croisé 6,3 % : la cohérence physique de la somme
ne protège pas contre une mauvaise estimation d'une composante.

## 5. Conclusion

- **Fait :** cohérence physique structurelle conforme avant sérialisation
  (`max 1,53e-05 < 1e-3`, taux de violation 0,0) et positivité 100 %.
- **Fait :** l'apparente violation de 9,58 % sur CSV est un artefact
  d'arrondi à 3 décimales et de comparaison flottante stricte ; max réel
  `1,000e-3`.
- **Fait :** la cohérence structurelle n'implique pas la précision prédictive ;
  les métriques de performance restent limitées, en particulier sur `HLC_mit`.
- **Recommandation :** conserver ce contrôle comme garde-fou d'intégrité et
  exporter les prédictions avec une précision suffisante pour les audits
  numériques fins.

Table : [physical_consistency_summary.csv](tables/physical_consistency_summary.csv).
