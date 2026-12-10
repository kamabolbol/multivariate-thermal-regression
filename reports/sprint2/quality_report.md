# Rapport qualité — features

- Dataset : `v001`
- Features : `features_30_v002` (30 features)
- Lignes analysées : 1,700,000 (34 batchs)
- Moyennes, écarts-types, min/max et corrélations : calcul exact en streaming.
- Quantiles et taux d'abordage : échantillon déterministe par batch.

## Intégrité

- Valeurs manquantes (NaN) : **0**
- Valeurs infinies : **0**
- Features constantes : **0**

## Paires fortement corrélées (|r| ≥ 0.95)

| Feature A | Feature B | Pearson r |
|---|---|---|
| `U__max` | `U__q75` | 1.0000 |
| `T_int__max` | `T_int__q75` | 0.9937 |
| `T_int__mean` | `T_int__median` | 0.9884 |
| `T_int__median` | `T_int__q75` | 0.9863 |
| `T_int__mean` | `T_int__q75` | 0.9784 |
| `T_int__max` | `T_int__median` | 0.9730 |
| `T_int__mean` | `T_int__max` | 0.9690 |

> Signalées pour étude, **conservées** dans le dataset.

## Dérive inter-batchs (10 features les plus instables)

| Feature | max |z| | Batch | moyenne |z| |
|---|---|---|---|
| `U__diff_std_per_hour` | 0.014 | 10 | 0.004 |
| `U__mean_on_duration` | 0.014 | 10 | 0.003 |
| `T_int__diff_std_per_hour` | 0.013 | 10 | 0.004 |
| `U__n_starts` | 0.013 | 10 | 0.004 |
| `T_int__final` | 0.012 | 17 | 0.004 |
| `phys__corr_TU` | 0.012 | 10 | 0.004 |
| `U__min` | 0.012 | 10 | 0.003 |
| `U__q75` | 0.011 | 4 | 0.003 |
| `U__max` | 0.011 | 4 | 0.003 |
| `U__std` | 0.011 | 10 | 0.004 |

## Features les plus liées aux cibles

| Feature | Cible | Pearson r |
|---|---|---|
| `T_int__final` | `tau_inf` | -0.0892 |
| `T_int__final` | `tau_b` | -0.0860 |
| `T_int__slope_per_hour` | `tau_inf` | -0.0814 |
| `T_int__slope_per_hour` | `tau_b` | -0.0781 |
| `T_int__max` | `tau_inf` | -0.0772 |
| `T_int__mean` | `tau_inf` | -0.0735 |
| `T_int__max` | `tau_b` | -0.0734 |
| `T_int__max` | `tau_n` | -0.0720 |
| `T_int__mean` | `tau_b` | -0.0703 |
| `T_int__mean` | `tau_n` | -0.0700 |
| `T_int__q75` | `tau_n` | -0.0699 |
| `T_int__q75` | `tau_inf` | -0.0684 |
| `T_int__final` | `tau_n` | -0.0673 |
| `T_int__slope_per_hour` | `tau_n` | -0.0670 |
| `T_int__q75` | `tau_b` | -0.0650 |

## Décisions

- Aucune feature supprimée sur la base des corrélations (règle du brief).
- Les cibles ne sont pas normalisées (décision reportée au Sprint 4).

