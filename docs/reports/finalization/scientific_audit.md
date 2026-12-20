# Audit scientifique — définitions, EDA, identifiabilité et limites

- **Date** : 2026-12-20
- **Portée** : lecture seule, données internes et documentation disponible ; **aucun accès aux batches 35–40**.
- **Statut** : `PASS_WITH_WARNINGS` pour l'audit scientifique ; **limite bloquante de release** : G05 `PASS_WITH_WARNINGS` non `PASS` strict (identité historique M4 confirmée avec avertissements ; correction du manifeste proposée mais non activée) et absence de test indépendant.
- **Livrable machine** : `docs/reports/finalization/scientific_audit.json`.

## 1. Définitions physiques et contrat de données

| Cible | Unité | Définition / contrat |
|---|---|---|
| `HLC` | W/K | Coefficient global de déperdition thermique, reconstruit exactement par `HLC = HLC_mit + HLC_ext`. |
| `HLC_mit` | W/K | Composante interne de `HLC` (tête `Hb`, indice 0). |
| `HLC_ext` | W/K | Composante externe de `HLC` (tête `Hb`, indice 1). |
| `tau_b` | h | Constante de temps thermique (tête `CDT`, indice 0). |
| `tau_n` | h | Constante de temps thermique (tête `CDT`, indice 1). |
| `tau_inf` | h | Constante de temps thermique (tête `CDT`, indice 2). |

- Entrées : `T_int` (°C) et `U` (W), fenêtre `T = 240` pas de `120 s` (8 h).
- Positivité : toutes les cibles sont positives dans les données internes et les prédictions vérifiées (100 %).
- Identité physique : écart maximal prédictions internes M4 `1.526e-05 W/K`, vérité `2.289e-05 W/K` (tolérance `1e-3`).
- **Aucune conclusion causale** : corrélations, résidus et attributions sont descriptifs (`causal_claim=false`).

## 2. EDA disponible

- Split train-only 1–28 : 1 260 000 lignes train, 140 000 lignes validation interne (5 000 par batch).
- Statistiques d'entrée train : `T_int` moyenne 5,7612 °C, écart-type 1,2773 °C ; `U` moyenne 4 957,40 W, écart-type 2 504,01 W.
- Statistiques des cibles train : `HLC` 218,6648 ± 42,9582 W/K ; `HLC_mit` 106,0333 ± 27,2687 W/K ; `HLC_ext` 112,6315 ± 33,2087 W/K ; `tau_b` 143,6217 ± 35,6250 h ; `tau_n` 42,3881 ± 9,5164 h ; `tau_inf` 130,1140 ± 32,8907 h.
- Qualité : aucune colonne constante, valeurs finies, cohérence des moyennes `HLC = HLC_mit + HLC_ext` à moins de `1e-3`.
- Les 30 features `features_30_v002` (16 statistiques, 8 temporelles, 4 chauffage, 2 physiques) sont utilisées par M1/M2 ; **le modèle M4 réel consomme les séries brutes `(2, 240)`**.
- Audit défensif des architectures M0–M5 sur entrées synthétiques (aucun checkpoint ni batch chargé) : sorties positives `softplus`, identité `HLC = HLC_mit + HLC_ext` exacte, ordre canonique respecté, M4 rejette une entrée tabulaire 30 features. Paramètres : M0 `0`, M1 `4 229`, M2 `36 581`, M3 `13 381`, M4 `19 557`, M5 `17 733` ; layouts explicites `NCT` (M2/M4) et `NTC` (M3/M5).
- Le notebook d'assessment final en 16 sections (`notebooks/assessment_coenergy_final.ipynb`, SHA `187b2b3e…`) restitue l'EDA, les contrôles physiques, la comparaison interne et les limites ; il est exécuté avec un véritable kernel `ipykernel` (`assessment_notebook_verification.json` : `PASS`, 16/16 cellules code). Le test final 35–40 reste bloqué et non exécuté.

## 3. Colinéarité et identifiabilité

Analyse Mission 2 interne M4 (validation 1–28, n = 140 000) :

- 18 caractéristiques de sollicitation ; rang de la matrice standardisée **14/18** ; nombre de condition `7.8757e15` ; |Pearson| hors diagonale maximal `1.0`.
- Paires dupliquées exactes : `U_max` / `max_power_wat` (ρ = 1.0) ; quasi-dupliquées : `prbs_min_duration_hours` / `prbs_max_duration_hours` (ρ = 1.0).
- Autres paires fortes : `T_int_mean` / `T_int_max` (0.969), `U_std` / `U_range` (0.962), `T_int_max` / `T_int_range` (0.943).
- Décomposition algébrique de la variance résiduelle `HLC` : part `HLC_mit` `86.33 %`, part `HLC_ext` `14.12 %`, terme croisé `-0.45 %` ; `corr(r_mit, r_ext) = -0.0064`. Conditionnée par l'identité `HLC = HLC_mit + HLC_ext`, elle ne constitue pas un budget causal indépendant.
- Ces constats limitent l'attribution individualisée de certains paramètres, **sans démontrer une non-identifiabilité physique intrinsèque**.

## 4. Robustesse inter-batch (validation interne M4)

| Cible | MAE moyenne | CV batch | min / max | ratio max/min | Spearman batch/MAE | p_BH | écart eval 23–28 vs fit 1–22 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HLC` | 20.8689 | 0.0086 | 20.327 / 21.141 | 1.0400 | -0.118 | 0.9978 | -0.0186 |
| `HLC_mit` | 19.5296 | 0.0092 | 19.107 / 19.923 | 1.0427 | 0.025 | 0.9978 | -0.0436 |
| `HLC_ext` | 7.0629 | 0.0144 | 6.827 / 7.256 | 1.0627 | 0.042 | 0.9978 | +0.0584 |
| `tau_b` | 17.0009 | 0.0115 | 16.474 / 17.439 | 1.0586 | 0.001 | 0.9978 | -0.1216 |
| `tau_n` | 4.7690 | 0.0101 | 4.669 / 4.881 | 1.0455 | -0.083 | 0.9978 | -0.0174 |
| `tau_inf` | 15.7840 | 0.0116 | 15.330 / 16.200 | 1.0567 | -0.031 | 0.9978 | -0.1103 |

La variabilité inter-batch est faible sur le split interne et aucune tendance monotone batch/MAE n'est détectée après correction BH. Cela ne remplace pas une validation indépendante.

## 5. Limites du split et de la preuve

1. **Split `row_random`** : tirage aléatoire par ligne `(batch_id, row)`, seed 42, dans les batches 1–28. La séparation train/validation ne garantit pas l'indépendance entre simulations ou familles de scénarios.
2. **Absence de métadonnées scientifiques** : pas d'identifiant officiel de famille/bâtiment/scénario dans 1–28 ; la clé opérationnelle `(batch_id,row)` n'est pas une clé d'indépendance.
3. **Batches 29–34** : comparaison historique descriptive uniquement, jamais utilisés pour la sélection.
4. **Batches 35–40** : jamais accédés ; aucune généralisation finale n'est mesurée.
5. **Normalisation** : train-only sur batches 1–28 (`n_rows_fit=1 260 000`), hash `db16ab5c…`.
6. **Réconciliation du candidat M4 (G05 `PASS_WITH_WARNINGS`)** : le protocole historique décrit `features_30_v002` (dimension 30) et un ordre de sorties `HLC/Hb_ext/Hb_mit/...`, alors que l'artefact M4 réel consomme les séries brutes `2 × 240` et produit l'ordre `HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf`. L'identité historique est confirmée par le code, le checkpoint, les artefacts, MLflow et les tests ; l'écart de libellé est tracé et corrigé uniquement dans la proposition `configs/releases/coenergy_m4_release_v002_proposed.json` (NON ACTIVÉE), sans substitution silencieuse. Voir `docs/reports/finalization/m4_identity_reconciliation.md/.json`.
7. **Lacunes EDA** : pas d'EDA complet par famille/scénario ; explicabilité p29 v2 : 24/27 succès, 3 échecs `shap_deep` documentés.

## 6. Verdict

L'audit scientifique est **`PASS_WITH_WARNINGS`** : les définitions, contrôles physiques et analyses internes sont traçables, mais les limites de split, de colinéarité, d'absence de test final et les réserves G05 (correction documentaire non activée, provenance Git limitée) interdisent toute revendication de validation finale indépendante.
