# Protocole de comparaison des métriques — pré-enregistrement Phase G1

- **Date** : 2026-12-20 — `2026-12-20T12:26:58+00:00`
- **Statut global** : `PRE_REGISTERED_DURING_PHASE_G`
- **Références** : `metric_definitions.json`, code source `src/coenergy/evaluation/metrics.py`, `residuals.py`, `release_m4.py`, `final_comparison.py`.

## 1. Principes

1. Toutes les métriques sont calculées en **unités physiques** (`HLC/HLC_mit/HLC_ext` en W/K ; `tau_*` en h), jamais sur des cibles normalisées.
2. Les formules et conventions héritées sont reprises du code existant (`INHERITED_PROTOCOL`) ; toute addition est marquée `PRE_REGISTERED_DURING_PHASE_G`.
3. Aucun seuil d’acceptation de performance n’est défini comme officiel ici ; toute proposition reste `PROPOSED_NOT_APPROVED`.
4. Aucune valeur non finie n’est imputée ou remplacée silencieusement ; les NaN de métrique sont rapportés explicitement.
5. La moyenne globale est calculée sur toutes les lignes valides de la cible, jamais comme moyenne des métriques par batch. Les deux niveaux sont rapportés séparément.

## 2. Métriques principales et physiques

| Métrique | Formule | Unité | Statut |
|---|---|---|---|
| MAE | mean(\|y_true − y_pred\|) | unité cible | `INHERITED_PROTOCOL` |
| MSE | mean((y_true − y_pred)²) | unité cible² | `PRE_REGISTERED_DURING_PHASE_G` |
| RMSE | sqrt(mean((y_true − y_pred)²)) | unité cible | `INHERITED_PROTOCOL` |
| R² | 1 − SS_res / SS_tot ; NaN si SS_tot ≤ 1e-12 | sans unité | `INHERITED_PROTOCOL` |
| Biais moyen | mean(y_pred − y_true) | unité cible | `INHERITED_PROTOCOL` |
| NMBE | 100 × sum(y_true − y_pred) / sum(y_true) ; positif = sous-estimation | % | `INHERITED_PROTOCOL` |
| Erreur absolue médiane | median(\|y_true − y_pred\|) | unité cible | `PRE_REGISTERED_DURING_PHASE_G` |
| p90/p95/p99 erreurs absolues | percentile(\|y_true − y_pred\|, q) | unité cible | `INHERITED_PROTOCOL` |
| Erreur absolue maximale | max(\|y_true − y_pred\|) | unité cible | `INHERITED_PROTOCOL` |
| CV(RMSE) | 100 × RMSE / \|mean(y_true)\| | % | `INHERITED_PROTOCOL` |
| Écart-type résidus | std(y_pred − y_true, ddof=0) | unité cible | `INHERITED_PROTOCOL` |
| Erreur relative MAE | 100 × MAE / \|mean(y_true)\| (si moyenne non nulle) | % | `PRE_REGISTERED_DURING_PHASE_G` |
| Corrélation Pearson | corrcoef(y_true, y_pred)[0,1] | sans unité | `INHERITED_PROTOCOL` (plan final) |
| Ratio σ_pred/σ_true | std(y_pred) / std(y_true) | sans unité | `INHERITED_PROTOCOL` (plan final) |
| Fraction positive | 100 × mean(y_pred ≥ 0) | % | `INHERITED_PROTOCOL` (contrôles archivés) |
| Écart d’identité HLC | max et MAE de \|HLC_pred − (HLC_mit_pred + HLC_ext_pred)\| | W/K | `INHERITED_PROTOCOL` |
| Taux de violation HLC | mean(écart ≥ 1e-3) | fraction | `INHERITED_PROTOCOL` |

## 3. Gestion des cas indéfinis et des agrégations

- Tableau vide → NaN ; variance réelle nulle → R² NaN ; moyenne réelle nulle → CV(RMSE)/NMBE/erreur relative NaN.
- Les prédictions et vérités doivent être finies avant calcul ; le nombre de valeurs non finies est compté et rapporté.
- Par batch : MAE/RMSE/R²/biais/NMBE (si définis) ; puis moyenne, écart-type (ddof=0), min, max et CV des métriques de batch. Toute cellule non définie reste NaN et est signalée.
- Arrondis : calculs en float64 ; stockage complet ; affichage 4–6 décimales avec unité. Une valeur arrondie ne doit pas être utilisée pour recalculer une autre métrique.

## 4. Règle de comparaison héritée (lecture, pas sélection)

La règle `default_selection_rule()` existante est reprise pour la lecture par cible : **MAE croissant**, départages **RMSE croissant**, **|NMBE| croissant**, **R² décroissant** ; **aucun score global unique**. Son statut est `INHERITED_PROTOCOL`. Elle **ne constitue pas** une sélection officielle de release en Phase G ; la cohorte M0–M5 est un benchmark pré-enregistré et aucun candidat n’est sélectionné (`selected_candidate=null`).

## 5. Incertitude et seuils

- Bootstrap optionnel : IC percentile 95 % par cible, B=1000, seed 42, si implémenté et validé avant l’ouverture ; sinon signalé `NOT_AVAILABLE`. Ne pas confondre IC de métrique et intervalle de prédiction individuel.
- Seuil hérité : tolérance d’identité HLC `1e-3 W/K` (`INHERITED_PROTOCOL`).
- Aucun seuil de performance officiel (`MAE`, `R²`, etc.) n’est fixé ; toute proposition est `PROPOSED_NOT_APPROVED`.
- Toute décision de sélection officielle nécessite un protocole humain distinct approuvé avant le test ; aucune règle ne peut être modifiée après observation des résultats.
