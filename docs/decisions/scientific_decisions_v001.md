# Décisions scientifiques ouvertes et référentiel d'audit — CoEnergy (v001)

> **Date** : 2026-12-16
> **Statut** : document d'aide à la décision, **aucune décision n'est prise ici**.
> **Mission** : audit et documentation uniquement ; aucun code, aucun run, aucune installation, aucun accès aux batches 35–40.
> **Document lié** : `docs/roadmaps/coenergy_next_phase_technical_roadmap.md` (plan P0–P14).

Ce document rassemble les faits vérifiés, les hypothèses non démontrées et les décisions humaines encore ouvertes. Il ne remplace ni un protocole pré-enregistré ni une revue scientifique.

---

## 1. Faits mesurés et provenance

### 1.1 Runs historiques M2

| Run | Run ID / nom | Commit | Métriques validation 29–34 | Rôle |
|---|---|---|---|---|
| M2-30E | `4c078872c82a4a88bf669e44cb1bb0d0`, `M2_CNN1D_FULL_ab14dcc_seed42` | `ab14dcc51427ed6374972b1a311636c158f40479` | R² HLC `0.4159`, R² `HLC_mit` `0.07863`, MAE `HLC_mit` `21.3721` | **Source unique** de `reports/m2_scientific_analysis/*` (F1) |
| M2-100E | `022435c8b8564a3bb0b87a97a19da6d4`, meilleure epoch 99 | non réaudité pour F1 ici | R² HLC `0.4790`, R² `HLC_mit` `0.0878`, R² `HLC_ext` `0.7808` | Vérifications d'archive antérieures (`51/51 PASS`, positivité `100 %`, cohérence HLC max `1.52587890625e-05`, `test_used=false`) ; statistiques fines à recalculer en P0/P1 |

### 1.2 Diagnostic F1 vérifié sur M2-30E (validation 29–34, n = 300 000)

Formules (implémentation `reports/m2_scientific_analysis/analyze_m2.py`) :

- Résidu : `r = pred - true` ; biais : `mean(pred - true)`.
- `NMBE = 100 · sum(true - pred) / sum(true)`.
- `R² = 1 - SS_res / SS_tot` ; pente OLS `polyfit(true, pred, 1)[0]`.
- Part de variance résiduelle : `var(r_cible) / var(r_HLC)` (descriptif, non causal).

Valeurs mesurées `HLC_mit` : `R² = 0.07863`, `MAE = 21.3721 W/K`, `RMSE = 26.1881 W/K`, `biais = -0.59547 W/K`, `NMBE = +0.5618 %`, `Pearson = 0.28167`, `Spearman = 0.28067`, `std_true = 27.2827`, `std_pred = 7.27057`, `variance_ratio = 0.07102` (`7,10 %`), pente `0.07506`, ordonnée `97.441`, `corr(r, true) = -0.96385`.

Décomposition descriptive de la variance résiduelle `HLC` : `var(r_HLC) = 1078.7986` ; part `HLC_mit = 63.54 %`, part `HLC_ext = 30.17 %`, terme croisé `2·cov / var = 6.29 %` ; `corr(r_mit, r_ext) = 0.07182`.

Queues : 1 % pire = `3.33 %` de MAE / `7.44 %` de MSE ; 5 % pire = `13.70 %` / `25.44 %`. Déciles 1 / 6 / 10 en U : MAE `36.88 / 5.64 / 48.48 W/K`, surestimation `99.99 % / 0 %`.

Identité : écart avant sérialisation `1.526e-05` (tolérance contrat `1e-3`), écart d'arrondi CSV `~1e-3` / `0.002`. Ces chiffres **ne doivent pas** être attribués à M2-100E sans recalcul.

### 1.3 Audit des métadonnées 1–28

- 1 400 000 lignes (28 × 50 000). Aucun champ `building_id`, `scenario_id`, `simulation_id`, `family_id` ou `group_id`.
- `solicitation` : 12 champs ; 8 constants (`start_amplitude_wat=0`, `end_amplitude_wat=0`, `start_period_hours=0`, `end_period_hours=0`, `transition_speed=14`, `phase_shift=0`, `average_fluctuation_wat=0`, `prbs_seed=80`) et 4 variables : `max_power_wat ∈ [4000, 8000]`, `prbs_min_duration_hours ∈ [0, 2]`, `prbs_max_duration_hours ∈ [0, 4]`, `prbs_probability_on ∈ [0.4, 1]`.
- Relation déterministe exacte : `prbs_max_duration_hours = 2 · prbs_min_duration_hours` → **3 paramètres continus indépendants effectifs**.
- 1 400 000 vecteurs 4D uniques ; moyennes par batch quasi identiques ; distributions proches des bornes uniformes.
- `SeriesSimulationDataset` expose `batch_id` et un `simulation_id` opérationnel `(batch_id - 1) * 50000 + row`, **pas** une métadonnée officielle de groupe.

### 1.4 Contrats et limites techniques vérifiés

- Modèle : `forward(series) -> {"HLC": (B,1), "Hb": (B,2), "CDT": (B,3)}`, sorties positives, `HLC = Hb[:,0] + Hb[:,1]`, contrôle `validate_model_output` (tolérance `1e-3`) ; `OUTPUT_SLICES` expose les six cibles (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`). `HLC` est **reconstruite** à partir de `Hb` et n'a pas d'attribution indépendante.
- Dataset : `"series"` de forme `(N, 2, 240)` ; `Trainer` attend par défaut `input_key="features"` → le moteur séries doit gérer explicitement `"series"`.
- Normalisation : `fit_series_normalization` filtre par `batch_ids` uniquement ; pas de sous-ensemble de lignes. Un split intra-batch exige une normalisation train-only sur indices de lignes.
- Exports : `write_predictions_csv` / `write_residuals_csv` sans `batch_id`, formatage `.6g`.
- M3 `gru` et M4 `cnn_gru` déclarés sans `module`/`class` dans `configs/model_registry.toml`.
- `captum`, `shap`, `optuna` absents de `.venv`.

---

## 2. Hypothèses non démontrées (à tester, jamais à présenter comme faits)

1. `HLC_mit` serait intrinsèquement non identifiable depuis `T_int`/`U` : non démontré ; un faible R² peut relever de l'architecture, la perte, la normalisation ou le budget d'entraînement.
2. Les erreurs proviendraient d'une mauvaise répartition entre `HLC_mit` et `HLC_ext` : hypothèse à tester en P1/P6.
3. Les simulations/batches seraient indépendants ou appartiendraient à des familles cachées : non vérifiable avec les métadonnées disponibles.
4. Les attributions Captum/SHAP refléteraient une causalité physique : faux par principe ; elles mesurent la sensibilité du modèle.

---

## 3. Matrice de décision — stratégies de split interne (1–28 uniquement)

Aucune stratégie n'est retenue. Les batches 29–34 ne servent qu'à une comparaison historique descriptive ; 35–40 restent interdits.

| ID | Stratégie | Avantages | Risques / limites | Statut proposé |
|---|---|---|---|---|
| S1 | Split aléatoire déterministe par ligne/simulation `(batch_id, row)` | Utilise tout 1–28 ; audit simple ; pas de fuite temporelle | Suppose l'indépendance des simulations ; familles cachées indétectables ; exige normalisation train-only par lignes et dataset par sous-ensemble de lignes | Candidat principal **conditionnel** |
| S2 | Batches entiers (ex. 1–24 / 25–28 ou leave-one-batch-out) | Compatible interfaces actuelles `batch_ids` | Batches non démontrés indépendants ; distributions quasi identiques ; effet d'ordre possible | Stress-test secondaire uniquement |
| S3 | Holdout de régimes de sollicitation (bins prédéfinis sur 3 paramètres) | Teste l'extrapolation/interpolation hors régime vu | Frontières arbitraires ; cellules vides ; difficulté possible extrême | Stress-test complémentaire après décision humaine |
| S4 | Pseudo-groupes par clustering | Peut révéler des régimes denses | Choix `k`/métrique arbitraire ; groupes non physiques | Non recommandé sans justification |
| S5 | Leave-one-family-out | Meilleur contrôle si disponible | **Impossible** : aucune métadonnée de famille/bâtiment/scénario | Interdit ; ne pas inventer |
| S6 | Split des 240 pas temporels | — | Fuite temporelle directe | Interdit |

Prérequis commun à S1/S3/S4 : extension de la normalisation (`series_normalization.py`) et du dataset pour sélectionner des **lignes** avec normalisation ajustée uniquement sur les lignes train ; manifeste de split gelé et hashé ; refus des batches 35–40 avant accès disque.

---

## 4. Décisions humaines ouvertes

| # | Décision | Bloque | Éléments à trancher |
|---|---|---|---|
| D1 | Stratégie de split interne | P2/P3/P4/P7 | Choix S1/S2/S3/autre, proportions/folds, seed, clés `(batch_id, row)`, bornes S3, normalisation train-only |
| D2 | Hypothèse d'indépendance des simulations | S1 | Accepter explicitement la limite « familles cachées » ou choisir un autre protocole |
| D3 | Politique de validation | Toutes phases | Confirmer 29–34 = comparaison historique descriptive seulement ; aucune sélection nouvelle dessus |
| D4 | Provenance M2-100E | P0/P1 | Autoriser récupération lecture seule des artefacts validés et recalcul des diagnostics fins |
| D5 | Objectif et budget Optuna | P7 | Formule multi-cibles (pas R² global seul), contraintes par cible, espace de recherche, trials/timeout, folds, arrêt |
| D6 | Protocole d'explicabilité | P5/P8 | Taille d'échantillon (200 initial, extension 500/1000), baselines, méthodes, six cibles, note HLC dérivée, go/no-go SHAP |
| D7 | Extras optionnels | P2/P7 | Approuver/refuser `explain-captum`, `explain-shap`, `tuning` et versions épinglées (imports paresseux) |
| D8 | Multi-seeds et ensembles | P10/P11 | Nombre de seeds (3 puis 5 ?), modèles inclus, budget GPU/VRAM, critères d'arrêt, intérêt des Deep Ensembles |
| D9 | Physics-informed | P12 | Existence d'une contrainte physique supplémentaire valide et documentée, sinon acter l'absence d'implémentation |
| D10 | Calibration post-hoc et exports | P9 | Autoriser/interdire un calibrateur post-hoc, jeu d'ajustement séparé ; ajout `batch_id` et précision supérieure pour nouveaux CSV |
| D11 | Sélection finale et accès test | P13/P14 | Règle multi-critères, responsable d'approbation, autorisation nominative écrite et mécanisme de déverrouillage distinct |

---

## 5. Règles de vocabulaire et de restitution

- Toute statistique indique : run source, split, `n`, formule, convention de signe (`r = pred - true`, `NMBE = 100·sum(true - pred)/sum(true)`).
- Distinguer systématiquement : faits mesurés / hypothèses ; attribution / causalité ; dispersion inter-seeds / incertitude totale ; R² global / qualité des six sorties.
- Ne jamais présenter un résultat mono-seed ou descriptif comme preuve de supériorité.
- Ne jamais formuler de conclusion sur 35–40 avant P14 et autorisation humaine explicite.
- Toute commande de ce référentiel ou de la roadmap est `NOT_EXECUTED` dans la mission courante.
