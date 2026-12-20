# Mission 2 complète — analyse des erreurs et provenance (M3 GRU, split interne 1–28)

**Statut** : `EXECUTED_REAL_INTERNAL_SPLIT` — analyses A–J exécutées dans `.venv` sur la table analytique réelle `140000 × 44` (batches 1–28), sorties dédiées dans `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/`. **Aucun test final n'est exécuté ni accessible** (`test_access_authorized=false`).

**Garde-fous appliqués** : `causal_claim=false`, `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`, `no_retraining=true`, `existing_files_overwritten=false`. Aucun batch 35–40 n'a été listé, lu, haché ou approché ; les batches 29–34 ne servent à aucune sélection. Aucun réentraînement, aucun nouvel entraînement, aucun nouvel Optuna.

---

## 1. Provenance réelle et correction documentaire

| Élément | Valeur réelle |
|---|---|
| Modèle analysé | **M3 GRU** (`M3_GRU`), config `configs/models/m3_gru.yaml` |
| Run ID | `6a1a98273fd647479506680ffdc408e9` |
| Checkpoint (`best_model.pt`) | SHA-256 `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` |
| Prédictions (`validation_predictions.csv`) | `reports/kaggle/raw/p15_m3_v4_complete/output/coenergy_runs/reports/6a1a98273fd647479506680ffdc408e9/validation_predictions.csv` ; SHA-256 `276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564` |
| Table analytique | `reports/kaggle/raw/p23_mission2_v6/output/mission2/mission2_analytic_table.parquet` ; SHA-256 `82ee3bffd49c9e5256f7b9d3d4d1d4ff49c276f2ede657e36f384dac9b9a7926` |
| Split | `internal_v001` (`internal_validation_1_28`), fichier SHA-256 `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6`, hash manifeste `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` |
| Hash normalisation | `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` |
| Empreinte dataset | `577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917` |
| Commit de référence | `5c13eaaa83340767e27a3540ea0ca04d2742a0e4` |

**Correction d'attribution** : le README et le schéma indiquaient auparavant par erreur M4 (`381c3194…` / `0b228228…`) ; cette attribution était contredite par le chemin d'entrée, le SHA-256 des prédictions et le dataset M3 v4 réellement consommé. La correction est consignée dans `reports/mission2/README.md` et `reports/mission2/mission2_analytic_table_schema.json`. Les sorties Kaggle brutes hachées n'ont pas été modifiées.

**Table analytique** : `140000` lignes × `44` colonnes, `0` valeur manquante, `0` doublon de clé `(batch_id, row)`, `5000` lignes par batch pour les batches `1..28`. La clé `row` est la ligne locale du batch (0–49 999) ; les prédictions CSV sont indexées séquentiellement globalement (`0..139999`) — la jointure doit utiliser `row_selection_from_manifest(manifest, "validation")` et les offsets de batches, jamais une jointure naïve `(batch_id, row)`.

**Cohérences** : identité HLC prédite max `1.526000005469541e-05 W/K`, identité HLC vérité max `2.2889000035775098e-05 W/K`, identité résidus max `3.814800004420249e-05 W/K`, cohérence prédictions HLC max `1.526000005469541e-05`, vérités HLC max `2.2889000035775098e-05`.

## 2. Audit de provenance (`mission2_provenance_audit.json/.md`)

- Statut global : **`PASS_WITH_WARNINGS`** — `52` contrôles `PASS`, `1` `WARNING`, `0` `FAIL` (53 contrôles).
- **Avertissement unique documenté** : anomalie auto-référentielle du JSON historique p23 v6 — le champ `outputs.report_json.sha256` vaut `57578733…` alors que le SHA-256 final attesté par `kaggle_mission2_summary.json` est `7157bc9caca33f06efaac415e0f92336956de08b2286d499ddf995a51b6e77ee`. Aucune modification du brut n'a été effectuée ; l'anomalie est documentée sans masquage.
- Le rapport historique `mission2_report.json` (SHA `7157bc9c…`) et `mission2_report.md` (SHA `36205a33…`) restent les preuves Kaggle d'origine ; la table analytique, les prédictions et le checkpoint sont vérifiés par SHA-256.

## 3. Métriques réelles M3 GRU (validation interne 1–28)

| Cible | Unité | n | MAE | RMSE | R² | Biais |
|---|---|---:|---:|---:|---:|---:|
| `HLC` | W/K | 140000 | 21.6705 | 27.1611 | 0.6007 | -0.8392 |
| `HLC_mit` | W/K | 140000 | 19.9969 | 24.7421 | 0.1750 | -1.0199 |
| `HLC_ext` | W/K | 140000 | 8.8760 | 12.2254 | 0.8648 | +0.1807 |
| `tau_b` | h | 140000 | 17.4798 | 22.9550 | 0.5828 | -0.7205 |
| `tau_n` | h | 140000 | 4.9429 | 6.4201 | 0.5437 | -0.1754 |
| `tau_inf` | h | 140000 | 16.2203 | 21.2891 | 0.5790 | -0.6695 |

Ces valeurs sont recalculées indépendamment depuis la table dans le notebook 13 (tolérance `1e-9`).

## 4. Résultats des analyses A–J

### Analyse A — corrélations Pearson/Spearman, IC95 % Fisher, p-values et BH

- `648` tests de corrélation ; `104` associations Spearman `|erreur absolue|` significatives après Benjamini–Hochberg (5 %).
- Tête de classement (toutes descriptives, `n=140000`) :
  - `T_int_mean_abs_diff` ↔ `HLC_ext` : ρ `0.2717`, IC95 % `[0.2669, 0.2766]`, p_BH `≈0` ;
  - `U_mean_abs_diff` ↔ `HLC_ext` : ρ `0.2717`, IC95 % `[0.2668, 0.2765]` ;
  - `U_std` ↔ `HLC_ext` : ρ `0.2117`, IC95 % `[0.2066, 0.2167]` ;
  - `prbs_max_duration_hours` et `prbs_min_duration_hours` ↔ `HLC_ext` : ρ `−0.1958`, IC95 % `[−0.2008, −0.1907]`.
- Fichier complet : `analysis_A_correlations.csv` (`102165` octets).

### Analyse B — non-linéarités (eta² 10 bins, gain quadratique, information mutuelle 10×10)

- `216` tests ; tête : `T_int_mean_abs_diff` ↔ `HLC_ext` (erreur absolue) eta² `0.17552`, gain R² quadratique `0.00886`, MI `0.10048 bits`, ρ Spearman `0.2717` ; `U_mean_abs_diff` ↔ `HLC_ext` eta² `0.16547`, MI `0.09486 bits`, gain quadratique `0.04145` ; durées PRBS ↔ `HLC_ext` eta² `0.10406`.
- Ces dépendances sont des associations descriptives, non des preuves de causalité.

### Analyse C — matrices 6×6 et décomposition de variance HLC

- Matrices exportées : `analysis_C_abs_error_pearson.csv`, `analysis_C_abs_error_spearman.csv`, `analysis_C_residual_pearson.csv`, `analysis_C_residual_spearman.csv`, `analysis_C_true_target_pearson.csv`, `analysis_C_error_matrix_long.csv` (toutes `6×6`, diagonale `1.0`).
- Décomposition algébrique de `Var(r_HLC)` (`737.0199`) : `Var(r_HLC_mit)=611.1308`, `Var(r_HLC_ext)=149.4271`, covariance `−11.7690`, terme `2cov=−23.5381`.
  - part `HLC_mit` : **`0.82919` (82,92 %)** ;
  - part `HLC_ext` : **`0.20275` (20,27 %)** ;
  - part terme croisé : **`−0.03194` (−3,19 %)** ;
  - corrélation résidus `HLC_mit`/`HLC_ext` : `−0.03895`.
- Écarts maximaux d'identité : résidu `3.815e-05`, prédiction HLC `1.526e-05`, vérité HLC `2.289e-05` W/K. Cette décomposition est conditionnée par l'identité `HLC = HLC_mit + HLC_ext` et n'est pas un budget causal indépendant.
- Corrélations de résidus notables : `tau_b`/`tau_inf` `0.9912`, `HLC`/`HLC_mit` `0.8931`, `HLC_mit`/`tau_n` `−0.8405`.

### Analyse D — compromis inter-cibles et annulation

- `n=140000` ; fraction de résidus `HLC_mit`/`HLC_ext` de signes opposés : `0.51445` ; fraction `|r_HLC| < max(|r_mit|, |r_ext|)` : `0.51445` ; fraction `|r_HLC| < |r_mit| + |r_ext|` : `0.75321`. Ces fractions décrivent l'arithmétique `HLC = HLC_mit + HLC_ext`, pas une compensation causale.
- Paires les plus fortement co-variables en erreur absolue : `tau_b`/`tau_inf` (ρ lignes `0.9618`, ρ batches `0.9748`, `2/28` batches conflictuels) ; `HLC`/`tau_n` (ρ lignes `0.8055`, ρ batches `0.7646`, `5/28`) ; `tau_n`/`tau_inf` (ρ lignes `0.7357`, `8/28`) ; `HLC`/`HLC_mit` (ρ lignes `0.7274`, `10/28`, discordance Q1/Q5 `0.0114`).
- Table complète : `analysis_D_intertarget_tradeoffs.csv` (15 paires).

### Analyse E — quintiles de sollicitation (`T_int_mean`, `U_mean`)

- Quintiles 1-indexés Q1..Q5, `28000` lignes chacun (total `140000`).
- Bornes `T_int_mean` : `[3.1931 ; 5.0929 ; 5.4118 ; 5.7699 ; 6.5046 ; 9.7019]` ; bornes `U_mean` : `[1488.6584 ; 3569.1058 ; 4423.5279 ; 5290.4154 ; 6418.2426 ; 7999.8623]`.
- Contrastes Welch `Q5 − Q1` (MAE, IC95 %, p_BH) :
  - `T_int_mean` : `HLC` `+1.8800 [1.5934, 2.1667]` ; `HLC_ext` `+3.9296 [3.7697, 4.0894]` ; `tau_b` `+2.8152 [2.5497, 3.0806]` ; `tau_inf` `+2.5596 [2.3136, 2.8057]` ; `HLC_mit` `+0.0872 [−0.1595, 0.3340]`, p_BH `0.586` (non significatif) ; `tau_n` `+0.0133 [−0.0592, 0.0857]`, p_BH `0.720`.
  - `U_mean` : `HLC` `−5.3573 [−5.6218, −5.0928]` ; `HLC_mit` `−3.4418` ; `HLC_ext` `−4.0852` ; `tau_b` `−5.4089` ; `tau_n` `−0.9606` ; `tau_inf` `−5.1204` (tous p_BH `≈0`).
- Fichiers : `analysis_E_quintiles.csv`, `analysis_E_quintile_contrasts.csv`. Les IC supposent l'indépendance des observations ; aucune métadonnée de famille n'est disponible pour vérifier cette hypothèse.

### Analyse F — familles HLC / Hb / CDT et physicalité

| Famille | Cibles | MAE moyenne | RMSE moyen | R² moyen | Part erreur abs. | Part erreur quad. |
|---|---|---:|---:|---:|---:|---:|
| `HLC` | `HLC` | 21.6705 | 27.1611 | 0.6007 | 24.30 % | 29.27 % |
| `Hb` | `HLC_mit`, `HLC_ext` | 14.4364 | 18.4837 | 0.5199 | 32.37 % | 30.21 % |
| `CDT` | `tau_b`, `tau_n`, `tau_inf` | 12.8810 | 16.8881 | 0.5685 | 43.33 % | 40.52 % |

- Physicalité : `100 %` de prédictions positives pour les 6 cibles ; identité HLC prédite max `1.526e-05 W/K`. HLC et Hb ne sont pas des budgets indépendants.
- Fichiers : `analysis_F_family_summary.csv`, `analysis_F_families_per_target.csv`.

### Analyse G — fronts de Pareto internes (descriptifs, sans sélection)

- **Batches** : `10 / 28` sur le front ; meilleur compromis `6` (MAE normalisée moyenne `0.98742`) ; pire cas `6`.
- **Cellules quintiles `T×U`** : `8 / 25` sur le front ; meilleur compromis `Q4_Q5` (MAE normalisée moyenne `0.77260`) ; pire cas `Q4_Q5`.
- Aucun score global unique n'est utilisé pour sélectionner un modèle ; ces fronts cartographient des compromis internes uniquement.
- Fichiers : `analysis_G_pareto_batches.csv`, `analysis_G_pareto_cells.csv`.

### Analyse H — robustesse inter-batches (1–28)

- Variabilité inter-batches faible : CV maximal `0.0144` pour `HLC_ext` (ratio max/min `1.0584`), CV `0.0091` pour `HLC` (ratio `1.0374`). Pour toutes les cibles, `p_Spearman_BH` batch/MAE = `0.8422` (aucune tendance monotone détectable).
- Écart MAE `eval 23–28` vs `fit 1–22` : `HLC +0.0257`, `HLC_mit +0.0227`, `HLC_ext +0.0219`, `tau_b −0.0576`, `tau_n −0.0244`, `tau_inf −0.0351` (unités physiques).
- Fichiers : `analysis_H_batch_summary.csv`, `analysis_H_batch_target_metrics.csv`. Couvre uniquement les batches internes 1–28.

### Analyse I — identifiabilité descriptive

| Cible | σ réel | σ prédit | σ pred/true | corr(pred,true) | corr(rés,true) | pente OLS | R² préd. | R² Ridge eval 23–28 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `HLC` | 42.9827 | 33.1868 | 0.7721 | 0.7753 | -0.6355 | 0.5986 | 0.6007 | 0.0097 |
| `HLC_mit` | 27.2403 | 11.2751 | **0.4139** | 0.4201 | -0.9103 | 0.1739 | 0.1750 | 0.0343 |
| `HLC_ext` | 33.2457 | 30.7490 | 0.9249 | 0.9300 | -0.3804 | 0.8601 | 0.8648 | 0.0041 |
| `tau_b` | 35.5379 | 26.4582 | 0.7445 | 0.7639 | -0.6680 | 0.5687 | 0.5828 | 0.0666 |
| `tau_n` | 9.5042 | 6.8485 | 0.7206 | 0.7378 | -0.6936 | 0.5316 | 0.5437 | 0.0386 |
| `tau_inf` | 32.8093 | 24.3344 | 0.7417 | 0.7614 | -0.6711 | 0.5647 | 0.5790 | 0.0723 |

- Sous-dispersion marquée pour `HLC_mit` (`σ_pred/σ_true=0.414`, pente OLS `0.174`). La prédictibilité linéaire Ridge des caractéristiques vers les cibles en évaluation 23–28 est faible (`R² 0.004–0.072`).
- Colinéarité des 18 caractéristiques : rang `14/18`, conditionnement `7.8757e15`, `2` paires avec `|r| ≥ 0.999999` : `U_max` = `max_power_wat` (exactement identiques) et `prbs_min_duration_hours` ↔ `prbs_max_duration_hours` (quasi exactes). Limite l'attribution individualisée des variables, sans démontrer une non-identifiabilité physique intrinsèque.
- Fichiers : `analysis_I_identifiability.csv` et métadonnées dans `mission2_complete_metrics.json` / rapport complet.

### Analyse J — synthèse, hypothèses non testées et recommandations

- **5 constats soutenus (descriptifs)** : S1 `HLC_mit` faiblement reconstruit ; S2 décomposition de variance HLC ; S3 gradient de quintiles `T_int_mean` sur HLC ; S4 faible variabilité inter-batches ; S5 colinéarité des entrées.
- **4 hypothèses non démontrées** : H1 sous-entraînement/architecture ; H2 régimes de sollicitation causaux ; H3 non-identifiabilité intrinsèque ; H4 généralisation externe (bloquée).
- **4 recommandations** : R1 documenter `HLC_mit` comme contributeur principal ; R2 traiter la colinéarité `U_max`/`max_power_wat` et durées PRBS ; R3 pré-enregistrer toute robustesse/compromis futur ; R4 maintenir le verrou 29–40/test final fermé.
- Fichiers : `analysis_J_recommendations.json` (SHA `50f9a89f…`), `analysis_J_recommendations.md` (SHA `1949df0f…`).

## 5. Sorties, figures et manifeste SHA-256

- Dossier : `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/`.
- **31 fichiers** : `30` fichiers déclarés au manifeste + le manifeste lui-même. Manifeste `mission2_complete_manifest.json` : SHA-256 `fdfc4c3a0e0c53a1356316f7ba2dec27a180ab75c1acff17c000bdd8810afc7e` ; `30` fichiers vérifiés en taille et SHA-256.
- Fichiers clés : `mission2_complete_metrics.json` (SHA `1b5c7313…`), `mission2_complete_report.md` (SHA `a7a7d885…`), `mission2_provenance_audit.json` (SHA `4ba2d2b7…`), `mission2_provenance_audit.md` (SHA `36d4cd6f…`).
- 6 figures PNG : `fig_01_correlations_abs_error_spearman.png`, `fig_02_error_matrices_6x6.png`, `fig_03_quintiles_T_int_mean.png`, `fig_04_batch_relative_mae.png`, `fig_05_pareto_batches.png`, `fig_06_identifiability_summary.png`.
- Reproductibilité : `.venv/bin/python scripts/run_mission2_complete.py` (dry-run par défaut, aucune écriture) ; `--execute` pour exécuter ; `--overwrite` refusé par défaut. Tests ciblés : `tests/test_mission2_complete.py` (6 tests passés). Le lint Ruff est passé sur le module, le script et les tests.

## 6. Limites explicites

- Toutes les analyses portent sur la **validation interne 1–28** ; elles ne constituent pas un test final et ne permettent aucune conclusion de généralisation externe.
- Associations descriptives uniquement ; `causal_claim=false`. Les p-values/IC supposent l'indépendance des observations, non vérifiable sans métadonnées de familles.
- L'identité `HLC = HLC_mit + HLC_ext` conditionne la décomposition de variance et l'annulation arithmétique.
- Colinéarité exacte/quasi exacte de caractéristiques : ne pas interpréter séparément les attributions des variables concernées.
- Les batches 29–34 restent des références descriptives historiques séparées, jamais utilisées pour la sélection ; les batches 35–40 et le test final restent **BLOCKED** derrière le verrou humain P13/P14.
