# Méthodologie scientifique — CoEnergy

Ce document décrit la démarche scientifique **réellement appliquée** dans le dépôt, ses contrats, ses règles de décision et ses limites. Il complète `docs/protocols/coenergy_final_protocol.md` et `docs/reports/release/pre_release_audit.md`.

## 1. Problème et variables

- **Entrées** : deux séries temporelles de longueur `T = 240` pas de `dt = 120 s` (fenêtre de 8 h) : `T_int` (°C, température intérieure) et `U` (W, puissance de chauffage).
- **Cibles** : six indicateurs thermiques positifs :
  - `HLC` (W/K), coefficient global de déperdition, reconstruit structurellement par `HLC = HLC_mit + HLC_ext` ;
  - `HLC_mit` et `HLC_ext` (W/K), composantes interne et externe (tête `Hb`) ;
  - `tau_b`, `tau_n`, `tau_inf` (h), constantes de temps (tête `CDT`).
- **Contrat de sortie modèle** : `{"HLC": (N,1), "Hb": (N,2), "CDT": (N,3)}` en unités physiques. La positivité est imposée par `softplus` pour M1–M5 ; M0 (`MeanBaseline`) utilise des buffers de moyennes positives sans Softplus. `HLC` est reconstruit comme somme des deux composantes `Hb`.
- **Ordre canonique des cibles** : `HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf` (contrat figé et testé).

## 2. Données et séparation train / validation / test

- 40 batchs de 50 000 simulations chacun. **Aucun accès n'est autorisé aux batches 35–40** sans autorisation officielle valide et mécanisme de déverrouillage dédié.
- **Split interne de travail** : `configs/splits/internal_v001.json` — tirage `row_random` 90/10 par ligne `(batch_id, row)`, seed 42, **strictement dans les batches 1–28** : 1 260 000 lignes train, 140 000 lignes validation interne (5 000 par batch), hash manifeste `c3f6d56e…`, hash fichier `f25df013…`.
- **Batches 29–34** : utilisés uniquement comme référence historique descriptive, jamais pour la sélection.
- **Batches 35–40** : test indépendant verrouillé ; non listés, non lus, non hachés dans le cadre de la finalisation.
- **Normalisation** : standard train-only ajustée sur les 1 260 000 lignes du train interne (`normalization_hash=db16ab5c…`), sans aucune donnée 29–40.
- **Limite d'indépendance** : la clé `(batch_id, row)` est une clé opérationnelle de traçabilité, pas un identifiant scientifique de bâtiment/scénario/famille. Un split aléatoire par ligne ne garantit pas l'indépendance entre simulations ou familles de scénarios. Cette limite est documentée dans le manifeste de split et les audits.

## 3. Deux familles de modèles

| Famille | Modèles | Entrée | Remarque |
|---|---|---|---|
| Features tabulaires `features_30_v002` | M0 (moyenne), M1 (MLP) | 30 features standardisées | 16 statistiques, 8 temporelles, 4 chauffage, 2 physiques |
| Séries brutes | M2 (CNN1D), M3 (GRU), M4 (CNN1D-GRU), M5 (LSTM) | `(N, 2, 240)` ou `(N, 240, 2)` selon layout | Normalisation série train-only |

- **M0** : prédit les moyennes train par cible via des buffers positifs (sans Softplus), avec reconstruction `HLC`.
- **M1** : MLP `30 → 64 → 32 →` têtes `Hb(2)` / `CDT(3)`.
- **M2** : CNN1D trois blocs convolutifs, pooling adaptatif.
- **M3** : GRU 1 couche, `hidden_size=64`, layout `NTC`.
- **M4** : Conv1d(2→32, k=5) + BatchNorm + ReLU, puis GRU(32→64), têtes linéaires + softplus, 19 557 paramètres, layout `NCT`.
- **M5** : LSTM 1 couche, `hidden_size=64`, layout `NTC`.
- **Fonction de perte** : `SmoothL1` (β = 1) multi-sorties avec pondérations `HLC: 1.0`, `Hb: 1.0`, `CDT: 2.0`.
- **Optimisation** : AdamW (`lr=1e-3`, `weight_decay=1e-4`), gradient clipping 1.0, `ReduceLROnPlateau`, early stopping (patience 12 sur les runs internes M0–M5), seeds 42, déterminisme demandé quand applicable.

> **Réconciliation G05 (`PASS_WITH_WARNINGS`)** : le protocole historique décrit un candidat `features_30_v002` (dimension 30) avec un ordre `HLC/Hb_ext/Hb_mit/...`, alors que l'artefact M4 gelé réel est un modèle de séries brutes `(2, 240)` avec sorties canoniques `HLC/HLC_mit/HLC_ext/...`. L'identité historique est confirmée avec avertissements (provenance Git limitée) dans `docs/reports/finalization/m4_identity_reconciliation.md/.json` ; l'écart est tracé et corrigé uniquement dans la proposition `configs/releases/coenergy_m4_release_v002_proposed.json` (NON ACTIVÉE). G05 n'est pas `PASS` strict, reste bloquant, et n'est jamais contourné par substitution silencieuse.

## 4. Metrics et contrôles physiques

- Implémentation unique : `src/coenergy/evaluation/metrics.py` — 11 métriques × 6 cibles = 66 valeurs par évaluation : MAE, RMSE, R², biais, NMBE, écart-type résiduel, quantiles d'erreur absolue (p90/p95/p99), etc. Les analyses finales ajoutent médiane des erreurs absolues, erreur absolue maximale, corrélation vérité/prédiction et ratio `σ_pred/σ_true`.
- **Contrôles physiques** : positivité de toutes les cibles prédites, identité `HLC = HLC_mit + HLC_ext` (tolérance `1e-3`), valeurs finies, absence de doublons de clés `(batch_id, row)`, couverture complète des batchs attendus, dimensions et clés conformes.
- Validation indépendante interne M0–M5 : `6/6 VERIFIED` (recalcul des métriques, cohérence HLC, positivité, provenance). Résultats descriptifs internes uniquement.

## 5. Règles de comparaison et de sélection

- **Pas de score global unique** : comparaison **par cible**, métrique primaire MAE, départages RMSE puis `|NMBE|` puis R².
- La comparaison M0–M5 sur validation interne est **strictement descriptive** (`descriptive_only=true`, `test_used=false`, `eligible_for_selection=false` pour tous). Aucune sélection officielle n'est prononcée : le verrou conserve `selected_candidate=null`.
- Toute sélection ou promotion exige une décision humaine documentée et un protocole pré-enregistré ; le verrou `configs/final_protocol.lock.json` reste fermé (`test_access_authorized=false`).

## 6. Mission 2 — analyse des erreurs et de la provenance

- **Analyses A–J préspécifiées** sur la validation interne M4 (`140 000` lignes, batches 1–28) : A corrélations erreur absolue, B tests non linéaires, C matrices de corrélation et décomposition algébrique de HLC, D compromis inter-cibles, E quintiles de `T_int_mean`, F familles de cibles et physicalité, G fronts de Pareto descriptifs, H robustesse inter-batch, I identifiabilité/colinéarité, J constats/hypothèses/recommandations.
- **Inférence statistique** : intervalles de confiance, correction de tests multiples de Benjamini–Hochberg (BH) ; les comptes sont rapportés sans tri sélectif et les résultats défavorables/non significatifs sont conservés.
- **Descriptif uniquement** : `causal_claim=false`. Corrélations et attributions ne sont pas des relations causales. La décomposition de la variance résiduelle de `HLC` est conditionnée par l'identité algébrique `HLC = HLC_mit + HLC_ext` et ne constitue pas un budget causal.
- **Comparaison M3/M4** : descriptive sur le split interne uniquement, sans utilisation des batches 29–34 pour la sélection.
- **Mission 2 finale** : non exécutée ; elle devra utiliser les mêmes définitions A–J, sur les batches 35–40 uniquement après autorisation, sans mélanger les populations interne et finale.

## 7. Explicabilité

- Campagne interne p29 v2 : `27` tentatives, `24` succès, `3` échecs `shap_deep` documentés (background requis pour M3/M4/M5, non contournés). Stabilité IG exacte vérifiée (`max_abs_diff=0.0`), `device=cpu`, `sample_size=8`, `seed=42`, `window_size=10`.
- Les attributions sont descriptives (`causal_claim=false`) ; l'attribution de `HLC` est dérivée des composantes et n'est pas une explication indépendante.

## 8. Limites et critères de validation finale

1. Split `row_random` sans identifiant scientifique d'indépendance.
2. Colinéarité des features (`18` caractéristiques de sollicitation, rang `14`, condition number `7.88e15`, doublons exacts `U_max`/`max_power_wat`) limitant l'attribution individualisée.
3. Absence de test indépendant exécuté : aucune métrique de généralisation externe n'est disponible.
4. G05 `PASS_WITH_WARNINGS` (identité historique M4 confirmée avec avertissements ; correction du manifeste proposée mais non activée ; non `PASS` strict) et absence de mécanisme officiel de déverrouillage (G07 `FAIL`) : statut release **`BLOCKED`**.
5. L'autorisation conditionnelle `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` n'est déclenchée que si toutes les conditions G01–G15 sont satisfaites (G01 `PASS`/`PASS_WITH_WARNINGS` sans risque bloquant ; G02–G15 `PASS`) ; aucun `PASS_WITH_WARNINGS` sur G02–G15, `FAIL`, `BLOCKED` ou `NOT_EXECUTED` n'est converti en `PASS`.

## 9. Reproductibilité

- Environnement `.venv` Python 3.12, dépendances verrouillées (`uv.lock`), sans installation nouvelle.
- Graines seed 42, déterminisme demandé ; limites GPU documentées dans `docs/reproducibility.md`.
- Artefacts, hashes, journaux et notebooks d'analyse conservés dans `reports/`, `docs/reports/` et `notebooks/`. Voir `docs/reports/finalization/` et `docs/reports/release/`.
