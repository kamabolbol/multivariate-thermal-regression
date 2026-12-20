# Model card — CoEnergy (M0–M5 et candidat M4)

## 1. Vue d'ensemble

CoEnergy prédit six indicateurs thermiques (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`) à partir de séries temporelles `T_int` (°C) et `U` (W) de 240 pas de 120 s (8 h). Les modèles M1–M5 produisent des sorties positives via `softplus` ; M0 (`MeanBaseline`) retourne directement des buffers de moyennes train positives, **sans Softplus**. Tous reconstruisent `HLC = HLC_mit + HLC_ext`.

- **Usage prévu** : recherche, comparaison méthodologique et estimation d'indicateurs thermiques sur des simulations de bâtiments.
- **Usage non prévu** : décision opérationnelle ou réglementaire sans validation externe ; toute conclusion causale ; extrapolation hors distribution sans contrôle ; utilisation des résultats internes comme preuve de généralisation finale.
- **État de release** : les résultats disponibles sont **internes uniquement** (validation 1–28). Le test indépendant 35–40 est **`NOT_EXECUTED_BLOCKED`** ; statut release **`BLOCKED`**.

## 2. Données d'entraînement et d'évaluation

- **Entraînement / validation interne** : split `internal_v001`, `row_random` 90/10 seed 42, batches 1–28 ; 1 260 000 lignes train, 140 000 lignes validation interne (5 000 par batch).
- **Normalisation** : train-only (`db16ab5c…`), aucune donnée 29–40.
- **Batches 29–34** : référence historique descriptive uniquement, jamais utilisés pour la sélection.
- **Batches 35–40** : verrouillés, non accédés.
- **Limite d'indépendance** : clé `(batch_id, row)` opérationnelle, sans identifiant scientifique bâtiment/scénario/famille ; split aléatoire par ligne.

## 3. Modèles

| ID | Nom | Famille | Entrée | Architecture | Paramètres / remarques |
|---|---|---|---|---|---|
| M0 | `M0_MeanBaseline` | baseline | constantes / moyennes train | moyenne par cible | référence naïve, cohérence HLC exacte |
| M1 | `M1_MLP` | réseau de neurones | 30 features `features_30_v002` | MLP 30→64→32, têtes `Hb(2)`/`CDT(3)` | comparaison tabulaire |
| M2 | `M2_CNN1D` | convolutif | séries brutes `NCT (2,240)` | CNN1D blocs 32/64/128, kernels 7/5/3, pooling adaptatif | — |
| M3 | `M3_GRU` | récurrent | séries brutes `NTC (240,2)` | GRU hidden 64, 1 couche | utilisé pour la Mission 2 historique |
| M4 | `M4_CNNGru` | hybride | séries brutes `NCT (2,240)` | Conv1d(2→32,k=5)+BN+ReLU, GRU(32→64), têtes linéaires+softplus | 19 557 paramètres, layout `NCT` sans pooling global avant GRU |
| M5 | `M5_LSTM` | récurrent | séries brutes `NTC (240,2)` | LSTM hidden 64, 1 couche, non bidirectionnel | registre extension, fichier verrouillé inchangé |

- **Note d’implémentation M0** : `MeanBaseline.forward()` ne contient pas d’activation Softplus ; il expose des buffers de moyennes positives validés à l’initialisation et vérifiés par les contrôles de positivité. Le champ `output_activation: softplus` de `configs/models/m0_mean_baseline_internal_v001.yaml` est déclaratif et non appliqué par le code ; cette configuration historique est conservée telle quelle pour préserver les preuves du run vérifié.
- **Perte** : SmoothL1 (β=1), pondérations `HLC:1.0`, `Hb:1.0`, `CDT:2.0`.
- **Optimisation** : AdamW (lr 1e-3, weight decay 1e-4), gradient clipping 1.0, `ReduceLROnPlateau`, early stopping ; seed 42.
- **Registre** : `configs/model_registry.toml` (M0–M4) et `configs/model_registry_extensions/m5_lstm.toml` (M5). Toute déclaration sans `module`/`class` lève `ModelNotImplementedError`.

## 4. Performances internes (validation 1–28, n = 140 000)

Résultats **descriptifs internes** produits par les runs vérifiés M0–M5 (`reports/final/final_validation_report.json`, `6/6 VERIFIED`). Aucune sélection officielle n'est prononcée (`selected_candidate=null`).

### MAE internes

| Cible | M0 | M1 | M2 | M3 | M4 | M5 |
|---|---:|---:|---:|---:|---:|---:|
| `HLC` (W/K) | 35.1984 | 29.8179 | 25.8389 | 21.6705 | **20.8689** | 21.2937 |
| `HLC_mit` (W/K) | 22.3655 | 21.4361 | 21.2509 | 19.9969 | **19.5296** | 19.9457 |
| `HLC_ext` (W/K) | 28.6299 | 19.0545 | 12.7945 | 8.8760 | **7.0629** | 8.0480 |
| `tau_b` (h) | 27.9200 | 21.8959 | 19.9673 | 17.4798 | **17.0009** | 17.4135 |
| `tau_n` (h) | 7.5048 | 5.9387 | 5.4375 | 4.9429 | **4.7690** | 4.8714 |
| `tau_inf` (h) | 25.7581 | 20.1386 | 18.4430 | 16.2203 | **15.7840** | 16.1699 |

### M4 en détail (validation 1–28, n = 140 000)

| Cible | MAE | RMSE | R² | NMBE | Biais |
|---|---:|---:|---:|---:|---:|
| `HLC` | 20.8689 | 26.0785 | 0.6319 | 0.2292 | -0.5012 |
| `HLC_mit` | 19.5296 | 24.2393 | 0.2082 | 0.7664 | -0.8128 |
| `HLC_ext` | 7.0629 | 9.8036 | 0.9130 | -0.2769 | +0.3117 |
| `tau_b` | 17.0009 | 22.3320 | 0.6051 | 0.6373 | -0.9154 |
| `tau_n` | 4.7690 | 6.1954 | 0.5751 | 0.4368 | -0.1851 |
| `tau_inf` | 15.7840 | 20.7184 | 0.6012 | 0.6476 | -0.8427 |

Contrôles physiques M4 : 100 % de prédictions positives ; identité `HLC` max `1.526e-05 W/K` (seuil `1e-3`) ; 0 doublon ; 0 valeur non finie ; 28 batches couverts ; recalcul des métriques écart max `1.51e-12`.

### Robustesse inter-batch interne M4

CV inter-batch des MAE `0.0086`–`0.0144`, ratio max/min `1.0400`–`1.0627`, aucune tendance monotone batch/MAE significative après BH (`p_BH ≥ 0.9978`). Faible variabilité interne, **ne remplace pas une validation indépendante**.

## 5. Interprétation et explicabilité

- Analyses Mission 2 internes M4 (A–J) : descriptives, `causal_claim=false`, correction BH ; 648 tests de corrélation, 106 significatifs (A). Colinéarité des features de sollicitation : 18 features, rang 14, condition number `7.88e15`, doublons exacts `U_max`/`max_power_wat`.
- Explicabilité p29 v2 : 27 tentatives, 24 succès, 3 échecs `shap_deep` documentés (background requis). Attribution `HLC` dérivée, non indépendante ; `causal_claim=false`.
- **Aucune interprétation causale** ne doit être tirée des corrélations, résidus ou attributions.

## 6. Limites, biais et risques

1. Validation interne uniquement ; test indépendant 35–40 non exécuté (`BLOCKED`).
2. Split `row_random` sans garantie d'indépendance entre simulations/familles.
3. Sous-dispersion et faible prédictibilité linéaire (`HLC_mit` R² faible `0.208`, ratio `σ_pred/σ_true` à examiner) ; biais négatifs sur HLC et constantes de temps.
4. Colinéarité forte des caractéristiques de sollicitation, limitant les attributions individualisées.
5. **Réconciliation du candidat M4 (G05 `PASS_WITH_WARNINGS`)** : le protocole historique demande `features_30_v002` (dimension 30) et un ordre `HLC/Hb_ext/Hb_mit/...` ; l'artefact réel est un modèle de séries brutes `(2, 240)` avec sorties `HLC/HLC_mit/HLC_ext/...`. L'identité historique est confirmée avec avertissements (provenance Git limitée) ; l'écart est tracé et corrigé uniquement dans `configs/releases/coenergy_m4_release_v002_proposed.json` (NON ACTIVÉ). G05 n'est pas `PASS` strict et reste **bloquant**.
6. **Mécanisme officiel de déverrouillage absent** (`P14_ACCESS_IMPLEMENTED=false`, refus systématique) : G07 `FAIL`.
7. Échecs `shap_deep` non masqués ; pas d'EDA complet par famille/scénario.

## 7. Évaluation finale et gouvernance

- Le candidat M4 est gelé (`CANDIDATE_FROZEN`) via `configs/releases/coenergy_m4_release_v001.json` (SHA `337d2762…`), mais la release est **`BLOCKED`**.
- Conditions G01–G15 : 11 `PASS`, 1 `PASS_WITH_WARNINGS` (G05), 1 `FAIL` (G07), 1 `BLOCKED` (G10), 1 `NOT_EXECUTED` (G15). L'autorisation conditionnelle `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` n'est **pas déclenchée** (`NOT_GRANTED`).
- Aucun réentraînement, recalibrage, réglage de seuil post-hoc, nouveau seed, GPU, Optuna ou `pip install` n'a été effectué. Seule mise à jour d'environnement : stack Jupyter du groupe `notebook` ajoutée par `uv lock`/`uv sync` sans toucher au verrou de protocole, au split ni aux historiques.
- Toute ouverture future des batches 35–40 exige (1) finalisation humaine documentée de G05 (approbation/activation de la correction du manifeste ou autre candidat conforme, sans conversion silencieuse de `PASS_WITH_WARNINGS` en `PASS`), (2) mécanisme de déverrouillage officiel sûr et testé (G07), (3) réévaluation complète G01–G15 et déclenchement de l'autorisation, (4) exécution unique sans réglage post-hoc avec sorties séparées et manifeste.
