# Vérification scientifique de M4 CNN1D–GRU — architecture, contrat et décision G05

- **Date** : 2026-12-20 (addendum scientifique)
- **Portée** : vérification en lecture seule des artefacts historiques M4 ; **aucun `Batchs/` ni batch 35–40 consulté, listé, lu ou haché** ; aucun entraînement, recalibrage, remplacement de checkpoint ou sélection de seuil.
- **Run audité** : `381c3194a2ab4888a0fabe1de1938e45` (`M4_CNNGru`, seed 42, epoch 95).
- **Checkpoint** : `best_model.pt`, SHA-256 `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` (inchangé avant/après chargement).
- **Preuve machine** : `docs/reports/finalization/m4_architecture_verification.json` (32/32 contrôles `PASS`, SHA-256 `147fe6d9a5c1ef816c55f3e78983ac0d55142a750d5ffbfcf646c9702a3224d0`), générée par `scripts/verify_m4_architecture.py`.
- **Réconciliation complémentaire** : `docs/reports/finalization/m4_identity_reconciliation.md/.json` (conclusion `M4_IDENTITY_CONFIRMED_WITH_WARNINGS`, proposition de manifeste corrigé `configs/releases/coenergy_m4_release_v002_proposed.json` **NON ACTIVÉE**).
- **Décision G05** : **`PASS_WITH_WARNINGS`** (non `PASS` strict, bloquant) — toutes les caractéristiques du modèle historique sont démontrées par le code, les configurations, les artefacts et les tests ; l'ordre des sorties est établi. Deux avertissements subsistent : provenance Git limitée et écart de libellé du protocole historique (`features_30_v002`, ordre `Hb_ext/Hb_mit`) documenté et corrigé uniquement dans une proposition de manifeste non activée, sans substitution silencieuse.

## 1. Mission 1 — Architecture réelle de M4 historique

| Question | Réponse vérifiée | Preuve |
|---|---|---|
| Deux branches parallèles ? | **Non** — un seul flux séquentiel | `src/coenergy/models/cnn_gru.py` : `encoder`, `gru`, `hb_head`, `cdt_head` ; préfixes du `state_dict` = `encoder`, `gru`, `hb_head`, `cdt_head` |
| CNN1D consomme `features_30_v002` ? | **Non** — séries brutes `T_int/U` de forme `(B, 2, 240)` | `forward(series)` exige `(B, 2, 240)` ; un vecteur `(N, 30)` est rejeté (`ValueError`) ; aucune occurrence `features_30` dans `config.yaml` ni dans le checkpoint |
| GRU consomme les séries brutes `indoor_temperature`/`indoor_U` ? | **Non directement** — le GRU consomme la sortie du CNN transposée `(B, 240, 32)` | `cnn_features = encoder(series)` → `(4, 32, 240)` ; `features.transpose(1, 2)` → `(4, 240, 32)` → `gru` → `(4, 240, 64)` → dernier état caché `(4, 64)` |
| Fusion de deux branches ? | **Non** — enchaînement séquentiel unique CNN1D → GRU, puis têtes sur le dernier état caché | Code et configuration `temporal_transposition: "(B,F,T)->(B,T,F)"`, `global_pooling_before_gru: false` |
| Checkpoint = architecture exacte ? | **Oui** — compatibilité stricte | `ThermalCNNGru(**requested_kwargs)` ; `model_config` du checkpoint = `architecture_config()` de la classe = `config.yaml` ; `load_state_dict(..., strict=True)` sans clé manquante/inattendue ; 19 557 paramètres ; hash checkpoint inchangé |

Détail de l'architecture confirmée :

```text
Input (B, 2, 240)  [canal 0 = T_int, canal 1 = U]
  -> Conv1d(2, 32, kernel=5, padding=2) + BatchNorm1d(32) + ReLU   (pooling=1, aucun pooling global)
  -> sortie CNN (B, 32, 240)
  -> transposition (B, 32, 240) -> (B, 240, 32)
  -> GRU(input=32, hidden=64, num_layers=1, batch_first=True)
  -> dropout Identity (dropout=0.0)
  -> dernier état caché (B, 64)
  -> hb_head Linear(64 -> 2) + softplus  => Hb  (B, 2)
  -> cdt_head Linear(64 -> 3) + softplus => CDT (B, 3)
  -> HLC = Hb[:, 0] + Hb[:, 1]            (B, 1)
```

Paramètres du `state_dict` : `encoder.blocks.0.0.weight` `(32, 2, 5)`, `encoder.blocks.0.1.*` BatchNorm, `gru.weight_ih_l0` `(192, 32)`, `gru.weight_hh_l0` `(192, 64)`, `hb_head.weight` `(2, 64)`, `cdt_head.weight` `(3, 64)`. Le checkpoint réel est bien chargé et exécuté de façon déterministe (sorties identiques sur deux passages `eval()`), positives et finies.

## 2. Mission 2 — Différences avec Kim et al. (2023)

Référence : Kim et al. (2023), *The Design of the 1D CNN–GRU Network Based on the RCS for Classification of Multiclass Missiles*, Remote Sensing 15(3), 577, DOI `10.3390/rs15030577`.

| Dimension | A. Chaîne de la publication | B. Hypothèse « CNN1D(features) + GRU(time_series) → fusion multimodale » | M4 historique réel |
|---|---|---|---|
| Données | Signaux RCS (séries) de missiles | Hétérogènes : 30 features tabulaires + séries brutes | Séries thermiques homogènes : `T_int` (°C), `U` (W), 240 pas de 120 s |
| Tâche | Classification multi-classes | Régression multimodale hypothétique | Régression multi-cibles de 6 indicateurs thermiques |
| Chaîne | CNN1D → **Global Average Pooling** → GRU → classification | Deux branches parallèles potentielles + fusion | CNN1D **sans pooling global** → transposition → GRU → têtes de régression |
| Rôle du CNN | Extraction locale puis compression temporelle (GAP) | Extraction sur features tabulaires | Extraction locale en conservant l'axe temporel `(B, 32, 240)` |
| Rôle du GRU | Dépendances temporelles sur caractéristiques agrégées | Dépendances temporelles sur séries brutes | Dépendances temporelles sur la séquence CNN `(B, 240, 32)` ; dernier état caché |
| Sortie | Classes/scores de classification | Fusion de représentations | `HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf` en unités physiques positives |

**Conclusion** : la variante B n'existe pas dans M4 historique. M4 n'est pas une reproduction de A : la similarité se limite à l'idée générale d'enchaîner un CNN1D et un GRU. Le pooling global, la tâche de classification, les données RCS et les sorties de classes sont absents. La publication constitue une justification méthodologique générale, pas une preuve d'identité architecturale.

## 3. Mission 3 — Contrat de données et de sorties

### 3.1 Contrat `features_30_v002` (défini mais non utilisé par M4)

Version `features_30_v002`, 30 features ordonnées (`src/coenergy/features/schema.py`, `configs/features.yaml`) :

```text
0  T_int__mean                 15 U__iqr
1  T_int__std                  16 T_int__final
2  T_int__min                  17 T_int__slope_per_hour
3  T_int__max                  18 T_int__diff_std_per_hour
4  T_int__median               19 T_int__peak_position_hour
5  T_int__q25                  20 U__final
6  T_int__q75                  21 U__slope_per_hour
7  T_int__iqr                  22 U__diff_std_per_hour
8  U__mean                     23 U__peak_position_hour
9  U__std                      24 U__activation_rate
10 U__min                      25 U__n_starts
11 U__max                      26 U__mean_on_duration
12 U__median                   27 U__max_off_duration_hour
13 U__q25                      28 phys__corr_TU
14 U__q75                      29 phys__temp_amp_per_kwh
```

Ce contrat appartient aux modèles tabulaires (M1) ; **M4 ne le consomme pas**.

### 3.2 Séries d'entrée, dimensions et normalisation

- **Ordre des canaux** : `INPUT_LABELS = ["T_int", "U"]` ; canal 0 = `indoor_temperature` (`T_int`), canal 1 = `indoor_U` (`U`) ; forme `(B, 2, 240)`, layout `NCT`.
- **Normalisation** : z-score standard par canal, `fit_on="train_only"` sur batches 1–28 (`n_rows_fit = 1 260 000`), hash canonique `db16ab5c…` ; statistiques : `T_int` moyenne `5.761161783294118` / écart-type `1.2773280744987094` ; `U` moyenne `4957.695289721298` / écart-type `2503.9327711164333`. Le normalizer du checkpoint est identique à `normalization.json`.
- **Normalisation des cibles** : ajustée train-only, utilisée uniquement dans la perte `SmoothL1` ; les sorties du modèle restent en unités physiques.
- **Dimensions mesurées par branche** (tenseur synthétique déterministe `(4, 2, 240)`) :
  - CNN : entrée `(4, 2, 240)` → sortie `(4, 32, 240)` ;
  - après transposition : `(4, 240, 32)` ;
  - GRU : sortie séquentielle `(4, 240, 64)` → dernier état caché `(4, 64)` ;
  - têtes : `Hb (4, 2)`, `CDT (4, 3)`, `HLC (4, 1)`.
- **Fusion** : aucune fusion de branches ; un seul flux séquentiel CNN1D → GRU, puis têtes `Hb`/`CDT` sur le dernier état caché.

### 3.3 Cibles, ordre exact et transformations

- **Ordre canonique** : `["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"]` (`TARGET_LABELS`, `OUTPUT_SLICES`).
- **Tête `Hb`** : `HB_LABELS = ["HLC_mit", "HLC_ext"]`, `IDX_HLC_MIT = 0`, `IDX_HLC_EXT = 1`, donc `HLC_mit = Hb[:, 0]`, `HLC_ext = Hb[:, 1]`.
- **Tête `CDT`** : `tau_b = CDT[:, 0]`, `tau_n = CDT[:, 1]`, `tau_inf = CDT[:, 2]`.
- **Transformations** : `softplus` + `clamp_min(SOFTPLUS_FLOOR)` sur `Hb` et `CDT` ; aucune transformation inverse n'est nécessaire car les sorties sont déjà en unités physiques.
- **Contrainte physique** : `HLC = HLC_mit + HLC_ext` réalisée structurellement par `hb.sum(dim=1, keepdim=True)` ; écart max synthétique `0.0` ; écart max archivé validation interne `1.526e-05 W/K` (tolérance `1e-3`).

### 3.4 Preuve convergente de l'ordre des sorties

- **Code** : `schema.py` (`HB_LABELS`, indices 0/1, `OUTPUT_SLICES`) ; `series_dataset.py` (`Hb[:,0]` → `HLC_mit`, `Hb[:,1]` → `HLC_ext`, `CDT[:,0..2]` → `tau_b/tau_n/tau_inf`) ; `loop.py` (empilement `[HLC_mit, HLC_ext]` et `_target_output`) ; `cnn_gru.py` (`HLC = hb.sum`).
- **Configurations** : `config.yaml`/checkpoint (`hb_dim=2`, `cdt_dim=3`, softplus, `hlc_reconstruction`) ; `normalization.json` (ordre des entrées et des cibles).
- **Artefacts** : `validation_predictions.csv` (colonnes `true/pred_HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`) ; `evaluation_summary.json` (`per_target` dans l'ordre canonique ; MAE recalculées identiques) ; hash checkpoint/prédictions inchangés.
- **Tests** : `tests/test_schema.py` (ordre `HB_LABELS` et indices), `tests/test_series_dataset.py` (mapping `Hb[:,0]/Hb[:,1]`, somme HLC), `tests/test_training_loop.py` (ordre Hb, identité HLC), `tests/test_cnn_gru_model.py` (architecture, absence de pooling global, contrat de sortie, 19 557 paramètres, roundtrip checkpoint). Exécution ciblée du 2026-12-20 : **43 passed**.

### 3.5 Test de compatibilité du checkpoint (sans modification)

- `ThermalCNNGru` reconstruit depuis `requested_kwargs` du `config.yaml` archivé ; `architecture_config()` == `model_config` du checkpoint == architecture de `config.yaml`.
- `load_state_dict(payload["model_state_dict"], strict=True)` : **toutes les clés correspondent**, aucune clé manquante ou inattendue.
- Forward synthétique déterministe : sorties `HLC (4,1)`, `Hb (4,2)`, `CDT (4,3)`, positives, finies, identité HLC exacte ; sorties identiques à deux passages en mode `eval()`.
- SHA-256 du checkpoint avant/après : `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` (inchangé).

## 4. Mission 4 — Décision G05

**Décision : `PASS_WITH_WARNINGS`** : toutes les caractéristiques du modèle historique M4 sont démontrées par le code, les configurations, les artefacts, MLflow et les tests, et l'ordre des sorties est établi sans incertitude exécutable. La décision n'est pas `PASS` strict en raison de deux avertissements : provenance Git limitée (`git_available=false`, `source_tree_clean=false`, `git_dirty=unknown`) et divergence de libellé du protocole historique (`features_30_v002` dimension 30 et `HLC/Hb_ext/Hb_mit/...` vs séries brutes `(2, 240)` et `HLC/HLC_mit/HLC_ext/...`), divergence de nommage **et** d'ordre, corrigée uniquement dans la proposition non activée `configs/releases/coenergy_m4_release_v002_proposed.json`.

### Faits vérifiés

1. Architecture mono-flux séquentielle CNN1D → GRU sur séries brutes `(2, 240)`, sans branches parallèles ni fusion multimodale.
2. Absence totale de `features_30_v002` dans le modèle, la configuration et le checkpoint M4.
3. Checkpoint strictement compatible avec `ThermalCNNGru` (19 557 paramètres, hash inchangé).
4. Contrat d'entrée `[T_int, U]` et contrat de sortie `[HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf]`, avec `Hb[:,0] = HLC_mit`, `Hb[:,1] = HLC_ext`, `CDT[:,0..2] = tau_b/tau_n/tau_inf`.
5. Sorties positives `softplus` et identité `HLC = HLC_mit + HLC_ext`.

### Hypothèses

- La publication Kim et al. (2023) est une justification méthodologique générale, pas une preuve de reproduction exacte.
- La description initiale du prompt de release (`features_30_v002` dimension 30, sorties `Hb_ext` avant `Hb_mit`) est une hypothèse de départ réfutée par les artefacts historiques ; elle est corrigée ici explicitement, sans modifier le verrou ni les artefacts.

### Éléments non vérifiables à partir des artefacts disponibles

- L'état exact du code source au moment de l'entraînement n'est pas archivé cryptographiquement : `git_available=false`, `source_tree_clean=false`, `git_dirty=unknown`, `provenance_source=snapshot_manifest`.
- Le checkpoint seul ne stocke pas de noms textuels de colonnes pour les têtes ; l'ordre est fixé par le contrat exécutable, les tests et les artefacts de prédiction cohérents.
- Aucune reproduction d'entraînement ni évaluation sur les batches 35–40 n'est possible ou autorisée dans cette mission ; le test indépendant reste `NOT_EXECUTED_BLOCKED`.

### Conséquence sur la release

G05 est réévalué de `FAIL` à **`PASS_WITH_WARNINGS`** (non `PASS` strict). La release demeure **`BLOCKED`** et l'autorisation conditionnelle reste **`NOT_GRANTED`** : G05 `PASS_WITH_WARNINGS` n'est pas accepté par la règle stricte G02–G15 `PASS`, la proposition de manifeste corrigé n'est pas activée, et G07 (`FAIL`, mécanisme officiel de déverrouillage absent), G10 (`BLOCKED`) et G15 (`NOT_EXECUTED`) ne sont pas satisfaites. Le manifeste historique `configs/releases/coenergy_m4_release_v001.json` reste intact. Aucun batch 35–40 n'a été consulté ; aucune métrique finale n'est produite ou simulée.
