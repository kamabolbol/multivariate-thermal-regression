# Sprint 2 — Feature Engineering et dataset Parquet

**Date** : 2026-12-10
**Périmètre** : extraction de 30 features, stockage Parquet partitionné, split,
normalisation train-only, analyse qualité, tracking MLflow.
**Hors périmètre** : entraînement M0/M1, batches 35–40 (verrouillés), modification
des `.pt`.

---

## 1. Audit et décisions de conception

### 1.1 Constats mesurés avant implémentation

| # | Constat | Preuve |
|---|---|---|
| F1 | Les « 30 features » n'existaient que sous forme de listes YAML | `grep` dans `src/` : 0 implémentation |
| F2 | Le contrat v001 ne couvrait ni chauffage (C) ni physique (D) | `features.yaml` : 10×2 + 5×2 |
| F3 | 44,1 % des séries `U` sont constantes | 22 059 / 50 000 sur le batch 1 |
| F4 | Skewness/kurtosis explosent sur série constante | calcul naïf : ±1,16 × 10²⁶ |
| F5 | Corrélation `T↔U` indéfinie quand `U` constant | 8 337 séries à dénominateur ≈ 0 |
| F6 | `variance = std²`, `amplitude = max − min` | identités exactes |
| F7 | `diff_mean = (final − initial)/(T−1)` | identité exacte |
| F8 | Les 4 paramètres de `solicitation` ne sont pas des entrées | 4/12 champs varient, config de simulation |
| F9 | Prototype vectorisé : 0,48 s / batch, RSS ≈ 640 Mo | mesure torch |
| F10 | `pyarrow 26.0.1` disponible | import OK |

### 1.2 Migration de contrat `features_30_v001 → features_30_v002`

Le nombre **30** est conservé ; la composition est corrigée. Chaque retrait est
justifié par une mesure, pas par un choix arbitraire.

| Feature retirée | Justification mesurée |
|---|---|
| `variance` | `= std²` (redondance exacte) |
| `amplitude` | `= max − min` (redondance exacte) |
| `skewness` | non définie sur 44,1 % des séries `U` ; explosion numérique démontrée |
| `kurtosis` | idem |
| `diff_mean` | `= (final − initial)/(T−1)` (colinéaire) |
| `autocorr_lag1`, `autocorr_lag10` | indéfinies sur série constante, redondantes |
| `T_int__initial` | **constante sur 1,7 M de simulations** (condition initiale unique 4,3 °C) |
| `energy_kwh` | `= U__mean × T × dt` → r = **1,0000** avec `U__mean` |

Deux features C ont également été écartées après mesure sur données réelles :

| Candidat | Mesure | Décision |
|---|---|---|
| `mean_on_power` | r = 1,0000 avec `U__max` et `U__q75` (puissance constante par simulation) | écartée |
| `time_to_first_on_hour` | r = 1,0000 avec `U__peak_position_hour` | écartée |

Composition finale : **A = 16, B = 8, C = 4, D = 2 = 30**.

---

## 2. Contrat des 30 features

Conventions : `x_t`, `t = 0…239` ; `Δt = 120 s` ; `ε = 1e-8` ; `std` avec
`ddof = 0` ; quantiles par interpolation linéaire.

### A — Statistiques (16 = 8 × 2 canaux `T_int`, `U`)

| Feature | Formule | Unité | Cas limite |
|---|---|---|---|
| `mean` | `(1/T) Σ x_t` | °C / W | — |
| `std` | `√((1/T) Σ (x_t − μ)²)` | °C / W | série constante → 0 |
| `min` | `min_t x_t` | °C / W | — |
| `max` | `max_t x_t` | °C / W | — |
| `median` | `quantile(x, 0.5)` | °C / W | — |
| `q25` | `quantile(x, 0.25)` | °C / W | — |
| `q75` | `quantile(x, 0.75)` | °C / W | — |
| `iqr` | `q75 − q25` | °C / W | série constante → 0 |

### B — Temporelles (8 = 4 × 2 canaux)

| Feature | Formule | Unité | Cas limite |
|---|---|---|---|
| `final` | `x_239` | °C / W | — |
| `slope_per_hour` | pente OLS de `x_t` vs `t`, × 30 | °C/h / W/h | série constante → 0 |
| `diff_std_per_hour` | `std(x_{t+1} − x_t) × 30` | °C/h / W/h | série constante → 0 |
| `peak_position_hour` | `argmax_t(x_t) × 120 / 3600` | h | série constante → 0 |

### C — Chauffage (4, canal `U`)

| Feature | Formule | Unité | Cas limite |
|---|---|---|---|
| `activation_rate` | `(1/T) Σ 1[U_t > 0]` | – ∈ [0,1] | aucune activation → 0 |
| `n_starts` | `#{t : U_t > 0, U_{t−1} ≤ 0}`, `U_{−1}=0` | nombre | 0 |
| `mean_on_duration` | longueur moyenne des séquences ON | pas (× 2 min) | 0 si aucune |
| `max_off_duration_hour` | plus longue séquence `U_t = 0`, × 120/3600 | h | aucune interruption → 0 ; tout éteint → 8 h |

### D — Physiques (2)

| Feature | Formule | Unité | Cas limite | Interprétation |
|---|---|---|---|---|
| `corr_TU` | Pearson(`T_int`, `U`) | – | `std(T)=0` ou `std(U)=0` → 0,0 | couplage linéaire (corrélation ≠ causalité) |
| `temp_amp_per_kwh` | `(max T − min T) / max(energy_kwh, ε)` | °C/kWh | énergie < ε → 0,0 | proxy d'inertie/efficacité, confondu avec les pertes |

Contrat exécutable : `src/coenergy/features/schema.py` (nom, famille, canal,
unité, formule, interprétation, cas limite, ordre figé).
Un test vérifie que `configs/features.yaml` et ce module déclarent **exactement**
la même liste, dans le même ordre.

---

## 3. Architecture et exécution batch par batch

```text
Batchs/*.pt
  → loader.load_batch (1 batch)
    → extraction.extract_features par blocs de 8 192 simulations
      → pipeline.build_batch_frame (contrôle lignes/colonnes/NaN/Inf)
        → dataset.write_partition (Parquet snappy, écriture atomique)
          → marqueur _SUCCESS + SHA-256
```

| Module | Rôle |
|---|---|
| `features/schema.py` | contrat des 30 features |
| `features/extraction.py` | calcul vectorisé torch |
| `features/pipeline.py` | partition par batch + contrôles |
| `features/quality.py` | accumulateur streaming (stats exactes, quantiles échantillonnés) |
| `data/dataset.py` | Parquet atomique, marqueurs, reprise, manifeste |
| `data/splits.py` | split déterministe + JSON |
| `data/normalization.py` | scaler train-only, JSON, transform |
| `scripts/build_features.py` | CLI batch par batch + MLflow |
| `scripts/finalize_dataset.py` | split + scaler + couche normalisée + MLflow |

**Mémoire** : un batch de 50 000 × 240 est traité par blocs ; l'analyse qualité
utilise un accumulateur (sommes, sommes de carrés, produits croisés, échantillon
déterministe) — le dataset complet n'est jamais matérialisé en RAM.

**Reprise** : une partition est réutilisée si le marqueur existe, que
`dataset_version`, `feature_version` et le nombre de lignes concordent, et
optionnellement que le SHA-256 du fichier est identique. Un échec est journalisé
avec le batch et les `simulation_id` concernés, sans interrompre les autres.

**Débit mesuré** : 34 batchs en **38,5 s** (moyenne 1,13 s / batch), 0 échec.

---

## 4. Dataset Parquet

```text
data/processed/
├── features/features_30_v002/
│   ├── raw/part-batch_01.parquet … part-batch_34.parquet        (276 Mo)
│   ├── normalized/part-batch_01.parquet … part-batch_34.parquet (276 Mo)
│   ├── _SUCCESS/raw-part-batch_XX.json
│   ├── _SUCCESS/normalized-part-batch_XX.json
│   ├── manifest.json
│   ├── normalized_manifest.json
│   └── quality/{feature_stats.csv, quality_report.md, figures/, …}
├── splits/split_42_v001.json
└── normalization/standard_v001.json
```

**Schéma stable (39 colonnes)** :

| Groupe | Colonnes | Type |
|---|---|---|
| Identifiants | `simulation_id` (global), `batch_id`, `split` | int64, int32, string |
| Features | 30 colonnes `<canal>__<feature>` | float32 |
| Cibles | `HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf` | float32 |

- `simulation_id = (batch_id − 1) × 50 000 + index`, déterministe.
- Une partition = 50 000 lignes ; 34 partitions = **1 700 000 lignes**.
- Compression **snappy** ; écriture `.tmp` → `os.replace` (aucun fichier partiel).
- Version dataset et version features inscrites dans le footer Parquet et le
  marqueur ; le contenu Parquet est **déterministe** (aucun horodatage dans les
  métadonnées), vérifié par deux régénérations successives :
  - brut : `5b3879f1d840e5a5…` (identique sur deux `--force`)
  - normalisé : `4718c3a467926e52…` (identique sur deux `--force`)
- Aucun dataset existant n'est écrasé silencieusement : `--force` est explicite
  et les marqueurs sont réécrits après succès.

---

## 5. Split et normalisation

**Split** (`split_42_v001.json`, `seed = 42`) : train 1–28, validation 29–34,
test 35–40 (`locked: true`). Aucun batch de test n'a été lu, ni pour les
features, ni pour le scaler. Le split est identique à `schema.py` et
`configs/data.yaml` (vérifié par `config.validate_consistency` et par les tests).

**Scaler** : `StandardScaler`, `partial_fit` par blocs de 100 000 lignes sur les
**28 batchs de train uniquement** (1 400 000 lignes).

| Choix | Justification |
|---|---|
| `StandardScaler` | `partial_fit` exact (moyenne/variance accumulées), streaming compatible |
| `RobustScaler` écarté | pas de `partial_fit` ; quantiles exacts impossibles sur 1,4 M lignes sans tout charger |
| Cibles non normalisées | décision scientifique reportée au Sprint 4, enregistrée (`targets_normalized: false`) |

**Preuve d'absence de fuite** — comparaison avec un ajustement train + validation
(diagnostic uniquement, jamais écrit) :

```text
Lignes train            : 1 400 000
Lignes train+validation : 1 700 000
Écart max moyenne       : 0,971764
Écart max écart-type    : 7,434668
```

Les deux ajustements diffèrent nettement : la validation n'a **pas** participé au
fit. Le test dédié vérifie que `fit([1]) ≠ fit([1, 29])`.

`standard_v001.json` contient : méthode, `mean`, `scale`, `var`,
`n_samples_seen = 1 400 000`, les 30 colonnes, les 28 batchs de fit, les
versions scikit-learn/NumPy, `targets_normalized: false`.

---

## 6. Qualité des données (1,7 M lignes, 34 batchs)

Rapport complet : `reports/sprint2/quality_report.md`.

| Indicateur | Valeur |
|---|---|
| Valeurs manquantes | **0** |
| Valeurs infinies | **0** |
| Features constantes | **0** |
| Paires `\|r\| ≥ 0,95` | **7** (toutes statistiques, conservées) |
| Dérive inter-batchs max | **\|z\| = 0,014** (très stable) |
| Taux d'abordage (échantillon) | 0 % → 36,6 % (médiane 1,0 %) |

Paires fortement corrélées : `U__max ↔ U__q75` (1,0000, signal de chauffage
quasi binaire), puis 6 paires de quantiles de `T_int` (0,969 → 0,994). Elles
sont **signalées, documentées et conservées** : aucune suppression automatique
sur simple corrélation, conformément au brief.

**Constat scientifique important** : les corrélations linéaires features/cibles
sont **faibles** (|r| max ≈ 0,089, `T_int__final` vs `tau_inf`). Ce n'est pas un
défaut du pipeline : les séries sont excitées par PRBS et les paramètres
thermiques agissent de façon non linéaire et multivariée. Cela indique que :
1. M1 devra apprendre des relations non linéaires (MLP justifié) ;
2. les features physiques dérivées (Sprint 3) devront être enrichies ;
3. une régression linéaire sur ces 30 features serait un benchmark faible.

Aucune feature n'a été supprimée sur cette base. Les features à forte masse de
zéros (`U__min` 56 %, `U__iqr` 64 %, `U__peak_position_hour` 65 %) sont
documentées ; elles correspondent aux séries `U` constantes ou toujours actives.

---

## 7. Tracking MLflow

Expérience dédiée : **`CoEnergy_Sprint2_Features`** (id `370308173057247809`).
Aucune expérience existante supprimée.

| Run canonique | Id | Contenu |
|---|---|---|
| `S2_Features_30features_v002` | `e38e49e982a24d15bcece4834026bfae` | 34 batchs, 1,7 M lignes |
| `…_normalization` | `d0e3ede2690c4ca49504f42a7b036162` | scaler train-only, 34 partitions |

**Paramètres** : `dataset_version`, `dataset_manifest_sha256`
(`1a40d2e0ef77…`), `feature_version`, `feature_count`, `chunk_size = 8192`,
`batch_ids = 1-34`, `n_batches`, `seed`, `scaler`, `scaler_train_batches = 1-28`.

**Métriques** (run features) : `n_rows = 1 700 000`, `n_features = 30`,
`n_missing_values = 0`, `n_infinite_values = 0`, `n_constant_features = 0`,
`n_invalid_rows = 0`, `n_batches_ok = 34`, `n_batches_failed = 0`,
`n_high_correlations = 7`, durée totale 38,5 s, durée par batch (34 métriques).

**Artifacts** (13) : `feature_schema.json`, `feature_stats.csv`,
`feature_correlations.csv`, `feature_target_correlations.csv`,
`high_correlations.json`, `quality_report.md`, 5 figures PNG, `manifest.json`,
`config/` (snapshot YAML).

**Métriques** (run normalisation) : `n_rows_fit = 1 400 000`, `n_features = 30`,
`n_partitions_written = 34`, `n_zero_scale_features = 0`,
`leak_max_abs_mean_delta = 0,9718`, `leak_max_abs_std_delta = 7,4347`,
durées de fit et de transformation.

**Artifacts** : `standard_v001.json`, `split_42_v001.json`, `manifest.json`,
`normalized_manifest.json`.

> **Note d'audit** : un run `FAILED` (`96a8ed03e106…`) subsiste. Il correspond à
> un bug de clé (`scaler_meta["scale"]`) corrigé avant la génération finale.
> Il est conservé comme trace réelle ; aucun run n'a été supprimé.

---

## 8. Tests

```text
$ uv run pytest -q
100 passed in 6.58s

$ uv run ruff check src tests scripts
All checks passed!

$ uv run ruff format --check src tests scripts
38 files already formatted
```

| Fichier | Couverture |
|---|---|
| `test_features.py` | valeurs connues, dimensions/types, `T` constante, `U = 0`, chauffage toujours actif, signaux incomplets, NaN/Inf, ordre des 30 features, indépendance par bloc, reproductibilité |
| `test_pipeline.py` | colonnes, identifiants, batch complet 50 000 lignes, `HLC = HLC_mit + HLC_ext`, split train/validation, verrou test 35, NaN détectés avec `simulation_id` |
| `test_parquet.py` | aller-retour, marqueur, SHA-256, version/lignes, hash corrompu, absence de `.tmp`, manifeste, partition absente |
| `test_normalization.py` | fit sur les batchs fournis, **absence de fuite**, transform sans mutation, aller-retour JSON, scaler absent/incomplet |
| `test_splits.py` | affectation, manifeste valide/verrouillé, incohérences, aller-retour, fichier absent |
| `test_quality.py` | statistiques/corrélations exactes vs pandas, paires fortes, drift avec feature constante, accumulateur vide |
| `test_features_tracking.py` | run pipeline isolé, paramètre/métrique/tag/artifact restitués, tags protégés/réservés, expérience inconnue |

Les 55 tests du Sprint 1 restent verts ; un seul test a été mis à jour
(`test_features_et_modele_alignes`) pour refléter le contrat **validé** v002
(A16 + B8 + C4 + D2), sans affaiblir l'assertion.

---

## 9. Reproductibilité

| Élément | Preuve |
|---|---|
| Seed | 42 (`config.training.seed`) |
| Features | calcul pur torch déterministe ; test d'égalité stricte |
| Parquet brut | hash identique sur deux régénérations `--force` |
| Parquet normalisé | hash identique sur deux régénérations `--force` |
| Reprise | second passage : 34/34 ignorés, manifeste inchangé |
| Versions | dataset `v001`, features `features_30_v002`, scaler `standard_v001`, split `split_42_v001` |
| Git | à committer à l'issue de ce sprint |

---

## 10. Limites et risques résiduels

| Risque | Statut / mitigation |
|---|---|
| Faible corrélation linéaire features/cibles | **constaté et documenté** ; MLP non linéaire justifié ; enrichissement physique au Sprint 3 |
| Quantiles/taux d'abordage estimés sur échantillon | déterministe, documenté ; moyennes/écarts-types/corrélations exactes |
| `torch.load(weights_only=False)` | accepté (données de confiance + SHA-256 du manifeste) |
| Test 35–40 non traité | **voulu** ; features et normalisation du test au Sprint 5 avec scaler gelé |
| Runs MLflow d'itération (dont 1 FAILED) | conservés comme trace d'audit |
| Expérience orpheline `sprint1_baselines` | toujours présente, suppression non demandée |

---

## 11. Critères d'acceptation

| Critère | État | Preuve |
|---|---|---|
| Features documentées scientifiquement | ✅ | `features/schema.py`, §2 |
| Nombre de features = contrat validé | ✅ | 30 = 16 + 8 + 4 + 2, testé |
| Calcul batch par batch | ✅ | 34 batchs, 1,13 s/batch, 1 seul batch en RAM |
| Stockage Parquet | ✅ | 34 partitions × 2 couches, 276 Mo/couche |
| Dataset relisible et vérifiable | ✅ | marqueurs, SHA-256, manifestes, tests |
| Normalisation train-only | ✅ | 1,4 M lignes, écart train vs train+val prouvé |
| Batches 35–40 isolés | ✅ | `PermissionError` testée, jamais lus |
| Distributions analysées | ✅ | rapport qualité + 5 figures |
| MLflow enregistre exécutions et artefacts | ✅ | 2 runs canoniques, 13 + 4 artefacts |
| Tests passent | ✅ | 100/100 |
| Résultats reproductibles | ✅ | hashes identiques sur régénération |

---

## 12. Suite (Sprint 3)

1. Baseline M0 (moyenne / régression linéaire) sur les features v002.
2. Étude d'identifiabilité (`tau_b` vs `tau_inf`, r ≈ 0,996).
3. Enrichissement physique des features si la baseline linéaire confirme la
   faiblesse mesurée des relations linéaires.
4. Aucun entraînement n'a été lancé pendant ce sprint.
