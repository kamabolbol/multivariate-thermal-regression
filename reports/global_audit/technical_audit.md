# Audit technique — CoEnergy

> Périmètre : données, features, preprocessing, modèles, entraînement,
> évaluation, tracking, CQAF, tests, CI/CD, infrastructure.
> Méthode : lecture du code et des artefacts, exécution des contrôles
> non destructifs (Ruff, pytest, `scripts/ci_checks.py`, inspections CQAF en
> mémoire). Aucun entraînement relancé, aucun `.pt` modifié, aucun batch 35–40
> chargé.

## 1. Données

### 1.1 Ce qui est en place

- **Ingestion** : `data/loader.py` charge les `.pt` via un module de
  compatibilité, refuse les batchs de test avant tout accès disque
  (`batch_path`/`load_batch` avec `allow_test=False`).
- **Validation** : `data/validation.py` vérifie dimensions `(50 000, 240)`,
  types flottants, labels `Hb`, champs de sollicitation, NaN/Inf, positivité,
  plages physiques et la contrainte `HLC = HLC_mit + HLC_ext`.
- **Manifeste** : `data/manifest.py` calcule un SHA-256 par fichier et un hash
  agrégé indépendant de l'ordre. Les batchs 35–40 sont listés mais non
  inspectés (`validation_status=not_run_test_locked`).
- **Splits** : `data/splits.py` matérialise train 1–28, validation 29–34,
  test 35–40 verrouillé.
- **Partitions** : écriture atomique `.tmp` + `os.replace`, marqueur
  `_SUCCESS`, contrôle de hash et de nombre de lignes.

### 1.2 Preuves mesurées

| Contrôle | Résultat |
|---|---|
| Batchs listés / inspectés | 40 / 34 |
| Simulations inspectées | 1 700 000 |
| Pas de temps | 240 |
| Batchs invalides | 0 |
| Batchs test inspectés | 0 (6 verrouillés) |
| Hash agrégé dataset | `1a40d2e0…` |
| Partitions raw | 34, 1,7 M lignes, hash `5b3879f1…` |

### 1.3 Limites

- Le loader exécute du pickle (`weights_only=False`) : risque d'exécution de
  code arbitraire, documenté mais non mitigé techniquement (R-08).
- Aucun contrôle de dérive ni de distribution en continu : la qualité est
  mesurée à la matérialisation, pas à l'inférence.
- Le manifeste ne contient pas de politique de rétention ni de versionnement
  de source des batchs au-delà du hash.

## 2. Features

### 2.1 Contrat et implémentation

- 30 features `features_30_v002` : 16 statistiques (8 × 2 canaux), 8 temporelles
  (4 × 2), 4 chauffage, 2 physiques.
- Contrat exécutable `FeatureSpec` avec formule, unité, description et cas
  limite ; test de cohérence avec `configs/features.yaml`.
- Extraction vectorisée PyTorch, sans boucle par simulation ; politiques
  explicites pour séries constantes, corrélations indéfinies et énergie nulle.
- Pipeline par blocs (`chunk_size=8192`), identifiants globaux déterministes,
  refus des features non finies.

### 2.2 Qualité mesurée

| Indicateur | Résultat |
|---|---|
| NaN / Inf / features constantes | 0 / 0 / 0 (1,7 M lignes) |
| Paires `|r| ≥ 0,95` | 7, dont `U__max`/`U__q75` = 1,0000 |
| Corrélation max feature/cible | `|r| = 0,0892` (`T_int__final` vs `tau_inf`) |
| Dérive inter-batchs max | `|z| ≈ 0,014` |

### 2.3 Diagnostic

Le contrat est solide et testé, mais la **valeur informative linéaire est
faible**. Les features décrivent surtout la sollicitation et la température ;
elles capturent peu les paramètres physiques cibles (`tau_*`, `HLC_mit`). Sept
paires redondantes sont conservées sans étude d'ablation. C'est le principal
facteur limitant pour M2 (R-02, R-14).

## 3. Preprocessing

- `StandardScaler` ajusté en streaming sur le train uniquement
  (`fit_standard_scaler`), sérialisé en JSON auditable (moyenne, échelle,
  variance, `n_samples_seen`, versions).
- `load_normalization` est l'unique chargeur et valide les 30 colonnes, les
  statistiques par cible et la cohérence du contrat.
- `transform_frame` ne mute pas l'entrée.
- Cibles non normalisées : décision documentée, reportée au Sprint 4.

**Preuves** : `normalization.json` a `count=1 400 000` pour les cibles
(28 × 50 000) et `count=336 000 000` pour les entrées (1,4 M × 240) ; hash
`62999c06…` identique au manifeste ; test d'absence de fuite
`tests/test_normalization.py:64`.

**Limite** : aucune étude de l'impact du scaling (ou de l'absence de
normalisation des cibles) sur la convergence et les métriques de M1.

## 4. Modèles

### 4.1 M0 — MeanBaseline

- Prédit la moyenne train par cible ; `HLC` reconstruit comme
  `HLC_mit + HLC_ext`.
- Aucun paramètre, aucun checkpoint (`checkpoint_status=not_applicable`).
- 6 artefacts seulement ; tag `artifact_status=complete` sur la base d'une liste
  réduite (R-07).

### 4.2 M1 — ThermalModel

- MLP 30 → 64 → 32, têtes `Hb(2)` et `CDT(3)` en softplus, biais initiaux
  ciblant les moyennes, reconstruction HLC.
- AdamW, lr 1e-3, weight decay 1e-4, `ReduceLROnPlateau` (factor 0,5,
  patience 5), early stopping patience 10, grad clip 1,0.
- Batch canonique 256, seed 42, 100 epochs, best epoch 99,
  `best_val_loss=1.173206199760437`, durée ≈ 2 928 s sur RTX 3050 6 Go.

### 4.3 Modèles déclarés non implémentés

M2 (CNN1D), M3 (GRU), M4 (CNN+GRU) sont déclarés dans le registry sans
`module`/`class` ; la factory lève `ModelNotImplementedError`. M5 n'existe pas.

## 5. Entraînement et évaluation

- Boucle découplée du tracking ; `training.trainer` n'importe pas MLflow (test
  d'architecture).
- Checkpoint atomique, optimiseur et configuration inclus ; hash vérifié.
- 66 métriques (11 × 6) : MAE, RMSE, R², biais, CV(RMSE), NMBE, P90, P95, P99,
  max absolu, écart-type des résidus.
- Contrôle de cohérence HLC intégré à l'évaluation : `max_abs_error=1,53e-5`,
  `violation_rate=0,0`, `ok=true`.

### Résultats de validation (300 000 lignes)

| Cible | MAE M0 | MAE M1 | R² M1 |
|---|---:|---:|---:|
| HLC | 35,1686 | 28,8067 | 0,3045 |
| HLC_mit | 22,4259 | 21,4221 | 0,0686 |
| HLC_ext | 28,5984 | 17,6130 | 0,5284 |
| tau_b | 27,9739 | 21,3565 | 0,3891 |
| tau_n | 7,5195 | 5,8032 | 0,3666 |
| tau_inf | 25,8072 | 19,6703 | 0,3921 |

M1 améliore M0 sur toutes les cibles, mais le R² reste faible, surtout pour
`HLC_mit` (0,0686). Aucun test de significativité ni intervalle de confiance
n'est fourni (R-15).

## 6. Tracking MLflow

- Store file-store relatif `mlruns`, `MLFLOW_ALLOW_FILE_STORE=true`,
  tags Git/Python/torch/CUDA/GPU/modèle, artefacts par run.
- M1 : 16 artefacts, dont `best_model.pt`, prédictions, résidus, courbes,
  `lineage.json`, `git_diff.patch`.
- M0 : 6 artefacts, pas de checkpoint.
- Le run de référence porte `git_dirty=true`, commit `6734a17`, 80 fichiers
  modifiés : le code exact n'est pas un commit (R-03).
- `mlruns/1/` sans `meta.yaml` génère des erreurs de recherche d'expériences
  (R-11), sans invalider les runs.
- La validation distante est conditionnée à un secret absent : job `skipped`
  (R-05).

## 7. CQAF

### 7.1 Implémentation

- 92 règles, 66 obligatoires ; 32 CRITICAL, 38 HIGH, 15 MEDIUM, 7 LOW.
- 7 inspecteurs (data, features, dataset, preprocessing, model, mlflow,
  infrastructure), moteur, portes par étape, rapports JSON/Markdown,
  historique append-only.
- Intégrations Airflow/Streamlit paresseuses, sans dépendance du cœur.

### 7.2 Exécution réelle

| Élément | Résultat |
|---|---|
| Inspection modèle M1 | `FAIL`, score 78,95 |
| Règles en échec | `ML-008` (cohérence HLC), `ML-009` (violations physiques) |
| Écart reconstruit | max 0,001 ; 8,16 % des lignes ≥ 1e-3 |
| Écart réel du modèle | 1,53e-5 (`ok=true`) |
| Cause | CSV écrit en `:.6g` (`residuals.py:90-91`) |
| Intégration pipeline | aucune |
| `make quality` | exit 2 (sous-commande requise) |

Le CQAF fonctionne techniquement mais **produit un faux positif** sur un modèle
cohérent et **n'est jamais exécuté** par le pipeline ou la CI : la qualité est
donc implémentée, pas opérationnelle (R-01, R-06).

## 8. Tests

- 294 tests locaux, 0 échec ; clone propre : 275 passed, 19 skipped.
- Couverture fonctionnelle large : loader, schéma, manifeste, splits,
  normalisation, features, pipeline, datasets, modèles, boucle, métriques,
  tracking smoke, CQAF (une dizaine de fichiers), architecture, non-fuite test.
- Les tests vérifient des **invariants et contrats** (formes, positivité,
  cohérence, absence de fuite), pas la qualité prédictive.
- Aucun test de performance, aucun test statistique, aucun test de
  reproductibilité multi-seed.
- Aucun outil de typage, aucune mesure de couverture.

## 9. CI/CD

### CI (`ci.yml`)

Étapes : `uv sync --locked --no-install-package torch`, torch CPU 2.6.0,
Ruff check/format, `ci_checks configs/imports/integrity`, pytest + junit.
Pas de CQAF, pas de typage, pas de couverture. Statut documenté vert sur
`53c6023` (run `49168459918`).

### ML Validation (`ml-validation.yml`)

Configs, manifeste, intégrité ; job MLflow en lecture seule conditionné au
secret, sinon `skipped`. Statut documenté vert sur `53c6023`
(run `49168459873`).

### CD (`cd.yml`)

Manuelle, `verify_release.py`, bundle, publication production avec approbation
GitHub. Jamais exécutée sur GitHub ; bundle M1 testé localement. L'approbation
production reste à configurer manuellement.

### Limites

- `main` absente du remote : déclencheurs `main` inactifs (R-13).
- `gh` CLI absent : les statuts sont repris des rapports, non re-interrogés.
- Aucune protection de branche ni règle de merge vérifiée.

## 10. Infrastructure et exploitation

- Pas de serving, pas d'API, pas d'orchestrateur, pas de monitoring continu.
- Pas de politique de réentraînement, de dérive ni de rollback.
- Espace disque/RAM non instrumenté dans les runs au-delà de
  `environment.json`.
- Pas de secrets gérés dans le dépôt (bon point) ; la CI utilise les secrets
  GitHub, non configurés pour MLflow.

## 11. Synthèse technique

| Domaine | Statut | Score /10 |
|---|---|---:|
| Data Engineering | IMPLEMENTED + TESTED + VALIDATED | 7,5 |
| Data Quality | IMPLEMENTED + TESTED + VALIDATED | 7,2 |
| Feature Engineering | IMPLEMENTED + TESTED + VALIDATED (valeur scientifique limitée) | 6,0 |
| Preprocessing | IMPLEMENTED + TESTED + VALIDATED | 6,8 |
| ML | IMPLEMENTED + TESTED + VALIDATED | 6,4 |
| MLOps | IMPLEMENTED + CONFIGURED + TESTED + NOT_VERIFIED | 6,2 |
| CQAF | IMPLEMENTED + TESTED + CONFIGURED + FAILED (intégration) | 6,9 |
| Software Engineering | IMPLEMENTED + TESTED + VALIDATED | 8,0 |
| CI/CD | IMPLEMENTED + CONFIGURED + TESTED | 7,0 |
| Reproducibility | IMPLEMENTED + TESTED + NOT_VERIFIED | 6,6 |
| Industrialization | PLANNED + NOT_VERIFIED | 4,5 |

Le socle logiciel est nettement plus mature que la chaîne scientifique et
opérationnelle.
