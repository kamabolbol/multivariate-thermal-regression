# CQAF — Rapport d'implémentation et de vérification

**Date** : 2026-12-11
**Version CQAF** : 1.0.0
**Commit de référence** : `6734a17`
**Périmètre** : sous-système `src/coenergy/quality/`, configuration
`configs/quality.yaml`, tests `tests/test_quality_*.py`, documentation
`docs/cqaf.md`.
**Mode** : implémentation additive ; aucun composant scientifique existant n'a
été réécrit. Les fichiers CQAF sont encore **non commités** à la date de ce
rapport.

---

## 1. Résumé

Le CoEnergy Quality Assurance Framework est implémenté comme un sous-système
indépendant, modulaire et en lecture seule. Il couvre les sept domaines
demandés : données brutes, features, dataset, preprocessing, modèle, MLflow et
infrastructure.

| Indicateur | Valeur vérifiée |
| --- | --- |
| Règles déclaratives | **92** |
| Règles obligatoires | **66** |
| Inspecteurs de domaine | **7** |
| Tests CQAF | **115 passés** |
| Suite complète du projet | **210 passés** |
| `ruff check` (CQAF + tests) | **All checks passed** |
| `ruff format --check` | **38 fichiers conformes** |
| Inspections réelles exécutées | Data, Feature, Dataset, Preprocessing, MLflow, Infrastructure (batchs 1 et 1–34) |
| Modèle réel inspecté | **Non** — aucun modèle n'existe dans le dépôt |

---

## 2. Phase 0 — Évaluation du dépôt

L'audit lecture seule a confirmé :

- les batchs `.pt` existent (40 fichiers) et les contrats `data/schema.py`,
  `features/schema.py` et `features.yaml` sont la source de vérité ;
- le dataset matérialisé contient 34 partitions raw et 34 normalisées
  (batchs 1–34), 39 colonnes, 1 700 000 lignes par couche ;
- le scaler est ajusté sur les batchs 1–28 et la validation 29–34 est seulement
  transformée ;
- le test 35–40 est déclaré mais jamais matérialisé ;
- MLflow contient des runs réels, dont un run échoué et des doublons ;
- aucun modèle, entraînement, checkpoint, boucle d'évaluation ou entrée de
  Model Registry n'existe ;
- Airflow et Streamlit ne sont pas présents dans le dépôt ;
- aucun CI n'est configuré.

Cette évaluation a servi à éviter toute duplication : CQAF réutilise
`data/schema.py`, `data/loader.py`, `data/splits.py`,
`features/schema.py`, `features/pipeline.py`, `features/quality.py`,
`data/normalization.py` et `configs/*.yaml`.

---

## 3. Phases 1 à 7 — Implémentation

### Phase 1 — Cœur CQAF

Fichiers :

- `src/coenergy/quality/types.py`
- `src/coenergy/quality/registry.py`
- `src/coenergy/quality/rules.py`
- `src/coenergy/quality/config.py`
- `src/coenergy/quality/engine.py`
- `src/coenergy/quality/reporting.py`
- `src/coenergy/quality/cli.py`
- `src/coenergy/quality/__init__.py`
- `src/coenergy/quality/__main__.py`

Contenu :

- vocabulaire commun `Severity`, `Status`, `Decision`, `Domain` ;
- `RuleSpec` immuable et `RuleResult` avec observation, preuve, éléments
  affectés, action, durée et horodatage ;
- `InspectionReport` avec provenance, compteurs, score descriptif,
  `content_hash` et décision ;
- `RuleRegistry` déterministe avec surcharges YAML validées ;
- `QualityConfig` avec seuils, justifications, contrat d'expérience et portes ;
- `QualityEngine` avec dispatch, agrégation et `GateDecision` ;
- `ReportStore` avec écriture exclusive JSON/Markdown et historique
  append-only ;
- CLI complète et testable.

### Phase 2 — Data Quality Inspector

Fichier : `src/coenergy/quality/inspectors/data.py`.

Règles `DQ-001` à `DQ-011` : fichiers, structure, dimensions, dtypes,
NaN/Inf, séries constantes, plages physiques, contrainte
`HLC = HLC_mit + HLC_ext`, distributions/outliers, identification et dérive,
verrou du test.

### Phase 3 — Feature Quality Inspector

Fichier : `src/coenergy/quality/inspectors/features.py`.

Règles `FQ-001` à `FQ-015` : contrat v002 (30 features, noms, ordre, familles
16/8/4/2), complétude, colonnes matérialisées, finitude, constance, variance
quasi nulle, corrélations, dérive, reproductibilité, fuite de cible, fuite
temporelle, disponibilité à l'inférence, stabilité numérique.

### Phase 4 — Dataset et Preprocessing Inspectors

Fichiers :

- `src/coenergy/quality/inspectors/dataset.py`
- `src/coenergy/quality/inspectors/preprocessing.py`

Dataset (`DS-001..012`) : Parquet, schéma, dtypes, identifiants, lignes,
alignement features/cibles, split, métadonnées, manifeste, sorties incomplètes,
alignement strict raw/normalized.

Preprocessing (`PP-001..010`) : scaler, colonnes, paramètres, provenance
train-only, volume/hash, round-trip, transformation, cibles intactes, splits,
compatibilité M0/M1.

### Phase 5 — Model Quality Inspector

Fichier : `src/coenergy/quality/inspectors/model.py`.

Règles `ML-001..014` : checkpoint, historique, convergence, surapprentissage,
schéma des prédictions, métriques par cible, positivité, cohérence HLC,
violations physiques, prédictions invalides, biais, erreurs par batch,
généralisation, comparaison multi-critères.

Le module `compare_models()` calcule les métriques par cible et les violations
physiques pour au moins deux modèles, sans désigner un vainqueur sur le seul
RMSE global.

### Phase 6 — MLflow Integrity Inspector

Fichier : `src/coenergy/quality/inspectors/mlflow.py`.

Règles `MF-001..018` : URI, inventaire, paramètres, métriques, tags,
provenance dataset, version features, split, configuration modèle, seed,
commit Git, environnement, artefacts, checkpoint, rechargement, hash, runs
incomplets, doublons.

Le store est ouvert en lecture seule. `MLFLOW_ALLOW_FILE_STORE=true` est
positionné paresseusement pour la compatibilité MLflow 3 avec le backend
fichier existant du projet.

### Phase 7 — Infrastructure Inspector

Fichier : `src/coenergy/quality/inspectors/infrastructure.py`.

Règles `IN-001..012` : CPU, RAM, GPU, VRAM, disque, durée, santé MLflow,
Airflow, jobs/checkpoints, synchronisation, réseau, Colab.

---

## 4. Phase 8 — Intégrations

| Intégration | Fichier | État |
| --- | --- | --- |
| Airflow | `src/coenergy/quality/integrations/airflow.py` | Adaptateur optionnel ; `quality_gate_callable()` testé sans Airflow ; `airflow_quality_task()` importe Airflow paresseusement |
| Streamlit | `src/coenergy/quality/integrations/streamlit.py` | Centre qualité en lecture seule ; `st` injectable pour les tests ; Streamlit importé paresseusement |
| Pipeline existant | API + CLI | **Partiel** : aucun hook automatique n'a été ajouté dans `scripts/` ou `src/coenergy/features/` |

Le cœur reste indépendant. Un test en sous-processus vérifie que
`import coenergy.quality` n'importe ni `airflow`, ni `streamlit`, ni `mlflow`.

Aucune dépendance n'a été ajoutée à `pyproject.toml`.

---

## 5. Phase 9 — Vérification finale

### 5.1 Tests

```text
uv run pytest tests/test_quality*.py -q
115 passed in 14.09s

uv run pytest -q
210 passed in 18.86s

uv run ruff check src/coenergy/quality tests/test_quality*.py
All checks passed!

uv run ruff format --check src/coenergy/quality tests/test_quality*.py
38 files already formatted
```

La suite CQAF couvre : types, registre, configuration, moteur et portes,
rapports, sept inspecteurs, CLI, intégrations, verrou du test et indépendance
du cœur. Les tests négatifs couvrent notamment les features manquantes ou
désordonnées, NaN/Inf, doublons d'identifiants, provenance de scaler invalide,
prédictions physiquement invalides, artefacts MLflow manquants et métadonnées
corrompues.

### 5.2 Inspections réelles (lecture seule, `--no-save`)

| Inspection | Périmètre | Décision | Score | PASS | WARNING | FAIL | SKIPPED | N/A |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Data | batch 1 | WARNING | 95,83 | 9 | 2 | 0 | 0 | 0 |
| Feature | batch 1, couche raw | WARNING | 97,73 | 13 | 1 | 0 | 0 | 1 |
| Dataset | batch 1, raw + normalized | PASS | 100,00 | 12 | 0 | 0 | 0 | 0 |
| Preprocessing | batch 1 | WARNING | 95,59 | 8 | 1 | 0 | 0 | 1 |
| Model | sans artefact modèle | WARNING | non calculable | 0 | 0 | 0 | 13 | 1 |
| MLflow | store local | WARNING | 83,33 | 9 | 5 | 0 | 0 | 4 |
| Infrastructure | hôte local | PASS | 100,00 | 9 | 0 | 0 | 0 | 3 |

Constats non bloquants observés :

- `DQ-006` : séries constantes détectées sur le batch 1 (observation, pas
  suppression).
- `DQ-009` : taux d'outliers élevé sur l'échantillon (revue recommandée).
- `FQ-009` : paires fortement corrélées documentées, aucune suppression.
- `PP-005` : volume d'ajustement cohérent, mais hash de dataset absent du
  scaler.
- `MF-002` : expérience non déclarée dans le store.
- `MF-006` : provenance dataset partielle sur des runs de pipeline.
- `MF-011` : runs issus d'un arbre Git sale.
- `MF-017` : run historique échoué.
- `MF-018` : runs dupliqués (même nom et mêmes paramètres).

Aucun `FAIL` n'a été observé sur ces périmètres. Cela ne signifie pas que le
projet est prêt pour une release : l'absence de modèle et de checkpoint rend
les règles `ML-*` non exécutables sur des artefacts réels, et les seuils
provisoires doivent être confirmés.

### 5.3 Porte qualité de bout en bout

Une démonstration a été exécutée avec une racine de rapports temporaire
(`/tmp/opencode/cqaf_demo`), afin de ne pas polluer `artifacts/quality` :

```text
dataset --batches 1      → PASS, 12/12
preprocessing --batches 1 → WARNING, 8 PASS / 1 WARNING / 0 FAIL
gate --stage dataset_materialization --latest
  → Decision : WARNING
  → Peut continuer : oui
  → Avertissements : PP-005
```

Les fichiers `report.json`, `report.md` et `history.jsonl` ont été produits et
relus par la porte. Le comportement est conforme : un avertissement reste
visible sans bloquer l'étape.

### 5.4 Verrou du jeu de test

Les tests `tests/test_quality_guarantees.py` vérifient que :

- `TEST_BATCHES == [35, 36, 37, 38, 39, 40]` ;
- Data refuse un batch 35 ;
- Feature refuse un batch 36 ;
- Dataset refuse un batch 37 ;
- Preprocessing refuse un batch 38 ;
- chaque batch 35–40 produit une décision `FAIL`.

Aucune inspection réelle n'a chargé les batchs 35–40.

---

## 6. Fichiers ajoutés

### Code

```text
src/coenergy/quality/__init__.py
src/coenergy/quality/__main__.py
src/coenergy/quality/config.py
src/coenergy/quality/engine.py
src/coenergy/quality/registry.py
src/coenergy/quality/reporting.py
src/coenergy/quality/rules.py
src/coenergy/quality/types.py
src/coenergy/quality/cli.py
src/coenergy/quality/inspectors/__init__.py
src/coenergy/quality/inspectors/base.py
src/coenergy/quality/inspectors/data.py
src/coenergy/quality/inspectors/features.py
src/coenergy/quality/inspectors/dataset.py
src/coenergy/quality/inspectors/preprocessing.py
src/coenergy/quality/inspectors/model.py
src/coenergy/quality/inspectors/mlflow.py
src/coenergy/quality/inspectors/infrastructure.py
src/coenergy/quality/integrations/__init__.py
src/coenergy/quality/integrations/airflow.py
src/coenergy/quality/integrations/streamlit.py
```

### Configuration et documentation

```text
configs/quality.yaml
docs/cqaf.md
reports/cqaf_implementation_2026-12-11.md
```

### Tests

```text
tests/test_quality_types.py
tests/test_quality_registry.py
tests/test_quality_config.py
tests/test_quality_engine.py
tests/test_quality_reporting.py
tests/test_quality_data.py
tests/test_quality_features.py
tests/test_quality_dataset.py
tests/test_quality_preprocessing.py
tests/test_quality_model.py
tests/test_quality_mlflow.py
tests/test_quality_infrastructure.py
tests/test_quality_cli.py
tests/test_quality_integrations.py
tests/test_quality_integration.py
tests/test_quality_guarantees.py
tests/test_quality.py
```

Aucun fichier existant de `src/coenergy/data/`, `src/coenergy/features/`,
`configs/data.yaml`, `configs/features.yaml`, `configs/mlflow.yaml`,
`scripts/` ou `mlruns/` n'a été modifié.

---

## 7. Matrice de statut d'implémentation

| Élément | Statut | Commentaire |
| --- | --- | --- |
| Cœur CQAF | `IMPLEMENTED`, `TESTED` | Types, registre, config, moteur, rapports |
| CLI | `IMPLEMENTED`, `TESTED` | Toutes les commandes testées |
| Data Inspector | `IMPLEMENTED`, `TESTED`, `VALIDATED` | Validé sur batch 1 réel |
| Feature Inspector | `IMPLEMENTED`, `TESTED`, `VALIDATED` | Validé sur batch 1 réel |
| Dataset Inspector | `IMPLEMENTED`, `TESTED`, `VALIDATED` | Validé sur batch 1 réel |
| Preprocessing Inspector | `IMPLEMENTED`, `TESTED`, `VALIDATED` | Validé sur batch 1 réel |
| Model Inspector | `IMPLEMENTED`, `TESTED` | Fixtures uniquement ; pas de modèle réel |
| MLflow Inspector | `IMPLEMENTED`, `TESTED`, `VALIDATED` | Store local réel |
| Infrastructure Inspector | `IMPLEMENTED`, `TESTED`, `VALIDATED` | Hôte réel |
| Airflow adapter | `PARTIALLY IMPLEMENTED` | Callable testé ; pas d'instance Airflow |
| Streamlit adapter | `PARTIALLY IMPLEMENTED` | Rendu testé avec faux objet ; pas d'app réelle |
| Hook pipeline automatique | `PARTIALLY IMPLEMENTED` | API/CLI disponibles, pas d'appel automatique |
| CI | `NOT FOUND` | `.github/` absent |
| Modèle M0/M1 | `NOT FOUND` | Hors périmètre CQAF |
| Registry de modèles | `NOT FOUND` | Aucune entrée |

---

## 8. Limites et risques résiduels

1. **Règles modèle non validées sur artefacts réels** : aucun checkpoint,
   historique ou prédiction n'existe. Les tests synthétiques prouvent la
   logique, pas la pertinence des seuils sur M0/M1.
2. **Seuils provisoires** : `min_r2`, `max_negative_r2`,
   `physical_violation_rate_max`, `physical_violation_magnitude_max`,
   `outlier_rate_warn` et `batch_drift_z_max` doivent être réévalués sur la
   validation avant release.
3. **Rechargement MLflow partiel** : `MF-015` vérifie la présence des
   métadonnées `MLmodel`, pas un chargement effectif.
4. **Mémoire** : inspection séquentielle par partition ; pas de mesure du pic
   RSS. La contrainte 7,5 Gio impose de surveiller les inspections longues.
5. **Intégrations non opérationnelles en l'état** : Airflow et Streamlit ne
   sont pas installés ; les adaptateurs sont prêts mais non exercés en
   conditions réelles.
6. **Absence de CI** : les garanties sont locales.
7. **`audit_results.json`** : contient des statistiques sur les batchs 35–40.
   Risque de gouvernance documentaire, hors code CQAF. Sa quarantaine exige
   une décision explicite.
8. **Expérience MLflow orpheline** : `sprint1_baselines`
   (`817025488263689070`, 0 run) ne doit pas être supprimée sans accord.
9. **Verrou test logiciel** : CQAF refuse les identifiants 35–40, mais un accès
   direct aux fichiers `.pt` hors CQAF reste possible.

---

## 9. Feuille de route

| Priorité | Action |
| --- | --- |
| P0 | Appeler CQAF après `build_features.py` et `finalize_dataset.py` |
| P0 | Exécuter `ML-*` sur les premiers checkpoints M0/M1 |
| P1 | Ajouter un workflow CI (pytest, ruff, `cqaf ... --strict`) |
| P1 | Mesurer le pic mémoire des inspections |
| P1 | Tracer le hash du manifeste dans le scaler (`PP-005`) |
| P2 | Centre qualité Streamlit réel |
| P2 | Tâche Airflow de porte qualité |
| P2 | Comparaison de deux inspections historiques |
| P3 | Seuils par régime de simulation |

---

## 10. Critères d'acceptation

| Critère | État |
| --- | --- |
| Le moteur exécute une inspection indépendamment | Satisfait |
| Chaque règle a un résultat et une preuve | Satisfait |
| Les inspecteurs sont indépendants | Satisfait |
| Un échec critique bloque l'étape concernée | Satisfait et testé |
| Les avertissements restent visibles | Satisfait et testé |
| Les rapports sont générables et consultables | Satisfait et testé |
| La provenance dataset/features est préservée | Satisfait |
| Le preprocessing est validable de façon reproductible | Satisfait et validé sur batch 1 |
| Les contraintes physiques sont évaluables | Satisfait (`DQ-008`, `ML-007..009`) |
| Les expériences MLflow sont auditables | Satisfait et validé sur le store local |
| Les fonctionnalités existantes restent opérationnelles | Satisfait (210 tests) |
| Les tests démontrent le comportement | Satisfait (115 tests CQAF) |
| Les batchs 35–40 restent intacts | Satisfait (verrou logiciel testé) |

---

## 11. Conclusion

CQAF est un sous-système fonctionnel, testé et documenté. Il produit des
rapports immuables, applique des portes configurables et refuse explicitement
les batchs de test. Ses limites sont connues et explicites : absence de modèle
réel, seuils provisoires, intégrations non exercées en conditions live et
absence de CI.

Le sous-système n'est pas encore commité. La prochaine étape recommandée est
une revue de la documentation et des rapports, puis l'ajout des hooks pipeline
et l'exécution des règles modèle sur les premiers checkpoints.
