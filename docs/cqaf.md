# CoEnergy Quality Assurance Framework (CQAF)

> Sous-système de contrôle qualité du cycle de vie ML de CoEnergy.
> Version CQAF : **1.0.0** — documentation de référence.
> Dernière vérification : **2026-12-11**.

---

## 1. Objet et principes

CQAF vérifie qu'une étape du pipeline respecte des règles explicites avant de
pouvoir être considérée comme valide. Il ne remplace pas les composants métier :
il les inspecte en **lecture seule** et produit des preuves auditables.

Principes non négociables :

1. **Lecture seule par défaut** : aucune donnée source, partition, scaler,
   rapport ou run MLflow n'est modifié.
2. **Aucune réparation silencieuse** : les anomalies sont signalées, jamais
   corrigées automatiquement.
3. **Séparation faits / interprétation / recommandation** : un rapport contient
   les observations mesurées, une interprétation et des actions distinctes.
4. **Un score ne masque jamais un échec** : un `FAIL` obligatoire bloque
   l'étape, même si le score global est élevé.
5. **`SKIPPED` n'est pas `PASS`** : une vérification non exécutée reste
   visible et peut bloquer une porte qualité.
6. **Indépendance du cœur** : `import coenergy.quality` n'importe ni Airflow,
   ni Streamlit, ni MLflow. Les intégrations sont optionnelles et paresseuses.
7. **Contrats scientifiques inchangés** : CQAF lit `configs/data.yaml`,
   `configs/features.yaml` et `configs/mlflow.yaml` ; il ne les réécrit pas.

---

## 2. Architecture

```mermaid
flowchart TD
    CLI["CLI cqaf<br/>python -m coenergy.quality"]
    API["API Python<br/>QualityEngine"]
    CFG["configs/quality.yaml<br/>seuils + portes + overrides"]
    REG["RuleRegistry<br/>92 RuleSpec"]
    ENG["QualityEngine<br/>dispatch + agrégation + portes"]

    subgraph INSPECTORS["Inspecteurs indépendants"]
        DATA["DataQualityInspector<br/>DQ-001..011"]
        FEAT["FeatureQualityInspector<br/>FQ-001..015"]
        DS["DatasetIntegrityInspector<br/>DS-001..012"]
        PP["PreprocessingInspector<br/>PP-001..010"]
        ML["ModelQualityInspector<br/>ML-001..014"]
        MF["MlflowQualityInspector<br/>MF-001..018"]
        INFRA["InfrastructureInspector<br/>IN-001..012"]
    end

    STORE["ReportStore<br/>artifacts/quality/&lt;inspection_id&gt;/<br/>report.json + report.md<br/>history.jsonl"]
    GATE["GateDecision<br/>PASS / WARNING / FAIL"]
    EXT["Intégrations optionnelles<br/>Airflow · Streamlit · pipeline"]

    CLI --> ENG
    API --> ENG
    CFG --> ENG
    REG --> ENG
    ENG --> DATA & FEAT & DS & PP & ML & MF & INFRA
    DATA & FEAT & DS & PP & ML & MF & INFRA --> ENG
    ENG --> STORE
    ENG --> GATE
    GATE --> EXT
```

### Flux de données

1. La CLI ou l'API construit un `QualityEngine` à partir de
   `configs/quality.yaml`.
2. Le moteur sélectionne l'inspecteur du domaine demandé et lui transmet le
   périmètre (batchs, chemins, options).
3. L'inspecteur charge uniquement les artefacts nécessaires, évalue les règles
   et émet un `RuleResult` par règle : statut, observation, preuve, éléments
   affectés, action recommandée, horodatage.
4. L'inspecteur assemble un `InspectionReport` avec la provenance (version
   CQAF, commit Git, dataset, features, batchs).
5. Le `ReportStore` écrit `report.json` et `report.md` dans un répertoire
   immuable, puis ajoute une ligne à `history.jsonl`.
6. Pour une étape de pipeline, `QualityEngine.assess()` agrège les rapports,
   applique la politique de l'étape et retourne une `GateDecision`.

---

## 3. Composants et responsabilités

| Composant | Fichier | Responsabilité |
| --- | --- | --- |
| Types et vocabulaire | `src/coenergy/quality/types.py` | `Severity`, `Status`, `Decision`, `RuleSpec`, `RuleResult`, `InspectionReport`, `StagePolicy`, `GateDecision`, `QualityGateError` |
| Registre | `src/coenergy/quality/registry.py` | Enregistrement déterministe des règles, recherche par domaine/étape, surcharges de sévérité ou de caractère obligatoire |
| Catalogue | `src/coenergy/quality/rules.py` | 92 règles déclaratives, avec identifiant, domaine, sévérité, étapes, attendu et justification |
| Configuration | `src/coenergy/quality/config.py` | Lecture et validation de `configs/quality.yaml`, seuils, justifications, contrat d'expérience, portes |
| Moteur | `src/coenergy/quality/engine.py` | Dispatch des inspecteurs, agrégation des rapports, décision de porte |
| Rapports | `src/coenergy/quality/reporting.py` | Écriture exclusive JSON/Markdown, historique append-only, rendu lisible |
| CLI | `src/coenergy/quality/cli.py` | Commandes `rules`, `data`, `features`, `dataset`, `preprocessing`, `model`, `mlflow`, `infrastructure`, `gate`, `list`, `show` |
| Inspecteurs | `src/coenergy/quality/inspectors/` | Un module et une classe par domaine |
| Intégrations | `src/coenergy/quality/integrations/` | Adaptateurs Airflow et Streamlit, sans dépendance du cœur |

### Modèle de sévérité

| Sévérité | Poids descriptif | Usage |
| --- | --- | --- |
| `CRITICAL` | 4 | Intégrité scientifique, fuite de données, contrainte physique, verrou du test |
| `HIGH` | 3 | Reproductibilité, provenance, contrats de schéma |
| `MEDIUM` | 2 | Redondance, dérive, qualité statistique |
| `LOW` | 1 | Confort d'exploitation, surveillance |

### Modèle de statut

| Statut | Signification |
| --- | --- |
| `PASS` | Règle évaluée et satisfaite |
| `WARNING` | Anomalie non bloquante, à revoir |
| `FAIL` | Condition non respectée |
| `SKIPPED` | Vérification non exécutée faute de contexte |
| `NOT_APPLICABLE` | Vérification légitimement sans objet |

Une règle `FAIL` **obligatoire** bloque l'étape. Une règle `FAIL` non
obligatoire devient un avertissement si la politique de l'étape utilise
`fail_on_any_fail: false` (valeur par défaut). Un `SKIPPED` obligatoire bloque
si `fail_on_skipped_mandatory: true`.

### Score descriptif

Le score est une moyenne pondérée par la sévérité : `PASS` = 100 % du poids,
`WARNING` = 50 %, `FAIL` = 0 %. Les règles `SKIPPED` et `NOT_APPLICABLE` sont
exclues du calcul. Le score est **supplémentaire** : il n'intervient jamais
dans la décision bloquante.

---

## 4. Catalogue des règles

| Domaine | Préfixe | Nombre | Rôle principal |
| --- | --- | --- | --- |
| Data | `DQ` | 11 | Structure, dimensions, dtypes, NaN/Inf, séries constantes, plages physiques, `HLC = HLC_mit + HLC_ext`, dérive, verrou test |
| Feature | `FQ` | 15 | Contrat v002 (30 features, noms, ordre, familles), colonnes, finitude, variance, corrélations, dérive, reproductibilité, fuites |
| Dataset | `DS` | 12 | Parquet, schéma, dtypes, identifiants, lignes, alignement features/cibles, split, métadonnées, manifeste, sorties incomplètes, alignement raw/normalized |
| Preprocessing | `PP` | 10 | Scaler, colonnes, paramètres, provenance train-only, volume/hash, round-trip, transformation, cibles intactes, séparation des splits, compatibilité M0/M1 |
| Model | `ML` | 14 | Checkpoint, historique, convergence, surapprentissage, schéma de prédiction, métriques par cible, positivité, cohérence HLC, violations, prédictions invalides, biais, erreurs par batch, généralisation, comparaison |
| MLflow | `MF` | 18 | URI, inventaire, paramètres, métriques, tags, provenance dataset, version features, split, configuration modèle, seed, commit Git, environnement, artefacts, checkpoint, rechargement, hash, runs incomplets, doublons |
| Infrastructure | `IN` | 12 | CPU, RAM, GPU, VRAM, disque, durée, santé MLflow, Airflow, jobs/checkpoints, synchronisation, réseau, métadonnées Colab |

Total : **92 règles**, dont **66 obligatoires**.
Répartition des sévérités : **32 CRITICAL**, **38 HIGH**, **15 MEDIUM**,
**7 LOW**.

Le registre complet est consultable avec :

```bash
uv run python -m coenergy.quality rules
uv run python -m coenergy.quality rules --json
```

---

## 5. Configuration

Fichier unique : `configs/quality.yaml`.

```yaml
cqaf:
  version: "1.0.0"
  report_root: artifacts/quality
  history_file: history.jsonl

thresholds:
  nan_fraction_max: 0.0
  high_correlation_min: 0.95
  batch_drift_z_max: 3.0
  physical_tolerance: 1.0e-3
  # ...

stage_gates:
  training:
    domains: [data, feature, dataset, preprocessing]
    fail_on_skipped_mandatory: true
    fail_on_any_fail: false
    allow_warnings: true
```

Chaque seuil statistique possède une justification dans `rationales`. Les
seuils marqués **provisoires** dans le fichier (par exemple `min_r2`,
`physical_violation_rate_max`, `outlier_rate_warn`, `batch_drift_z_max`)
doivent être réévalués sur les données de validation avant une décision de
release ; ils ne sont pas des lois physiques.

Les règles peuvent être surchargées sans modifier le code :

```yaml
rules:
  FQ-009:
    mandatory: false
    severity: LOW
```

Une surcharge portant sur un identifiant inconnu lève une erreur : une faute de
frappe ne peut pas désactiver silencieusement une règle.

---

## 6. Utilisation

### 6.1 CLI

```bash
# Registre
uv run python -m coenergy.quality rules

# Données brutes (batchs 1-28 par défaut)
uv run python -m coenergy.quality data --batches 1-3 --no-save

# Contrat de features et partitions matérialisées
uv run python -m coenergy.quality features --batches 1-3 --layer raw --no-save

# Intégrité du dataset Parquet (raw + normalized)
uv run python -m coenergy.quality dataset \
  --data-root data/processed/features/features_30_v002 \
  --batches 1-3 --no-save

# Scaler et normalisation
uv run python -m coenergy.quality preprocessing --batches 1-3 --no-save

# Modèle (prédictions / métriques / historique / checkpoint)
uv run python -m coenergy.quality model \
  --predictions predictions.parquet --metrics metrics.json --no-save

# MLflow
uv run python -m coenergy.quality mlflow --no-save

# Infrastructure
uv run python -m coenergy.quality infrastructure --no-save

# Porte qualité d'une étape
uv run python -m coenergy.quality gate --stage training --latest
uv run python -m coenergy.quality gate --stage release --report <id> --json

# Historique
uv run python -m coenergy.quality list --limit 20
uv run python -m coenergy.quality show <inspection_id>
```

Options transverses :

- `--no-save` : inspection sans écriture de rapport.
- `--strict` : code retour `1` si la décision du rapport est `FAIL`.
- `--root` : racine de sortie alternative.
- `--config` : configuration alternative.

Le verrou du jeu de test est actif par défaut. Les batchs **35–40** sont
refusés par les inspecteurs Data, Feature, Dataset et Preprocessing. L'option
`--allow-test` existe uniquement pour une évaluation finale explicitement
autorisée ; elle produit un avertissement et ne doit pas être utilisée pendant
le développement.

### 6.2 API Python

```python
from coenergy.quality import QualityEngine

engine = QualityEngine()

report = engine.data(batch_ids=[1], sample_size=10_000)
saved = engine.save(report)

gate = engine.assess("data_ingestion", [report])
if not gate.can_proceed:
    raise SystemExit(gate.reasons)
```

Un inspecteur peut aussi être utilisé seul :

```python
from coenergy.quality.inspectors.features import FeatureQualityInspector

report = FeatureQualityInspector().inspect(batch_ids=[1], layer="raw")
```

---

## 7. Rapports et piste d'audit

Chaque inspection persistée produit :

```text
artifacts/quality/
├── history.jsonl
└── cqaf-<domaine>-<horodatage>-<suffixe>/
    ├── report.json
    └── report.md
```

Garanties :

- **Écriture exclusive** : un répertoire d'inspection existant n'est jamais
  écrasé (`FileStoreConflict`).
- **JSON machine-readable** : provenance, compteurs, décision, score,
  `content_hash`, résultats détaillés.
- **Markdown humain** : provenance, décision, tableau d'observations, constats,
  interprétation, recommandations.
- **Historique append-only** : `history.jsonl` conserve toutes les inspections.
- **Empreinte de contenu** : `content_hash` est stable pour des entrées
  équivalentes ; il exclut l'horodatage pour permettre la comparaison.
- **Séparation** : les faits mesurés, l'interprétation et les recommandations
  sont des sections distinctes du rapport Markdown.

Chaque `RuleResult` contient : identifiant, domaine, nom, sévérité, caractère
obligatoire, étapes concernées, statut, valeur observée, attendu, message,
preuve, éléments affectés, action recommandée, durée et horodatage.

---

## 8. Détail des inspecteurs

### 8.1 Data (`DQ`)

Entrées : `batch_ids`, `batch_dir` optionnel, `sample_size`, `allow_test`,
`loader` injectable pour les tests.

Vérifie les 8 attributs obligatoires (`HLC`, `Hb`, `CDT`,
`indoor_temperature`, `indoor_U`, `solicitation`,
`solicitation_field_names`, `Hb_labels`), les dimensions `(N,)`, `(N,2)`,
`(N,3)`, `(N,240)`, `(N,12)`, les dtypes flottants, NaN/Inf, les séries
constantes, les plages physiques (`T_int ∈ [-100, 100] °C`, `U ≤ 1e6 W`,
positivité de `HLC/Hb/CDT/U`), la contrainte `HLC = HLC_mit + HLC_ext`, les
distributions, les outliers et la dérive inter-batchs.

Aucune suppression d'outlier. Les séries constantes et les queues atypiques
sont des observations non bloquantes.

### 8.2 Feature (`FQ`)

Vérifie le contrat sémantique v002 : 30 features, noms et ordre exacts,
répartition 16/8/4/2, complétude des définitions (nom, famille, canal, unité,
formule, cas limite), colonnes matérialisées (39 colonnes), finitude, features
constantes, variance quasi nulle, corrélations, dérive, reproductibilité par
recalcul, absence de fuite de cible et disponibilité à l'inférence.

La reproductibilité (`FQ-011`) n'est exécutée que si `--recompute` est demandé.
Les corrélations et quantiles sont calculés sur un échantillon par batch ; les
moyennes, écarts-types, min/max et corrélations globales utilisent des sommes
exactes.

Aucune feature n'est supprimée sur la base d'une corrélation ou d'une variance.

### 8.3 Dataset (`DS`)

Inspecte les couches `raw` et `normalized` : lisibilité Parquet, schéma et
ordre des 39 colonnes, dtypes, identifiants attendus et uniques, nombre de
lignes, alignement features/cibles, cohérence `batch_id`/`split`, métadonnées
de partition, manifeste, marqueurs, fichiers temporaires et alignement strict
raw/normalized (`simulation_id` identiques, cibles bit-à-bit égales).

Le manifeste `normalized_manifest.json` est utilisé pour la couche normalisée.

### 8.4 Preprocessing (`PP`)

Vérifie le scaler `StandardScaler` sérialisé, ses colonnes, ses paramètres,
sa provenance **train-only** (batchs 1–28), le volume d'ajustement, le
round-trip de sérialisation, la transformation recalculée par rapport au
Parquet normalisé, l'intégrité des cibles, la séparation des splits et la
compatibilité de preprocessing entre modèles comparés.

Le test (`35–40`) reste inaccessible. La validation (29–34) n'est que
transformée.

### 8.5 Model (`ML`)

Accepte des prédictions au format long (`target`, `y_true`, `y_pred`) ou large
(`<target>_true`, `<target>_pred`), un historique (`epoch`, `train_loss`,
`val_loss`), des métriques JSON, un checkpoint et un dictionnaire de
comparaison M0/M1.

Calcule ou valide, par cible : MAE, RMSE, R², NRMSE (`RMSE / (max-min)`),
erreur absolue maximale, biais, ratio de biais, écart-type et quantiles des
résidus. Vérifie la positivité, `HLC = HLC_mit + HLC_ext`, le taux et la
magnitude des violations, les prédictions non finies, les erreurs par batch et
l'écart train/validation.

Aucune prédiction n'est corrigée pour faire passer une règle.

### 8.6 MLflow (`MF`)

Audite le store en lecture seule : URI, expériences déclarées/orphelines,
paramètres, métriques et tags obligatoires, provenance dataset, version de
features, split, seed, commit Git, environnement, artefacts, checkpoint,
métadonnées de rechargement, hash d'artefacts, runs incomplets et doublons.

Un run terminé n'est pas nécessairement reproductible : les règles distinguent
complétude, traçabilité, disponibilité des artefacts et cohérence scientifique.
Le rechargement effectif du modèle n'est pas simulé ; `MF-015` vérifie la
présence des métadonnées `MLmodel`.

### 8.7 Infrastructure (`IN`)

Mesure la charge CPU, la RAM disponible, la présence GPU, la VRAM, l'espace
disque, la durée d'inspection, la santé du store MLflow, la présence
d'Airflow, les checkpoints et marqueurs de jobs, les fichiers temporaires, la
connectivité requise et les métadonnées Colab.

Les mesures sont descriptives ; aucun entraînement ni benchmark GPU n'est
lancé.

---

## 9. Portes qualité

Les portes sont déclarées dans `configs/quality.yaml` :

| Étape | Domaines agrégés |
| --- | --- |
| `data_ingestion` | data |
| `feature_materialization` | feature |
| `dataset_materialization` | dataset, preprocessing |
| `training` | data, feature, dataset, preprocessing |
| `evaluation` | model |
| `release` | model, mlflow, preprocessing |
| `monitoring` | infrastructure, mlflow |

Règles de décision :

- `FAIL` obligatoire → `FAIL` (blocage).
- `WARNING` → `WARNING`, jamais bloquant.
- `SKIPPED` obligatoire → `FAIL` si la politique l'exige.
- Règle obligatoire de l'étape absente du rapport → traitée comme `SKIPPED`.
- Aucun rapport pertinent → `WARNING` explicite, pas un `PASS` silencieux.

L'adaptateur Airflow expose `quality_gate_callable()` (callable pur, testable)
et `airflow_quality_task()` (import paresseux d'Airflow). L'adaptateur
Streamlit expose `render_quality_center()` et n'est jamais importé par le
cœur.

---

## 10. Tests et garanties

Suite dédiée : `tests/test_quality_*.py`.

Couverture fonctionnelle :

- types, sévérités, statuts, décisions, hash de contenu ;
- registre, surcharges, validations ;
- configuration et seuils ;
- moteur, agrégation, portes, score non masquant ;
- rapports JSON/Markdown, immuabilité, historique ;
- inspecteurs Data, Feature, Dataset, Preprocessing, Model, MLflow,
  Infrastructure ;
- CLI ;
- intégrations Airflow et Streamlit avec objets injectés ;
- verrou des batchs 35–40 pour les quatre inspecteurs de données ;
- indépendance du cœur (test en sous-processus : `airflow`, `streamlit` et
  `mlflow` absents de `sys.modules`).

Dernière exécution vérifiée :

```text
uv run pytest tests/test_quality*.py -q   → 115 passed
uv run pytest -q                           → 210 passed
uv run ruff check src/coenergy/quality tests/test_quality*.py → All checks passed
uv run ruff format --check src/coenergy/quality tests/test_quality*.py
                                           → 38 files already formatted
```

Les tests utilisent des fixtures synthétiques et des batchs réels non verrouillés
(1–34) lorsqu'ils sont présents. Aucun entraînement coûteux n'est exécuté.

---

## 11. Sécurité et gouvernance

- Aucune écriture dans `Batchs/`, `data/processed/` ou `mlruns/`.
- Aucune suppression d'outlier ou de feature.
- Aucun écrasement de rapport.
- Aucun secret journalisé.
- Les chemins d'artefacts MLflow sont validés avant hachage.
- Les erreurs d'inspection sont conservées comme preuves, pas masquées.
- Une opération de réparation doit être un workflow séparé, explicite et
  auditable ; CQAF n'en fournit aucune par défaut.

Risque de gouvernance connu, hors périmètre CQAF : `audit_results.json`
contient des statistiques précalculées pour les batchs 35–40. Il ne doit pas
être utilisé pour sélectionner features, seuils ou hyperparamètres. Sa mise en
quarantaine requiert une décision explicite du responsable projet.

---

## 12. Matrice de statut

| Élément | Statut | Preuve |
| --- | --- | --- |
| Types, sévérités, statuts, décisions | `IMPLEMENTED`, `TESTED` | `tests/test_quality_types.py` |
| Registre de 92 règles | `IMPLEMENTED`, `TESTED` | `tests/test_quality_registry.py`, `rules --json` |
| Configuration et seuils | `IMPLEMENTED`, `TESTED` | `tests/test_quality_config.py` |
| Moteur et portes | `IMPLEMENTED`, `TESTED` | `tests/test_quality_engine.py` |
| Rapports JSON/Markdown/historique | `IMPLEMENTED`, `TESTED` | `tests/test_quality_reporting.py` |
| Inspecteur Data | `IMPLEMENTED`, `TESTED`, `VALIDATED` | batch 1 réel : 9 PASS, 2 WARNING, 0 FAIL |
| Inspecteur Feature | `IMPLEMENTED`, `TESTED`, `VALIDATED` | batch 1 réel : 13 PASS, 1 WARNING, 0 FAIL |
| Inspecteur Dataset | `IMPLEMENTED`, `TESTED`, `VALIDATED` | batch 1 réel : 12 PASS, 0 FAIL |
| Inspecteur Preprocessing | `IMPLEMENTED`, `TESTED`, `VALIDATED` | batch 1 réel : 8 PASS, 1 WARNING, 0 FAIL |
| Inspecteur Model | `IMPLEMENTED`, `TESTED` | fixtures synthétiques ; `NOT VERIFIED` sur modèle réel (aucun modèle dans le dépôt) |
| Inspecteur MLflow | `IMPLEMENTED`, `TESTED`, `VALIDATED` | store local réel : 9 PASS, 5 WARNING, 0 FAIL |
| Inspecteur Infrastructure | `IMPLEMENTED`, `TESTED`, `VALIDATED` | hôte réel : 9 PASS, 0 FAIL |
| CLI | `IMPLEMENTED`, `TESTED` | `tests/test_quality_cli.py` |
| Intégration Airflow | `PARTIALLY IMPLEMENTED` | adaptateur + test du callable ; pas d'instance Airflow dans le dépôt |
| Intégration Streamlit | `PARTIALLY IMPLEMENTED` | adaptateur + test avec faux objet ; pas d'application Streamlit dans le dépôt |
| Intégration pipeline existant | `PARTIALLY IMPLEMENTED` | API/CLI disponibles ; aucun hook automatique dans les scripts existants |
| CI | `NOT FOUND` | `.github/` absent |
| Modèles M0/M1, entraînement, évaluation réelle | `NOT FOUND` | hors périmètre CQAF ; inspecteur prêt |

---

## 13. Limites connues

1. **Aucun modèle réel** : les règles `ML-*` sont testées sur fixtures, mais
   ne peuvent pas être validées sur M0/M1 tant qu'aucun checkpoint, historique
   ou prédiction n'existe.
2. **Seuils provisoires** : les seuils statistiques et physiques marqués
   `provisional` doivent être confirmés sur la validation avant release.
3. **Rechargement MLflow** : `MF-015` vérifie la présence des métadonnées
   `MLmodel`, pas un chargement effectif du modèle.
4. **Mémoire** : le dataset est inspecté partition par partition, mais
   certaines vérifications chargent une partition complète en Arrow/pandas.
   Une inspection des 34 batchs reste séquentielle et doit être surveillée sur
   une machine à 7,5 Gio.
5. **Pas de suivi de pic mémoire** : la durée est mesurée, pas le pic RSS.
6. **Pas d'intégration live** : Airflow et Streamlit ne sont pas installés
   dans l'environnement ; les adaptateurs sont testés avec des objets injectés.
7. **Pas de hook pipeline** : les scripts existants n'appellent pas encore CQAF
   automatiquement ; l'intégration est manuelle ou via l'API.
8. **Pas de CI** : les garanties reposent sur l'exécution locale des tests.
9. **Verrou test** : la garantie est logicielle (refus des identifiants
   35–40), pas cryptographique ; un accès direct aux fichiers `.pt` reste
   possible hors CQAF.

---

## 14. Feuille de route

| Priorité | Action | Justification |
| --- | --- | --- |
| P0 | Brancher CQAF dans le pipeline après `build_features` et `finalize_dataset` | Rendre les portes effectives, pas seulement disponibles |
| P0 | Exécuter `ML-*` sur les premiers checkpoints M0/M1 | Valider les règles modèle sur des artefacts réels |
| P1 | Ajouter un job CI (pytest + ruff + CQAF `--strict`) | Empêcher les régressions |
| P1 | Ajouter le suivi du pic mémoire (`resource.getrusage`) | Respecter la contrainte 7,5 Gio |
| P1 | Tracer le hash du manifeste dans le scaler | Supprimer l'avertissement `PP-005` |
| P2 | Exposer un centre qualité Streamlit réel | Si une application Streamlit est ajoutée au projet |
| P2 | Ajouter une tâche Airflow de porte qualité | Si l'orchestration Airflow est retenue |
| P2 | Comparer deux inspections (`content_hash`, deltas) | Faciliter la revue historique |
| P3 | Étendre les seuils par régime de simulation | Affiner la surveillance sans supprimer de données |

---

## 15. Correspondance avec les critères d'acceptation

| Critère | État | Preuve |
| --- | --- | --- |
| Le moteur exécute une inspection de façon autonome | Satisfait | CLI et API, tests moteur |
| Chaque règle a un résultat et une preuve | Satisfait | `RuleResult`, rapports JSON |
| Les inspecteurs sont indépendants | Satisfait | Un module par domaine, dispatch par registre |
| Un échec critique bloque l'étape | Satisfait | `GateDecision`, tests de porte |
| Les avertissements restent visibles sans être des échecs | Satisfait | `WARNING`, tests dédiés |
| Les rapports sont générables et consultables | Satisfait | `ReportStore`, `list`, `show` |
| La provenance dataset/features est préservée | Satisfait | `InspectionReport`, manifestes, hash |
| Le preprocessing est validable de façon reproductible | Satisfait | `PP-001..010`, round-trip et transformation |
| Les contraintes physiques sont évaluables | Satisfait | `DQ-008`, `ML-007..009` |
| Les expériences MLflow sont auditables | Satisfait | `MF-001..018` |
| Les fonctionnalités existantes restent opérationnelles | Satisfait | 210 tests du projet |
| Les tests démontrent le comportement | Satisfait | 115 tests CQAF |
| Les batchs 35–40 restent intacts | Satisfait | Verrou logiciel et tests dédiés |
