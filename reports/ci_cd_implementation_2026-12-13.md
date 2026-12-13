# CI/CD et gel de la baseline — 2026-12-13

> Branche : `baseline-reference`
> Commits : `c4ff627` (gel + CI/CD) puis `0db9df5` (validation ML + CD)
> Remote : `git@github.com:kamabolbol/multivariate-thermal-regression.git`
> Aucun entraînement n'a été relancé. Aucun fichier `.pt` modifié. Aucun
> batch 35–40 accédé.

## 1. Synthèse

| Élément | Statut |
|---|---|
| Audit préalable | OK |
| M0_reference taggé | OK |
| M1_reference taggé | OK |
| 66 métriques vérifiées | OK |
| Checkpoints identifiés | OK (M0 sans paramètres, M1 vérifié) |
| Hash SHA-256 enregistrés | OK |
| Batch 256 canonique | OK |
| JOURNAL.md actualisé | OK |
| Branche créée | OK |
| Commit effectué | OK (`c4ff627`, `0db9df5`) |
| Push effectué | OK |
| CI fonctionnelle | OK (run GitHub `49168171896`) |
| ML validation fonctionnelle | OK (run GitHub `49168171876`) |
| CD configurée | OK (manuelle, non exécutée) |
| Tests réussis | OK (294 locaux, 275 + 19 skips en clone propre) |

Liens :

- CI : <https://github.com/kamabolbol/multivariate-thermal-regression/actions/workflows/ci.yml>
- ML Validation : <https://github.com/kamabolbol/multivariate-thermal-regression/actions/workflows/ml-validation.yml>
- CD : <https://github.com/kamabolbol/multivariate-thermal-regression/actions/workflows/cd.yml>

## 2. Référence gelée `baseline_v001`

| Rôle | Run ID | Nom | Métriques | Checkpoint |
|---|---|---|---:|---|
| M0 | `1975f37cf7d9436094384bb64c8a1010` | `S1_M0_MeanBaseline_seed42_v001` | 66 | non applicable (baseline sans paramètres) |
| M1 | `5d0dcf596daa48939b758095a3f1da72` | `S1_M1_MLP_30features_seed42_v001` | 66 | `72537609564e…` |
| M1 historique | `ac2d5593d7b344c6a21a2081424ad625` | `—` | 48 | ancien run de comparaison |
| M0 historique | `ceea1b75f7ce4581a685dd4b1851a98f` | `—` | 48 | ancien run de comparaison |

Tags posés par `scripts/freeze_reference.py` (idempotent, seconde exécution :
« tags modifiés : aucun ») :

- communs : `reference=baseline_v001`, `frozen_at=2026-12-13T21:34:01+00:00`,
  `n_metrics=66`, `regression_check=passed` ;
- M1 : `batch_size=256` ;
- M0 : aucun `batch_size` (non applicable, valeur non inventée).

Les métriques, artefacts et checkpoints n'ont pas été modifiés. Le script ne
pose que des tags MLflow.

## 3. Intégrité

| Élément | Valeur |
|---|---|
| Dataset (`aggregate_sha256`) | `1a40d2e0ef7712f20db071b4b0314f0b7556f9ed532df2ecb927dc0f42518653` |
| Normalisation `data/processed/normalization.json` | `62999c06f038fca41a352f2d1d146bde7200ded23407e754d050fdb1b8d9094a` |
| Checkpoint M1 `best_model.pt` | `72537609564e4a6fa6707dedfa24363c25a326e593399eced90c581bae8d4876` |
| Métriques M1 (`metrics.json`) | `40cf7f8151c5219523379d73853510a4edda60311b91537042802768b44cc7ba` |
| Métriques M0 (`metrics.json`) | `08b6e6d061a74426d0b68f26d27fb78d924c1f7830ae584f15e286650dee6b42` |

Le checkpoint MLflow et le checkpoint local ont le même SHA-256. Le manifeste
versionné `configs/baseline_reference.json` est la source machine lue par la CI.

Comparaison M1 : **48 métriques communes**, **écart absolu maximal = 0,0**
(identique bit à bit). Le rapport détaillé, avec les 48 lignes, est dans
`reports/baseline_reference_2026-12-13.md`.

## 4. Configuration canonique

`configs/training.yaml` :

```yaml
data:
  # Batch canonique de la baseline gelée (référence baseline_v001).
  # La variante 64 reste réservée aux expériences de comparaison post-M2.
  batch_size: 256
```

Aucun autre hyperparamètre n'a changé. **Batch 64 conservé comme variante
expérimentale pour les expériences post-M2.**

## 5. CI

Workflow `.github/workflows/ci.yml` :

- déclencheurs : push `main` / `baseline-reference`, PR vers `main` /
  `baseline-reference` ;
- permissions : `contents: read` ;
- Python 3.12, `uv` avec cache, `uv sync --locked` (torch CUDA exclu du pas
  verrouillé, torch 2.6.0 CPU installé explicitement) ;
- lint Ruff, format Ruff, validation YAML/TOML, imports critiques, règles
  d'intégrité, `pytest` avec rapport JUnit ;
- publication de l'artefact `ci-report` (`junit.xml` + rapports de contrôles).

Aucun entraînement, aucun dataset, aucun GPU, aucun accès MLflow en écriture,
aucun test set.

### Validation locale

```text
ruff check                  → All checks passed
ruff format --check         → 118 files already formatted
pytest (dataset local)      → 294 passed
clone propre (sans Batchs)  → 275 passed, 19 skipped
```

Les 7 tests qui dépendaient implicitement du dataset sont désormais marqués
`@requires_dataset` : ils sont ignorés en CI, jamais faussement verts.

## 6. ML Validation

Workflow `.github/workflows/ml-validation.yml` :

- job `reference-manifest` : configuration canonique, manifeste M0/M1,
  intégrité et verrouillage du test — sans MLflow ;
- job `mlflow-availability` : détecte la présence du secret
  `MLFLOW_TRACKING_URI` ;
- job `mlflow-readonly` : uniquement si le secret existe. Il compare les tags,
  les 66 métriques et le hash du checkpoint au manifeste, en **lecture seule**
  (`scripts/verify_mlflow_reference.py`).

Sans secret, le job MLflow est explicitement `skipped` et le résumé indique
« NON EXÉCUTÉ » : aucune validation MLflow n'est déclarée réussie à tort.

Vérification locale de la lecture seule :

```text
M0 (1975f37c…) conforme au manifeste
M1 (5d0dcf59…) conforme au manifeste
Validation MLflow en lecture seule : OK
```

## 7. CD

Workflow `.github/workflows/cd.yml`, déclenchement manuel uniquement :

- entrées : `run_id`, `model` (`M1`/`M2`), `environment`
  (`development`/`staging`/`production`) ;
- `scripts/verify_release.py` vérifie statut `FINISHED`, tags, 66 métriques,
  lineage Git, contraintes physiques `HLC`, hash du checkpoint et refuse :
  - un run M1 différent de la référence gelée,
  - un modèle M2 sans tag manuel `release_approved=true`,
  - un checkpoint dont le hash diverge ;
- aucun entraînement, aucune écriture MLflow, aucune modification de `.pt` ;
- le bundle (`release.json`, `release_notes.md`, `model.pt`) est publié comme
  artefact de workflow ;
- en `production`, un job séparé crée une GitHub Release ; l'approbation
  manuelle doit être activée dans **Settings → Environments → production →
  Required reviewers** (configuration GitHub, non versionnable dans le code).

Test local du bundle M1 : OK (`model.pt` = `72537609…`, 66 métriques,
`HLC ok=true`).

La CD n'a pas été exécutée sur GitHub : elle est configurée et vérifiée
localement, mais aucune release n'a été publiée.

## 8. Limites restantes

1. L'approbation `production` est une règle de dépôt GitHub à activer
   manuellement.
2. Le secret `MLFLOW_TRACKING_URI` n'est pas configuré : la validation MLflow
   distante reste non exécutée.
3. La CD suppose un serveur MLflow accessible en lecture ; le store local
   `mlruns/` n'est pas versionné.
4. Aucun outil de typage statique n'est déclaré : l'étape est absente plutôt
   que factice.
5. `main` n'existe pas encore sur le remote ; les déclencheurs la concernant
   seront actifs dès sa création.
6. Le vestige `mlruns/1/` sans `meta.yaml` reste présent, non supprimé.

## 9. Préparation de M2 (Kaggle) — recommandation

1. **Données** : générer les 30 features en local, publier sur Kaggle un
   dataset privé versionné (train 1–28, validation 29–34), jamais 35–40.
2. **Exécution** : notebook Kaggle GPU qui importe le package `coenergy`,
   fixe `seed=42`, utilise `batch_size=256` par défaut et journalise dans un
   store MLflow local au notebook.
3. **Récupération** : exporter le run MLflow (`mlruns/` zippé) et le
   checkpoint comme artefacts Kaggle ; rapatrier sans modifier les références.
4. **Enregistrement** : réimporter le run dans le store de référence via une
   copie non destructive, avec lineage Git et hash du dataset.
5. **Anti-régression** : `scripts/verify_release.py` refuse tout M2 sans
   `release_approved=true` et compare le hash du checkpoint ; la CI et la ML
   Validation continuent de protéger M0/M1.
6. **Comparaison** : réutiliser `evaluation/comparison.py` sur les mêmes 66
   métriques et le même split ; le test set 35–40 reste verrouillé jusqu'à
   une décision explicite.

Aucun entraînement M2 n'a été lancé.
