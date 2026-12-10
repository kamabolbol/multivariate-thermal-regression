# CoEnergy — Identification d'indicateurs thermiques

Prédiction de **six indicateurs thermiques** (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`,
`tau_n`, `tau_inf`) à partir des séries temporelles `T_int` et `U`
(240 pas de 120 s) issues de simulations de bâtiments.

> Ce README décrit **l'état réel** du dépôt. Pour l'historique des décisions,
> voir `JOURNAL.md` ; pour l'audit technique, voir `reports/sprint1_audit.md`.

## Environnement

| Élément | Valeur |
|---|---|
| Python | **3.12** (`.python-version`, `requires-python = "==3.12.*"`) |
| Gestionnaire | **uv** (`pyproject.toml` + `uv.lock`) |
| Deep learning | PyTorch 2.6.0 + CUDA 12.4 |
| Tracking | MLflow 3.18.1 (FileStore local) |
| Qualité | pytest, Ruff |

## Installation

```bash
uv sync --all-groups
```

Vérification :

```bash
uv run python --version                 # Python 3.12.x
uv run python -c "import torch; print(torch.cuda.is_available())"
```

## Commandes

```bash
make help                  # liste des cibles
make test                  # suite pytest
make lint                  # ruff check
make check                 # lint + tests
make manifest              # data/manifests/dataset_manifest.json
make manifest-verify       # vérifie le manifeste contre le disque
make mlflow-smoke          # smoke test MLflow isolé (store temporaire)
make mlflow-ui             # interface MLflow locale
```

## Structure réelle

```text
src/coenergy/
├── config.py                # configuration centralisée et validée
├── tracking.py              # MLflow : registre, tags, smoke test
└── data/
    ├── schema.py            # contrat de données (dimensions, labels, splits)
    ├── loader.py            # chargement d'un batch + verrou test 35-40
    ├── validation.py        # contrôles physiques et structurels
    └── manifest.py          # manifeste SHA-256 des batchs

configs/                     # YAML lus par coenergy.config + registre TOML
tests/                       # tests unitaires et d'intégration
scripts/                     # CLI (manifeste, smoke test MLflow)
data/manifests/              # manifeste de données versionné (JSON)
```

Les dossiers `features/`, `models/`, `training/` et `analysis/` sont **vides** :
ils correspondent aux sprints suivants et ne contiennent aucune implémentation.

## Données

- 40 batchs `Batchs/batch_*.pt` (≈ 3,8 Go, 2 000 000 simulations).
- **Un seul batch en mémoire** à la fois (≈ 100 Mio).
- Splits déterministes par batch : train 1–28, validation 29–34, test 35–40.
- Le **jeu de test est verrouillé par le code** (`PermissionError`) pendant les
  sprints 1 et 2 ; il n'est jamais chargé par les tests.
- Chaque batch est identifié par un **SHA-256** dans
  `data/manifests/dataset_manifest.json`. Les batchs de test y apparaissent
  verrouillés : empreinte et taille enregistrées, dimensions non inspectées.

## Contraintes physiques

- Toutes les cibles sont positives dans les données (vérifié par batch).
- `HLC = HLC_mit + HLC_ext` est vérifié à **3,05 × 10⁻⁵** près (tolérance 1e-3).
- L'ordre `["HLC_mit", "HLC_ext"]` est un contrat figé et testé.

## État d'avancement

| Sprint | Contenu | État |
|---|---|---|
| 1 | Fondations : Git, config, manifeste, tests, MLflow | **en cours de clôture** |
| 2 | Feature Engineering (30 features) | non commencé |
| 3 | Baseline M0 | non commencé |
| 4 | MLP multi-sorties M1 | non commencé |
| 5 | Signatures, packaging, Model Registry | non commencé |
| 6 | Orchestration et interface de pilotage | non commencé |

Aucun résultat expérimental n'est publié à ce stade : il n'existe ni modèle ni
run d'entraînement.
