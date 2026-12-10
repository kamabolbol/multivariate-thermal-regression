# CoEnergy — Identification d'indicateurs thermiques

Prédiction de **six indicateurs thermiques** (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`,
`tau_n`, `tau_inf`) à partir des séries temporelles `T_int` et `U`
(240 pas de 120 s) issues de simulations de bâtiments.

> Ce README décrit **l'état réel** du dépôt. Pour l'historique des décisions,
> voir `JOURNAL.md` ; pour les audits, voir `reports/`.

## Environnement

| Élément | Valeur |
|---|---|
| Python | **3.12** (`.python-version`, `requires-python = "==3.12.*"`) |
| Gestionnaire | **uv** (`pyproject.toml` + `uv.lock`) |
| Deep learning | PyTorch 2.6.0 + CUDA 12.4 |
| Tracking | MLflow 3.18.1 (FileStore local) |
| Données tabulaires | pandas 3.1, pyarrow 26.0 (Parquet) |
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
make check                 # lint + tests
make features              # 30 features, batchs 1–34 (~40 s)
make finalize              # split + scaler train-only + couche normalisée
make dataset               # features + finalize
make manifest              # data/manifests/dataset_manifest.json
make manifest-verify       # vérifie le manifeste contre le disque
make mlflow-smoke          # smoke test MLflow isolé (store temporaire)
make mlflow-ui             # interface MLflow locale
```

## Structure réelle

```text
src/coenergy/
├── config.py                # configuration centralisée et validée
├── tracking.py              # MLflow : runs pipeline/modèle, tags, smoke test
├── data/
│   ├── schema.py            # contrat de données (dimensions, labels, splits)
│   ├── loader.py            # chargement d'un batch + verrou test 35-40
│   ├── validation.py        # contrôles physiques et structurels
│   ├── manifest.py          # manifeste SHA-256 des batchs .pt
│   ├── dataset.py           # Parquet partitionné, atomique, reprise
│   ├── splits.py            # split déterministe + JSON
│   └── normalization.py     # scaler train-only, JSON, transform
└── features/
    ├── schema.py            # contrat exécutable des 30 features
    ├── extraction.py        # calcul vectorisé torch
    ├── pipeline.py          # partition par batch + contrôles
    └── quality.py           # statistiques streaming, figures

configs/                     # YAML lus par coenergy.config + registre TOML
tests/                       # 100 tests
scripts/                     # CLI manifeste, features, finalize, smoke test
data/manifests/              # manifeste des .pt (versionné)
data/processed/              # dataset Parquet généré (non versionné)
reports/                     # audits et rapports (versionnés)
```

Les dossiers `models/`, `training/` et `analysis/` ne contiennent pas encore
d'implémentation : ils correspondent aux sprints suivants.

## Données sources

- 40 batchs `Batchs/batch_*.pt` (≈ 3,8 Go, 2 000 000 simulations).
- **Un seul batch en mémoire** à la fois.
- Splits déterministes par batch : train 1–28, validation 29–34, test 35–40.
- Le **jeu de test est verrouillé par le code** (`PermissionError`) pendant les
  sprints 1 et 2 ; il n'est jamais chargé.
- Chaque batch est identifié par un **SHA-256** dans
  `data/manifests/dataset_manifest.json` ; les batchs de test y apparaissent
  verrouillés (empreinte et taille enregistrées, dimensions non inspectées).

## Dataset de features (Sprint 2)

- **30 features** (`features_30_v002`) : 16 statistiques, 8 temporelles,
  4 chauffage, 2 physiques. Définitions complètes dans
  `src/coenergy/features/schema.py` et
  `reports/sprint2_feature_engineering.md`.
- 1 700 000 lignes sur les batchs 1–34, partitionnées par batch
  (`part-batch_XX.parquet`, 50 000 lignes chacune).
- Deux couches : `raw/` (unités physiques) et `normalized/`
  (StandardScaler ajusté **uniquement** sur train 1–28).
- Écriture atomique + marqueur `_SUCCESS` + SHA-256 ; reprise sans recalcul.
- Split : `data/processed/splits/split_42_v001.json`.
- Scaler : `data/processed/normalization/standard_v001.json`.

Le dataset généré n'est pas versionné (276 Mo par couche) ; il est entièrement
reproductible via `make dataset` et vérifiable par ses manifestes.

## Contraintes physiques

- Toutes les cibles sont positives dans les données (vérifié par batch).
- `HLC = HLC_mit + HLC_ext` est vérifié à **3,05 × 10⁻⁵** près (tolérance 1e-3).
- L'ordre `["HLC_mit", "HLC_ext"]` est un contrat figé et testé.
- `corr_TU` mesure une **corrélation**, jamais une causalité.

## État d'avancement

| Sprint | Contenu | État |
|---|---|---|
| 1 | Fondations : Git, config, manifeste, tests, MLflow | terminé |
| 2 | Feature Engineering (30 features, Parquet, scaler) | **en attente de validation** |
| 3 | Baseline M0 | non commencé |
| 4 | MLP multi-sorties M1 | non commencé |
| 5 | Signatures, packaging, Model Registry | non commencé |
| 6 | Orchestration et interface de pilotage | non commencé |

Aucun modèle n'a été entraîné et aucun résultat de prédiction n'est publié à ce
stade.
