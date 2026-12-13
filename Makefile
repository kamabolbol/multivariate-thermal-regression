# CoEnergy — commandes reproductibles.
# `.RECIPEPREFIX` évite toute ambiguïté tabulation/espace.
.RECIPEPREFIX = >
.DEFAULT_GOAL := help

PYTHON := uv run python
PYTEST := uv run pytest
RUFF := uv run ruff

.PHONY: help install sync test test-fast lint format check ci \
        features finalize dataset normalize manifest manifest-verify \
        train-m0 train-m1 quality profile \
        mlflow-smoke mlflow-ui clean

help:
> @echo "CoEnergy — cibles disponibles"
> @echo "  make install          installer les dépendances (uv sync)"
> @echo "  make test             suite de tests complète"
> @echo "  make lint             ruff check"
> @echo "  make format           ruff format"
> @echo "  make check            lint + tests"
> @echo "  make ci               lint + tests (identique à la CI GitHub)"
> @echo "  make features         calculer les 30 features (batchs 1-34)"
> @echo "  make normalize        recalculer le scaler train-only"
> @echo "  make finalize         split + scaler train-only + couche normalisée"
> @echo "  make dataset          features + finalize"
> @echo "  make manifest         générer data/manifests/dataset_manifest.json"
> @echo "  make manifest-verify  vérifier le manifeste contre le disque"
> @echo "  make train-m0         entraîner la baseline M0 (moyennes train)"
> @echo "  make train-m1         entraîner le MLP M1"
> @echo "  make quality          exécuter le CQAF sur les artefacts disponibles"
> @echo "  make profile          profiler une epoch M1 (CPU, dataset réduit)"
> @echo "  make mlflow-smoke     smoke test MLflow isolé (store temporaire)"
> @echo "  make mlflow-ui        lancer l'interface MLflow locale"

install: sync
sync:
> uv sync --all-groups

test:
> $(PYTEST) -q

test-fast:
> $(PYTEST) -q -x

lint:
> $(RUFF) check src tests scripts
> $(RUFF) format --check src tests scripts

format:
> $(RUFF) format src tests scripts

check: lint test
ci: check

features:
> $(PYTHON) scripts/build_features.py

normalize:
> $(PYTHON) scripts/compute_normalization.py

finalize:
> $(PYTHON) scripts/finalize_dataset.py

dataset: features finalize

manifest:
> $(PYTHON) scripts/build_dataset_manifest.py

manifest-verify:
> $(PYTHON) scripts/build_dataset_manifest.py --verify

train-m0:
> $(PYTHON) scripts/train_baseline.py

train-m1:
> $(PYTHON) scripts/train_mlp.py

quality:
> $(PYTHON) -m coenergy.quality --config configs/quality.yaml

profile:
> $(PYTHON) scripts/profile_training.py

mlflow-smoke:
> $(PYTHON) scripts/mlflow_smoke_test.py

mlflow-ui:
> uv run mlflow ui --backend-store-uri "file://$(CURDIR)/mlruns"

clean:
> find . -type d -name __pycache__ -prune -exec rm -rf {} +
> rm -rf .pytest_cache .ruff_cache
