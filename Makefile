# CoEnergy — commandes reproductibles.
# `.RECIPEPREFIX` évite toute ambiguïté tabulation/espace.
.RECIPEPREFIX = >
.DEFAULT_GOAL := help

PYTHON := uv run python
PYTEST := uv run pytest

.PHONY: help install sync test test-fast lint format check features finalize dataset manifest manifest-verify mlflow-smoke mlflow-ui clean

help:
> @echo "CoEnergy — cibles disponibles"
> @echo "  make install          installer les dépendances (uv sync)"
> @echo "  make test             suite de tests complète"
> @echo "  make lint             ruff check"
> @echo "  make format           ruff format"
> @echo "  make check            lint + tests"
> @echo "  make features         calculer les 30 features (batchs 1-34)"
> @echo "  make finalize         split + scaler train-only + couche normalisée"
> @echo "  make dataset          features + finalize"
> @echo "  make manifest         générer data/manifests/dataset_manifest.json"
> @echo "  make manifest-verify  vérifier le manifeste contre le disque"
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
> uv run ruff check src tests scripts

format:
> uv run ruff format src tests scripts

check: lint test

features:
> $(PYTHON) scripts/build_features.py

finalize:
> $(PYTHON) scripts/finalize_dataset.py

dataset: features finalize

manifest:
> $(PYTHON) scripts/build_dataset_manifest.py

manifest-verify:
> $(PYTHON) scripts/build_dataset_manifest.py --verify

mlflow-smoke:
> $(PYTHON) scripts/mlflow_smoke_test.py

mlflow-ui:
> uv run mlflow ui --backend-store-uri "file://$(CURDIR)/mlruns"

clean:
> find . -type d -name __pycache__ -prune -exec rm -rf {} +
> rm -rf .pytest_cache .ruff_cache
