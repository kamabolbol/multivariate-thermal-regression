# CoEnergy — commandes reproductibles.
# `.RECIPEPREFIX` évite toute ambiguïté tabulation/espace.
.RECIPEPREFIX = >
.DEFAULT_GOAL := help

PYTHON := uv run python
PYTEST := uv run pytest
RUFF := uv run ruff
UV_SYNC := uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning

.PHONY: help install sync test test-fast lint format check ci \
        notebook verify-notebook protocol audit \
        features finalize dataset normalize manifest manifest-verify \
        train-m0 train-m1 quality profile \
        mlflow-smoke mlflow-ui clean

help:
> @echo "CoEnergy — cibles disponibles"
> @echo "  make install          installer l'environnement complet (uv sync --frozen + extras)"
> @echo "  make test             suite de tests complète (uv run pytest -q)"
> @echo "  make lint             ruff check src tests scripts"
> @echo "  make format           ruff format src tests scripts"
> @echo "  make check            lint + tests"
> @echo "  make ci               lint + tests (identique à la CI GitHub)"
> @echo "  make notebook         exécuter les notebooks finaux avec le kernel Jupyter réel"
> @echo "  make verify-notebook  vérifier le notebook assessment final (16 sections, kernel réel)"
> @echo "  make protocol         vérifier le verrou de protocole final"
> @echo "  make audit            vérifications protocole + réconciliation M4 + architecture + notebook"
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
> $(UV_SYNC)

test:
> $(PYTEST) -q

test-fast:
> $(PYTEST) -q -x

lint:
> $(RUFF) check src tests scripts

format:
> $(RUFF) format src tests scripts

check: lint test
ci: check

notebook:
> $(PYTHON) scripts/execute_notebook_kernel.py --notebook notebooks/assessment_coenergy_final.ipynb --report docs/reports/finalization/assessment_notebook_execution_report.json
> $(PYTHON) scripts/execute_notebook_kernel.py --notebook notebooks/release/coenergy_m4_final_test_kaggle.ipynb --report docs/reports/release/release_notebook_execution_report.json
> $(PYTHON) scripts/verify_assessment_notebook.py

verify-notebook:
> $(PYTHON) scripts/verify_assessment_notebook.py

protocol:
> $(PYTHON) scripts/check_final_protocol.py --lock configs/final_protocol.lock.json

audit: protocol
> $(PYTHON) scripts/verify_m4_identity_reconciliation.py
> $(PYTHON) scripts/verify_m4_architecture.py
> $(PYTHON) scripts/verify_assessment_notebook.py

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
