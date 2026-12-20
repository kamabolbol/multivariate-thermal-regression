# Rapport de reproductibilité Kaggle — Phases C/D/E

- **Date** : 2026-12-20
- **Statut** : `PASS_WITH_WARNINGS` (reproductibilité locale et bundle testés ; exécution Kaggle réelle `NOT_EXECUTED`).

## 1. Commandes exécutées localement

```bash
# Verrou et protocole
uv lock --check                                   # Resolved 177 packages
uv run --offline python scripts/check_final_protocol.py --lock configs/final_protocol.lock.json  # ok=true, test_access_authorized=false

# Visualisations (38 figures, catalogues, résumé notebook)
uv run --offline python scripts/build_kaggle_visualizations.py   # Generated 38 figures, errors=0

# Notebook final : exécution locale with réel kernel ipykernel
uv run --offline python scripts/execute_notebook_kernel.py \
  --notebook notebooks/coenergy_kaggle_final.ipynb \
  --report docs/reports/kaggle_preparation/kaggle_execution_report.json
# COMPLETED, 21/21 cellules, 0 erreur, 2.971 s

uv run --offline python scripts/verify_kaggle_final_notebook.py
# overall_status=PASS, failures=[]

# Bundle code Kaggle privé (dry-run puis bundle hors dépôt)
uv run --offline python scripts/sync_kaggle_workspace.py --profile configs/execution/kaggle_v001.yaml --dry-run
uv run --offline python scripts/sync_kaggle_workspace.py --profile configs/execution/kaggle_v001.yaml --destination <répertoire_temporaire> --execute
# 259 fichiers, forbidden_paths: 0 ; test isolé du notebook du bundle : 21/21, 0 erreur

# Qualité / tests ciblés
uv run --offline ruff check --no-cache src tests scripts   # All checks passed!
uv run --offline pytest -q -p no:cacheprovider tests/test_kaggle_integration.py  # 7 passed
git diff --check                                            # PASS (0 staged)
```

## 2. Versions et environnement

- Environnement UV local : Python `3.12.15`, PyTorch `2.6.0+cu124`, CUDA `12.4`, NumPy `1.26.4`, pandas `3.0.6`, PyArrow `18.1.0`, Matplotlib `3.11.2`, Seaborn `0.13.2`, MLflow `3.18.1`, Captum `0.8.0`, SHAP `0.47.0`, Optuna `4.2.0`, Jupyter (`ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`).
- `pyproject.toml` / `uv.lock` inchangés ; `uv lock --check` vert.
- Profil Kaggle : `configs/execution/kaggle_v001.yaml` ; aucune altération des paramètres expérimentaux.

## 3. Fichiers produits et preuves

- Notebook : `notebooks/coenergy_kaggle_final.ipynb` (SHA `078bd964d322c2a0e0fa1aacc45626c30fc59a404730965bb34c626dc9400743`), 43 cellules, 21 sections, 21/21 code exécutées, 0 erreur.
- Rapport d'exécution local : `docs/reports/kaggle_preparation/kaggle_execution_report.json` (`COMPLETED`, kernel `ipykernel` `python3`, `executable=.venv/bin/python`).
- Validation notebook : `docs/reports/kaggle_preparation/kaggle_notebook_validation.json` (`PASS`, 21 sections, 0 chemin local, 0 secret, 0 référence finale).
- Figures : `reports/kaggle/figures/` — 38 figures (16 `GENERATED_VALIDATED_SOURCE`, 6 `GENERATED_DEV_SOURCE`, 4 `GENERATED_ARCHIVE_SOURCE`, 12 `REUSED_VALIDATED`), 51 fichiers au manifeste (PNG/PDF/JSON), catalogues avec SHA-256.
- Bundle : `kaggle_bundle_manifest.json` — 259 fichiers, 17,76 Mo, sans données/checkpoints/secrets ; notebook inclus ; 52 actifs de figures/catalogues inclus.
- Tests : `tests/test_kaggle_integration.py` 7 passed ; `ruff check src tests scripts` `All checks passed!` ; protocole P13 `ok=true`.

## 4. Limites de reproductibilité

- **Exécution Kaggle réelle non exécutée** : aucune publication de dataset privé, aucun kernel Kaggle lancé ; le test isolé du bundle avec `COENERGY_CODE_ROOT` est une preuve locale, pas une preuve Kaggle distante.
- Historique M0 indisponible : aucune courbe M0 produite.
- Les figures p29 SHAP/Captum sont des agrégations sur archives (8 échantillons, device CPU) ; 3 échecs `shap_deep` non contournés.
- Optuna non exécuté ; aucune figure d'optimisation.
- Les protocoles 1–28 (interne), 29–34 (historique descriptif séparé) et 35–40 (verrouillé) restent strictement disjoints ; aucune conclusion de généralisation indépendante n'est tirée.
