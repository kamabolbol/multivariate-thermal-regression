# Documentation d'architecture et des modules réutilisables CoEnergy

**Périmètre** : état effectif du dépôt au commit `5c13eaaa83340767e27a3540ea0ca04d2742a0e4` (branche `experiment/m2-cnn1d-kaggle`), complété par les modules de finalisation Mission 2 et le runner de notebook. Ce document décrit l'architecture **observée dans le code** ; `docs/architecture.md` reste le document historique de la refactoration (antérieur à l'extension M2–M5, l'explicabilité, l'incertitude et Mission 2 complète) et n'est pas réécrit ici.

## 1. Principes et flux de dépendances

Le dépôt suit une séparation par responsabilités :

```
data ──► features ──► models ──► training ──► scripts
                         │           │
                         └──► evaluation ◄──┘
                                 │
                         explainability / uncertainty / tuning (campagnes)
                                 │
                        tracking / lineage / utils / quality
```

- `evaluation` ne dépend ni de `training` ni de MLflow pour ses calculs ; `training.trainer` n'impose pas MLflow.
- Les scripts CLI sont minces : préconditions, options explicites, appel des modules, sorties JSON/Markdown/CSV/PNG, codes de sortie.
- Aucune donnée brute n'est modifiée. Les écritures de finalisation vont dans des dossiers dédiés et refusent l'écrasement par défaut.
- Interdiction structurelle d'accès aux batches 35–40 : les gardes de split/verrou et les préconditions des scripts Mission 2 empêchent toute lecture de batches hors `1–28` ; `configs/final_protocol.lock.json` demeure `test_access_authorized=false`, `selected_candidate=null`.

## 2. Cartographie des packages (`src/coenergy/`)

| Package / module | Rôle | Points d'entrée et conventions |
|---|---|---|
| `coenergy.config` | Chargement configuration YAML/TOML, chemins projet | Types validés, pas d'effets de bord |
| `coenergy.data` | Chargement partitions parquet/`.pt`, manifestes, normalisation, splits | `loader.py`, `manifest.py`, `dataset.py`, `series_dataset.py`, `series_normalization.py`, `torch_dataset.py`, `validation.py` |
| `coenergy.data.internal_splits` | Split interne reproductible `internal_v001` (row_random 90/10 sur batches 1–28) | `validate_internal_split`, `manifest_hash`, `row_selection_from_manifest` ; clé `(batch_id,row)`, hash normalizer, empreinte dataset |
| `coenergy.features` | Contrat et extraction des caractéristiques (30 features batch par batch) | `schema.py`, `pipeline.py`, `extraction.py`, `quality.py` |
| `coenergy.models` | Contrats de modèles, registry TOML, factory | `base.py`, `baseline.py`, `mlp.py`, `cnn1d.py`, `gru.py`, `cnn_gru.py`, `lstm.py`, `factory.py`, `registry.py` ; sorties positives, `HLC = HLC_mit + HLC_ext` |
| `coenergy.training` | Boucle, callbacks, checkpoints, artefacts, expériences, régularisations physiques, publication, seeding | `loop.py`, `trainer.py`, `checkpoint.py`, `artifacts.py`, `artifact_contract.py`, `experiment.py`, `cnn_experiment.py`, `series_experiment.py`, `physics_regularizers.py`, `publication.py`, `seeding.py` |
| `coenergy.evaluation.metrics` | Implémentation unique des métriques (11 × 6 cibles = 66) | MAE, RMSE, biais, R², NMBE, etc., unités physiques W/K et h |
| `coenergy.evaluation.mission2` | Base Mission 2 (modèle d'erreur, analyse de sollicitation, split fit/eval) | `FEATURE_NAMES` (18 features), erreurs `Mission2Error`, conventions `residual = pred - true`, `abs_error = |residual|` |
| **`coenergy.evaluation.mission2_complete`** | **Nouveau module réutilisable** : analyses descriptives A–J et audit de provenance Mission 2 | `run_analyses`, `audit_mission2_provenance`, `render_complete_report`, `render_recommendations_markdown`, `compact_metrics_json`, `sha256_file`, `benjamini_hochberg`, `compute_correlations`, `compute_error_matrices`, `compute_quintiles`, `compute_identifiability` ; docstrings, types, unités, hypothèses et limites explicites |
| `coenergy.evaluation.final_comparison` | Règle de sélection par cible P13, comparaison descriptive, contrôle de verrou | `default_selection_rule`, `validate_selection_rule`, `check_protocol_lock` ; interdit tout score global unique |
| `coenergy.evaluation.final_test_guard` | Garde P14 : accès test 35–40 toujours refusé | Aucune fonction d'accès n'est fournie |
| `coenergy.evaluation.calibration`, `diagnostics`, `residuals`, `predictions`, `comparison`, `multiseed` | Calibration/résidus par batch, diagnostics, agrégation multi-seeds et intervalles bootstrap | Sorties traçables par batch ; hypothèses de dépendance documentées |
| `coenergy.explainability` | Contrats d'attribution, échantillonnage, adaptateurs Captum/SHAP, stockage, campagne | `contracts.py`, `adapters.py`, `captum_adapter.py`, `shap_adapter.py`, `sampling.py`, `storage.py`, `campaign.py` ; `shap_deep` exige un background |
| `coenergy.uncertainty.ensembles` | Deep Ensembles et intervalles empiriques | Non exécuté dans cette finalisation (bloqué) |
| `coenergy.tuning` | Configuration, folds, espaces et runner Optuna | **Hors périmètre / abandonné** pour cette finalisation (`ABANDONED_OUT_OF_SCOPE`) |
| `coenergy.tracking` | Wrapper MLflow SQLite, tags, Lineage | Optionnel ; aucun accès MLflow par `check_final_protocol.py` |
| `coenergy.quality` | CQAF (qualité lecture seule), inspecteurs, règles, rapports | Réutilise les métriques de `evaluation` |
| `coenergy.kaggle_integration`, `execution`, `lineage`, `utils` | Intégration Kaggle, exécution, empreinte Git/diff, sérialisation/environnement | `lineage.git_snapshot`, `utils.environment`, `utils.serialization` |

## 3. Invariants scientifiques et conventions

- **Cibles** : `HLC`, `HLC_mit`, `HLC_ext` (W/K) et `tau_b`, `tau_n`, `tau_inf` (h). Aucun score global inter-cibles unique n'est calculé pour la sélection.
- **Identité physique** : `HLC = HLC_mit + HLC_ext` ; tolérances d'audit : cohérence prédictions/vérités `≤ 1e-3` (observé `~1.5e-5` / `~2.3e-5 W/K`), positivité des sorties, cohérence des résidus.
- **Résidus** : `residual = pred - true` ; `abs_error = |residual|` ; biais `mean(residual)` ; NMBE selon convention du protocole (`100·Σ(true-pred)/Σ(true)`).
- **Sélection** : règle par cible `MAE ↑` puis `RMSE ↑`, `|NMBE| ↑`, `R² ↓`, départage lexicographique ; tous les candidats M0–M5 sont marqués `eligible_for_selection=false` (`declared_descriptive_only`) ; décision finale humaine.
- **Séparation des splits** : batches `1–28` uniquement pour entraînement/validation interne/analyses ; batches `29–34` historiques descriptifs séparés, jamais utilisés pour la sélection ; batches `35–40` et test final inaccessibles.
- **Descriptif** : toutes les analyses A–J portent `causal_claim=false` ; les p-values/IC supposent l'indépendance des observations, non vérifiable sans métadonnées de familles.
- **Colinéarité** : les caractéristiques `U_max` ≡ `max_power_wat` et `prbs_min_duration_hours` ≈ `prbs_max_duration_hours` limitent toute attribution individualisée.

## 4. Scripts de finalisation et contrats d'exécution

### 4.1 `scripts/run_mission2_complete.py`

- **Rôle** : lancer les analyses A–J et l'audit de provenance à partir de la table analytique interne M3 GRU (`140000 × 44`) et des artefacts de provenance.
- **Modes** : `--dry-run` par défaut (vérifie les préconditions et imprime le plan, aucune écriture) ; `--execute` exécute et écrit dans `--output-dir` (défaut `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/`).
- **Préconditions** : table analytique lisible et conforme (`140000` lignes, 44 colonnes, batches 1–28 uniquement, clé unique, 0 NaN), prédictions/checkpoint/manifeste de split présents et hachés, README Mission 2 présent, aucun batch interdit.
- **Garde-fous** : refus d'écraser des fichiers existants sauf `--overwrite` explicite ; aucune écriture hors dossier de sortie ; aucun accès MLflow, aucun réentraînement, aucune sélection.
- **Codes de sortie** : `0` succès (ou dry-run valide) ; `2` précondition/validation échouée.
- **Sorties** : 30 fichiers déclarés + manifeste = 31 fichiers (CSV A–I, JSON/MD J et audit, rapport complet, 6 figures PNG, manifeste SHA-256).
- **Tests** : `tests/test_mission2_complete.py` (BH, corrélations/IC, matrices/décomposition, quintiles, identifiabilité, rejet batches interdits/doublons/table vide, rendus, `sha256_file`).

### 4.2 `scripts/execute_notebook.py`

- **Rôle** : exécuter un notebook `nbformat 4` dans `.venv` sans stack Jupyter externe (absente de `.venv`).
- **Fonctionnement** : lecture JSON, validation structurelle, exécution séquentielle des cellules `code` dans un espace de noms partagé, capture `stdout`/`stderr`, résultat d'expression finale (`execute_result`), trace d'erreur, remplissage `execution_count`/`outputs`, sauvegarde atomique (`os.replace`), rapport JSON optionnel.
- **Préconditions / validation** : fichier existant, JSON valide, `nbformat == 4`, au moins une cellule `code`, types de cellules connus ; `--dry-run` valide sans exécuter.
- **Options** : `--notebook`, `--output` (défaut : même fichier), `--report`, `--working-dir` (défaut : racine projet), `--continue-on-error`.
- **Codes de sortie** : `0` notebook exécuté intégralement (ou dry-run valide) ; `1` au moins une cellule en erreur (notebook et rapport écrits) ; `2` précondition/usage invalide.
- **Limites** : pas un kernel Jupyter complet (pas de widgets, magics, `display` riche, exécution asynchrone) ; couvre les 16 cellules Python standards du rapport 13. Backend matplotlib forcé à `Agg` par défaut.

### 4.3 Autres scripts de contrôle et de production

- `scripts/check_final_protocol.py --lock configs/final_protocol.lock.json` : vérifie schéma, checksum, absence d'autorisation test, hashes des fichiers verrouillés, cohérence split/normalisation ; n'accède pas à MLflow.
- `scripts/build_internal_split.py`, `scripts/build_final_comparison.py`, `scripts/verify_release.py`, `scripts/audit_m2_runs.py`, `scripts/build_science_diagnostic.py`, `scripts/run_explainability_campaign.py` : outils existants réutilisables, à préconditions explicites et sorties dédiées.
- `scripts/run_mission2_analysis.py`, `scripts/run_explainability.py`, `scripts/run_multiseed_study.py`, `scripts/run_optuna_study.py` : campagnes antérieures ou abandonnées/bloquées, non relancées dans cette finalisation.

## 5. Documentation, journaux et reproductibilité

- **Documentation** : `docs/architecture.md` (historique), `docs/reproducibility.md`, `docs/protocols/coenergy_final_protocol.md`, `docs/protocols/final_test_authorization_v001.md`, `docs/guides/kaggle_*.md`, `reports/mission2/README.md`, et le présent dossier `docs/reports/finalization/`.
- **Journalisation** : sorties stdout/stderr, JSON/Markdown structurés, manifestes SHA-256, rapports d'exécution (`notebook_execution_report.json`, `verification_summary.json`, `deliverables_manifest.json`). Aucun secret ni accès réseau requis.
- **Environnement** : `.venv/bin/python` (Python 3.12.15) ; utiliser `.venv/bin/python -m pytest` et `.venv/bin/python -m ruff check` plutôt que le Python système. Aucun `uv sync`/`uv lock` n'avait été lancé à cette étape historique (voir section 6 pour la mise à jour outillage du 2026-12-20).
- **Tests** : suite complète exécutée lors de la finalisation et consignée dans `docs/reports/finalization/verification_summary.json` ; tests ciblés Mission 2 : `tests/test_mission2_complete.py`.


## 6. Mise à jour outillage et notebooks finaux (2026-12-20)

- La stack Jupyter a été ajoutée au groupe `notebook` de `pyproject.toml` (`ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`, `jupyter-client 8.10.0`, `jupyter-core 5.9.1`, `ipython 9.19.1`) et `uv.lock`/`.venv` ont été synchronisés (`uv lock --check` : `Resolved 177 packages`). Le verrou de protocole, le split et les historiques restent inchangés.
- `scripts/execute_notebook_kernel.py` exécute un notebook `nbformat 4` de haut en bas avec `nbclient` et un véritable kernel `ipykernel` (`python3`) issu de `.venv`, réécrit atomiquement les sorties et produit un rapport JSON v2.
- `scripts/verify_assessment_notebook.py` vérifie la structure en **16 sections**, les imports `coenergy`, l'absence de chemins absolus/TODO, l'exécution réelle des 16 cellules code, le kernel `ipykernel` et les 6 figures PNG ; sortie `assessment_notebook_verification.json` (`overall_status=PASS`).
- Le runner historique `scripts/execute_notebook.py` est conservé pour rejouer le notebook 13 (preuve antérieure), mais n'est plus le mécanisme des notebooks finaux.
- Suite de tests actuelle : `uv run pytest -q` → `530 passed, 4 warnings in 305.29s` ; Ruff ciblé `uv run ruff check src tests scripts` → `All checks passed!`. `ruff format --check src tests scripts` reste non vert sur 70 fichiers historiques et n'est pas un gate.
