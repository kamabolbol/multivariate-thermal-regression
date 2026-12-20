# Rapport final de livraison — Finalisation CoEnergy M4

- **Date** : 2026-12-20
- **Dépôt** : dépôt local CoEnergy — branche `experiment/m2-cnn1d-kaggle`, HEAD `5c13eaaa83340767e27a3540ea0ca04d2742a0e4`
- **Protocole** : finalisation scientifique M4 / `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION`
- **Release évaluée** : `coenergy_m4_release_v001` (candidat `M4_CNNGru`, run `381c3194a2ab4888a0fabe1de1938e45`)
- **Verdict d'évaluation global** : **`ASSESSMENT_BLOCKED`** — le test final indépendant et la release restent **`BLOCKED`** ; l'autorisation conditionnelle n'est **pas déclenchée** (`NOT_GRANTED`), aucun batch 35–40 n'a été accédé, le test indépendant est **`NOT_EXECUTED_BLOCKED`**.
- **Statut d'intégration du rapport** : **`REPORT_INTEGRATION_BLOCKED`**.
- **Portée** : bilan de finalisation ; **aucun réentraînement, recalibrage, seuil post-hoc, nouveau seed, GPU, Optuna** (`ABANDONED_OUT_OF_SCOPE`), **commit/push/staging**, **suppression/déplacement**, aucun accès `Batchs/` ni batches 35–40. Seule mise à jour d'environnement : ajout de la stack Jupyter requise dans le groupe `notebook` UV (`uv lock`/`uv sync`), sans modifier le verrou de protocole ni les historiques.

## 1. Résumé exécutif

Les résultats **internes** (validation 1–28, `internal_v001`) sont intacts et vérifiés : runs M0–M5 `6/6 VERIFIED`, candidat M4 gelé avec 31/31 contrôles PASS et recalcul des métriques à `1.51e-12` près, smoke test synthétique autorisé `PASS`, notebooks finaux exécutés réellement avec un **véritable kernel Jupyter `ipykernel`** (assessment en **16 sections**, 16/16 cellules code, 0 erreur ; release 6/6 cellules code, 0 erreur), six figures PNG produites, suite de tests `530 passed`, `uv run ruff check src tests scripts` : `All checks passed!`.

L'ouverture du test indépendant 35–40 reste **refusée** par l'évaluation formelle G01–G15 : `11 PASS`, `1 PASS_WITH_WARNINGS` (`G05`), `1 FAIL` (`G07`), `1 BLOCKED` (`G10`), `1 NOT_EXECUTED` (`G15`). Les causes matérielles sont :

1. **G05 `PASS_WITH_WARNINGS` (non `PASS` strict) — identité historique du candidat M4 réconciliée avec avertissements** : le protocole historique demande `features_30_v002` (dimension 30) et l'ordre `HLC/Hb_ext/Hb_mit/tau_b/tau_n/tau_inf` ; l'artefact M4 réel est un modèle de séries brutes `(N, 2, 240)` avec les sorties canoniques `HLC/HLC_mit/HLC_ext/tau_b/tau_n/tau_inf`. L'identité est confirmée par le code, le checkpoint, les artefacts, MLflow et les tests ; la provenance Git est limitée et l'écart de libellé est corrigé uniquement dans la proposition `configs/releases/coenergy_m4_release_v002_proposed.json` (**NON ACTIVÉE** ; manifeste historique v001 intact). Aucune substitution silencieuse n'a été faite ; G05 n'étant pas `PASS`, il reste bloquant.
2. **G07 `FAIL` — mécanisme officiel de déverrouillage absent** : `src/coenergy/evaluation/final_test_guard.py` expose `P14_ACCESS_IMPLEMENTED=false` et refuse toujours tout accès (`FinalTestAccessError`), même avec un payload d'autorisation. Aucun contournement ni modification du garde n'a été tenté.
3. **G10 `BLOCKED`** (autorisation conditionnelle non déclenchée, `NOT_GRANTED`) et **G15 `NOT_EXECUTED`** (aucun accès 35–40).

Par conséquent, **aucune métrique finale, aucun contrôle final, aucune Mission 2 finale ne sont fabriqués ou extrapolés** ; les sections finales du notebook d'assessment affichent explicitement `BLOCKED` / `NOT_EXECUTED`. Le rapport de blocage dédié est `docs/reports/release/final_test_report_m4.md` (copie de synthèse `docs/reports/release/final_test_report.md`).

## 2. Les 18 points exigés

Statuts utilisés distinctement : `PASS` (vérifié), `PASS_WITH_WARNINGS` (vérifié avec réserve non bloquante documentée), `FAIL` (condition non satisfaite), `BLOCKED` (empêché par une dépendance), `NOT_EXECUTED` (non réalisé), `NOT_APPLICABLE` (sans objet).

| # | Point de livraison | Statut | Fait mesuré / preuve |
|---:|---|---|---|
| 1 | État Git et préservation du dépôt | `PASS` | Branche `experiment/m2-cnn1d-kaggle`, HEAD `5c13eaaa…`, 151 entrées `git status` (28 suivis modifiés + 123 entrées non suivies), `0` staged ; aucun commit/push/staging/reset/clean/suppression. Preuve : `docs/reports/finalization/github_publishability_audit.md`, `global_project_audit.md`. |
| 2 | Respect des interdictions d'accès et d'outils | `PASS` | Aucun accès/listage/lecture/hash/stat de `Batchs/` ou des batches 35–40 ; aucun entraînement, nouveau seed, GPU, Optuna, pip install arbitraire ; `uv lock`/`uv sync` uniquement pour la stack Jupyter requise. Preuves : manifeste de gel `test_batches_accessed=false`, smoke test, `final_test_guard.py`. |
| 3 | Audit global du projet | `PASS` | `docs/reports/finalization/global_project_audit.md` + `global_project_audit.json` (Git, verrou, split, M0–M5, M4, architectures/paramètres, MLflow, Mission 2, explicabilité, environnement, blocages). |
| 4 | Audit scientifique et limites | `PASS_WITH_WARNINGS` | `docs/reports/finalization/scientific_audit.md` + `scientific_audit.json` : définitions physiques, EDA, colinéarité 18 features/rang 14, identifiabilité, robustesse inter-batch, limites `row_random`, contrats modèles M0–M5 ; réserve bloquante de release : G05 `PASS_WITH_WARNINGS`, absence de test indépendant. |
| 5 | Inventaire de nettoyage sans suppression | `PASS` | `docs/reports/maintenance/cleanup_inventory.md/.json` : 75 entrées dédupliquées (`KEEP_CRITICAL` 7, `KEEP_SOURCE` 7, `KEEP_SCIENTIFIC` 12, `KEEP_HISTORICAL` 28, `ARCHIVE_CANDIDATE` 1, `REVIEW_REQUIRED` 1, `DELETE_SAFE` 19) ; aucune suppression/déplacement. |
| 6 | Audit de publiabilité GitHub | `PASS_WITH_WARNINGS` | `docs/reports/finalization/github_publishability_audit.md` : aucune clé/secret réel détecté dans le périmètre scanné ; réserves : `sys` (~46,7 Mo), scripts racine historiques, erreurs Ruff préexistantes hors périmètre ciblé, chemins locaux dans des rapports historiques. `.gitignore` n'ignore plus `docs/reports/release/`, `notebooks/release/`, `reports/release/`. Aucun staging. |
| 7 | Verrou P13, split interne et normalisation intacts | `PASS` | Verrou SHA `7c4224b6…`, `check_final_protocol.py` `ok=true`, `test_access_authorized=false`, `selected_candidate=null`, `release_run_ids=[]`, 12 fichiers verrouillés vérifiés ; split SHA `f25df013…`, hash `c3f6d56e…` ; normalisation hash `db16ab5c…`, train-only 1 260 000 lignes. |
| 8 | Artefacts M4 gelés et métriques internes recalculées | `PASS` | `release_m4.verify_m4_artifacts(recompute_metrics=True)` : 31/31 contrôles PASS, 0 échec ; écart max recalcul `1.5063505998114124e-12` ; checkpoint `0b228228…`, prédictions `72c73add…` ; 140 000 lignes, batches 1–28, positivité 100 %, identité HLC max `1.526e-05 W/K`. |
| 9 | Manifeste de gel release M4 et smoke test autorisé | `PASS` | `configs/releases/coenergy_m4_release_v001.json` (SHA `337d2762…`) : `candidate_status=CANDIDATE_FROZEN`, `release_status=BLOCKED`, hashes, provenance, plan, conflits ; smoke test synthétique déterministe `PASS` (`reports/release/coenergy_m4_release_v001/smoke_test.json`). |
| 10 | Réconciliation de l'identité historique du candidat M4 (G05) | **`PASS_WITH_WARNINGS`** | Identité confirmée avec avertissements (`M4_IDENTITY_CONFIRMED_WITH_WARNINGS`, synthèse `WARNING`, 55/55 contrôles PASS) : architecture mono-flux CNN1D→GRU, entrées séries brutes `(2, 240)`, ordre canonique `HLC/HLC_mit/HLC_ext/tau_b/tau_n/tau_inf`, checkpoint strictement compatible (19 557 paramètres, hash inchangé), preuves MLflow/artefacts concordantes. Deux conflits historiques documentés (`CANDIDATE_INPUT_MISMATCH`, `CANDIDATE_OUTPUT_ORDER_MISMATCH`), corrigés uniquement dans `configs/releases/coenergy_m4_release_v002_proposed.json` (**NON ACTIVÉE**). Preuves : `m4_identity_reconciliation.md/.json`, `m4_architecture_verification.json`, `pre_release_audit.json`, `gates_g01_g15.json` G05. Non `PASS` strict, reste bloquant. |
| 11 | Mécanisme officiel de déverrouillage P14 (G07) | **`FAIL`** | `P14_ACCESS_IMPLEMENTED=false` ; `require_test_access` refuse tout accès, même avec autorisation ; garde non modifié pour ouvrir l'accès. Preuve : `src/coenergy/evaluation/final_test_guard.py`, `tests/test_release_m4.py`, G07. |
| 12 | Environnement et exécution avec véritable kernel Jupyter | `PASS` | `.venv` Python 3.12.15, torch 2.6.0+cu124, pandas 3.0.6, pyarrow 18.1.0, mlflow 3.18.1, captum 0.8.0, shap 0.47.0. Stack Jupyter réelle provisionnée dans le groupe `notebook` (`ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`, `jupyter-client 8.10.0`, `jupyter-core 5.9.1`, `ipython 9.19.1`), kernel `python3` détecté dans `.venv` ; `uv lock --check` vert (`Resolved 177 packages`), `uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning` cohérent, extras optionnels préservés. Exécution réelle des notebooks via `scripts/execute_notebook_kernel.py` (`nbclient` + `ipykernel`). |
| 13 | Tests ciblés et suite complète | `PASS` | `uv run --offline pytest -q` : **`530 passed, 4 warnings in 305.29s`** (code retour 0, 0 échec/erreur). Tests ciblés release/garde/architecture/séries (2026-12-20) : **`23 passed in 12.20s`** (`tests/test_release_m4.py`, `tests/test_final_test_guard.py`, `tests/test_cnn_gru_model.py`, `tests/test_series_experiment.py`). |
| 14 | Lint Ruff | `PASS_WITH_WARNINGS` | `uv run --offline ruff check src tests scripts` : `All checks passed!` (y compris `scripts/execute_notebook_kernel.py`, `scripts/verify_assessment_notebook.py`). Réserve non masquée : `ruff check .` sur tout le dépôt remonte **453 erreurs préexistantes** (dont majoritairement scripts d'exploration racine historiques) et `ruff format --check src tests scripts` signale **70 fichiers** à reformater, non modifiés pour ne pas altérer le travail existant. |
| 15 | Notebook d'assessment final unique (16 sections) | `PASS` | `notebooks/assessment_coenergy_final.ipynb` (SHA `187b2b3e…`), 34 cellules (18 markdown + 16 code), **16 sections numérotées 1–16**, 16/16 cellules exécutées par un véritable kernel Jupyter, 0 erreur, imports depuis `coenergy`, aucun `TODO`/`RUN_ID_TO_FILL`/`/home/`, 6 figures PNG réelles dans `reports/finalization/assessment_figures/` contrôlées (taille + SHA). Preuves : `assessment_notebook_execution_report.json`, `assessment_notebook_verification.json` (`PASS`, 14/14 contrôles). |
| 16 | Notebook Kaggle de release M4 distinct | `PASS_WITH_WARNINGS` | `notebooks/release/coenergy_m4_final_test_kaggle.ipynb` (SHA `9e61456b…`), distinct, 13 cellules (7 markdown + 6 code), exécuté réellement avec kernel Jupyter en mode bloqué : 6/6 cellules OK, 0 erreur ; refuse l'inférence 35–40 sans autorisation ; écriture idempotente protégée (`UNCHANGED` au second passage), statut `reports/release/coenergy_m4_release_v001/kaggle_release_blocked_status.json` SHA `ae321939…`. Réserve : en cas d'autorisation future, le mécanisme d'inférence reste à implémenter (G07). |
| 17 | Évaluation G01–G15 et autorisation conditionnelle | **`G10 BLOCKED`** / autorisation **`NOT_GRANTED`** | `docs/reports/release/gates_g01_g15.md/.json` : `PASS=11`, `PASS_WITH_WARNINGS=1` (`G05`, non `PASS` strict), `FAIL=1` (`G07`), `BLOCKED=1` (`G10`), `NOT_EXECUTED=1` (`G15`). Règle appliquée : G01 `PASS`/`PASS_WITH_WARNINGS` sans risque bloquant et G02–G15 tous `PASS` ; aucun statut non-PASS converti en `PASS`. `authorization_status.json/.md` : `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` non déclenchée, `test_access_authorized=false`, `final_test_access_granted=false`. |
| 18 | Test indépendant 35–40, Mission 2 finale et statut release | **`NOT_EXECUTED` / `BLOCKED`** | Aucun batch 35–40 accédé ; aucune métrique finale, aucun quantile/corrélation final, aucune Mission 2 finale calculés ou simulés. Statut release **`BLOCKED`**, test `NOT_EXECUTED_BLOCKED`, intégration **`REPORT_INTEGRATION_BLOCKED`**. Preuves : manifeste de gel `test_status`, `authorization_status`, `final_test_report_m4.md`, notebook assessment sections 15–16. |

**Décompte des 18 points** : `PASS` = 10, `PASS_WITH_WARNINGS` = 5 (points 4, 6, 10, 14, 16), `FAIL` = 1 (point 11), `BLOCKED` = 1 (point 17), `NOT_EXECUTED` = 1 (point 18), `NOT_APPLICABLE` = 0. Les gates détaillées sont `PASS=11`, `PASS_WITH_WARNINGS=1` (`G05`), `FAIL=1` (`G07`), `BLOCKED=1` (`G10`), `NOT_EXECUTED=1` (`G15`).

## 3. Livrables clés et hashes

| Livrable | SHA-256 |
|---|---|
| `configs/final_protocol.lock.json` | `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` |
| `configs/splits/internal_v001.json` | `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6` |
| `configs/releases/coenergy_m4_release_v001.json` | `337d276217a18f9d399f0b8e3dcf54292a295a6cafe4d086b4febe23aa051894` |
| `configs/releases/coenergy_m4_release_v002_proposed.json` (NON ACTIVÉ) | `a55bf639fa59ad6242e53716f5ce9f9264bf94fb3508eb0f8088d38a53a86923` |
| `src/coenergy/evaluation/release_m4.py` | `ea8ec457cd999788733d3e88140fe78d055b2cfd391360304e1bae9cdd057667` |
| `tests/test_release_m4.py` | `060468e6590d3aaa3031cd6ff55d93aa5002dcbe6b5c315a29405e6c3347a007` |
| `notebooks/assessment_coenergy_final.ipynb` | `187b2b3e64af28ed716933004b749b8c2a42ae3f511db7ca8d86f6479dc67983` |
| `notebooks/release/coenergy_m4_final_test_kaggle.ipynb` | `9e61456b788062e012710a340c19de44ff4a78707a86cc0a47210122d55639fe` |
| `docs/reports/release/gates_g01_g15.json` | `b64d7622006ddfd56760dd35da87999acf5ce46f25ef41a9d5b7429923037180` |
| `docs/reports/release/authorization_status.json` | `7cbe25ff61e6f84345744abed22edea21165e40de5e20896c93d5388f6854227` |
| `docs/reports/release/final_test_report_m4.md` | `00d4577c3b19e9e77a309f495316150124aca5d409b019d9307ccce51eeeffb9` |
| `reports/release/coenergy_m4_release_v001/kaggle_release_blocked_status.json` | `ae321939372584dada25832333a9dd75ed170eb0870713ace83aa0341d9ccda4` |
| `docs/reports/finalization/m4_identity_reconciliation.json` | `3190a8d0ebdbd2dc0eac3a7a610fd4a0192a2a97eb671172d67794a372a9d847` |
| `docs/reports/finalization/m4_architecture_verification.json` | `147fe6d9a5c1ef816c55f3e78983ac0d55142a750d5ffbfcf646c9702a3224d0` |
| `reports/release/coenergy_m4_release_v001/smoke_test.json` | `8ec0bd2750deb446e221618e0d0dabbd87be32241d14c7194dc88a4f41324fd0` |
| `docs/reports/finalization/assessment_notebook_execution_report.json` | `501f9121f8ededa31ef452f1c4c9b8c51fb944f72a9a91ef8843bf8731cc68e9` |
| `docs/reports/finalization/assessment_notebook_verification.json` | `ac810fda11708281a013cfdb5764efecd53987e166e8eb3d5cd8d5c64b8ffe44` |
| `docs/reports/finalization/acceptance_criteria_a01_a20.md` | `117219fcd5c0d435a6820dfacab7da4dc79d1f4f1d4bab7a2fa3dd22190feb2d` |
| `docs/reports/finalization/acceptance_criteria_a01_a20.json` | `4c9d6451095ba2144246068fdb8cd717c32ed34b31ecd07cc646fd0395d8588c` |
| `scripts/execute_notebook_kernel.py` | `c6b9d19c321d90ff3fab5dc2dbcd098079eedf5a44ca9f79bb33d66f7621b43b` |
| `scripts/verify_assessment_notebook.py` | `153eaadef2679cae1a671af11361a8e02cad0e637dae825dd979b79caa32abcd` |
| `pyproject.toml` | `d85cc7e39d77af8c71555c058827f9af2fbd2b61448836187618f1de70ad4fcd` |
| `uv.lock` | `46d6bee77f21e1b02f477e83c548592bd520bc968c8221394c3d7efc98ab9a9e` |
| `Makefile` | `b7ac394848fb4a7b9a75c14218bf44b82b1088c1421bf3246ea7e61f25ec69bf` |
| `README.md` | `bbfce5de48c1ee6090f014c88c3b7649c0e4bb739728f19504b56628a0ef90c9` |
| `JOURNAL.md` | `bfdd0cc1a1a69b91ce30b34b716c056d1887b2e1e70d3cc82a14dbbfc29b75eb` |
| `notebooks/README.md` | `31f7789465110199554a778429495dc1457a3eb3ca1f4d4ac5a1048225998d21` |

### Figures PNG du notebook d'assessment

| Figure | Taille | SHA-256 |
|---|---:|---|
| `reports/finalization/assessment_figures/fig_01_m4_internal_errors.png` | 35 116 o | `e2cab62725c59b7398341dd9ef89f8830dfbf68d2a27e31b10263fe17a407981` |
| `reports/finalization/assessment_figures/fig_02_model_mae_internal.png` | 80 620 o | `c641b3d27bcb1efef51aef9a9d2e5d4e33cb7af1ac22dd78eb68d2172a3e973a` |
| `reports/finalization/assessment_figures/fig_03_batch_robustness.png` | 36 846 o | `a5e08c71ceb64f5ba28c2d128374dfc9319cf4a6fcebdda4148e946bf50da5f1` |
| `reports/finalization/assessment_figures/fig_04_family_error_shares.png` | 22 199 o | `e8181252f364239140026edb1c2fe931b8afcd279329d03e693ea451a6ff9c0c` |
| `reports/finalization/assessment_figures/fig_05_feature_collinearity.png` | 35 239 o | `741ffee3f3e04bd0bfe948782bf81a47bac5da3d45a92ac24b1ec319633784b8` |
| `reports/finalization/assessment_figures/fig_06_gates_status.png` | 22 074 o | `d12d5dc26aadad17b087f7818c862d3c7611e7c196f6a3bb1f3c2e7c387eb12a` |

## 4. Documentation produite/mise à jour

- Méthodologie et données : `docs/scientific_methodology.md`, `docs/data_dictionary.md`.
- Modèles et expériences : `docs/model_card.md`, `docs/experiment_registry.md`.
- Architecture et reproductibilité : `docs/architecture.md`, `docs/reproducibility.md`.
- Point d'entrée et notebooks : `README.md`, `JOURNAL.md`, `Makefile`, `.gitignore`, `notebooks/README.md`.
- Audits : `docs/reports/finalization/global_project_audit.md/.json`, `scientific_audit.md/.json`, `github_publishability_audit.md` ; `docs/reports/maintenance/cleanup_inventory.md/.json`.
- Release : `docs/reports/release/pre_release_audit.md/.json`, `gates_g01_g15.md/.json`, `authorization_status.md/.json`, `final_test_report_m4.md`, `final_test_report.md`, `release_notebook_execution_report.json`.
- Réconciliation M4 : `docs/reports/finalization/m4_identity_reconciliation.md/.json`, `m4_architecture_verification.md/.json`, `scripts/verify_m4_identity_reconciliation.py`, `scripts/verify_m4_architecture.py`, proposition `configs/releases/coenergy_m4_release_v002_proposed.json` (**NON ACTIVÉE**).
- Exécution/vérification notebooks : `scripts/execute_notebook_kernel.py`, `scripts/verify_assessment_notebook.py`, `docs/reports/finalization/assessment_notebook_execution_report.json`, `assessment_notebook_verification.json`.
- Critères d'acceptation : `docs/reports/finalization/acceptance_criteria_a01_a20.md/.json`.

## 5. Verdict et conditions de levée du blocage

**Verdict final : `ASSESSMENT_BLOCKED`.** Le travail indépendant autorisé est complet et traçable ; le test final indépendant 35–40 et la Mission 2 finale restent **interdits et non exécutés** (statut release `BLOCKED`, intégration `REPORT_INTEGRATION_BLOCKED`).

Pour lever le blocage, il faudra une décision humaine explicite et documentée :

1. **Finaliser G05** : approuver et activer formellement la correction du manifeste (`configs/releases/coenergy_m4_release_v002_proposed.json`, actuellement **NON ACTIVÉE**) ou fournir un autre candidat conforme au protocole, avec revue humaine explicite, sans modifier le verrou ni les faits historiques et sans conversion silencieuse de `PASS_WITH_WARNINGS` en `PASS`.
2. **Résoudre G07** : implémenter et tester un mécanisme officiel de déverrouillage sûr, distinct du garde d'entraînement, journalisé et à passage unique, sans altérer les garanties historiques.
3. **Réévaluer G01–G15** et déclencher `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` uniquement si toutes les conditions sont satisfaites (G01 `PASS`/`PASS_WITH_WARNINGS` sans risque bloquant ; G02–G15 `PASS`).
4. **Exécuter un seul passage 35–40** sans réentraînement, recalibrage, sélection de seuil ou réglage post-hoc ; produire métriques globales/par cible/par batch, contrôles physiques, Mission 2 finale A–J, artefacts, manifeste et rapports dans un nouveau dossier de release sans écraser l'historique.
5. **Mettre à jour** le notebook d'assessment et le statut d'intégration (`REPORT_INTEGRATION_COMPLETE`) uniquement après exécution réelle.
6. Toute publication Git (staging/commit/push) exige une **validation humaine distincte** ; ne pas utiliser `git add -A`, `git reset --hard`, `git clean -fd` ni `git push --force*`.
