# H5-A — Diagnostic et correction de la CI GitHub Actions après publication

- **Date UTC** : 2026-12-20T13:51:07+00:00 (2026-12-20)
- **Branche** : `experiment/m2-cnn1d-kaggle` — **HEAD** : `49bc23e16032a81515e3f500a55b706c6e7ef25c` — **Origin** : `49bc23e16032a81515e3f500a55b706c6e7ef25c`
- **Commit publié préservé** : `49bc23e16032a81515e3f500a55b706c6e7ef25c` — aucun commit ni push supplémentaire.
- **Verdict global** : **`PASS_WITH_WARNINGS`**

## 1. Résultat CI avant correction

| Indicateur | Valeur |
|---|---:|
| Tests passés | 497 |
| Tests ignorés | 27 |
| Tests en échec | **6** |
| Warnings | 4 |

Échec principal : `FileNotFoundError` sur les artefacts attendus sous `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45/`.

## 2. Causes racines des six échecs

| Test | Catégorie | Cause racine | Correction appliquée | Avant | Après local | Après simulation CI sans raw |
|---|---|---|---|---|---|---|
| `tests/test_mission2_models.py::test_cli_dry_run_et_conflit_de_modes` | A_UNIT_TEST_CLI_CONTRACT | Le test invoquait le CLI sans chemins synthétiques ; les valeurs par défaut pointent vers les artefacts Kaggle bruts exclus de Git (scripts/run_mission2_m4.py:52-65, 87-101 ; build_campaign:142-163 vérifie leur existence ; build_plan:180-230 calcule leurs hashes). En CI, reports/kaggle/raw est absent -> code 2 'prédictions M4 introuvable' au lieu de 0. | Test isolé avec répertoire de run, prédictions, checkpoint et feature source synthétiques explicites dans tmp_path, hashes attendus recalculés ; vérifie le contrat dry-run, l'absence d'écriture, le conflit --dry-run/--execute et le code 2 avec erreur explicite si une prédiction manque. | FAIL | PASS | PASS |
| `tests/test_release_m4.py::test_verify_m4_artifacts_recomputes_internal_metrics` | B_INTEGRATION_REAL_ARTIFACTS | Test d'intégration appelant verify_m4_artifacts(PROJECT_ROOT, recompute_metrics=True) ; release_m4.py:55-57 pointe vers reports/kaggle/raw/.../381c3194... et verify_m4_artifacts:152-193 retourne FAIL si best_model.pt/validation_predictions.csv/manifestes absents. Ces fichiers sont ignorés par .gitignore:109 et absents du commit GitHub. | Conservé comme test d'intégration réel, marqué skipif explicite si les artefacts M4 historiques sont absents (jamais remplacé silencieusement). Ajout d'un test unitaire séparé à fixture synthétique complète (140 000 lignes, 28 batches, hashes/constantes patchés explicitement). | FAIL | PASS | BLOCKED (SKIPPED: artefacts M4 historiques absents) |
| `tests/test_release_m4.py::test_smoke_test_is_deterministic_and_never_accesses_test_batches` | B_INTEGRATION_REAL_ARTIFACTS | Test de smoke réel appelant run_m4_smoke_test(PROJECT_ROOT) ; release_m4.py:631-666 enchaîne verify_m4_artifacts puis load_m4_inference_bundle:453-472 qui exige le checkpoint brut. Sans raw, vérification FAIL et bundle ReleaseM4Error. | Test d'intégration réel conservé sous skipif explicite ; ajout d'un test smoke séparé sur fixture synthétique complète, exerçant réellement verify, chargement du checkpoint synthétique, inférence déterministe et garde P14/P13. | FAIL | PASS | BLOCKED (SKIPPED: artefacts M4 historiques absents) |
| `tests/test_release_m4.py::test_inference_bundle_rejects_malformed_series` | A_UNIT_TEST_INPUT_VALIDATION_WITH_REAL_BUNDLE_DEPENDENCY | Le test chargeait load_m4_inference_bundle(PROJECT_ROOT) avant de tester les entrées malformées ; le chargement exige le checkpoint brut absent (release_m4.py:453-467) et lève 'Artefacts M4 incomplets' avant le scénario testé. | Test d'intégration réel conservé sous skipif explicite ; ajout d'un test séparé sur bundle synthétique complet testant rejet de mauvaises dimensions et de NaN ; ajout d'un test explicite des artefacts manquants (verify -> FAIL, load -> ReleaseM4Error compréhensible). | FAIL | PASS | BLOCKED (SKIPPED: artefacts M4 historiques absents) |
| `tests/test_release_m4.py::test_recompute_metrics_rejects_non_internal_batches` | A_UNIT_TEST | Le test lisait le header du vrai reports/kaggle/raw/.../validation_predictions.csv (release_m4.py:380-400 attend les colonnes M4_PREDICTION_COLUMNS) ; fichier absent en CI -> FileNotFoundError avant d'écrire le CSV invalide. | Construction du header attendu et d'une ligne batch 35 dans tmp_path ; le test vérifie toujours que recompute_metrics_from_predictions lève ReleaseM4Error pour des batches hors 1–28. | FAIL | PASS | PASS |
| `tests/test_release_m4.py::test_manifest_hash_helper_is_stable` | A_UNIT_TEST | Le test calculait sha256_file sur reports/kaggle/raw/.../best_model.pt (release_m4.py:99-107) et le comparait au hash historique ; fichier absent en CI -> FileNotFoundError. | Test SHA-256 sur fichiers temporaires à contenu connu (vide et b'abc') avec valeurs SHA-256 attendues ; le contrôle cryptographique est conservé et renforcé sans dépendre d'un checkpoint Kaggle. | FAIL | PASS | PASS |

### Artefacts manquants — statut

- `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45/best_model.pt` (318 014 octets) et `validation_predictions.csv` (24 717 155 octets) existent **localement** mais sont **volontairement exclus de Git** par `.gitignore:109` (`/reports/kaggle/raw/`) ; `git ls-files reports/kaggle/raw` est vide et ces fichiers ne sont pas dans le commit publié `49bc23e...`.
- Ils proviennent du stockage local/Kaggle et ne sont nécessaires qu’à l’intégration réelle. Aucun fichier synthétique n’est présenté comme artefact réel ; aucune copie n’est ajoutée au dépôt.
- **Pourquoi le dry-run CLI exigeait un fichier de prédictions** : `scripts/run_mission2_m4.py` définit ses chemins par défaut sous `reports/kaggle/raw` (`:52-65`, `:87-101`), `build_campaign` vérifie leur existence (`:142-163`) et `build_plan` calcule leurs hashes même en dry-run (`:180-230`). Le dry-run n’écrit rien mais vérifie les préconditions ; le test utilise désormais des chemins synthétiques explicites et vérifie aussi le code 2 explicite si une prédiction manque.

## 3. Stratégie de correction

- **A — Tests unitaires** : fixtures synthétiques déterministes dans `tmp_path`, aucun artefact Kaggle historique requis ; 140 000 lignes / 28 batches pour la fixture M4 synthétique, constantes de hash patchées explicitement ; tests séparés et nommés `_synthetic_fixture`.
- **B — Tests d’intégration réels** : `verify_m4_artifacts`, `run_m4_smoke_test` et `load_m4_inference_bundle` réels conservés mais marqués `@pytest.mark.skipif(... reason="artefacts M4 historiques absents ...")` ; en CI ils sont **BLOCKED/skip explicites**, jamais remplacés silencieusement ni déclarés PASS.
- **C — Contrôles scientifiques de release** : hashes SHA-256, identité M4, contrôles physiques, recalcul de métriques, garde P13/P14 et refus des batches 35–40 conservés ; aucune métrique, aucun manifeste, aucun split, aucun protocole modifié.

## 4. Fichiers modifiés (non commités, non staged)

- `tests/test_release_m4.py` — SHA-256 `1c4548abb6b20140974cc82b5f2c08609f34927bcae0401914af3093a549f04f` — fixtures synthétiques, skipif explicites des 3 tests d’intégration réels, tests synthétiques verify/smoke/malformed, test artefacts manquants, tests unitaires recompute et SHA-256.
- `tests/test_mission2_models.py` — SHA-256 `7cce009f153d6c6db47d57c19b42f2da089cd90144f125f3c054ae4a39c14c01` — CLI dry-run isolé avec entrées synthétiques explicites, conflit de modes, erreur explicite code 2 si prédictions absentes.
- Aucune modification de `src/`, des métriques scientifiques, des manifestes, du protocole, ni des artefacts historiques.

## 5. Validation exécutée

| Validation | Commande | Résultat | Statut |
|---|---|---|---|
| Six tests concernés — dépôt local (artefacts réels présents) | `uv run --offline --no-sync pytest -q -p no:cacheprovider <6 tests> -rs` | **6 passed in 14.10s** | **PASS** |
| Six tests concernés — simulation CI sans `reports/kaggle/raw` | `pytest -q -p no:cacheprovider <6 tests> -rs` dans copie hors dépôt HEAD 49bc + tests modifiés | **3 passed, 3 skipped in 12.27s** | **PASS_WITH_WARNINGS** (3 intégrations BLOCKED/skip) |
| Suite complète CPU sans dataset — simulation CI | `pytest -q -p no:cacheprovider -rs` | **505 passed, 29 skipped, 4 warnings in 309.03s** | **PASS_WITH_WARNINGS** |
| Ruff | `uv run --offline --no-sync ruff check --no-cache src tests scripts` | **All checks passed!** | **PASS** |
| Contrôles provenance/sécurité | hashes protégés, flags test final, absence accès batches/final | inchangés | **PASS** |

## 6. Limites restantes

- Les 3 tests d’intégration M4 réels restent explicitement ignorés en CI sans `reports/kaggle/raw` ; ce sont des **BLOCKED** documentés, pas des PASS.
- 4 avertissements préexistants non liés (SHAP `PendingDeprecationWarning` ×3, MLflow/SQLAlchemy `SADeprecationWarning` ×1).
- Validation CI reproduite dans une copie hors dépôt sans Batchs/raw ; aucune vérification GitHub Actions distante effectuée dans cette session.
- **Aucun commit, aucun push, aucune publication** : corrections laissées en working tree pour validation humaine.

## 7. Hashes des artefacts synthétiques de test

- SHA-256 de `b''` utilisé par le test helper : `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- SHA-256 de `b'abc'` utilisé par le test helper : `ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad`
- Les artefacts M4 synthétiques complets sont éphémères dans `tmp_path` (fixture `_build_synthetic_m4_project`), nommés explicitement `synthetic_m4_project` / `synthetic_m4_run` / `synthetic-test-fixture` ; leurs hashes sont recalculés dans la fixture et associés aux constantes patchées du module, sans aucune prétention d’artefact réel.

- Rapport JSON associé : `docs/reports/ci/h5a_ci_failure_diagnosis.json` (SHA-256 `b21e6923e76ea7dbd700bbc11afca949ebd11aec9adc2c9012bdbef9d22a3cd7`).
