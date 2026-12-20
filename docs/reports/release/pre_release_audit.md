# Audit pré-release M4 — `coenergy_m4_release_v001`

- **Date d'évaluation (UTC)** : 2026-12-20
- **Statut release** : **`BLOCKED`**
- **Statut candidat** : `CANDIDATE_FROZEN` (artefacts intacts) mais non promu `RELEASE_READY`
- **Autorisation conditionnelle** : `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` **non déclenchée** (`NOT_GRANTED`)
- **Statut d'intégration rapport** : `REPORT_INTEGRATION_BLOCKED`
- **Accès test 35–40** : `false` — aucun batch listé, lu, haché ou staté.
- **Livrables machine** : `docs/reports/release/pre_release_audit.json`, `gates_g01_g15.json`, `authorization_status.json`.

## 1. Intégrité vérifiée

| Contrôle | Résultat |
|---|---|
| Verrou `configs/final_protocol.lock.json` SHA `7c4224b6…` | `ok=true`, `test_access_authorized=false`, `selected_candidate=null` |
| Split `internal_v001` SHA fichier `f25df013…` / hash `c3f6d56e…` | inchangé, batches 1–28 |
| Normalisation train-only hash `db16ab5c…`, `n_rows_fit=1 260 000` | inchangée |
| Artefacts M4 (checkpoint `0b228228…`, prédictions `72c73add…`) | 31/31 contrôles PASS, recalcul métriques écart max `1.51e-12` |
| Manifeste de gel `configs/releases/coenergy_m4_release_v001.json` | créé, SHA `337d276217a18f9d399f0b8e3dcf54292a295a6cafe4d086b4febe23aa051894` |
| Smoke test autorisé (séries synthétiques + artefacts internes) | `PASS` (9/9 contrôles), aucun batch 35–40 |
| Garde P14 | `P14_ACCESS_IMPLEMENTED=false`, `require_test_access` refuse toujours (`FinalTestAccessError`) |
| Fichiers verrouillés et historiques | 12/12 hashes inchangés, aucun entraînement/recalibrage/seed/GPU/Optuna ; stack Jupyter ajoutée à l'environnement UV sans toucher au verrou de protocole |

## 2. Conditions G01–G15

| ID | Condition | Statut |
|---|---|---|
| G01 | Audits global/scientifique, inventaire nettoyage, audit GitHub documentés | `PASS` |
| G02 | Verrou initial intact et valide | `PASS` |
| G03 | Split et normalisation train-only intacts | `PASS` |
| G04 | Artefacts M4 gelés intacts, métriques internes recalculées | `PASS` |
| G05 | Identité historique du candidat M4 réconciliée ; écart de libellé historique tracé, correction proposée non activée | **`PASS_WITH_WARNINGS`** |
| G06 | Aucun accès 35–40 ; garde par défaut refuse | `PASS` |
| G07 | Mécanisme officiel de déverrouillage sûr disponible et testé | **`FAIL`** |
| G08 | Aucune modification historique / aucun outil interdit | `PASS` |
| G09 | Manifeste de gel + smoke test autorisé | `PASS` |
| G10 | Autorisation conditionnelle valide (toutes conditions satisfaites) | **`BLOCKED`** |
| G11 | Plan final préspécifié + séparation stricte des 3 niveaux | `PASS` |
| G12 | Environnement/outillage conformes : stack Jupyter réelle provisionnée dans l'environnement UV, kernel `python3` (`ipykernel`) disponible | `PASS` |
| G13 | Notebook Kaggle release M4 distinct, idempotent, bloqué sans autorisation | `PASS` |
| G14 | Notebook assessment final unique 16 sections exécuté réellement avec un véritable kernel Jupyter | `PASS` |
| G15 | Test indépendant 35–40 et Mission 2 finale exécutés et intégrés | **`NOT_EXECUTED`** |

Décompte : 11 `PASS`, 1 `PASS_WITH_WARNINGS` (`G05`), 1 `FAIL` (`G07`), 1 `BLOCKED` (`G10`), 1 `NOT_EXECUTED` (`G15`).

Règle appliquée : G01 doit être `PASS` ou `PASS_WITH_WARNINGS` sans risque bloquant ; G02–G15 doivent être `PASS` ; tout `PASS_WITH_WARNINGS` sur G02–G15, `FAIL`, `BLOCKED` ou `NOT_EXECUTED` interdit l'ouverture. Aucun statut n'a été converti artificiellement en `PASS`.

### Mise à jour d'outillage (G12/G14)

La stack Jupyter (`ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`, `jupyter-client 8.10.0`, `jupyter-core 5.9.1`, `ipython 9.19.1`) a été ajoutée au groupe `notebook` de `pyproject.toml` ; `uv lock`/`uv sync --frozen --all-groups --extra explain-captum --extra explain-shap --extra tuning` ont été exécutés et `uv lock --check` est vert (`Resolved 177 packages`). Les notebooks finaux ont été exécutés avec un véritable kernel `ipykernel` (`scripts/execute_notebook_kernel.py`), l'assessment en 16 sections avec 16/16 cellules code sans erreur. Cette mise à jour d'outillage n'a modifié ni le verrou, ni le split, ni la normalisation, ni les historiques.

## 3. Motifs bloquants exacts

1. **G05 — identité historique réconciliée avec avertissements (`PASS_WITH_WARNINGS`, non `PASS` strict)** :
   - demandé historiquement : `features_30_v002`, dimension d'entrée 30, sorties `HLC/Hb_ext/Hb_mit/tau_b/tau_n/tau_inf` ;
   - réel vérifié : séries brutes `T_int/U` `(N, 2, 240)`, sorties canoniques `HLC/HLC_mit/HLC_ext/tau_b/tau_n/tau_inf`, architecture CNN1D-GRU, normalisation train-only ;
   - l'écart est documenté dans `docs/reports/finalization/m4_identity_reconciliation.md/.json` et corrigé uniquement dans la proposition `configs/releases/coenergy_m4_release_v002_proposed.json` (**NON ACTIVÉE**) ; le manifeste historique `coenergy_m4_release_v001.json` reste intact ; la provenance Git est limitée ; G05 n'étant pas `PASS`, il reste bloquant pour la règle stricte G02–G15 `PASS`.
2. **G07 — mécanisme officiel de déverrouillage absent** : le garde P14 actuel n'expose aucune procédure d'accès test (`P14_ACCESS_IMPLEMENTED=false`) et refuse systématiquement. Il n'a pas été modifié pour ouvrir l'accès.
3. **G15 — test final non exécuté** : par conséquent aucune métrique, contrôle physique ou Mission 2 finale sur 35–40 n'a été produit ou simulé.

## 4. Plan final préspécifié (gelé, non exécuté)

- Candidat : run M4 `381c3194…`, checkpoint SHA `0b228228…`, normalisation `db16ab5c…`, ordre canonique des six cibles.
- Test : batches `35, 36, 37, 38, 39, 40` ; volume attendu `300 000` lignes à confirmer réellement, jamais supposé.
- Métriques globales, par cible, par batch et par batch/cible : MAE, RMSE, R², biais moyen, NMBE, médiane des erreurs absolues, quantiles p90/p95/p99, erreur absolue max, corrélation vérité/prédiction, ratio `σ_pred/σ_true`.
- Contrôles physiques : positivité des six cibles, `HLC = HLC_mit + HLC_ext`, valeurs finies, couverture 35–40, unicité `(batch_id,row)`, dimensions et clés.
- Mission 2 finale : analyses A–J préspécifiées, sources/n/méthode/IC/BH/figures/limites, `causal_claim=false`, sans mélange des populations interne/final.
- Interdits : réentraînement, recalibrage, sélection de seuil post-hoc, fusion des lignes internes et finales dans une métrique unique, écrasement de l'historique.

## 5. Décision

`PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` n'est **pas** déclenchée. Le statut release reste `BLOCKED`, l'accès test reste `false`, et le rapport d'intégration reste `REPORT_INTEGRATION_BLOCKED`. Voir `docs/reports/release/authorization_status.md` pour les actions correctives requises.
