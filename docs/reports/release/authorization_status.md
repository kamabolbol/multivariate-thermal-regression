# Statut d'autorisation de release M4

- **Date d'évaluation (UTC)** : 2026-12-20 (réévaluation après mise à jour outillage Jupyter)
- **Nom de l'autorisation conditionnelle** : `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION`
- **Statut** : **`NOT_GRANTED`** (non déclenchée)
- **Statut release** : `BLOCKED`
- **Statut d'intégration rapport** : `REPORT_INTEGRATION_BLOCKED`
- **Accès test 35–40** : `false` — `FINAL_TEST_ACCESS_GRANTED` non atteint
- **Candidat** : release `coenergy_m4_release_v001`, run M4 `381c3194a2ab4888a0fabe1de1938e45`, checkpoint `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72`

## 1. Décision motivée

L'autorisation conditionnelle ne peut être déclenchée que si **toutes** les conditions G01–G15 sont satisfaites (G01 `PASS`/`PASS_WITH_WARNINGS` sans risque bloquant ; G02–G15 `PASS`). L'évaluation réelle donne :

- **G05 `PASS_WITH_WARNINGS`** : identité historique du candidat M4 **confirmée avec avertissements** — l'artefact M4 gelé réel est un modèle de séries brutes `(2, 240)` avec sorties canoniques `HLC/HLC_mit/HLC_ext/tau_b/tau_n/tau_inf`, et non `features_30_v002` avec `HLC/Hb_ext/Hb_mit/...`. L'écart de libellé historique est documenté et corrigé uniquement dans la proposition `configs/releases/coenergy_m4_release_v002_proposed.json` (**NON ACTIVÉE** ; manifeste historique `coenergy_m4_release_v001.json` intact). La provenance Git est limitée (`git_available=false`, `git_dirty=unknown`). Ce statut n'est pas `PASS` et reste donc bloquant pour la règle stricte G02–G15 `PASS`.
- **G07 `FAIL`** : le mécanisme officiel de déverrouillage est absent (`P14_ACCESS_IMPLEMENTED=false`) ; le garde P14 refuse systématiquement tout accès test, même avec un payload d'autorisation. Aucun contournement n'a été tenté.
- **G10 `BLOCKED`** : l'autorisation conditionnelle ne peut pas être validée tant que les conditions ne sont pas toutes satisfaites.
- **G15 `NOT_EXECUTED`** : aucun batch 35–40 n'a été ouvert, aucune métrique finale ni Mission 2 finale n'a été calculée. Rapport de blocage : `docs/reports/release/final_test_report_m4.md`.

G12 et G14 sont `PASS` après provisionnement de la stack Jupyter réelle dans l'environnement UV et exécution des notebooks avec un véritable kernel `ipykernel` (`assessment` 16 sections, `release` 6 sections). Aucun statut n'a été artificiellement requalifié en `PASS` ; G05 `PASS_WITH_WARNINGS` reste explicitement non conforme à la règle stricte G02–G15 `PASS`.

## 2. Hashes de référence au moment de l'évaluation

| Artefact | SHA-256 / hash |
|---|---|
| Verrou `configs/final_protocol.lock.json` | `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` |
| Split `configs/splits/internal_v001.json` (fichier) | `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6` |
| Split (hash manifeste canonique) | `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5` |
| Checkpoint M4 `best_model.pt` | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` |
| Prédictions internes M4 `validation_predictions.csv` | `72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b` |
| Normalisation M4 (hash canonique) | `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28` |
| Manifeste de gel release M4 | `337d276217a18f9d399f0b8e3dcf54292a295a6cafe4d086b4febe23aa051894` |
| Notebook assessment final (16 sections) | `187b2b3e64af28ed716933004b749b8c2a42ae3f511db7ca8d86f6479dc67983` |
| Notebook release Kaggle M4 | `9e61456b788062e012710a340c19de44ff4a78707a86cc0a47210122d55639fe` |

## 3. Ce qui a été fait / n'a pas été fait

**Fait** : audits en lecture seule, vérification des artefacts M4, recalcul des métriques internes, création du manifeste de gel, smoke test synthétique déterministe, évaluation formelle G01–G15, création des notebooks release/assessment et de la documentation associée, audit des architectures/contrats/paramètres M0–M5, réconciliation des preuves MLflow archivées, provisionnement de la stack Jupyter UV et exécution réelle des notebooks avec kernel `ipykernel`.

**Non fait (interdit à ce stade ou hors périmètre)** : ouverture/listage/lecture/hash des batches 35–40 ; déclenchement de l'autorisation conditionnelle ; réentraînement, recalibrage, seuil post-hoc, nouveau seed, campagne GPU, Optuna ; modification du verrou, du split, du garde ou des artefacts/manifestes historiques ; commit, push, staging ou suppression. `uv lock`/`uv sync` n'ont été exécutés que pour ajouter la stack Jupyter requise et préserver les extras, sans modifier le verrou de protocole.

## 4. Actions requises avant tout accès test

1. Finaliser G05 par une décision humaine explicite : approuver et activer formellement la correction du manifeste (`configs/releases/coenergy_m4_release_v002_proposed.json`, actuellement NON ACTIVÉE) ou fournir un autre candidat conforme au protocole, sans altérer le verrou ni les faits historiques et sans conversion silencieuse de `PASS_WITH_WARNINGS` en `PASS`. Voir `docs/reports/finalization/m4_identity_reconciliation.md/.json`.
2. Implémenter et tester G07 : mécanisme officiel de déverrouillage sûr, distinct du garde d'entraînement, journalisé, à sortie unique, sans modifier les garanties historiques.
3. Réévaluer G01–G15 ; déclencher `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` uniquement si toutes les conditions sont satisfaites.
4. Exécuter alors un seul passage sur 35–40, sans réentraînement/réglage, produire métriques, contrôles physiques, Mission 2 finale, manifestes et rapports séparés.
5. Mettre à jour le notebook d'assessment et le rapport final avec les résultats réels ; passer le statut d'intégration à `REPORT_INTEGRATION_COMPLETE` seulement après exécution réelle.

## 5. Livrables associés

- `docs/reports/release/pre_release_audit.md/.json`
- `docs/reports/release/gates_g01_g15.md/.json`
- `docs/reports/release/authorization_status.md/.json`
- `docs/reports/release/final_test_report_m4.md`
- `configs/releases/coenergy_m4_release_v001.json`
- `reports/release/coenergy_m4_release_v001/smoke_test.json`
- `notebooks/release/coenergy_m4_final_test_kaggle.ipynb`
- `notebooks/assessment_coenergy_final.ipynb`
