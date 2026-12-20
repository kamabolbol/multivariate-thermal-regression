# Rapport de test final indépendant M4 — batches 35–40

> Copie de synthèse du rapport canonique `docs/reports/release/final_test_report_m4.md` (chemin attendu par le plan préspécifié).

- **Date (UTC)** : 2026-12-20
- **Release** : `coenergy_m4_release_v001`
- **Candidat** : `M4_CNNGru`, run `381c3194a2ab4888a0fabe1de1938e45`, checkpoint `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72`
- **Statut du test** : **`NOT_EXECUTED_BLOCKED`**
- **Statut release** : **`BLOCKED`**
- **Autorisation** : `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` **`NOT_GRANTED`** (`test_access_authorized=false`, `final_test_access_granted=false`)
- **Statut d'intégration rapport** : `REPORT_INTEGRATION_BLOCKED`
- **Accès batches 35–40 / `Batchs/`** : **aucun** (aucun listage, lecture, hash ni `stat`)

## 1. Constat

Le test final indépendant sur les batches `35, 36, 37, 38, 39, 40` **n'a pas été exécuté** et aucune métrique finale, aucun contrôle physique final et aucune analyse Mission 2 finale n'ont été calculés ou simulés. Les seuls résultats disponibles dans le dépôt restent les résultats **internes** de validation 1–28 (`internal_v001`).

## 2. Gates bloquantes

| Gate | Statut | Motif |
|---|---|---|
| G05 | `PASS_WITH_WARNINGS` | Identité historique M4 confirmée avec avertissements ; écart de libellé historique (`features_30_v002` / `HLC/Hb_ext/Hb_mit/...` vs séries brutes `(2,240)` / `HLC/HLC_mit/HLC_ext/...`) ; correction uniquement dans `configs/releases/coenergy_m4_release_v002_proposed.json` **NON ACTIVÉE**, manifeste v001 intact. Non `PASS` strict, donc bloquant. |
| G07 | `FAIL` | `P14_ACCESS_IMPLEMENTED=false` : aucun mécanisme officiel sûr de déverrouillage n'est implémenté/testé ; `require_test_access` refuse systématiquement (`FinalTestAccessError`), même avec un payload d'autorisation. |
| G10 | `BLOCKED` | L'autorisation conditionnelle exige G01 `PASS`/`PASS_WITH_WARNINGS` sans risque bloquant et G02–G15 tous `PASS` ; conditions non satisfaites. |
| G15 | `NOT_EXECUTED` | Le test indépendant et la Mission 2 finale n'ont pas été exécutés. |

Décompte G01–G15 : `11 PASS`, `1 PASS_WITH_WARNINGS` (G05), `1 FAIL` (G07), `1 BLOCKED` (G10), `1 NOT_EXECUTED` (G15). G12 et G14 sont `PASS` (stack Jupyter UV réelle, notebook assessment 16 sections exécuté avec kernel `ipykernel`).

## 3. Plan final préspécifié (inchangé, non exécuté)

Le plan reste défini dans `src/coenergy/evaluation/release_m4.py` et `docs/reports/release/pre_release_audit.json` :

- batches cibles : `35–40` ; volume attendu à vérifier réellement, jamais supposé acquis ;
- métriques globales, par cible, par batch et par batch/cible : MAE, RMSE, R², biais, NMBE, médiane de l'erreur absolue, quantiles p90/p95/p99, erreur absolue max, corrélation vérité/prédiction, ratio `σ_pred/σ_true` ;
- contrôles physiques : positivité des six cibles, identité `HLC = HLC_mit + HLC_ext`, valeurs finies, couverture 35–40, unicité `(batch_id,row)` ;
- Mission 2 finale A–J préspécifiée, descriptive (`causal_claim=false`), séparation stricte des populations interne et finale ;
- sorties prévues : `reports/final_test/coenergy_m4_release_v001`, `reports/final_test/mission2_m4_v001`, `docs/reports/release/final_test_report_m4.md` ;
- interdits : réentraînement, recalibrage, réglage de seuil post-hoc, sélection post-test, fusion interne/final dans une métrique unique, écrasement de l'historique.

## 4. Conditions de levée du blocage

1. Décision humaine explicite sur G05 : activer formellement le manifeste corrigé proposé `v002_proposed` ou fournir un autre candidat conforme, sans altérer le verrou ni les faits historiques.
2. Implémenter et tester le mécanisme officiel de déverrouillage sûr (G07), distinct du garde d'entraînement, journalisé et à passage unique.
3. Réévaluer formellement G01–G15 et déclencher l'autorisation conditionnelle uniquement si toutes les conditions sont satisfaites.
4. Exécuter un seul passage sur 35–40, produire les artefacts, manifestes et rapports séparés, puis mettre à jour le notebook d'assessment et le statut d'intégration (`REPORT_INTEGRATION_COMPLETE`) uniquement avec des résultats réels.

Aucune publication Git (staging/commit/push) n'a été effectuée ; toute publication exige une validation humaine explicite.
