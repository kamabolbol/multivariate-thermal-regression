# Limites et perspectives — index court

> Index de synthèse. Le détail des preuves et réserves se trouve dans les rapports canoniques existants.

## Limites scientifiques

1. **Validation indépendante absente** : les résultats disponibles sont internes (validation 1–28) ; le test 35–40 est verrouillé et non exécuté (`NOT_EXECUTED_BLOCKED`), la release M4 est `BLOCKED`.
2. **Split interne** : `row_random` 90/10 seed 42 sur batches 1–28 ; la clé `(batch_id, row)` n'est pas un identifiant scientifique officiel d'indépendance entre simulations, bâtiments, scénarios ou familles.
3. **Identifiabilité et colinéarité** : `HLC_mit` moins identifiable que `HLC_ext` ; colinéarité forte des features de sollicitation.
4. **Biais et robustesse** : biais négatifs interne sur `HLC` et constantes de temps ; robustesse inter-batch interne non substitutive d'une validation externe.
5. **Explicabilité partielle** : 3 échecs `shap_deep` documentés et non contournés ; attribution `HLC` dérivée ; aucune inférence causale.
6. **Campagnes non exécutées** : Optuna `BLOCKED_GPU_QUOTA_AND_BUDGET` / `ABANDONED_OUT_OF_SCOPE` ; multi-seeds et Deep Ensemble non exécutés/bloqués.
7. **Réconciliation M4** : G05 `PASS_WITH_WARNINGS` non `PASS` strict ; proposition de correction `configs/releases/coenergy_m4_release_v002_proposed.json` non activée ; G07 `FAIL` (`P14_ACCESS_IMPLEMENTED=false`).
8. **Dette de formatage** : 70 fichiers historiques ne satisfont pas `ruff format --check` ; formatage préservé sans diff massif.
9. **Publication** : dépôt privé, droits et licence non tranchés ; données sources, preuves brutes volumineuses et chemins locaux historiques exclus ou à assainir avant toute publication.

## Perspectives

- Décision humaine explicite sur G05 (activation ou non de la proposition `v002`, ou autre candidat conforme) sans altérer le verrou ni les faits historiques.
- Implémentation et test du mécanisme officiel de déverrouillage sûr (G07), distinct du garde d'entraînement, journalisé et à passage unique.
- Réévaluation complète G01–G15 et déclenchement d'une autorisation uniquement si toutes les conditions sont satisfaites ; exécution unique du test 35–40 sans réentraînement ni réglage post-hoc.
- Gouvernance GitHub : décision licence/droits, périmètre de publication privée, staging explicite après validation, nettoyage contrôlé des chemins locaux et preuves brutes.
- Recherche future : multi-seeds, Deep Ensemble, Optuna uniquement dans un nouveau cadre budgétaire et protocole pré-enregistré.

## Références canoniques

- [`scientific_methodology.md`](scientific_methodology.md)
- [`model_card.md`](model_card.md)
- [`reports/finalization/scientific_audit.md`](reports/finalization/scientific_audit.md)
- [`reports/finalization/final_project_status.md`](reports/finalization/final_project_status.md)
- [`reports/release/gates_g01_g15.md`](reports/release/gates_g01_g15.md)
- [`reports/release/final_test_report_m4.md`](reports/release/final_test_report_m4.md)
- [`reports/github_preparation/github_final_status.md`](reports/github_preparation/github_final_status.md)
