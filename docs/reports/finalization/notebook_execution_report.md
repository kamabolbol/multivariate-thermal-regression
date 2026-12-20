# Rapport d'exécution du notebook 13 — rapport scientifique final CoEnergy

> **Note de traçabilité (mise à jour 2026-12-20)** : ce rapport documente l'exécution historique du notebook 13 le 2026-12-19 via le runner Python `scripts/execute_notebook.py`, à une date où la stack Jupyter était absente. Depuis, le groupe `notebook` a été provisionné dans l'environnement UV et les notebooks finaux `assessment_coenergy_final.ipynb` (16 sections) et `release/coenergy_m4_final_test_kaggle.ipynb` sont exécutés avec un véritable kernel Jupyter (`scripts/execute_notebook_kernel.py`). Les faits historiques ci-dessous sont conservés sans réécriture.

**Notebook** : `notebooks/kaggle_preparation/13_coenergy_final_comparison_report.ipynb`
**Rapport machine** : `docs/reports/finalization/notebook_execution_report.json` (SHA-256 `417ff16218721ded444e5c19e4514a409e31ae28eec764c6bf542ae73f002190`)
**Statut** : **`COMPLETED`** — `16/16` cellules code exécutées sans erreur, sorties enregistrées dans le notebook.

## 1. Contrainte d'environnement et méthode retenue

L'audit de `.venv` a confirmé l'absence de la stack Jupyter : `nbformat`, `nbclient`, `nbconvert`, `ipykernel`, `jupyter_client`, `jupyter_core`, `ipython`, `traitlets` sont absents (`importlib.util.find_spec` retourne `None` pour chacun). Aucune installation de dépendance n'a été faite (`uv sync`/`uv lock` non exécutés), conformément à la consigne de ne pas modifier l'environnement sans nécessité démontrée.

**Mécanisme équivalent retenu** : `scripts/execute_notebook.py` (Python 3.12.15, `.venv/bin/python`), runner minimal qui :

1. lit le notebook JSON `nbformat 4` et valide sa structure ;
2. exécute séquentiellement les cellules `code` dans un espace de noms partagé dans le processus `.venv` ;
3. capture `stdout`, `stderr`, le résultat d'expression finale (`execute_result`) et les erreurs/tracebacks ;
4. renseigne `execution_count` et `outputs` dans chaque cellule code ;
5. force `MPLBACKEND=Agg` si non défini et sauvegarde le notebook de façon atomique (`os.replace`) ;
6. écrit un rapport JSON d'exécution optionnel (`--report`) ;
7. code de sortie `0` si toutes les cellules code réussissent, `1` si au moins une échoue, `2` si précondition/JSON invalide.

**Limites explicites** : ce runner n'est pas un kernel Jupyter complet (pas de widgets, magics, `display` riche, exécution asynchrone, ni de gestion d'un kernel séparé). Il couvre les cellules Python standards du notebook 13 ; l'absence de kernel externe est consignée dans le rapport (`no_kernel_external=true`). Le notebook n'utilise ni magics ni affichage riche.

## 2. Exécution réelle

| Élément | Valeur |
|---|---|
| Commande d'exécution | `.venv/bin/python scripts/execute_notebook.py --notebook notebooks/kaggle_preparation/13_coenergy_final_comparison_report.ipynb --report docs/reports/finalization/notebook_execution_report.json` |
| Validation préalable | `.venv/bin/python scripts/execute_notebook.py --notebook notebooks/kaggle_preparation/13_coenergy_final_comparison_report.ipynb --dry-run` (`n_code_cells=16`, JSON valide) |
| Date d'exécution | `2026-12-19T23:07:53+00:00` |
| Durée | `3.581 s` |
| Cellules totales | `33` (17 markdown + 16 code) |
| Cellules code exécutées avec succès | **`16 / 16`** (`execution_count` `1..16`) |
| Erreurs | `0` |
| Cellules code sans sortie | `0` |
| SHA-256 avant exécution (notebook réécrit, non exécuté) | `d5a7746f58f46bf89a69aa98333029b92da86e1a673762834da7a51b9903614d` |
| SHA-256 après exécution (notebook final avec sorties) | `56d58a1a85eb093d56970f104f0f2b98f7dd95720cd706e8cfe385fed8d947b0` |
| Taille finale | `90109` octets |
| Runner | `scripts/execute_notebook.py` (SHA-256 à vérifier dans `deliverables_manifest.json`) |

Métadonnées enregistrées dans le notebook (`metadata.coenergy_execution`) : moteur `scripts/execute_notebook.py`, Python `3.12.15`, exécutable `.venv/bin/python`, `n_code_cells=16`, `n_executed_ok=16`, `n_errors=0`, `status=COMPLETED`.

## 3. Contenu du notebook et contrôles exécutés

Notebook autonome en français, structuré en **11 sections** :

1. Cadre, périmètre et sources — découverte du dépôt sans chemin codé en dur (variable `COENERGY_PROJECT_ROOT` ou racine via `coenergy`), vérification de l'existence des sources, périmètre validation interne 1–28.
2. Règle de sélection officielle par cible — `default_selection_rule()`/`validate_selection_rule()`, 6 cibles, aucun score global unique, `historical_29_34_used_for_selection=false`, `test_used=false`.
3. Verrou de protocole final et intégrité — `check_protocol_lock`, hashes du verrou (`7c4224b6…`) et du split (`f25df013…`, hash canonique `c3f6d56e…`), `test_access_authorized=false`, `selected_candidate=null`, `release_run_ids=[]`.
4. Inventaire des runs M0–M5 et environnements réels — 6 runs `VERIFIED`, M0/M1 `local_cpu`, M2–M5 `kaggle_gpu`, `test_used=false`.
5. Comparaison descriptive par cible M0–M5 — lecture de `reports/final_comparison/final_comparison.json`, tableaux MAE/RMSE/R²/biais/NMBE, tous `eligible_for_selection=false`.
6. Mission 2 complète — provenance M3 GRU, vérification des SHA des 30 fichiers du manifeste `mission2_complete_v001`, audit provenance (`PASS_WITH_WARNINGS`), recalcul indépendant des métriques depuis la table Parquet (tolérance `1e-9`), analyses A–J, figures.
7. Explicabilité p29 v2 — 27 tentatives / 24 succès / 3 échecs `shap_deep` (`background requis`), 1 152 lignes d'attribution lues depuis `attribution_summary.csv`, stabilité IG exacte `max_abs_diff=0.0`.
8. Reproductibilité, tests et environnements — branche/HEAD, environnements local/Kaggle/p29 v1, rapport de tests historique, statut global des phases, commandes, absence de modules Jupyter.
9. Limites, interdictions et statut du test final — tableau explicite `BLOCKED`/`INTERDIT_SELECTION`/`NON_EXECUTEE`/`WARNING`/`LIMITE`.
10. Synthèse des domaines et statuts — tableau domaines/statut/preuve/limitation.
11. Conclusion et prochaines étapes — verrou fermé, résultats internes uniquement, décision humaine requise, pas d'Optuna/réentraînement.

**Vérification post-exécution** :

- `execution_count` séquentiel `1..16` pour les 16 cellules code ;
- aucune cellule code sans sortie ; aucune sortie de type `error` ;
- recherche de marqueurs de remplissage (`TODO`, `à renseigner`, `placeholder`, `XXX`, `NotImplemented`) : aucun trouvé ;
- toutes les valeurs affichées proviennent de lectures JSON/CSV/Parquet réelles de `reports/` ou de recalculs avec assertions ; aucune valeur fabriquée ;
- les cellules ont échoué une première fois sur une assertion de type `manifest["constraints"].items()` (le format réel est un dictionnaire de clés/valeurs, pas une liste de tuples) ; le code du notebook a été corrigé puis l'exécution complète a réussi (`16/16`). Le notebook exécuté reflète la version finale.

## 4. Reproductibilité

Pour ré-exécuter intégralement le notebook dans l'environnement du projet :

```bash
.venv/bin/python scripts/execute_notebook.py \
  --notebook notebooks/kaggle_preparation/13_coenergy_final_comparison_report.ipynb \
  --report docs/reports/finalization/notebook_execution_report.json
```

Le runner réécrit le notebook de manière atomique et remplit les sorties ; il ne lit lui-même aucun batch. Les lectures du notebook sont limitées à `configs/final_protocol.lock.json`, `configs/splits/internal_v001.json`, aux rapports JSON/CSV/Parquet internes listés dans la section 1 et aux PNG de `mission2_complete_v001/figures/` (noms vérifiés). Aucun accès réseau, aucun réentraînement, aucun accès aux batches 35–40.
