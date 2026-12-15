# Résumé exécutif — Audit global CoEnergy

> Audit indépendant, en lecture seule, réalisé le 2026-12-15.
> Périmètre : données → features → preprocessing → modèles → MLflow → CQAF →
> tests/CI-CD → reproductibilité → industrialisation.
> Aucun entraînement relancé, aucun `.pt` modifié, aucun batch 35–40 accédé.
> Seul ajout : `reports/global_audit/`.

## En une phrase

CoEnergy est un **socle ML pré-industriel rigoureux** (ingénierie ≈ 8/10) dont
la **preuve scientifique reste partielle** (≈ 5,5/10) et dont les **garde-fous
qualité et MLOps ne sont pas encore opérationnels** (CQAF non branché, CD non
exécutée), malgré une baseline M0/M1 complète et vérifiée.

## Chiffres clés vérifiés

| Indicateur | Valeur |
|---|---|
| Batchs / simulations | 40 listés, 34 inspectés, 1 700 000 simulations |
| Features | 30 (`features_30_v002`), 0 NaN/Inf/constante |
| Tests | 294 locaux, 0 échec ; 275 + 19 skipped en clone propre |
| CI | Ruff OK, 118 fichiers ; `ci_checks` configs/imports/integrity OK |
| M1 | best epoch 99, `best_val_loss=1.173206`, 66 métriques |
| M1 vs M0 | meilleur sur 6/6 cibles ; R² 0,0686–0,5284 |
| Cohérence physique | 1,53e-5 au niveau modèle (`ok=true`) |
| CQAF | 92 règles, 66 obligatoires ; inspection M1 → `FAIL` (faux positif) |
| Hashes | dataset, normalisation, métriques, checkpoint : tous concordants |
| Baseline | gelée, mais produite sur arbre sale (`git_dirty=true`) |

## Scores de maturité (moyenne 6,55/10)

| Domaine | /10 |
|---|---:|
| Software Engineering | 8,0 |
| Data Engineering | 7,5 |
| Data Quality | 7,2 |
| CI/CD | 7,0 |
| CQAF | 6,9 |
| Preprocessing | 6,8 |
| Reproducibility | 6,6 |
| Machine Learning | 6,4 |
| MLOps | 6,2 |
| Feature Engineering | 6,0 |
| Scientific Validation | 5,5 |
| Industrialization Readiness | 4,5 |

## Ce qui est réellement acquis

- Une chaîne complète et testée : ingestion validée, features matérialisées,
  split verrouillé, entraînement, évaluation 66 métriques, tracking MLflow.
- Une baseline M0/M1 gelée, avec hashes et non-régression à delta 0,0.
- Une architecture propre : 0 cycle d'import, frontières testées, scripts
  minces.
- Une CI verte et une CD configurée (manuelle).
- Un CQAF substantiel (92 règles) — un actif, pas encore un contrôle.

## Les cinq problèmes majeurs

1. **CQAF non opérationnel** : aucune porte n'est exécutée ; `make quality`
   sort en erreur ; la CI ne l'appelle pas.
2. **Preuve scientifique insuffisante pour M2** : features peu corrélées aux
   cibles (`|r| max ≈ 0,089`), R² faible, un seul seed.
3. **Baseline non reconstruisible depuis un commit** : run produit sur arbre
   sale (80 fichiers), avant le commit de gel.
4. **Faux positifs CQAF** : `ML-008`/`ML-009` échouent à cause du CSV en
   `:.6g`, alors que le modèle est cohérent à 1,53e-5.
5. **Chaîne MLOps non prouvée** : validation MLflow distante `skipped`, CD
   jamais exécutée, branche `main` absente du remote.

## Cinq actions prioritaires

1. **Re-geler depuis un commit propre** et mettre à jour le manifeste
   (`git_dirty=false`).
2. **Brancher le CQAF** : corriger `make quality`, appeler la porte après
   entraînement et en CI.
3. **Corriger la précision des prédictions sérialisées et calibrer les seuils**
   CQAF.
4. **Mesurer le plafond d'information et la robustesse** (mutual information,
   ablations, 3–5 seeds) avant M2.
5. **Exécuter la chaîne MLOps distante** (secret MLflow, dry-run CD staging,
   `main`) et rafraîchir la documentation obsolète.

## Recommandation

Ne pas engager M2 immédiatement. D'abord **P0** (vérité de la référence,
qualité opérationnelle), puis **P1.1–P1.3** (plafond d'information, robustesse,
décision M2). Si M2 est justifié, l'implémenter avec une hypothèse explicite et
une comparaison à budget comparable. Réserver le test 35–40 à une évaluation
finale unique, pré-enregistrée.

## Livrables

| Fichier | Contenu |
|---|---|
| `executive_summary.md` | Ce résumé |
| `global_diagnostic.md` | Diagnostic complet et réponses aux 6 questions |
| `technical_audit.md` | Audit technique par domaine |
| `scientific_audit.md` | Audit scientifique et menaces à la validité |
| `maturity_matrix.csv` | 12 domaines, scores et statuts |
| `risk_register.csv` | 18 risques classés et priorisés |
| `architecture_current.md` | Architecture réelle et écarts documentation |
| `roadmap.md` | Plan P0–P3 avec critères d'acceptation |
| `evidence_inventory.md` | Preuves, commandes et résultats |
