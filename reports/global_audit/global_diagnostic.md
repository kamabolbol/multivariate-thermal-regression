# Diagnostic global — CoEnergy

> Audit indépendant, en lecture seule, du dépôt au 2026-12-15 (HEAD `53c6023`,
> branche `baseline-reference`). Ce document agrège les preuves des autres
> livrables et répond aux questions imposées.

## 1. Niveau réel du projet

Le projet n'est **ni un prototype jetable, ni une plateforme industrielle**.
C'est une **chaîne ML supervisée de niveau pré-industriel**, avec :

- un socle logiciel solide (65 modules, frontières testées, 294 tests, Ruff,
  CI verte) ;
- des données et features matérialisées, versionnées par hash, sans fuite du
  test ;
- deux modèles exécutés (M0 moyenne, M1 MLP) et une baseline gelée ;
- un CQAF riche (92 règles) mais non opérationnel ;
- une CD configurée mais jamais exécutée ;
- une preuve scientifique limitée à la validation, avec un R² faible et
  hétérogène.

**Verdict** : maturité logicielle ≈ 8/10, maturité scientifique ≈ 5,5/10,
maturité MLOps ≈ 6/10, préparation industrielle ≈ 4,5/10. Le projet est
**crédible comme socle d'expérimentation rigoureux**, pas encore comme système
prédictif validé.

## 2. Acquis depuis le début

1. **Fondations reproductibles** : `pyproject.toml`, `uv.lock`, Python 3.12,
   structure `src/coenergy`, configuration centralisée.
2. **Contrat de données** : 40 batchs inventoriés, hash agrégé, splits
   verrouillés, validation physique par batch, manifeste diff-able.
3. **Feature engineering réel** : 30 features spécifiées, calculées,
   matérialisées en Parquet, contrôlées (0 NaN/Inf/constante).
4. **Baseline M0 et M1** : deux runs complets, 66 métriques, artefacts,
   checkpoints, tags de lignée.
5. **Gel de référence** : `configs/baseline_reference.json`, hashes vérifiés,
   non-régression 48 métriques à delta 0,0.
6. **Architecture refactorée** : 0 cycle d'import, responsabilités séparées,
   scripts minces.
7. **CI/CD** : CI et validation ML vertes, CD manuelle configurée, bundle de
   release testé localement.
8. **CQAF** : 92 règles, 7 inspecteurs, moteur, CLI, tests — un actif réel,
   même s'il reste à brancher.

## 3. Ce qui reste incomplet

| Élément | État | Preuve |
|---|---|---|
| CQAF dans le pipeline/CI | FAILED | `make quality` exit 2 ; aucun appel |
| Seuils CQAF | CONFIGURED non calibrés | `configs/quality.yaml` |
| Validation MLflow distante | NOT_VERIFIED | secret absent, job `skipped` |
| CD production | NOT_VERIFIED | jamais exécutée |
| Test set 35–40 | NOT_VERIFIED (verrouillé) | `test_used=false` |
| M2–M4 | PLANNED | `ModelNotImplementedError` |
| Reproducibilité depuis un commit | FAILED | run sale, `git_dirty=true` |
| Typage / couverture | PLANNED | absents |
| Monitoring / dérive | PLANNED | absent |
| Documentation CQAF | FAILED (obsolète) | « CI: NOT FOUND » |

## 4. La baseline M0/M1 est-elle protégée ?

**Oui sur les artefacts, non sur le code.**

- Protégée : manifeste gelé, hashes metrics/checkpoint/normalisation/dataset
  vérifiés, tags `reference`/`frozen_at`, non-régression 48 métriques à 0,0,
  batch 256 canonique, script de gel idempotent.
- Non protégée : le run a été produit sur un arbre sale à `6734a17` (80 fichiers
  modifiés), avant le commit de gel `c4ff627`. Le code exact n'est pas un
  commit. La baseline est donc **intègre en tant qu'artefact**, mais **pas
  reconstruisible à l'identique depuis Git**.

C'est le risque le plus structurant (R-03) : toute amélioration ultérieure sera
comparée à une référence dont la provenance code est partielle.

## 5. Le projet est-il prêt pour M2 ?

**Pas encore.** Trois conditions manquent :

1. **Sens scientifique** : les features sont linéairement très peu corrélées aux
   cibles (`|r| max ≈ 0,089`) et M1 plafonne à R² 0,53. Ajouter des couches sur
   les mêmes entrées risque de ne pas améliorer. Il faut d'abord mesurer le
   plafond d'information.
2. **Protocole de décision** : aucun critère a priori ne dit quand M2 est
   accepté (cibles, seuils, budget, test statistique).
3. **Robustesse** : un seul seed, pas d'intervalle de confiance, run de
   référence sale.

M2 est **souhaitable**, mais doit être précédé de P0.1 et P1.1–P1.3. Sinon on
produira un modèle plus complexe sans preuve de gain.

## 6. Les cinq problèmes majeurs

1. **R-01 — CQAF non opérationnel** : 92 règles, aucune porte exécutée ;
   `make quality` cassé ; CI sans CQAF. L'assurance qualité est déclarative.
2. **R-02 — Fondation scientifique insuffisante pour M2** : features peu
   informatives, R² faible, aucune étude du plafond ni de robustesse.
3. **R-03 — Baseline non reconstruisible depuis un commit** : run produit sur
   arbre sale (80 fichiers), `git_dirty=true`.
4. **R-06 — Faux positifs CQAF** : `ML-008`/`ML-009` échouent à cause du CSV en
   `:.6g` sur un modèle cohérent à 1,53e-5.
5. **R-05 — Chaîne MLOps non prouvée** : validation MLflow distante `skipped`,
   CD jamais exécutée, `main` absente du remote.

## 7. Les cinq actions prioritaires

1. **Committer l'état exact et re-geler la référence** (P0.1), avec
   `git_dirty=false` et manifeste mis à jour.
2. **Brancher le CQAF** : corriger `make quality`, appeler la porte après
   entraînement et en CI, rendre les règles obligatoires bloquantes (P0.2).
3. **Corriger la précision des preuves et calibrer les seuils** pour éliminer
   les faux positifs physiques (P0.3, P0.4).
4. **Mesurer le plafond d'information et la robustesse** (mutual information,
   ablations, 3–5 seeds) avant d'implémenter M2 (P1.1, P1.2).
5. **Exécuter réellement la chaîne MLOps distante** (secret MLflow, dry-run CD
   staging, `main`) et rafraîchir la documentation (P1.4, P1.5).

## 8. Matrice de maturité (synthèse)

| Domaine | Score /10 | Statut |
|---|---:|---|
| Data Engineering | 7,5 | IMPLEMENTED + TESTED + VALIDATED |
| Data Quality | 7,2 | IMPLEMENTED + TESTED + VALIDATED |
| Feature Engineering | 6,0 | IMPLEMENTED + TESTED + VALIDATED |
| Preprocessing | 6,8 | IMPLEMENTED + TESTED + VALIDATED |
| Machine Learning | 6,4 | IMPLEMENTED + TESTED + VALIDATED |
| Scientific Validation | 5,5 | IMPLEMENTED + TESTED + NOT_VERIFIED |
| MLOps | 6,2 | IMPLEMENTED + CONFIGURED + TESTED + NOT_VERIFIED |
| CQAF | 6,9 | IMPLEMENTED + TESTED + CONFIGURED + FAILED |
| Software Engineering | 8,0 | IMPLEMENTED + TESTED + VALIDATED |
| CI/CD | 7,0 | IMPLEMENTED + CONFIGURED + TESTED |
| Reproducibility | 6,6 | IMPLEMENTED + TESTED + NOT_VERIFIED |
| Industrialization Readiness | 4,5 | PLANNED + NOT_VERIFIED |

Moyenne simple : **6,55/10**. La dispersion est le vrai diagnostic : le socle
logiciel est en avance, la preuve scientifique et l'exploitation sont en retard.

## 9. Conclusion

Le projet a **réellement progressé** : il dispose désormais d'une chaîne
complète, testée, traçable, avec une baseline gelée et des garde-fous
scientifiques (splits, non-fuite, cohérence physique). Ce n'est pas une
déclaration : les artefacts, hashes, tests et runs le prouvent.

Mais il ne faut pas confondre :

- **documentation** et **implémentation** — le CQAF est documenté, pas branché ;
- **configuration** et **exécution** — la CD est configurée, pas exécutée ;
- **test réussi** et **validation scientifique** — 294 tests ne valident pas un
  modèle prédictif ;
- **checkpoint** et **reproductibilité démontrée** — le checkpoint est vérifié,
  le code exact ne l'est pas.

Le niveau réel est celui d'un **socle pré-industriel rigoureux**, prêt pour une
phase de **preuve scientifique** (P1), pas encore pour une phase
d'industrialisation. Les cinq actions P0/P1 ci-dessus sont les conditions
nécessaires pour que M2 et la suite aient un sens mesurable.
