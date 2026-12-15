# Roadmap P0–P3 — CoEnergy

> Priorisation fondée sur les risques et les preuves de l'audit. Chaque action
> est bornée par un résultat attendu et un critère d'acceptation vérifiable.
> Aucune technologie n'est recommandée sans besoin démontré : pas d'Airflow, pas
> de Streamlit, pas de calcul distribué à ce stade.

## Vue d'ensemble

| Priorité | Thème | Objectif | Dépendances |
|---|---|---|---|
| P0 | Vérité de la référence | Rendre la baseline reconstruisible et les portes qualité opérationnelles | — |
| P1 | Preuve scientifique | Mesurer le plafond d'information, robustesse, décision M2 | P0 |
| P2 | Industrialisation contrôlée | Test set unique, monitoring, typage, documentation | P1 |
| P3 | Confort et extensions | Nettoyage, profilage, packaging si besoin démontré | P2 |

---

## P0 — Rétablir la vérité de la référence et brancher la qualité

### P0.1 — Geler l'état de code exact de la baseline

- **Objectif** : rendre M0/M1 reconstruisibles depuis un commit.
- **Problème** : le run de référence a été produit sur un arbre sale
  (`git_dirty=true`, 80 fichiers, commit `6734a17`), avant le commit de gel.
- **Fichiers** : `configs/baseline_reference.json`, `reports/<run_id>/lineage.json`,
  `scripts/freeze_reference.py`, `JOURNAL.md`.
- **Dépendances** : aucune.
- **Résultat attendu** : un commit propre contenant le code exact, et un
  manifeste de référence qui pointe ce commit avec `git_dirty=false`.
- **Critère d'acceptation** : `git status --porcelain` vide ; `git_commit` du
  manifeste = HEAD ; `scripts/ci_checks.py manifest` OK ; re-exécution M1
  (ou vérification que le code au commit produit les mêmes artefacts) avec
  `git_dirty=false`.
- **Complexité** : faible (1–2 h), mais re-exécution GPU coûteuse si exigée.

### P0.2 — Rendre `make quality` et la porte CQAF opérationnelles

- **Objectif** : exécuter réellement le CQAF et bloquer une étape sur `FAIL`
  obligatoire.
- **Problème** : `make quality` retourne `exit 2` (sous-commande requise) ;
  aucun script d'entraînement ni workflow CI n'appelle le CQAF.
- **Fichiers** : `Makefile`, `.github/workflows/ci.yml`,
  `src/coenergy/quality/cli.py`, `scripts/train_mlp.py`,
  `scripts/train_baseline.py`.
- **Dépendances** : P0.3 (faux positifs).
- **Résultat attendu** : `make quality` exécute une inspection pertinente ;
  la CI lance au moins `cqaf rules` + une inspection modèle sur les artefacts
  disponibles ; la porte est appelée après entraînement.
- **Critère d'acceptation** : `make quality` exit 0 sur un état sain ; un run
  volontairement invalide (métrique manquante) produit un `FAIL` bloquant ;
  logs CI visibles.
- **Complexité** : moyenne (0,5–1 j).

### P0.3 — Corriger les faux positifs physiques du CQAF

- **Objectif** : aligner la précision des preuves sérialisées avec les seuils.
- **Problème** : les CSV sont écrits en `:.6g` ; `ML-008`/`ML-009` échouent sur
  un modèle cohérent à 1,53e-5.
- **Fichiers** : `src/coenergy/evaluation/residuals.py`,
  `src/coenergy/quality/inspectors/model.py`, `configs/quality.yaml`.
- **Dépendances** : aucune.
- **Résultat attendu** : prédictions exportées en précision suffisante
  (`float64`/`17g`) et/ou règles physiques évaluées avant sérialisation ;
  `ML-008`/`ML-009` PASS sur M1.
- **Critère d'acceptation** : inspection M1 → `PASS` (ou `WARNING` justifié),
  aucun `FAIL` physique ; test de non-régression ajouté.
- **Complexité** : faible (0,5 j).

### P0.4 — Calibrer et documenter les seuils CQAF

- **Objectif** : transformer des seuils provisoires en seuils défendables.
- **Problème** : `max_p99_*`, `max_residual_std_*`, `min_r2`,
  `physical_violation_*` ne sont pas calibrés sur M0/M1.
- **Fichiers** : `configs/quality.yaml`, `reports/`.
- **Dépendances** : P0.3.
- **Résultat attendu** : M0 = plancher, M1 = référence ; chaque seuil a une
  justification mesurée et une date.
- **Critère d'acceptation** : `configs/quality.yaml` sans mention `provisional`
  non justifiée ; tableau seuil/valeur/preuve dans le rapport.
- **Complexité** : moyenne (0,5 j).

---

## P1 — Établir la preuve scientifique

### P1.1 — Mesurer le plafond d'information des 30 features

- **Objectif** : savoir si M2 peut battre M1 avec les mêmes entrées.
- **Problème** : corrélation linéaire max `|r| ≈ 0,089` ; R² M1 faible.
- **Fichiers** : `src/coenergy/features/`, `reports/sprint2/`,
  nouveau script d'analyse (`scripts/analyze_features.py`).
- **Dépendances** : P0.
- **Résultat attendu** : mutual information par cible, ablations par famille,
  baseline non linéaire (ex. gradient boosting) sur les mêmes splits.
- **Critère d'acceptation** : rapport avec plafond estimé par cible et décision
  explicite : M2 justifié ou non.
- **Complexité** : moyenne (1–2 j).

### P1.2 — Étude multi-seed et incertitude

- **Objectif** : quantifier la variabilité des résultats.
- **Problème** : un seul seed (42), aucune barre d'erreur.
- **Fichiers** : `configs/training.yaml`, `src/coenergy/training/seeding.py`,
  scripts d'expérience.
- **Dépendances** : P0.1.
- **Résultat attendu** : 3–5 seeds M0/M1, moyenne ± écart-type, comparaison
  appariée par cible.
- **Critère d'acceptation** : tableau multi-seed ; conclusion sur la robustesse
  du gain M0→M1.
- **Complexité** : moyenne (coût GPU).

### P1.3 — Décider et implémenter M2 avec hypothèse explicite

- **Objectif** : ajouter de l'information, pas seulement de la profondeur.
- **Problème** : M2–M4 déclarés non implémentés ; aucun besoin démontré.
- **Fichiers** : `configs/model_registry.toml`, `src/coenergy/models/`,
  `scripts/train_mlp.py` (ou script dédié).
- **Dépendances** : P1.1, P1.2.
- **Résultat attendu** : une hypothèse testable (ex. séries brutes), un modèle
  1D léger, comparaison à budget comparable.
- **Critère d'acceptation** : M2 ≥ M1 sur au moins les cibles ciblées, avec
  preuve statistique ; sinon M2 rejeté et documenté.
- **Complexité** : élevée (3–5 j + GPU).

### P1.4 — Prouver la chaîne MLOps distante

- **Objectif** : exécuter réellement validation MLflow et CD.
- **Problème** : secret absent, job `skipped`, CD jamais exécutée.
- **Fichiers** : `.github/workflows/ml-validation.yml`, `cd.yml`,
  `scripts/verify_mlflow_reference.py`, `scripts/verify_release.py`.
- **Dépendances** : P0.1.
- **Résultat attendu** : secret configuré ; job MLflow vert ; dry-run CD staging
  produisant un bundle ; approbation production configurée.
- **Critère d'acceptation** : rapports de run GitHub liés dans `reports/` ;
  bundle vérifié ; aucune publication implicite.
- **Complexité** : moyenne (0,5–1 j + configuration GitHub).

### P1.5 — Rafraîchir la documentation pour refléter l'état réel

- **Objectif** : éliminer les affirmations contredites par le code.
- **Problème** : `docs/cqaf.md` et le rapport CQAF déclarent « CI: NOT FOUND »,
  « aucun modèle réel ».
- **Fichiers** : `docs/cqaf.md`, `reports/cqaf_implementation_2026-12-11.md`,
  `docs/architecture.md`, `docs/reproducibility.md`.
- **Dépendances** : P0.
- **Résultat attendu** : documentation datée, avec statuts et preuves.
- **Critère d'acceptation** : aucun « NOT FOUND » obsolète ; chaque statut est
  vérifiable.
- **Complexité** : faible (0,5 j).

---

## P2 — Industrialisation contrôlée

### P2.1 — Protocole d'évaluation test unique

- **Objectif** : produire une estimation de généralisation non biaisée.
- **Problème** : test 35–40 jamais évalué ; aucune règle d'usage.
- **Fichiers** : `src/coenergy/data/schema.py`, script d'évaluation finale,
  `docs/reproducibility.md`.
- **Dépendances** : P1.3.
- **Résultat attendu** : protocole pré-enregistré (modèle, métriques, seuils),
  exécution unique, rapport scellé.
- **Critère d'acceptation** : un seul rapport test, horodaté, avec hash des
  prédictions ; aucune réutilisation pour sélectionner un modèle.
- **Complexité** : moyenne (0,5 j + décision).

### P2.2 — Typage statique et couverture

- **Objectif** : prévenir les régressions de contrat.
- **Problème** : aucun mypy/pyright, aucune couverture.
- **Fichiers** : `pyproject.toml`, `.github/workflows/ci.yml`.
- **Dépendances** : P0.2.
- **Résultat attendu** : typage progressif sur `data`, `features`,
  `evaluation` ; seuil de couverture sur les modules critiques.
- **Critère d'acceptation** : CI bloque sur erreur de typage ; couverture
  mesurée et publiée.
- **Complexité** : moyenne (1–2 j).

### P2.3 — Surveillance de dérive et contrats de données

- **Objectif** : détecter une distribution qui change avant l'inférence.
- **Problème** : dérive mesurée une fois, non surveillée.
- **Fichiers** : `coenergy.features.quality`, `configs/quality.yaml`,
  `coenergy.quality.inspectors.data`.
- **Dépendances** : P0.4.
- **Résultat attendu** : rapport de dérive récurrent, seuils `|z|`, alerte.
- **Critère d'acceptation** : seuil défini, testé sur batchs historiques ;
  aucune fausse alerte sur le train.
- **Complexité** : moyenne (1 j).

### P2.4 — Nettoyer le store MLflow et la stratégie de branches

- **Objectif** : supprimer le bruit opérationnel.
- **Problème** : `mlruns/1` corrompu ; `main` absente du remote.
- **Fichiers** : `mlruns/1/` (action utilisateur), workflows, documentation.
- **Dépendances** : aucune.
- **Résultat attendu** : store sans expérience malformée ; branche
  d'intégration unique et documentée.
- **Critère d'acceptation** : `search_experiments` sans warning ; workflows
  déclenchés sur la branche réelle.
- **Complexité** : faible.

---

## P3 — Confort et extensions

### P3.1 — Nettoyage de l'espace de travail

- **Objectif** : éviter les commits accidentels.
- **Problème** : `plannn` non suivi.
- **Fichiers** : `.gitignore`.
- **Résultat attendu / acceptation** : `git status` propre.
- **Complexité** : trivial.

### P3.2 — Profilage versionné

- **Objectif** : guider les optimisations par la mesure.
- **Problème** : aucun profil de référence archivé.
- **Fichiers** : `scripts/profile_training.py`, `reports/`.
- **Résultat attendu / acceptation** : profil CPU/GPU (temps/epoch, mémoire)
  attaché au run de référence.
- **Complexité** : faible.

### P3.3 — Packaging/serving **si** un besoin est démontré

- **Objectif** : ne pas construire une plateforme sans usage.
- **Problème** : aucun consommateur identifié.
- **Condition** : seulement après P2.1 et une demande explicite.
- **Résultat attendu / acceptation** : un contrat d'inférence minimal, testé,
  sans orchestrateur ni UI tant que le besoin n'est pas prouvé.
- **Complexité** : élevée, à ne pas engager prématurément.

---

## Séquencement recommandé

```
P0.1 ─┬─► P0.2 ─► P0.3 ─► P0.4
      ├─► P1.1 ─► P1.2 ─► P1.3 ─► P2.1
      ├─► P1.4
      └─► P1.5
P0.4 ─► P2.3
P0.2 ─► P2.2
```

Les actions P0 sont des prérequis : sans référence reconstruisible ni portes
qualité opérationnelles, toute amélioration ultérieure restera non prouvée.
