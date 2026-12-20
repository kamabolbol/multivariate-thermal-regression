# Protocole final CoEnergy — comparaison multi-cibles et gel (P13)

- Version : `coenergy_final_v001`
- Date de rédaction : 2026-12-16
- Statut : **règle de sélection et verrou prêts ; candidat final non encore désigné**
  (`selected_candidate = null`, `test_access_authorized = false`).
- Références : `configs/final_protocol.lock.json`, `src/coenergy/evaluation/final_comparison.py`.

## 1. Périmètre des données

| Batches | Usage autorisé | Sélection / optimisation |
|---|---|---|
| 1–28 | Train + validation interne via `configs/splits/internal_v001.json` | **Oui**, validation interne uniquement |
| 29–34 | Comparaison historique **descriptive** uniquement (M2 30E/100E) | **Non, jamais** |
| 35–40 | Aucun accès, listing, lecture ou statistique avant P14 | **Non, jamais** |

Le test 35–40 n'est ni chargé ni évoqué par un quelconque résultat avant une
autorisation humaine nominative distincte en P14. Le verrou P13 conserve
`test_access_authorized=false` et `historical_29_34_for_selection=false`.

## 2. Critères de comparaison (par cible, jamais de R² global unique)

Les six cibles (`HLC`, `HLC_mit`, `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`) sont
évaluées et classées **cible par cible**. Aucun score agrégé de type « R²
global unique » n'est calculé ni utilisé pour choisir un modèle.

Règle de classement déterministe appliquée à chaque cible sur la validation
interne 1–28 :

1. **Primaire** : `mae_<cible>` croissant (erreur absolue moyenne en unité
   physique de la cible) ;
2. **Secondaire 1** : `rmse_<cible>` croissant ;
3. **Secondaire 2** : `|nmbe_<cible>|` croissant (biais relatif normalisé,
   convention `NMBE = 100·Σ(true-pred)/Σ(true)`) ;
4. **Secondaire 3** : `r2_<cible>` décroissant (descriptif, jamais primaire) ;
5. **Départage final** : identifiant de candidat par ordre lexicographique
   croissant.

Les métriques physiques et de calibration (`hlc_consistency`,
`hlc_residual_max_abs`, `pct_positive_<cible>`, queues/déciles) sont rapportées
en regard et ne peuvent pas être masquées par un gain moyen. Le coût
(paramètres, durée par epoch, mémoire/VRAM) et les intervalles de dispersion
inter-seeds sont documentés séparément.

La règle est déclarée dans le verrou sous
`selection_rule` avec `scope=per_target`,
`forbid_single_global_score=true`, `selection_split=internal_validation_1_28`.
Toute proposition de score global unique est rejetée par validation.

## 3. Candidats et éligibilité

- Sont éligibles à la sélection les modèles entraînés et évalués uniquement sur
  le split interne 1–28 (M3 GRU, M4 CNN1D-GRU, variantes optimisées P7/P8,
  multi-seeds P10, ensembles P11 le cas échéant).
- Les runs M2 historiques évalués sur 29–34 (M2-30E, M2-100E) restent des
  **références descriptives** : ils figurent dans la comparaison mais sont
  marqués `eligible_for_selection=false` et ne peuvent pas être choisis par
  `rank_candidates`.
- Tout candidat déclarant `test_used=true`, un batch 35–40 ou un split de test
  est refusé avant comparaison.
- La décision finale de retenir un candidat reste **humaine** ; le verrou
  enregistre le candidat retenu dans `selected_candidate` et les run IDs dans
  `candidate_run_ids` / `release_run_ids` après revue.

## 4. Contenu et intégrité du gel

`configs/final_protocol.lock.json` contient :

- schéma, version de protocole et date de génération ;
- règle de sélection complète ;
- `selected_candidate` (initialement `null`) et `candidate_run_ids` ;
- `release_run_ids` (run IDs autorisés à publication M2+, initialement vide) ;
- seeds, hash du manifeste de split, hash normalizer, empreinte dataset ;
- hashes SHA-256 des fichiers verrouillés (document, split, registre,
  configs M2/M3/M4, protocoles P6/P10/P11/P12, décision P12) ;
- `test_access_authorized=false`, `test_batch_ids=[35..40]`,
  `historical_29_34_for_selection=false`, `human_approval_required=true` ;
- limites et notes ;
- `checksum` SHA-256 canonique de l'ensemble sans le champ `checksum`.

Toute altération d'un champ ou d'un fichier verrouillé est détectée par
`scripts/check_final_protocol.py` et par `scripts/verify_release.py` pour les
modèles M2+.

## 5. Vérification et publication

- `scripts/check_final_protocol.py --lock configs/final_protocol.lock.json`
  vérifie schéma, checksum, absence d'autorisation test, hashes des fichiers,
  cohérence split/normalizer. Il n'écrit jamais dans MLflow.
- `scripts/verify_release.py` exige, pour tout modèle M2+ :
  1. `release_approved=true` (tag manuel) et `test_used=false` ;
  2. un verrou P13 valide et non altéré ;
  3. que le `run_id` figure dans `release_run_ids` du verrou.
- M0/M1 (références gelées) restent inchangés et ne dépendent pas de ce verrou.

## 6. Conditions P14 (non autorisées ici)

L'évaluation finale sur 35–40 reste **strictement bloquée**. Elle exigera au
minimum : ce protocole gelé et vérifié, une autorisation humaine écrite et
nominative, un mécanisme d'accès contrôlé distinct du garde d'entraînement,
un seul passage sans réentraînement ni réglage, et la traçabilité complète de
l'accès. Aucune commande d'accès test n'est fournie en P13.
