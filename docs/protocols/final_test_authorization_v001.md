# P14 — Préparation de l'évaluation finale sur test 35–40 (verrouillée)

- Statut : **BLOCKED — préparation documentaire uniquement**
- Date : 2026-12-16
- Aucune commande d'accès aux batches 35–40 n'est fournie ni exécutable.
- Aucun batch 35–40 n'a été listé, lu, copié, haché ou statistiqué pendant les phases P0–P13/P15.

## 1. Prérequis impératifs avant toute autorisation

1. **Verrou P13 valide et vérifié** :
   `scripts/check_final_protocol.py --lock configs/final_protocol.lock.json` doit
   renvoyer `ok=true`, avec `test_access_authorized=false`.
2. **Candidat final désigné** dans le verrou P13 (`selected_candidate` non nul,
   `candidate_run_ids` et `release_run_ids` renseignés après décision humaine),
   et protocole de sélection inchangé après observation des résultats internes.
3. **Autorisation humaine écrite, nominative et distincte** : identité du
   responsable d'approbation, date, portée exacte (une seule évaluation),
   commitment du candidat gelé (checkpoint SHA-256, run ID, configuration,
   hash normalizer, split), engagement de ne lancer aucun réentraînement, aucun
   réglage et aucune sélection supplémentaire sur 35–40.
4. **Mécanisme d'accès contrôlé distinct du garde d'entraînement** : revue de
   sécurité dédiée, journalisation de chaque accès, sortie unique et horodatée.
   Le garde `SeriesSimulationDataset` / `load_batch` par défaut reste inchangé et
   continue de refuser 35–40.

## 2. Règles d'exécution (à n'appliquer qu'après autorisation)

- un seul passage sur les six batches 35–40, sans entraînement, sans
  optimisation, sans sélection de seuil ou de calibrateur post-hoc sur le test ;
- évaluation avec le protocole figé (mêmes cibles, normalisation train-only
  gelée, convention `r = pred - true`, `NMBE = 100·Σ(true-pred)/Σ(true)`) ;
- contrôle de cohérence physique `HLC = HLC_mit + HLC_ext`, positivité ;
- rapport final séparé distinguant faits mesurés, limites, dispersion et
  absence de conclusion causale ;
- empreinte SHA-256 des fichiers accédés et des sorties, sans publier de
  données privées ni de batchs.

## 3. État actuel du garde P14

Le module `src/coenergy/evaluation/final_test_guard.py` expose uniquement un
**refus par défaut** (`require_test_access` lève toujours `FinalTestAccessError`
en l'absence de mécanisme approuvé). Aucune fonction de chargement ou
d'évaluation réelle n'est fournie en P13/P15. Toute activation future exigera
une revue de code et l'autorisation écrite ci-dessus.

## 4. Ce qui reste explicitement non autorisé

- Toute lecture, écriture ou statistique sur `Batchs/batch_35.pt` …
  `Batchs/batch_40.pt`.
- Toute commande `train_series.py`, `run_explainability.py`, Optuna, multi-seeds,
  Deep Ensembles, Kaggle ou script de vérification pointant sur 35–40.
- Toute modification du verrou P13 ou du garde pour rendre le test accessible
  sans nouvelle validation humaine.
