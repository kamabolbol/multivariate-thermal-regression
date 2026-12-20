# Audit d'intégration GitHub ↔ Kaggle — Phase A

- **Date** : 2026-12-20
- **Contexte** : dépôt GitHub privé `kamabolbol/multivariate-thermal-regression` (dépôt local `DataCoEnergy`, branche `experiment/m2-cnn1d-kaggle`) ; notebook principal cible `notebooks/coenergy_kaggle_final.ipynb` **absent** à ce stade.
- **Décisions conservées** : visibilité privée, licence indécidée, aucun staging/commit/push, `livrable/` hors Git, secrets jamais affichés.

## 1. Options d'intégration comparées

| Critère | Option 1 — clone du dépôt GitHub privé via Kaggle Secrets | Option 2 — bundle code versionné dans un Kaggle Dataset privé |
|---|---|---|
| Reproductibilité | Bonne si commit/tag épinglé et token disponible ; dépend d'un secret et du réseau | **Très bonne** : bundle immuable + `kaggle_code_manifest.json` SHA-256 par fichier ; lisible sans secret dans le notebook |
| Sécurité | Token GitHub en Kaggle Secrets ; risque de fuite si mal géré ; ne jamais écrire le token | **Aucun token dans le notebook** ; dataset privé, code seulement, pas de données/checkpoints ; contrôle de compte/checksums par scripts existants |
| Simplicité | Clonage/checkout en cellule ; gestion des credentials et des versions plus fragile | **Simple** : bundle local via `scripts/sync_kaggle_workspace.py --execute`, upload dataset privé, attachement en lecture seule |
| Maintenance | Deux dépôts à synchroniser ; dérive possible entre commit et dataset | Synchronisation explicite scriptée avec manifeste de hashes ; bon compromis |
| Audit/traçabilité | Commit Git exact ; historique complet | Manifeste de hashes + commit snapshot de provenance ; traçabilité suffisante pour l'évaluation |
| Compatibilité outils existants | Scripts `scripts/kaggle/*.sh` et `coenergy.kaggle_integration` existants | **Déjà supportée** par `package_code_bundle`, `validate_notebook`, `compatibility_report`, `scripts/sync_kaggle_workspace.py` |
| Risque principal | Exposition/perte de token, quota, clone réseau | Bundle non mis à jour s'il n'est pas republié ; risque de version périmée — atténué par manifeste et vérification de provenance dans le notebook |

## 2. État des outils existants

- `scripts/sync_kaggle_workspace.py` : dry-run par défaut, ne contacte pas Kaggle, écrit un bundle `coenergy_kaggle_code/` + `kaggle_code_manifest.json` avec `--destination ... --execute`.
- `scripts/kaggle/*.sh` : préparation/upload/téléchargement de datasets privés, confirmation explicite, refus d'afficher les jetons, séparation `coenergy-development` (1–34) et `coenergy-final-test` (35–40).
- `src/coenergy/kaggle_integration.py` : audit des actifs Kaggle, validation de layout dataset (refus des batches de test), validation de notebook (secrets/chemins), packaging code, rapport de compatibilité.
- `configs/execution/kaggle_v001.yaml` : profil de chemins Kaggle centralisé ; aucune modification d'hyperparamètres.
- **Manques constatés** : `notebooks/coenergy_kaggle_final.ipynb` absent ; `docs/reports/kaggle_preparation/` absent ; les scripts de packaging référencent les notebooks historiques M3/M4, pas encore le nouveau notebook final ; pas de preuve d'exécution Kaggle récente du notebook final.

## 3. Recommandation

**Option 2 (Kaggle Dataset privé de code)** comme méthode principale pour le notebook final :
1. depuis le dépôt local, générer le bundle avec `scripts/sync_kaggle_workspace.py --execute` (code/configs/notebook, sans `Batchs/`, checkpoints, données, secrets) ;
2. publier/mettre à jour le dataset privé de code avec les scripts Kaggle existants (confirmation explicite, jamais `--public`, jamais le dataset final) ;
3. attacher au notebook Kaggle le dataset de code privé + `boulbebabouchelliga/coenergy-development` uniquement pour le développement ;
4. vérifier le manifeste du bundle et enregistrer le hash/commit dans le notebook ;
5. réserver le dataset `coenergy-final-test` au notebook final séparé, après gates.

**Option 1** reste possible en complément pour une traçabilité Git directe si l'utilisateur configure correctement le secret Kaggle et épingle un commit ; ne jamais stocker ni afficher le token, ne pas en faire une dépendance par défaut.

## 4. Problèmes / risques

- Aucun staging/commit/push autorisé en Phase A/B : le bundle devra être généré depuis un état local explicitement validé.
- `livrable/` et `reports/kaggle/raw/` sont exclus de Git ; ne pas les inclure dans le bundle code.
- Le notebook final doit refuser explicitement toute présence de batches 35–40 dans l'environnement de développement.
- Les dépendances optionnelles (Captum/SHAP) doivent être testées via imports protégés et messages clairs, pas supposées présentes.
