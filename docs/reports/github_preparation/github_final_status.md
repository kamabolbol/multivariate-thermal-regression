# Statut final de la préparation GitHub — Phase D

- **Date** : 2026-12-20
- **Verdict** : **`GITHUB_READY_WITH_WARNINGS`**
- **Visibilité** : `PRIVATE` (inchangée) ; droits/licence `UNDECIDED` ; aucune licence ajoutée.

## 1. Résumé

Les corrections locales autorisées de la Phase D ont été appliquées :

- sécurisation ciblée de `.gitignore` sans suppression ni déplacement ;
- adaptation des 3 workflows (branche expérimentale, `workflow_dispatch`, extras Captum/SHAP, torch CPU, `uv run --no-sync`, retrait documenté du gate `ruff format --check` avec formatage préservé) ;
- correction documentaire de l'incohérence M0/Softplus sans modifier la configuration historique M0 ;
- README modernisé en 22 sections avec table des matières et statut scientifique exact ;
- création de 5 index documentaires courts et des 8 rapports `docs/reports/github_preparation/`.

## 2. Contrôles exécutés

- Validation YAML des 3 workflows : `PASS`.
- Ancres README : `22/22`, liens relatifs : `PASS` après création des rapports.
- `uv lock --check` : `PASS` (`Resolved 177 packages`).
- `uv run --offline ruff check --no-cache src tests scripts` : `PASS` (`All checks passed!`).
- Tests ciblés sans accès `Batchs/` : `PASS` (`30 passed in 17.42s`).
- `git diff --check` : `PASS`.
- Fichiers protégés (verrou, split, manifestes de release, config M0 historique, `pyproject.toml`, `uv.lock`) : hashes inchangés.
- `git diff --cached` : `0` fichier stagé.

## 3. Contrôles non exécutés / limites

- GitHub Actions réelles : **non exécutées** (aucun staging/commit/push autorisé) ; validation statique locale uniquement.
- Suite pytest complète : **non relancée** en Phase D pour ne pas accéder à `Batchs/` ; dernière preuve enregistrée antérieure : `530 passed, 4 warnings in 305.29s`.
- Scan de secrets de l'historique Git complet : non exécuté ; scan de l'arbre courant sans secret réel détecté.
- `ruff format --check` reste non conforme sur 70 fichiers historiques (décision `PRESERVE`, non gate).
- Droits de publication et licence non établis ; chemins locaux historiques encore présents ; preuves brutes volumineuses exclues mais conservées sur disque.

## 4. Sécurité Git — confirmation explicite

- **Aucun fichier stagé** (`git diff --cached --name-only` vide).
- **Aucun commit créé**.
- **Aucun push effectué**.
- **Aucune modification de l'historique Git** (pas de reset, clean, rebase, amend).
- **Aucune suppression de fichier suivi ou non suivi**.
- **Aucun accès à `Batchs/` ni aux batches 35–40** ; aucun entraînement, Optuna ou notebook exécuté.

## 5. Prochaine étape

Validation humaine du périmètre de staging et des droits/licence, puis staging explicite fichier par fichier, commit/push autorisés séparément, et exécution réelle de la CI GitHub. Le verdict pourra évoluer après ces étapes ; en l'état : **`GITHUB_READY_WITH_WARNINGS`**.
