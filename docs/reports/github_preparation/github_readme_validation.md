# Validation du README — Phase D

- **Date** : 2026-12-20
- **Fichier** : `README.md`
- **Statut** : `PASS` (validation statique locale ; rendu GitHub non exécuté car aucun push)

## 1. Structure

Les 22 sections demandées sont présentes dans l'ordre :

1. Présentation scientifique de CoEnergy
2. Problème et identification des paramètres thermiques
3. Séries temporelles d'entrée
4. Six sorties thermiques
5. Contraintes physiques
6. Architecture logicielle
7. Présentation de M0 à M5
8. Statut individuel des modèles
9. Méthodologie d'entraînement
10. Évaluation et métriques
11. Analyse des erreurs et résidus
12. Mission 2
13. Captum et SHAP
14. Optuna
15. MLflow et traçabilité
16. Reproductibilité
17. Installation
18. Commandes utiles
19. Structure du dépôt
20. Limites scientifiques
21. Statut du test indépendant
22. Perspectives

## 2. Table des matières et liens

- Table des matières ajoutée avec **22 ancres internes** ; contrôle script : **22/22 ancres valides**, `missing_anchors=[]`.
- Liens relatifs Markdown contrôlés sur `README.md`, les documents `docs/*.md` et `docs/reports/README.md` ; tous les liens pointent vers des fichiers existants après création des 8 rapports `github_preparation` (revalidation finale).
- Aucun badge ajouté : aucune cible de badge (CI publique, release, licence) n'est vérifiée à ce stade.

## 3. Exactitude scientifique

- Six modèles M0–M5 entraînés et vérifiés (`6/6 VERIFIED`), six évaluations internes ; **aucun candidat éligible à la sélection**, **aucun modèle scientifiquement validé sur le test indépendant**.
- Test 35–40 explicitement `NOT_EXECUTED_BLOCKED`, verrouillé ; release M4 `BLOCKED`, G05/G07/G10/G15 détaillés.
- Optuna décrit comme non exécuté (`BLOCKED_GPU_QUOTA_AND_BUDGET` / `ABANDONED_OUT_OF_SCOPE`) ; aucun résultat inventé.
- Captum/SHAP : seuls les résultats archivés p29 v2 (27 tentatives, 24 succès, 3 échecs `shap_deep`) et p29 v1 partielle sont mentionnés ; rien n'est fabriqué pour les échecs.
- Mission 2 : résultats descriptifs internes, `causal_claim=false`, Mission 2 finale 35–40 non exécutée.
- MLflow : `6/6` runs `VERIFIED` sur preuves archivées, limites de provenance documentées.
- **Correction M0** : le README indique explicitement que M0 n'utilise pas Softplus (buffers positifs) et que le champ `output_activation: softplus` de sa configuration historique est déclaratif/non appliqué ; M1–M5 utilisent Softplus.

## 4. Limites

- Le rendu visuel GitHub Markdown n'a pas été vérifié (aucun commit/push autorisé) ; seuls les ancres/liens et le contenu statique ont été contrôlés.
- Les chiffres cités proviennent des rapports existants ; la Phase D n'a relancé ni entraînement ni évaluation complète.
