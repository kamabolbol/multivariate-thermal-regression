# Plan d’exécution de la future campagne indépendante — Phase G1

- **Date** : 2026-12-20 — `2026-12-20T12:26:58+00:00`
- **Statut** : plan documentaire `PRE_REGISTERED_DURING_PHASE_G` — **non exécuté**
- **Interdiction** : ne pas ouvrir les batches 35–40 ni le dataset `coenergy-final-test` avant validation officielle de toutes les gates et activation du mécanisme P14.

## 1. Prérequis obligatoires (Phase H, indépendante)

1. Vérifier l’intégrité du protocole gelé (`configs/final_protocol.lock.json`, SHA `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`) et du split `internal_v001`.
2. Vérifier les manifestes, hashes et identités des six checkpoints M0–M5 (M0 sans checkpoint).
3. Vérifier G01–G15 : toutes les gates obligatoires doivent être `PASS` selon la règle officielle (état actuel : {'PASS': 11, 'PASS_WITH_WARNINGS': 1, 'FAIL': 1, 'BLOCKED': 1, 'NOT_EXECUTED': 1}, G05 `PASS_WITH_WARNINGS`, G07 `FAIL`, G10 `BLOCKED`, G15 `NOT_EXECUTED`).
4. Vérifier que le mécanisme officiel P14 est implémenté, testé et approuvé (état actuel `P14_ACCESS_IMPLEMENTED=false` — **aucun contournement par flag/variable**).
5. Obtenir l’autorisation officielle `PROJECT_OWNER_CONDITIONAL_AUTHORIZATION` / accès test (`authorization_status` actuel : `NOT_GRANTED`).
6. Geler et hasher le manifeste final de campagne pré-enregistré (modèles, cohorte, métriques, plan).

## 2. Conditions d’arrêt

Si une gate est `FAIL`, `BLOCKED`, `NOT_EXECUTED`, non vérifiable, ou si P14 n’est pas officiellement validé : **arrêt immédiat avant toute lecture/listage/chargement des batches 35–40**. Ne pas modifier le verrou, les manifestes ou les fichiers de gate pour forcer l’accès.

## 3. Séquence d’exécution future (uniquement après validation)

1. **Vérification des gates** : revue documentée et horodatée.
2. **Validation du mécanisme P14** : test du mécanisme officiel sûr, distinct du garde d’entraînement.
3. **Vérification de l’autorisation officielle** : statut `test_access_authorized=true` uniquement via le mécanisme prévu.
4. **Vérification des manifestes et hashes** : lock, split, normalizer, checkpoints M1–M5, cohorte M0–M5.
5. **Chargement contrôlé des données finales** : uniquement après autorisation officielle ; dataset final séparé, jamais attaché au notebook de développement ; vérification de couverture 35–40 et absence de données 1–34 dans le périmètre final.
6. **Chargement des six modèles pré-enregistrés** : checkpoints gelés uniquement, M0 baseline sans checkpoint.
7. **Inférence** : aucun entraînement, aucun réglage, aucune modification d’architecture, de seuil ou de normalizer.
8. **Calcul des métriques** : définitions `metric_definitions.json` ; globales, par cible, par batch et par batch/cible ; conservation des NaN/non-finis.
9. **Vérification de la cohérence physique** : positivité, identité HLC, fréquence de violation, valeurs finies, unicité `(batch_id,row)`, couverture.
10. **Analyses par batch** : moyenne, écart-type, CV, min/max, dispersion ; distinguer moyenne globale et moyenne des batchs.
11. **Génération des figures** : selon le plan visuel de campagne, à partir des seules prédictions réellement calculées.
12. **Rapport comparatif final** : résultats globaux/par cible/par batch, résidus, calibration, limites, comparaison avec interne 1–28 sans confusion de protocole.
13. **Audit de provenance** : environnement, versions, hashes, date, commit/working tree, seed, configuration, durée, absence d’accès hors campagne.
14. **Vérification indépendante** : recalcul indépendant des métriques, contrôle des manifestes et cohérence des rapports.

## 4. Sorties attendues et traçabilité

Répertoire cible indicatif : `reports/kaggle/final_test_campaign/` (structure dédiée à créer en Phase I), avec protocole, environnement, registre modèles, rapports, métriques, prédictions, contrôles physiques, figures, manifestes et rapport final. Un nouveau manifeste SHA-256 doit être créé sans écraser les historiques.

## 5. Interdits maintenus

Aucun accès 35–40 en Phase G ; aucun entraînement, Optuna, nouvelle campagne SHAP/Captum, sélection a posteriori, modification du verrou/splits/manifestes/checkpoints/MLflow, commit/staging/push. La Phase G s’arrête avant G/H/I.
