# Diagnostic scientifique — P6

- Protocole : `hypotheses_v001`
- Aucune modification de modèle dans cette phase ; aucune conclusion causale.
- Batches 35–40 non accédés ; 29–34 réservés à une comparaison descriptive.

## Hypothèses falsifiables

### H1_capacity_optimization

- **Observation** : Le R² HLC_mit mesuré en P1 reste faible sur la validation historique descriptive et sur les baselines.
- **Source** : reports/analysis/hlc_mit_analysis.md ; métriques des runs internes P3/P4
- **Hypothèse** : Une partie de l'erreur peut provenir d'un sous-ajustement (capacité, budget, pondération de perte) plutôt que d'une limite intrinsèque des entrées.
- **Expérience candidate** : `loss_weighting`
- **Résultat attendu** : Une amélioration mesurée sur les six cibles en validation interne, sans dégrader la calibration ni les queues.
- **Conclusion permise** : Sensibilité à la configuration d'entraînement sur le split interne, sans preuve d'identifiabilité physique.
- **Limites** : Validation croisée interne 1–28 seulement ; risque de sur-ajustement ; aucun accès test.
- **Statut** : `hypothesis_not_tested`

### H2_target_normalization

- **Observation** : Les cibles ont des échelles et dispersions différentes ; les six sorties sont apprises conjointement.
- **Source** : configs/models/m3_gru.yaml ; rapports P1
- **Hypothèse** : La normalisation et l'équilibrage des pertes entre cibles influencent la qualité relative de HLC_mit et HLC_ext.
- **Expérience candidate** : `target_normalization`
- **Résultat attendu** : Une variation des métriques par cible selon la normalisation/pondération, évaluée sans tester les extrêmes sur le test.
- **Conclusion permise** : Effet descriptif de la normalisation sur le split interne ; pas de conclusion causale.
- **Limites** : Les folds internes doivent être disjoints ; la normalisation est ajustée train-only.
- **Statut** : `hypothesis_not_tested`

### H3_residual_error_allocation

- **Observation** : La décomposition descriptive de la variance résiduelle HLC peut être dominée par HLC_mit selon le run.
- **Source** : reports/analysis/hlc_mit_analysis.md et rapports d'audit P0
- **Hypothèse** : Les erreurs de HLC_mit et HLC_ext peuvent être corrélées ou mal réparties sans que cela établisse une causalité.
- **Expérience candidate** : `robust_loss`
- **Résultat attendu** : Une réduction mesurée des queues/erreurs par cible si la perte robuste cible les régimes concernés.
- **Conclusion permise** : Association descriptive entre configuration et distribution des erreurs.
- **Limites** : La décomposition de variance n'est pas une preuve d'identifiabilité ni de mécanisme.
- **Statut** : `hypothesis_not_tested`

### H4_representation_sharing

- **Observation** : Les séries T_int/U sont partagées entre les composantes de HLC et les temps caractéristiques.
- **Source** : contrat modèle et infrastructure explicabilité P2
- **Hypothèse** : Un partage de représentation ou une tâche auxiliaire peut modifier les attributions et les erreurs par cible.
- **Expérience candidate** : `representation_sharing`
- **Résultat attendu** : Comparaison contrôlée des six cibles et des attributions à protocole identique.
- **Conclusion permise** : Comparaison descriptive de variantes sur validation interne.
- **Limites** : Aucune attribution n'est interprétée comme causalité ; budget GPU limité.
- **Statut** : `hypothesis_not_tested`

### H5_no_extra_physics

- **Observation** : Les seules contraintes contractuelles établies sont la positivité et HLC = HLC_mit + HLC_ext.
- **Source** : src/coenergy/models/base.py ; configs/model_registry.toml
- **Hypothèse** : Aucune relation physique supplémentaire n'est actuellement validée pour une régularisation.
- **Expérience candidate** : `none_no_model_change`
- **Résultat attendu** : Aucune modification de perte ou d'architecture en P12.
- **Conclusion permise** : Absence documentée de contrainte physique additionnelle approuvée.
- **Limites** : Une proposition scientifique écrite et une décision humaine explicite seraient requises.
- **Statut** : `decided_no_extra_constraint`

## Limites générales

- Un faible R² sur HLC_mit ne démontre pas une non-identifiabilité physique.
- Les attributions Captum/SHAP mesurent des sensibilités du modèle, pas une causalité.
- Aucune métadonnée de famille/bâtiment/scénario n'est disponible dans 1–28.
- Batches 29–34 : comparaison historique descriptive uniquement ; 35–40 jamais accédés.
