# Sécurité des notebooks Kaggle (préparation P0–P15)

Ce guide rassemble les règles de sécurité et de scientificité appliquées aux
15 notebooks de `notebooks/kaggle_preparation/`. Elles sont vérifiées par le
rapport `reports/audits/kaggle_notebooks/static_validation_report.md`.

## 1. Périmètre des données

| Plage | Usage autorisé | Règle |
|---|---|---|
| Batches 1–28 | Entraînement et validation interne S1 | Seule plage utilisée pour tout apprentissage et toute sélection |
| Batches 29–34 | Validation historique | Descriptif historique seulement ; jamais pour l'entraînement, l'optimisation ou la sélection |
| Batches 35–40 | Test final | **Strictement interdits** : aucune lecture, aucun listage, aucune métadonnée, aucun attachement de dataset |

Le dataset de test final (`coenergy-final-test`) n'est jamais attaché à un
notebook de développement. Les notebooks n'utilisent que
`boulbebabouchelliga/coenergy-development` (privé).

## 2. Verrou de protocole P13

`configs/final_protocol.lock.json` est conservé intact :

- `test_access_authorized = false`
- `selected_candidate = null`
- `release_run_ids = []`
- `historical_29_34_for_selection = false`
- `human_approval_required = true`
- Toutes les empreintes de `locked_files` correspondent.

Toute modification du protocole exige un nouveau gel et une revue humaine. Les
notebooks lisent ce verrou en lecture seule et ne l'écrivent jamais.

## 3. Classification des cellules

Chaque cellule de code porte `metadata.coenergy_cell_kind` :

| Classe | Signification | Comportement |
|---|---|---|
| `SAFE_TO_RUN` | Inspection statique sans donnée ni GPU | Exécutable sans risque |
| `REQUIRES_DATA_ARTIFACT` | Nécessite un dataset préparé | Désactivée par défaut ; jeton explicite requis |
| `REQUIRES_MODEL_ARTIFACT` | Nécessite un modèle entraîné / des prédictions | Désactivée par défaut ; jeton explicite requis |
| `EXPENSIVE_EXECUTION` | Entraînement, Optuna, Captum, SHAP, Deep Ensembles | Désactivée ; double autorisation explicite |
| `NOT_EXECUTED` | Plan descriptif | Non exécutée |
| `FORBIDDEN_TEST_ACCESS` | Interdiction absolue (test 35–40) | Réservée à la documentation d'interdiction ; aucun accès |
| `MANUAL_CONFIGURATION` | Réglage manuel encadré | Non automatisé |

## 4. Verrouillage des cellules coûteuses

Aucune cellule n'utilise un simple drapeau `RUN = True`. Les cellules
`EXPENSIVE_EXECUTION` combinent :

1. un jeton de cellule explicite (`AUTHORIZATION_TOKEN`) initialisé à `None` ;
2. une variable d'environnement dédiée (`COENERGY_ALLOW_*`) ;
3. un refus explicite (`RuntimeError`) si les deux sont fournis depuis le
   notebook, pour forcer le passage par un script officiel sous supervision.

Jetons définis :

| Notebook | Objet verrouillé | Jeton cellule | Variable d'environnement |
|---|---|---|---|
| 03 / 04 | Entraînement M3 / M4 | `COENERGY_TRAINING_AUTHORIZED` | `COENERGY_ALLOW_TRAINING` |
| 07 | Attributions Captum | `COENERGY_CAPTUM_AUTHORIZED` | `COENERGY_ALLOW_CAPTUM` |
| 08 | Calculs SHAP | `COENERGY_SHAP_AUTHORIZED` | `COENERGY_ALLOW_SHAP` |
| 09 | Étude Optuna | `COENERGY_OPTUNA_AUTHORIZED` | `COENERGY_ALLOW_OPTUNA` |
| 11 | Agrégation Deep Ensembles | `COENERGY_ENSEMBLE_AUTHORIZED` | `COENERGY_ALLOW_ENSEMBLE` |

Les cellules `REQUIRES_DATA_ARTIFACT` / `REQUIRES_MODEL_ARTIFACT` utilisent le
même principe à simple jeton (`COENERGY_DATA_AUDIT_AUTHORIZED`,
`COENERGY_DATASET_BUILD_AUTHORIZED`, `COENERGY_EVALUATION_AUTHORIZED`).

## 5. Interdictions d'exécution pendant la préparation

- Aucun entraînement (`fit`, `model.train`, `run_series_experiment`,
  `train_one_epoch`).
- Aucune optimisation Optuna (`study.optimize`).
- Aucun calcul Captum ou SHAP (`attribute`, `shap_values`).
- Aucun benchmark GPU.
- Aucun chargement du dataset complet (1,4 M de simulations).
- Aucun chargement de checkpoint via `torch.load` direct : seul
  `load_checkpoint` (wrapper projet) est référencé.

## 6. Secrets et publication

- Aucun secret dans les notebooks : ni jeton Kaggle, ni `kaggle.json`, ni clé
  privée, ni mot de passe, ni `api_key=`.
- Aucune sortie embarquée, aucun `execution_count` non nul : le notebook ne
  contient pas de preuve d'exécution figée.
- Les données restent **privées**. Aucun upload ou publication Kaggle n'est
  effectué par ces notebooks.
- La licence `CC0-1.0` est une valeur par défaut CLI : elle **n'est pas
  validée** tant qu'une confirmation humaine explicite n'a pas été obtenue.

## 7. Conventions scientifiques

- Résidus : `r = ŷ - y` (prédiction moins vérité).
- `NMBE = 100 * Σ(y - ŷ) / Σ(y)` (positif = sous-estimation moyenne).
- `HLC = HLC_mit + HLC_ext`, tolérance `1e-3`, reconstruction dérivée et non
  attribution indépendante.
- Normalisation ajustée sur le train 1–28 uniquement, hashée et rechargée.
- Aucun score global unique : comparaison cible par cible.
- Les corrélations et attributions ne prouvent pas de causalité.

## 8. Cas du run M3 en cours

Le run Kaggle `CoEnergy M3 GRU S1 v1` est préservé. Aucun notebook ne doit :

- lancer un job GPU concurrent ;
- lire des artefacts intermédiaires pendant l'écriture ;
- tenter d'évaluer M3 avant le statut `COMPLETE`.

Le notebook 03 contient une cellule de vérification de fin de run qui ne lit
aucun contenu de checkpoint.
