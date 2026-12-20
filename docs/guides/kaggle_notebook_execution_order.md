# Ordre d'exécution des notebooks Kaggle (préparation P0–P15)

Ordre de référence : **00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10
→ 11 → 12 → 13 → 14**. Chaque étape suppose les précédentes validées. Le numéro
de fichier fixe l'ordre de lecture ; il ne signifie pas que toutes les cellules
sont exécutables immédiatement.

## 1. Règle générale

- Pendant la mission de préparation, seules les cellules `SAFE_TO_RUN` sont
  exécutées (validation statique). Les autres cellules sont volontairement
  verrouillées ou non exécutées.
- Une cellule `EXPENSIVE_EXECUTION` exige une **double autorisation explicite**
  (jeton renseigné dans la cellule + variable d'environnement dédiée) et, en
  pratique, le passage par le script officiel sous supervision humaine.
- Une cellule `REQUIRES_DATA_ARTIFACT` ou `REQUIRES_MODEL_ARTIFACT` suppose un
  artefact disponible et vérifié (dataset préparé, run terminé).
- Aucun notebook ne lance d'entraînement, d'étude Optuna, de calcul
  Captum/SHAP ni de benchmark GPU.

## 2. Découpage en phases

### Phase A — Statique (exécutable dès maintenant, sans donnée)

| Notebook | Cellules à exécuter | Pourquoi |
|---|---|---|
| 00 | Toutes (`SAFE_TO_RUN`) | Vérifie fichiers, profils, verrou P13, versions |
| 01 | Cellules schéma/splits (`SAFE_TO_RUN`) | Documente le schéma réel |
| 02 | Validation du manifeste et contrat de normalisation (`SAFE_TO_RUN`) | Vérifie le split interne |
| 09 | Lecture des espaces de recherche (`SAFE_TO_RUN`) | Documente la configuration Optuna sans lancer d'étude |
| 10 | Lecture du protocole multi-seeds (`SAFE_TO_RUN`) | Documente les seeds officiels |
| 13 | Règle de sélection + lecture du verrou (`SAFE_TO_RUN`) | Rappelle le protocole, ne sélectionne rien |
| 14 | Inventaire, empreintes, validation (`SAFE_TO_RUN`) | Contrôle de cohérence global |

### Phase B — Après finalisation du run M3 (artefacts modèles)

1. **03** — vérifier que le kernel Kaggle `CoEnergy M3 GRU S1 v1` est au
   statut `COMPLETE` avant toute lecture d'artefact. La cellule de vérification
   ne lit aucun checkpoint intermédiaire.
2. **05** — une fois les prédictions exportées, brancher la cellule
   `REQUIRES_MODEL_ARTIFACT` (jeton `COENERGY_EVALUATION_AUTHORIZED`).
3. **06** — analyse d'identifiabilité : nécessite données autorisées 1–28 et
   prédictions. Priorité scientifique majeure.

### Phase C — Après finalisation du run M4

1. **04** — configuration et architecture CNN1D-GRU.
2. **05** / **06** — comparer M3 et M4 sur les mêmes cibles et le même split.

### Phase D — Analyses lourdes (autorisation humaine explicite)

| Notebook | Cellule verrouillée | Jeton cellule | Variable d'environnement |
|---|---|---|---|
| 07 | Attributions Captum | `COENERGY_CAPTUM_AUTHORIZED` | `COENERGY_ALLOW_CAPTUM` |
| 08 | Calculs SHAP | `COENERGY_SHAP_AUTHORIZED` | `COENERGY_ALLOW_SHAP` |
| 09 | Étude Optuna | `COENERGY_OPTUNA_AUTHORIZED` | `COENERGY_ALLOW_OPTUNA` |
| 11 | Agrégation Deep Ensembles | `COENERGY_ENSEMBLE_AUTHORIZED` | `COENERGY_ALLOW_ENSEMBLE` |

Ces cellules lèvent une erreur si les deux jetons sont fournis **depuis le
notebook** : l'exécution réelle doit passer par les scripts officiels
(`scripts/train_series.py --execute`, `scripts/run_optuna_study.py`,
`scripts/evaluate_deep_ensemble.py`) ou par une procédure humaine documentée.

### Phase E — Consolidation finale

1. **10** — robustesse multi-seeds (runs 42/43/44 terminés).
2. **11** — Deep Ensembles (artefacts membres présents).
3. **12** — calibration et résidus (prédictions et vérités disponibles).
4. **13** — tableau de décision multicritère rempli uniquement avec des valeurs
   mesurées ; aucun score global unique ; aucune sélection automatique.
5. **14** — contrôle final des livrables, des empreintes et du verrou P13.

## 3. Graphe de dépendances

```text
00 Environnement
  └─> 01 Audit données / EDA
        └─> 02 Pipeline de données
              ├─> 03 M3 GRU (run M3 terminé)
              │     ├─> 05 Évaluation
              │     └─> 06 Identifiabilité
              ├─> 04 M4 CNN1D-GRU (run M4 terminé)
              │     └─> 05 Évaluation
              ├─> 07 Explicabilité Captum (verrouillé)
              ├─> 08 Explicabilité SHAP (verrouillé)
              ├─> 09 Optuna (verrouillé)
              ├─> 10 Multi-seeds (runs 42/43/44)
              │     └─> 11 Deep Ensembles (verrouillé)
              └─> 12 Calibration et résidus
                    └─> 13 Comparaison finale
                          └─> 14 Reproductibilité / soumission
```

## 4. Commandes canoniques de reproduction

Chaque notebook contient une cellule `SAFE_TO_RUN` rappelant une commande
officielle en `--dry-run` (exemple M3 ; adapter `--config` au modèle ciblé) :

```bash
uv run python scripts/train_series.py \
  --config configs/models/m3_gru.yaml \
  --split-manifest configs/splits/internal_v001.json \
  --execution-config configs/execution/kaggle_v001.yaml \
  --dry-run
```

Pour M4 (notebook 04), la configuration est `configs/models/m4_cnn_gru.yaml` ;
le reste de la commande est identique. Les notebooks hors M3/M4 utilisent la
commande M3 comme exemple générique et ne doivent pas être lus comme une
prescription de modèle.

Passer à `--execute` exige une autorisation humaine explicite, `--data-dir` et
un run non interrompu. Le mode `--dry-run` ne lit aucune donnée, ne crée aucun
run MLflow et n'écrit aucun checkpoint.

## 5. Préconditions transverses

- Run M3 en cours : ne jamais le perturber, ne pas lancer de job GPU concurrent.
- Aucun accès aux batches 35–40, même en métadonnées.
- Verrou P13 inchangé : `test_access_authorized=false`,
  `selected_candidate=null`, `release_run_ids=[]`.
- Jeton/homologation humaine pour toute exécution coûteuse.
