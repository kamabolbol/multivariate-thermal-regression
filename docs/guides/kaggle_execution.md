# Exécution Kaggle reproductible (P15)

Ce guide décrit l'usage de Kaggle comme environnement **complémentaire** pour
M3 GRU et M4 CNN1D-GRU. Kaggle ne remplace jamais silencieusement le local :
les chemins changent, jamais les paramètres scientifiques.

## 1. Principes non négociables

- Entraînement et sélection uniquement sur les batches **1–28**, via le split
  interne `configs/splits/internal_v001.json` (seed 42, 90/10 par ligne).
- Normalisation ajustée sur le train uniquement, puis rechargée avec son hash.
- Batches **29–34** : jamais utilisés pour la sélection ou l'optimisation.
- Batches **35–40** : strictement interdits ; aucun notebook de développement ne
  les attache, ne les liste ou ne les lit.
- Aucun hyperparamètre, seed, split ou normalisation modifié par le profil
  d'exécution. Ressources insuffisantes ⇒ erreur bloquante.
- Aucun secret (jeton Kaggle, `kaggle.json`, clé privée) dans un notebook, un
  bundle ou un fichier suivi par Git.

## 2. Profils d'exécution

| Profil | Usage | Chemins |
|---|---|---|
| `configs/execution/local_v001.yaml` | poste local | `Batchs/`, `checkpoints/coenergy_runs`, `reports/coenergy_runs`, `mlflow.db`, `mlartifacts/` |
| `configs/execution/kaggle_v001.yaml` | notebook Kaggle | `/kaggle/input/datasets/boulbebabouchelliga/coenergy-development`, `/kaggle/working/coenergy_runs/...` |

Le profil est un YAML `coenergy_execution_profile_v1` avec :

```yaml
schema_version: coenergy_execution_profile_v1
environment: kaggle
paths:
  data_dir: /kaggle/input/datasets/boulbebabouchelliga/coenergy-development
  checkpoint_root: /kaggle/working/coenergy_runs/checkpoints
  reports_root: /kaggle/working/coenergy_runs/reports
  mlflow_tracking_uri: "sqlite:////kaggle/working/coenergy_runs/mlflow.db"
  mlflow_artifact_root: "/kaggle/working/coenergy_runs/mlartifacts"
resources:
  require_cuda: false
  min_ram_gb: 4
  check_only_no_parameter_change: true
```

`check_only_no_parameter_change` doit rester `true`. Le profil ne contient ni
architecture, ni learning rate, ni seed.

## 3. Préparation du bundle code

Le bundle ne contient **aucune donnée**, aucun checkpoint, aucun résultat et
aucun secret. Il est publié comme dataset privé de code.

```bash
# Audit local + validation des notebooks + rapport de compatibilité (dry-run)
python scripts/sync_kaggle_workspace.py \
  --profile configs/execution/kaggle_v001.yaml \
  --dry-run

# Écriture d'un bundle dans un répertoire vide
python scripts/sync_kaggle_workspace.py \
  --profile configs/execution/kaggle_v001.yaml \
  --destination /tmp/coenergy_kaggle_code \
  --execute
```

Le bundle produit :

```text
coenergy_kaggle_code/
├── coenergy_code/              # code, configs, notebooks, guide
├── kaggle_code_manifest.json   # SHA-256 par fichier
└── README_KAGGLE.md
```

Publier ensuite ce répertoire comme dataset privé (`kaggle datasets create -r zip`),
puis l'attacher au notebook sous `/kaggle/input/coenergy-code/`.

## 4. Données attachées

Attacher **uniquement** le dataset `boulbebabouchelliga/coenergy-development`
(privé). Il expose :

```text
/kaggle/input/datasets/boulbebabouchelliga/coenergy-development/
├── train/batch_1.pt … batch_28.pt
├── validation/batch_29.pt … batch_34.pt
└── manifests/
```

Le dataset `coenergy-final-test` (35–40) n'est jamais attaché à ces notebooks.
`coenergy.kaggle_integration.verify_dataset_layout` refuse toute tentative
d'inclure un batch de test et ne désérialise aucun contenu.

## 5. Exécution

Les notebooks `notebooks/coenergy_gru_kaggle.ipynb` et
`notebooks/coenergy_cnn1d_gru_kaggle.ipynb` suivent la même séquence :

1. vérifier le bundle et le profil ;
2. `--dry-run` pour afficher le plan (aucun batch lu) ;
3. `--execute` pour lancer l'entraînement ;
4. `--resume-checkpoint` pour reprendre un run interrompu ;
5. inspecter les artefacts et le store MLflow local.

Commande équivalente en cellule :

```bash
python scripts/train_series.py \
  --config configs/models/m3_gru.yaml \
  --execution-config configs/execution/kaggle_v001.yaml \
  --split-manifest configs/splits/internal_v001.json \
  --dry-run
```

Puis remplacer `--dry-run` par `--execute`.

### Reprise

Le moteur restaure modèle, optimiseur, scheduler, early stopping et historique.
Si `best_model.pt` est absent au moment de la reprise, le checkpoint de reprise
est copié comme meilleur modèle initial : cette limite est documentée dans
`docs/reproducibility.md`.

## 6. Synchronisation des résultats

Kaggle ne conserve pas `/kaggle/working` indéfiniment. Avant la fin de session :

1. vérifier `evaluation_summary.json`, `metrics.json` et les checkpoints ;
2. télécharger le store MLflow SQLite (`mlflow.db`) et les artefacts (`mlartifacts/`)
   ainsi que les rapports du run ;
3. conserver les hashes (`checkpoint_sha256`, `normalizer_hash`,
   `split_manifest_hash`) dans le rapport de run ;
4. ne jamais réinjecter un checkpoint Kaggle dans un run local sans vérifier son
   hash et sa provenance ;
5. ne pas publier de dataset de résultats sans décision humaine.

Les notebooks n'embarquent aucune sortie : la preuve d'exécution est le run
MLflow et les artefacts, pas une capture d'écran.

## 7. Comparaison local / Kaggle (performances, coûts, limites)

Aucun benchmark chiffré n'est inventé ici : les coûts réels dépendent du quota
du compte, de l'accélérateur attribué et de la durée effective du run, qui sont
journalisés dans `evaluation_summary.json` et MLflow (`elapsed_seconds`,
`mean_epoch_seconds`, `device`, `execution`).

| Critère | Local | Kaggle |
|---|---|---|
| Matériel | poste local (GPU/CPU selon disponibilité) | accélérateur attribué par la session, quota hebdomadaire |
| Coût | électricité/matériel déjà possédés | quota GPU/CPU limité ; session non persistante |
| Reproductibilité | profil `local_v001.yaml`, contrôle total | profil `kaggle_v001.yaml`, mêmes configs/seeds/split |
| Persistance | checkpoints/rapports locaux | `/kaggle/working` temporaire : télécharger avant arrêt |
| Mémoire | RAM/VRAM locales vérifiées | RAM/VRAM de la session vérifiées avant lancement |
| Limites | capacité GPU locale limitée | déterminisme GPU non garanti, stockage éphémère, pas de test 35–40 |
| Sécurité | données locales | datasets privés uniquement, aucun secret dans le notebook |

Le choix de l'environnement est explicite (`--execution-config` ou
`--environment`) et ne modifie jamais les hyperparamètres, seeds, split ou
normalisation.

## 8. Limites et sécurité

- Le déterminisme strict n'est pas garanti sur GPU Kaggle.
- Les simulations sont supposées indépendantes par ligne `(batch_id, row)` ;
  cette hypothèse reste une limite scientifique documentée.
- Les datasets restent privés. La licence `CC0-1.0` est une valeur par défaut
  CLI qui doit être validée humainement avant tout partage.
- Aucun notebook ne référence le dataset de test final.
- Toute publication M2+ reste refusée tant que le verrou P13 n'a pas été mis à
  jour par une décision humaine.
