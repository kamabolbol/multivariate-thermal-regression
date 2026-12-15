# Préparation des datasets Kaggle — 2026-12-15

> Aucun upload n'a été effectué. Aucun `.pt` n'a été désérialisé (ni `torch.load`,
> ni lecture tensorielle). Les batches 35-40 ont uniquement été copiés octet par
> octet puis hachés : leur contenu n'a pas été inspecté.

## 1. Arborescence préparée

```text
~/kaggle_upload/
├── coenergy-development/
│   ├── dataset-metadata.json
│   ├── train/            # batch_1.pt … batch_28.pt
│   ├── validation/       # batch_29.pt … batch_34.pt
│   └── manifests/
│       ├── SHA256SUMS
│       ├── split.json
│       └── dataset-metadata.json
└── coenergy-final-test/
    ├── dataset-metadata.json
    ├── raw/              # batch_35.pt … batch_40.pt
    └── manifests/
        ├── SHA256SUMS
        ├── split.json
        └── dataset-metadata.json
```

`dataset-metadata.json` est placé à la racine : c'est une exigence de la CLI
(`kaggle datasets create -p <dossier>`), pas un choix arbitraire. Une copie est
conservée dans `manifests/` pour l'archivage.

## 2. Répartition et volumétrie

| Dataset | Groupe | Batches | Fichiers | Octets | Taille |
|---|---|---|---|---|---|
| `coenergy-development` | train | 1-28 | 28 | 2 788 879 966 | 2,597 GiB |
| `coenergy-development` | validation | 29-34 | 6 | 597 617 772 | 0,557 GiB |
| `coenergy-final-test` | test | 35-40 | 6 | 597 617 772 | 0,557 GiB |

Total : 40 fichiers, 3,984 Gio. Source : `~/Bureau/DataCoEnergy/Batchs/`.

Aucun chevauchement : train ∪ validation = 1-34, test = 35-40.

## 3. Checksums SHA-256

Chaque dataset possède un manifeste `manifests/SHA256SUMS` (format
`sha256sum -c`, chemins relatifs au dataset) :

| Manifeste | SHA-256 du manifeste | Entrées |
|---|---|---|
| `coenergy-development/manifests/SHA256SUMS` | `77f9c748694235a7213fe063da562ff14aa161c2418d3e1ea8e0c7c4aca15db6` | 34 |
| `coenergy-final-test/manifests/SHA256SUMS` | `96e360acd3433f1688ce0cc7bdd60902fa769a07ed1ac221691ab3af9f1a2262` | 6 |

Manifestes de split :

| Manifeste | SHA-256 |
|---|---|
| `coenergy-development/manifests/split.json` | `2e6fdd880a796b976aed9d79a706b87c30d1c5cd1b931418b1fca0fc9bfb5293` |
| `coenergy-final-test/manifests/split.json` | `031af325db5082100f663b2e6f4da3dc995a839dd3abce60374c1e07b82ab576` |

### 3.1 Jeu de test (6 fichiers)

| Batch | SHA-256 |
|---|---|
| 35 | `f05ddb3d5c2008a521d7dee8b677fb0256ddb081b9e28814d96c248a0f69f796` |
| 36 | `2ee45fd24e18bfa423aed2db634d9ec78ab99d1f3ec7529cbfc10f009b78ee5c` |
| 37 | `75b902fe76fbbc0b735f5f1cf4acee1a1c06083925f138aa559416a6a7912e8c` |
| 38 | `a47b5ce5237b234ed6edc4733c773222e1002e780e1aefd455a5e0ad77a9cca0` |
| 39 | `66178b45d1a2e5891ed1ca97a6ecb5807a8414733f9951756b5f3684113155fe` |
| 40 | `ac82e18f0380cb3428ff550b54c77d5e8015a9fb2dd6e107fcea6ff084110fc8` |

La liste complète des 34 fichiers de développement figure dans le manifeste
(autorité unique, pour éviter toute divergence de copie).

### 3.2 Double vérification

1. `sha256sum -c manifests/SHA256SUMS` après préparation : OK pour les deux
   datasets (fait par `prepare_datasets.sh`).
2. Comparaison **source ↔ copie** des 40 fichiers, hash par hash :
   **40/40 identiques, 0 divergence**.

## 4. Métadonnées de dataset

| Champ | `coenergy-development` | `coenergy-final-test` |
|---|---|---|
| `id` | `boulbebabouchelliga/coenergy-development` | `boulbebabouchelliga/coenergy-final-test` |
| `title` | CoEnergy development (batches 1-34) | CoEnergy final test (batches 35-40) |
| `subtitle` | CoEnergy thermique : train 1-28, validation 29-34 | CoEnergy test final isolé : batches 35-40 |
| `isPrivate` | `true` | `true` |
| `licenses` | 1 × `CC0-1.0` | 1 × `CC0-1.0` |
| `keywords` | `[]` | `[]` |

`isPrivate: true` est explicite : la CLI crée de toute façon les datasets en
privé sans `--public`. La licence `CC0-1.0` est la valeur par défaut exigée par
la CLI ; elle est **à ajuster** si votre politique de données impose autre chose
(la CLI accepte une licence unique parmi celles proposées par Kaggle).

## 5. Séparation développement / test

- Le notebook de développement ne doit attacher que `coenergy-development`.
- `coenergy-final-test` n'est publié que par `upload_final_test.sh`, qui exige
  une confirmation distincte et ne crée aucun lien vers un notebook.
- Aucun script ne permet d'attacher automatiquement le dataset de test : c'est
  une action manuelle et traçable dans l'interface Kaggle.
- L'évaluation finale doit être un notebook séparé, avec le dataset test attaché
  uniquement à celui-ci.

## 6. Upload : exécuté le 2026-12-15

Les deux datasets ont été publiés après cette préparation. Résultat observé :
la CLI envoie `train.zip`, `validation.zip` / `raw.zip` (`-r zip`, obligatoire
pour les sous-dossiers), puis **Kaggle décompresse côté serveur**. Le dataset
publié expose donc directement :

| Dataset | Contenu réel côté Kaggle |
|---|---|
| `coenergy-development` | `train/batch_1..28.pt`, `validation/batch_29..34.pt`, `manifests/*` |
| `coenergy-final-test` | `raw/batch_35..40.pt`, `manifests/*` |

Côté notebook, utiliser directement `/kaggle/input/coenergy-development/train/`.
Détails et vérifications : `reports/kaggle_preparation/publication_report.md`.

## 7. Limites

- Les checksums prouvent l'identité octet-à-octet localement ; ils ne prouvent
  pas que les batches sont sémantiquement valides (ce n'est pas leur rôle).
- L'upload n'ayant pas eu lieu, l'état réel côté Kaggle reste `NOT_VERIFIED`.
- Le temps d'upload dépend du débit ; les archives zip sont générées par la CLI
  au moment de l'envoi (pas de copie intermédiaire locale).
- Kaggle peut mettre du temps à traiter un dataset : vérifier
  `kaggle datasets status <owner>/<slug>` avant de l'utiliser.
