# Rapport de publication des datasets CoEnergy sur Kaggle — 2026-12-15

> Compte : `boulbebabouchelliga` (compte principal, jeton API).
> Commit de préparation : `9ca0706` (branche `experiment/m2-cnn1d-kaggle`).
> Aucun entraînement lancé. Aucun contenu de batch désérialisé (ni `torch.load`).
> Les batches 35-40 n'ont été ni ouverts ni inspectés : seuls leurs octets ont
> été copiés puis hachés.

## 1. Résumé

| Dataset | Identifiant | Version | Statut | Privé | Fichiers | Taille |
|---|---|---|---|---|---|---|
| Développement | `boulbebabouchelliga/coenergy-development` | 1 | `ready` | **oui** | 37 (34 `.pt` + 3 manifestes) | 3 386 505 405 o (3,154 GiB) |
| Test final | `boulbebabouchelliga/coenergy-final-test` | 1 | `ready` | **oui** | 9 (6 `.pt` + 3 manifestes) | 597 619 763 o (0,557 GiB) |

- URL dev : https://www.kaggle.com/datasets/boulbebabouchelliga/coenergy-development
- URL test : https://www.kaggle.com/datasets/boulbebabouchelliga/coenergy-final-test

Les deux datasets ont été créés (pas de version antérieure écrasée : aucun
dataset n'existait avant la publication).

## 2. Compte et préalables

| Contrôle | Résultat |
|---|---|
| Compte actif | `boulbebabouchelliga` (`ACCESS_TOKEN`, `resources.admin:*`) |
| Branche / commit | `experiment/m2-cnn1d-kaggle` / `9ca0706`, arbre propre |
| Checksums locaux | dev 34/34 OK, test 6/6 OK (`sha256sum -c`) |
| Métadonnées | `id` conforme, `isPrivate: true`, licence `CC0-1.0` |
| Existence distante avant envoi | aucune (`datasets status` → absent) |
| Confirmation scripts | `CONFIRM_UPLOAD=<slug>` exigée et respectée |

## 3. Publication développement

Commande :

```bash
CONFIRM_UPLOAD=coenergy-development ./scripts/kaggle/upload_development.sh
```

Envoi observé : `train.zip` (1 GB), `validation.zip` (250 MB), puis création
privée. Après quelques instants de traitement (`403` transitoire), l'état est
passé à :

```json
{"status": "ready", "current_version_number": 1}
```

### 3.1 Contenu distant vérifié

| Préfixe | Fichiers | Octets |
|---|---|---|
| `train/` | 28 | 2 788 879 966 |
| `validation/` | 6 | 597 617 772 |
| `manifests/` | 3 | 7 667 |
| **Total** | **37** | **3 386 505 405** |

Répartition exacte : `train/batch_1..28.pt`, `validation/batch_29..34.pt`,
`manifests/{SHA256SUMS,split.json,dataset-metadata.json}`. Aucun chevauchement
train/validation, aucun batch 35-40.

### 3.2 Confidentialité

Métadonnée distante téléchargée depuis l'API :

```json
{"datasetSlug": "coenergy-development", "isPrivate": true,
 "licenses": [{"name": "CC0-1.0"}], "title": "CoEnergy development (batches 1-34)"}
```

`ownerUser` : `boulbebabouchelliga`. Aucune commande `--public` utilisée.

### 3.3 Intégrité distante

Téléchargement de chaque fichier publié puis comparaison aux SHA-256 locaux de
référence (`~/kaggle_upload/coenergy-development/manifests/SHA256SUMS`,
manifeste `77f9c748694235a7213fe063da562ff14aa161c2418d3e1ea8e0c7c4aca15db6`) :

**34/34 fichiers `.pt` : `Réussi` (`check_exit=0`).**

## 4. Publication test final

Commande :

```bash
CONFIRM_UPLOAD=coenergy-final-test ./scripts/kaggle/upload_final_test.sh
```

Envoi observé : `raw.zip` (250 MB) + `manifests.zip` (1 KB), création privée.

```json
{"status": "ready", "current_version_number": 1}
```

### 4.1 Contenu distant vérifié

| Fichier | Octets |
|---|---|
| `raw/batch_35.pt` | 99 602 962 |
| `raw/batch_36.pt` | 99 602 962 |
| `raw/batch_37.pt` | 99 602 962 |
| `raw/batch_38.pt` | 99 602 962 |
| `raw/batch_39.pt` | 99 602 962 |
| `raw/batch_40.pt` | 99 602 962 |
| `manifests/SHA256SUMS` | 492 |
| `manifests/split.json` | 1 077 |
| `manifests/dataset-metadata.json` | 422 |
| **Total** | **597 619 763** |

Exactement six batches (35-40), aucun batch de développement.

### 4.2 Confidentialité

```json
{"datasetSlug": "coenergy-final-test", "isPrivate": true,
 "licenses": [{"name": "CC0-1.0"}], "ownerUser": "boulbebabouchelliga"}
```

### 4.3 Intégrité distante

Comparaison aux SHA-256 locaux
(`~/kaggle_upload/coenergy-final-test/manifests/SHA256SUMS`, manifeste
`96e360acd3433f1688ce0cc7bdd60902fa769a07ed1ac221691ab3af9f1a2262`) :

**6/6 fichiers `.pt` : `Réussi` (`check_exit=0`).**

Contenu non inspecté : téléchargement + `sha256sum` uniquement.

## 5. Isolation vis-à-vis des notebooks

| Contrôle | Résultat |
|---|---|
| Notebooks du compte | 1 seul : `boulbebabouchelliga/notebook5b9b1f1121` (dernier run 2026-12-11, antérieur aux datasets) |
| `dataset_sources` du notebook | `[]` |
| `competition_sources` / `kernel_sources` | `[]` |
| Référence à `coenergy-development` / `coenergy-final-test` dans le code | aucune |
| Notebook créé pour M2 | aucun (hors périmètre de cette mission) |

Le dataset test n'est attaché à aucun notebook. Aucun script ne permet de
l'attacher automatiquement.

## 6. Anomalies et incidents (tous résolus ou sans impact)

1. **`403 Forbidden` transitoire** sur `datasets status/files/metadata` juste
   après création : le dataset était encore en traitement/indexation. Résolu
   sans action (état final `ready`).
2. **`datasets list --mine` vide** immédiatement après création : retard
   d'indexation de la recherche. Sans impact sur l'état réel (vérifié par
   `status`/`files`/`metadata`).
3. **Téléchargement groupé `404`** (`DownloadDataset`) pour les deux datasets,
   alors que `status`, `files`, `metadata` et le téléchargement fichier par
   fichier fonctionnent. Contourné par un repli fichier par fichier ; le script
   `download_dataset.sh` intègre désormais ce repli automatique.
4. **`/tmp` = tmpfs 3,8 Gio** : insuffisant pour un dataset de 3,2 Gio.
   Vérifications effectuées dans `$HOME/kaggle_verify` (disque 230 Gio libres),
   puis supprimées.
5. **Licence `CC0-1.0`** : valeur par défaut exigée par la CLI, conservée par
   les scripts. Les datasets étant privés, aucune diffusion n'a lieu, mais ce
   choix reste à valider (voir actions restantes). C'est la seule réserve de
   fond sur les métadonnées.

## 7. Vérifications impossibles

- **Téléchargement de l'archive complète** : impossible (404 côté API 2.2.5).
  L'intégrité a donc été établie fichier par fichier, ce qui couvre l'ensemble
  des 40 fichiers.
- **Contrôle visuel de l'UI Kaggle** (badge « Private ») : non réalisé depuis
  le terminal. La confidentialité est prouvée par la métadonnée API
  `isPrivate: true`, pas par une capture d'écran.
- **Compte secondaire** : non utilisé, non vérifié par API (par conception).

## 8. Actions restantes (manuelles)

1. Valider ou remplacer la licence (`CC0-1.0`) via les paramètres du dataset si
   votre politique de données l'exige.
2. Vérifier visuellement sur Kaggle que les deux datasets affichent bien
   « Private ».
3. Créer le notebook M2 de développement en n'attachant que
   `coenergy-development`.
4. Créer un notebook d'évaluation **séparé** pour `coenergy-final-test`, à
   n'utiliser qu'en phase finale.
5. Supprimer les copies de vérification locales si elles existent encore
   (`~/kaggle_verify`).

## 9. Conclusion

| Verdict | Justification |
|---|---|
| **DEVELOPMENT_DATASET_VERIFIED** | Version 1 `ready`, privé, 37 fichiers, 34/34 SHA-256 identiques aux sources |
| **FINAL_TEST_DATASET_VERIFIED** | Version 1 `ready`, privé, 6 batches exactement, 6/6 SHA-256 identiques, aucun attachement notebook |
| **NOT_VERIFIED** | Ne s'applique pas : les états distants ont été interrogés et les contenus vérifiés par hash |

Réserve unique : licence `CC0-1.0` à confirmer. Elle n'affecte ni la
confidentialité, ni l'intégrité, ni l'isolation des datasets.
