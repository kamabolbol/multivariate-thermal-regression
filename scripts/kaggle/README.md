# Scripts Kaggle — CoEnergy

Automatisation **sûre** de la préparation, de l'upload et du téléchargement des
datasets Kaggle de CoEnergy, et aide-mémoire pour les notebooks (kernels).

- Compte principal : `boulbebabouchelliga` (voir `reports/kaggle_account_configuration.md`).
- Aucun script n'affiche, ne copie dans Git ou ne journalise un jeton.
- Aucun upload ne part sans confirmation explicite (`CONFIRM_UPLOAD`).

## Fichiers

| Fichier | Rôle |
|---|---|
| `common.sh` | constantes (compte, chemins, slugs) + helpers d'authentification. Sourcé par les autres scripts. |
| `check_auth.sh` | vérifie que la CLI utilise le compte principal et que l'API l'accepte. |
| `prepare_datasets.sh` | crée `~/kaggle_upload/...`, copie les batches sans écrasement, génère checksums + manifestes. |
| `upload_dataset.sh` | socle interne : checksums, contrôle des métadonnées, création vs nouvelle version, confirmation. |
| `upload_development.sh` | publie `coenergy-development` (train 1-28, validation 29-34). |
| `upload_final_test.sh` | publie `coenergy-final-test` (test 35-40) — dataset privé séparé. |
| `download_dataset.sh` | télécharge un dataset dans un répertoire **vide** (anti-écrasement). |

## Authentification attendue

Ordre de la CLI Kaggle 2.2.x : `KAGGLE_API_TOKEN` (env) → `~/.kaggle/access_token`
→ `~/.kaggle/kaggle.json` → OAuth `~/.kaggle/credentials.json`.

Configuration installée : jeton API du compte principal dans
`~/.kaggle/access_token` (mode `600`), sans variable d'environnement. Le compte
secondaire a été sauvegardé hors du répertoire actif (voir le rapport de
configuration).

`common.sh` résout le jeton ainsi :

1. `KAGGLE_API_TOKEN` s'il est déjà exporté ;
2. sinon `$KAGGLE_PRIMARY_TOKEN_FILE` (défaut `~/.config/kaggle/account-a/access_token`) ;
3. sinon la configuration par défaut (`~/.kaggle`).

Puis `check_auth.sh` compare le nom d'utilisateur renvoyé par l'API au compte
principal attendu (`KAGGLE_PRIMARY_ACCOUNT`, surchargeable).

## Préparation des datasets

```bash
./scripts/kaggle/check_auth.sh
./scripts/kaggle/prepare_datasets.sh --dry-run   # aperçu, aucune écriture
./scripts/kaggle/prepare_datasets.sh             # copie + SHA-256 + manifestes
```

Résultat :

```text
~/kaggle_upload/
├── coenergy-development/
│   ├── dataset-metadata.json      # requis par la CLI (à la racine)
│   ├── train/                     # batches 1-28
│   ├── validation/                # batches 29-34
│   └── manifests/                 # SHA256SUMS, split.json, copie des métadonnées
└── coenergy-final-test/
    ├── dataset-metadata.json
    ├── raw/                       # batches 35-40
    └── manifests/
```

Garanties : vérification d'existence/taille des sources, `cp --no-clobber`,
comparaison SHA-256 en cas de fichier déjà présent, refus en cas de conflit,
`sha256sum -c` final. Aucun `.pt` n'est désérialisé ; le test n'est jamais
inspecté.

## Upload

```bash
# Création initiale (dataset privé) — confirmation en tapant le slug
CONFIRM_UPLOAD=coenergy-development ./scripts/kaggle/upload_development.sh

# Nouvelle version
VERSION_NOTES="Correction du split validation"
CONFIRM_UPLOAD=coenergy-development ./scripts/kaggle/upload_development.sh

# Test final : publication séparée, jamais attachée aux notebooks de dev
CONFIRM_UPLOAD=coenergy-final-test ./scripts/kaggle/upload_final_test.sh
```

Les scripts vérifient le compte, les checksums, le nombre de fichiers (34 / 6)
et les métadonnées (`id`, `isPrivate=true`). Ils distinguent création
(`kaggle datasets create`, privé par défaut) et nouvelle version
(`kaggle datasets version -m`). Ils n'écrasent jamais un dataset existant.

> **Dossiers = archives à l'envoi, arborescence à l'arrivée.** La CLI n'uploade
> pas les sous-dossiers sans `--dir-mode zip`. Les scripts utilisent donc
> `-r zip` (envoi de `train.zip`, `validation.zip` / `raw.zip`), mais Kaggle
> **décompresse côté serveur** : le dataset publié expose directement
> `train/batch_*.pt`, `validation/batch_*.pt` (ou `raw/batch_*.pt`). Côté
> notebook : `/kaggle/input/coenergy-development/train/`.

## Téléchargement

```bash
./scripts/kaggle/download_dataset.sh boulbebabouchelliga/coenergy-development ~/data/coenergy-development
```

La destination doit être inexistante ou vide. Si le téléchargement groupé renvoie
`404` (observé sur l'API 2.2.5 pour certains datasets privés), le script bascule
automatiquement sur un téléchargement fichier par fichier.

## Aide-mémoire CLI (version installée : 2.2.5)

| Objectif | Commande |
|---|---|
| Lister mes datasets | `kaggle datasets list --mine` |
| Créer un dataset | `kaggle datasets create -p <dossier> -r zip` (privé par défaut) |
| Publier une version | `kaggle datasets version -p <dossier> -m "notes" -r zip` |
| État d'un dataset | `kaggle datasets status <owner>/<slug>` |
| Lister les fichiers | `kaggle datasets files <owner>/<slug>` |
| Télécharger | `kaggle datasets download -d <owner>/<slug> -p <dest> --unzip` |
| Initialiser un notebook | `kaggle kernels init -p <dossier>` |
| Envoyer/exécuter | `kaggle kernels push -p <dossier> [--accelerator NvidiaTeslaT4] [--no-run]` |
| État d'exécution | `kaggle kernels status <owner>/<slug>` |
| Logs | `kaggle kernels logs <owner>/<slug>` (`-f` pour suivre) |
| Résultats | `kaggle kernels output <owner>/<slug> -p <dossier>` |
| Quota GPU/TPU | `kaggle quota` |

`datasets create` accepte `-u/--public` : **ne pas l'utiliser** pour CoEnergy.
`datasets version` accepte `-d/--delete-old-versions` : à éviter (perte
d'historique).

## Bonnes pratiques

- Ne jamais mettre un jeton dans un notebook, un fichier suivi par Git, une URL
  ou une commande shell (l'historique les conserve).
- Ne pas exposer le dataset de test dans un notebook de développement : ne
  l'attacher qu'au notebook d'évaluation finale.
- Vérifier `kaggle datasets status` après chaque upload (traitement asynchrone).
- Les limites Kaggle (taille/fichiers) doivent être surveillées si les batches
  grossissent ; la structure actuelle reste largement en dessous.
