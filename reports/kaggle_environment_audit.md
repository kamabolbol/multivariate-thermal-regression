# Audit de l'environnement Kaggle — 2026-12-15

> Audit réalisé en lecture seule. Aucune valeur de jeton, clé ou secret n'a été
> affichée, copiée ou transmise. Les identifiants ne sont décrits que par leur
> emplacement, leur type et leurs permissions.

## 1. Outils

| Élément | Valeur |
|---|---|
| OS | Kali Linux |
| `kaggle` | `/home/stone/.local/bin/kaggle` |
| Version CLI | **Kaggle CLI 2.2.5** |
| Installation | `uv tool` (`uv tool list` → `kaggle v2.2.5`) |
| Runtime du paquet | `/home/stone/.local/share/uv/tools/kaggle/lib/python3.12/site-packages/kaggle` |
| `uv` | 0.13.4 |
| `python3` | 3.14.10 |
| `jq` | absent (non requis : parsing via `python3`) |
| `shellcheck` | absent (scripts validés par `bash -n`) |

## 2. Méthodes d'authentification supportées par la CLI 2.2.5

Ordre de résolution observé dans le code du paquet installé
(`kaggle/api/kaggle_api_extended.py`, `authenticate`) :

1. **Jeton d'accès** : variable `KAGGLE_API_TOKEN` (valeur ou chemin de fichier),
   sinon `~/.kaggle/access_token` (ou `~/.kaggle/access_token.txt`).
2. **Clé API historique** : `KAGGLE_USERNAME` + `KAGGLE_KEY`, ou
   `~/.kaggle/kaggle.json`.
3. **OAuth** : `~/.kaggle/credentials.json` (`kaggle auth login`).
4. Repli anonyme pour certaines commandes publiques.

Points importants :

- `KAGGLE_CONFIG_DIR` ne déplace **pas** le chemin du jeton d'accès, codé en dur
  sur `~/.kaggle/access_token`.
- `kaggle config view` n'affiche que `username`, `auth_method`, `path`, `proxy`,
  `competition` : il ne révèle pas le jeton.
- `kaggle auth login` existe (`--no-launch-browser`, `--force`) et utilise le
  flux OAuth navigateur.

## 3. État initial constaté

### 3.1 Répertoires et fichiers

| Chemin | Type | Permissions | Taille | Observation |
|---|---|---|---|---|
| `~/.kaggle/` | répertoire | `700` | — | répertoire de configuration actif |
| `~/.kaggle/credentials.json` | OAuth | `600` | 375 o | compte `boulbababoucheliga` (structuré : `username`, `access_token`, `refresh_token`, `access_token_expiration`, `scopes`) |
| `~/.config/kaggle/account-a/access_token` | jeton API | `600` | 37 o | compte `boulbebabouchelliga` |
| `~/.config/kaggle/account-b/access_token` | jeton API | `600` | 37 o | compte secondaire (identité non introspectée) |

Aucun `~/.kaggle/kaggle.json`, aucun `~/.kaggle/access_token` initialement.

### 3.2 Environnement et shell

- Aucune variable `KAGGLE_*` exportée dans la session auditée.
- `~/.bashrc` et `~/.profile` : aucune référence Kaggle.
- `~/.zshrc` : deux fonctions `kaggle-a` et `kaggle-b` (lignes 266-280) qui
  lancent `kaggle` avec `KAGGLE_CONFIG_DIR` pointant vers chaque compte, en
  retirant `KAGGLE_API_TOKEN`, `KAGGLE_USERNAME` et `KAGGLE_KEY`. Aucun jeton
  n'est écrit dans le fichier ; seuls des chemins le sont.

### 3.3 Git

- Branche au moment de l'audit : `baseline-reference` (propre).
- Aucun fichier Kaggle suivi par Git.
- `.gitignore` ne contenait **aucune** règle Kaggle (seulement `.env`/`.env.*`).

## 4. Capacités de la CLI vérifiées

Commandes disponibles : `competitions`, `datasets`, `kernels`, `models`, `files`,
`forums`, `benchmarks`, `config`, `auth`, `quota`, `search`.

Sous-commandes utiles confirmées : `datasets {list,files,download,create,version,init,metadata,status,delete}`,
`kernels {list,files,get,init,push,pull,output,status,logs,update}`.

Contraintes relevées :

- `datasets create` et `datasets version` ignorent les sous-dossiers sans
  `--dir-mode {zip,tar}` ; les scripts utilisent `-r zip`.
- `datasets create` est **privé par défaut** (`-u/--public` rend public).
- La métadonnée requise à la racine du dossier est `dataset-metadata.json`
  (champs obligatoires : `title`, `id`, `licenses`, exactement une licence).
- `datasets status` renvoie un code non nul si le dataset n'existe pas : utilisable
  pour distinguer création et nouvelle version.

## 5. Limites de l'audit

- L'identité d'un compte n'est pas prouvée par un simple HTTP 200 : elle a été
  obtenue par l'introspection du jeton via `kaggle config view`
  (`username` renvoyé par l'API), puis recoupée par la confirmation du
  propriétaire.
- Le compte `account-b` n'a **pas** été introspecté (règle : ne pas utiliser le
  compte secondaire). Son identité exacte reste à confirmer par son propriétaire.
- Les quotas affichés (`kaggle quota`) sont ceux du compte principal, à la date
  de l'audit.
