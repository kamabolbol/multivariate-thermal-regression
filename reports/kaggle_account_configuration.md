# Configuration du compte Kaggle — 2026-12-15

> Document sans secret. Aucun jeton, clé, refresh token ni contenu de fichier
> d'identifiants n'y figure. Seuls des noms d'utilisateur publics, chemins et
> permissions sont mentionnés.

## 1. Compte principal

| Élément | Valeur |
|---|---|
| `KAGGLE_PRIMARY_ACCOUNT` | **`boulbebabouchelliga`** |
| Source d'identité | jeton API isolé `~/.config/kaggle/account-a/access_token` |
| Autorisation du propriétaire | confirmée explicitement le 2026-12-15 |
| Méthode d'authentification active | **jeton d'accès API** (`auth_method: ACCESS_TOKEN`) |
| Emplacement actif | `~/.kaggle/access_token` (copie du jeton, mode `600`, propriétaire `stone:stone`) |
| Variable d'environnement | **aucune** (`KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY` non définies) |

Le jeton n'apparaît dans aucun fichier suivi par Git, aucun notebook, aucune URL
et aucune ligne de commande historisée : il est lu par la CLI depuis un fichier
protégé.

## 2. Vérification d'identité (non destructive)

Date : **2026-12-15**.

```bash
kaggle --version          # Kaggle CLI 2.2.5
kaggle config view        # username: boulbebabouchelliga ; auth_method: ACCESS_TOKEN
kaggle datasets list --mine
kaggle quota              # quotas du compte principal
```

Résultats :

- `config view` renvoie `username: boulbebabouchelliga` et
  `auth_method: ACCESS_TOKEN` — l'identité provient de l'introspection du jeton
  par l'API, pas d'une simple réponse HTTP 200.
- `datasets list --mine` répond sans erreur (`No datasets found` : le compte
  n'a encore publié aucun dataset).
- `quota` répond normalement.

`./scripts/kaggle/check_auth.sh` automatise ce contrôle et échoue si le compte
actif diffère du compte principal.

## 3. Compte secondaire — isolé et inactif

| Élément | Valeur |
|---|---|
| Identité | **`boulbababoucheliga`** (confirmée par le propriétaire comme compte secondaire, token `account-b`) |
| Ancienne configuration active | OAuth dans `~/.kaggle/credentials.json` |
| Sauvegarde | `~/.config/kaggle/oauth-secondary-backup-2026-12-15/` (répertoire `700`) |
| Fichiers sauvegardés | `credentials.json` et `credentials.json.moved` (même contenu, mode `600`, vérifiés par `cmp`) |
| État actuel | **retiré** de `~/.kaggle/` : il n'est plus utilisé par défaut |
| Jeton `account-b` | toujours dans `~/.config/kaggle/account-b/access_token` (`600`), **non copié** dans l'emplacement actif, **non introspecté**, **non supprimé** |
| Variables persistantes | aucune |

Aucune donnée du compte secondaire n'a été consultée. Son jeton n'a pas été
utilisé.

## 4. Précédence d'authentification (CLI 2.2.5)

1. `KAGGLE_API_TOKEN` (valeur ou chemin) ;
2. `~/.kaggle/access_token` ;
3. `~/.kaggle/kaggle.json` (`KAGGLE_USERNAME`/`KAGGLE_KEY`) ;
4. OAuth `~/.kaggle/credentials.json`.

La configuration actuelle repose sur l'étape 2. Comme aucune variable
`KAGGLE_*` n'est exportée et que `~/.kaggle/credentials.json` a été retiré,
aucun autre compte ne peut prendre le dessus.

## 5. Fonctions shell existantes

`~/.zshrc` contient toujours `kaggle-a()` et `kaggle-b()` (lignes 266-280),
qui changent `KAGGLE_CONFIG_DIR`. Elles ne contiennent aucun secret, mais
`kaggle-b` permet de réactiver le compte secondaire à la demande.

**Recommandation manuelle** : supprimer `kaggle-b()` (et éventuellement
`kaggle-a()`, devenu redondant) pour réduire le risque de confusion. Cette
suppression n'a pas été faite automatiquement : elle modifie votre shell.

## 6. Commandes de vérification

```bash
./scripts/kaggle/check_auth.sh          # identité + accès API
kaggle datasets list --mine             # datasets du compte principal
kaggle quota                            # quotas
stat -c '%a %U:%G %n' ~/.kaggle/access_token
```

## 7. Limites

- L'identité du compte secondaire `boulbababoucheliga` est établie par votre
  confirmation et par l'ancien OAuth ; elle n'a pas été revérifiée par API
  (volontairement, pour ne pas utiliser ce compte).
- La sauvegarde OAuth contient un refresh token : elle doit rester en `600`
  dans un répertoire `700`, et ne jamais être versionnée.
- Si vous révoquez/renouvelez le jeton `account-b`, la sauvegarde OAuth
  deviendra invalide : ce n'est pas un problème, elle n'est qu'archivée.
- La rotation du jeton principal se fait manuellement sur Kaggle
  (Settings → API), puis en remplaçant `~/.kaggle/access_token` (mode `600`).
