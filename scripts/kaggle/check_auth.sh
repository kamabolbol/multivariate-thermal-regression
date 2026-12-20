#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# check_auth.sh — vérifie, sans rien modifier, que la CLI Kaggle utilise bien
# le compte principal et que le jeton est accepté par l'API.
#
# Usage :
#   ./scripts/kaggle/check_auth.sh
#
# Aucun secret n'est affiché : seul le nom d'utilisateur public l'est.
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

require_kaggle

log "CLI Kaggle : $(kaggle --version 2>/dev/null | head -1)"
log "Compte principal attendu : $KAGGLE_PRIMARY_ACCOUNT"

if [ -n "${KAGGLE_API_TOKEN:-}" ]; then
  log "Source d'authentification : variable KAGGLE_API_TOKEN (non affichée)"
elif [ -f "$KAGGLE_PRIMARY_TOKEN_FILE" ]; then
  perms="$(stat -c '%a %U:%G' "$KAGGLE_PRIMARY_TOKEN_FILE")"
  log "Source d'authentification : fichier de jeton isolé (permissions $perms)"
else
  log "Source d'authentification : configuration Kaggle par défaut (~/.kaggle)"
fi

require_primary_account

log "Vérification API non destructive : kaggle datasets list --mine"
kaggle_primary datasets list --mine

log "OK — le compte principal est actif."
