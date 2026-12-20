#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# CoEnergy — helpers partagés pour les scripts Kaggle.
#
# Ne contient AUCUN secret. Le jeton n'est jamais affiché ni journalisé.
# Source unique de vérité pour : compte principal, racine d'upload, identifiants
# de datasets.
# ---------------------------------------------------------------------------
set -euo pipefail

# Compte principal confirmé par le propriétaire (nom public, pas un secret).
KAGGLE_PRIMARY_ACCOUNT="${KAGGLE_PRIMARY_ACCOUNT:-boulbebabouchelliga}"

# Fichier de jeton isolé du compte principal (permissions 600 attendues).
# Utilisé uniquement si KAGGLE_API_TOKEN n'est pas déjà défini.
KAGGLE_PRIMARY_TOKEN_FILE="${KAGGLE_PRIMARY_TOKEN_FILE:-$HOME/.config/kaggle/account-a/access_token}"

# Racine locale de préparation des datasets (hors dépôt Git).
KAGGLE_UPLOAD_ROOT="${KAGGLE_UPLOAD_ROOT:-$HOME/kaggle_upload}"

# Source des batches bruts.
COENERGY_BATCH_DIR="${COENERGY_BATCH_DIR:-$HOME/Bureau/DataCoEnergy/Batchs}"

# Identifiants Kaggle des datasets.
DEV_DATASET_SLUG="coenergy-development"
TEST_DATASET_SLUG="coenergy-final-test"

# Plages de batches (incluses).
DEV_TRAIN_RANGE="1-28"
DEV_VALID_RANGE="29-34"
TEST_RANGE="35-40"

log()  { printf '%s\n' "$*"; }
warn() { printf 'AVERTISSEMENT: %s\n' "$*" >&2; }
fail() { printf 'ERREUR: %s\n' "$*" >&2; exit 1; }

# Résout l'authentification sans jamais exposer le jeton.
# Priorité : KAGGLE_API_TOKEN déjà exporté > fichier du compte principal.
kaggle_auth_env() {
  if [ -n "${KAGGLE_API_TOKEN:-}" ]; then
    printf '%s' "$KAGGLE_API_TOKEN"
    return 0
  fi
  if [ -f "$KAGGLE_PRIMARY_TOKEN_FILE" ]; then
    printf '%s' "$KAGGLE_PRIMARY_TOKEN_FILE"
    return 0
  fi
  return 1
}

# Exécute la CLI Kaggle avec l'authentification du compte principal.
kaggle_primary() {
  local token
  if token="$(kaggle_auth_env)"; then
    KAGGLE_API_TOKEN="$token" kaggle "$@"
  else
    kaggle "$@"
  fi
}

# Vérifie que la CLI est installée.
require_kaggle() {
  command -v kaggle >/dev/null 2>&1 || fail "kaggle introuvable dans le PATH"
}

# Vérifie l'identité du compte actif et échoue si ce n'est pas le compte principal.
# Ne renvoie que des informations publiques (nom d'utilisateur).
require_primary_account() {
  require_kaggle

  if [ -n "${KAGGLE_USERNAME:-}" ] || [ -n "${KAGGLE_KEY:-}" ]; then
    fail "KAGGLE_USERNAME/KAGGLE_KEY sont définis et prendraient le dessus : les retirer de l'environnement"
  fi

  local actual
  actual="$(kaggle_primary config view 2>/dev/null | awk -F': ' '/^- username:/ {print $2}')"
  [ -n "$actual" ] || fail "impossible de déterminer le compte Kaggle actif"

  if [ "$actual" != "$KAGGLE_PRIMARY_ACCOUNT" ]; then
    fail "compte actif '$actual' != compte principal '$KAGGLE_PRIMARY_ACCOUNT'"
  fi

  # Preuve d'accès API non destructive (échoue si le jeton est invalide/expiré).
  kaggle_primary datasets list --mine -v >/dev/null 2>&1 \
    || fail "l'API Kaggle a refusé le jeton du compte principal"

  log "Compte Kaggle actif vérifié : $actual"
}
