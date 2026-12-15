#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# download_dataset.sh — télécharge un dataset Kaggle dans un répertoire NEUF.
#
# Usage :
#   ./scripts/kaggle/download_dataset.sh <owner/slug> <destination>
#
# Refuse d'écrire dans un répertoire existant non vide (anti-écrasement).
# Vérifie le compte principal avant l'appel API.
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

[ "$#" -eq 2 ] || fail "usage: $0 <owner/slug> <destination>"
DATASET_REF="$1"
DEST="$2"

case "$DATASET_REF" in
  */*) : ;;
  *) fail "identifiant attendu au format <owner>/<slug>" ;;
esac

if [ -e "$DEST" ]; then
  [ -d "$DEST" ] || fail "la destination existe et n'est pas un répertoire: $DEST"
  if [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then
    fail "la destination n'est pas vide (aucune écriture autorisée): $DEST"
  fi
else
  mkdir -p "$DEST"
fi

require_primary_account

download_per_file() {
  local tmp
  tmp="$(mktemp -d)"
  kaggle_primary datasets files "$DATASET_REF" --page-size 200 --format json > "$tmp/files.json"
  python3 -c 'import json,sys; print("\n".join(f["name"] for f in json.load(open(sys.argv[1]))))' \
    "$tmp/files.json" > "$tmp/names.txt"
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    kaggle_primary datasets download -d "$DATASET_REF" -f "$name" -p "$DEST" -q
  done < "$tmp/names.txt"
  rm -rf "$tmp"
}

log "Téléchargement de $DATASET_REF vers $DEST"
if ! kaggle_primary datasets download -d "$DATASET_REF" -p "$DEST" --unzip; then
  warn "téléchargement groupé indisponible — repli fichier par fichier"
  download_per_file
fi
log "Terminé."
