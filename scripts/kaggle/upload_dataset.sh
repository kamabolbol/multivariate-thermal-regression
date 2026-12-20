#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# upload_dataset.sh — socle commun des uploads (appelé par les deux wrappers).
#
# Ne doit jamais être lancé directement sans variable CONFIRM.
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  fail "script interne : utiliser upload_development.sh ou upload_final_test.sh"
fi

# upload_dataset <slug> <local_dir> <n_expected_files> <version_notes|"">
upload_dataset() {
  local slug="$1" dir="$2" expected="$3" notes="${4:-}"
  local dataset_ref="$KAGGLE_PRIMARY_ACCOUNT/$slug"

  [ -d "$dir" ] || fail "répertoire de dataset absent: $dir"
  [ -f "$dir/dataset-metadata.json" ] || fail "dataset-metadata.json absent dans $dir"
  [ -f "$dir/manifests/SHA256SUMS" ] || fail "manifests/SHA256SUMS absent dans $dir"

  require_primary_account

  log "Dataset cible : $dataset_ref"
  log "Répertoire    : $dir"
  log "Vérification des checksums..."
  ( cd "$dir" && sha256sum -c manifests/SHA256SUMS >/dev/null ) \
    || fail "checksums invalides — upload refusé"

  local count
  count="$(find "$dir" -type f -name '*.pt' | wc -l)"
  [ "$count" -eq "$expected" ] \
    || fail "nombre de fichiers .pt inattendu: $count (attendu $expected)"

  if ! python3 - "$dir/dataset-metadata.json" "$dataset_ref" <<'PY'
import json, sys
meta = json.load(open(sys.argv[1]))
ok = meta.get("id") == sys.argv[2] and meta.get("isPrivate") is True
print("métadonnées: id et isPrivate=OK" if ok else "métadonnées: id/isPrivate invalides")
sys.exit(0 if ok else 1)
PY
  then
    fail "métadonnées dataset invalides (id ou isPrivate)"
  fi

  local exists=0
  if kaggle_primary datasets status "$dataset_ref" >/dev/null 2>&1; then
    exists=1
  fi

  if [ "$exists" -eq 1 ]; then
    [ -n "$notes" ] || fail "le dataset existe déjà : fournir des notes de version via VERSION_NOTES"
    log "Action prévue : NOUVELLE VERSION ($notes)"
    log "  kaggle datasets version -p '$dir' -m '$notes' -r zip"
  else
    log "Action prévue : CRÉATION (dataset privé, dossiers zippés)"
    log "  kaggle datasets create -p '$dir' -r zip"
  fi

  # Confirmation explicite obligatoire : taper le slug exact.
  if [ "${CONFIRM_UPLOAD:-}" != "$slug" ]; then
    log ""
    log "Confirmation requise. Relancer avec :"
    log "  CONFIRM_UPLOAD=$slug ./scripts/kaggle/$(basename "$0")"
    fail "upload non confirmé"
  fi

  if [ "$exists" -eq 1 ]; then
    kaggle_primary datasets version -p "$dir" -m "$notes" -r zip
  else
    kaggle_primary datasets create -p "$dir" -r zip
  fi

  log "Upload terminé. Suivre l'état avec :"
  log "  kaggle datasets status $dataset_ref"
}
