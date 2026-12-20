#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# upload_final_test.sh — crée (ou versionne) le dataset coenergy-final-test.
#
# Batches 35-40 uniquement (6 fichiers .pt). Dataset privé.
# Ce script ne permet PAS d'attacher le dataset à un notebook : il ne fait que
# publier le dataset. L'isolation vis-à-vis des notebooks de développement est
# une décision manuelle et documentée dans reports/kaggle_dataset_preparation.md.
#
# Confirmation explicite obligatoire :
#   CONFIRM_UPLOAD=coenergy-final-test ./scripts/kaggle/upload_final_test.sh
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
# shellcheck source=upload_dataset.sh
source "$SCRIPT_DIR/upload_dataset.sh"

[ -d "$KAGGLE_UPLOAD_ROOT/$TEST_DATASET_SLUG" ] \
  || fail "dataset non préparé : lancer d'abord ./scripts/kaggle/prepare_datasets.sh"

log "ATTENTION : ce dataset contient le jeu de test final (batches 35-40)."
log "Il ne doit jamais être attaché à un notebook de développement."

upload_dataset "$TEST_DATASET_SLUG" "$KAGGLE_UPLOAD_ROOT/$TEST_DATASET_SLUG" 6 "${VERSION_NOTES:-}"
