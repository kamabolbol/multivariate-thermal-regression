#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# upload_development.sh — crée (ou versionne) le dataset coenergy-development.
#
# Train 1-28 + validation 29-34. 34 fichiers .pt.
# N'inclut JAMAIS les batches 35-40.
#
# L'upload exige une confirmation explicite :
#   CONFIRM_UPLOAD=coenergy-development ./scripts/kaggle/upload_development.sh
#
# Pour publier une nouvelle version :
#   VERSION_NOTES="..." CONFIRM_UPLOAD=coenergy-development ./scripts/kaggle/upload_development.sh
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
# shellcheck source=upload_dataset.sh
source "$SCRIPT_DIR/upload_dataset.sh"

[ -d "$KAGGLE_UPLOAD_ROOT/$DEV_DATASET_SLUG" ] \
  || fail "dataset non préparé : lancer d'abord ./scripts/kaggle/prepare_datasets.sh"

upload_dataset "$DEV_DATASET_SLUG" "$KAGGLE_UPLOAD_ROOT/$DEV_DATASET_SLUG" 34 "${VERSION_NOTES:-}"
