#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# prepare_datasets.sh — prépare localement les deux datasets Kaggle.
#
#   ~/kaggle_upload/coenergy-development/{train,validation,manifests}
#   ~/kaggle_upload/coenergy-final-test/{raw,manifests}
#
# Règles :
#   - vérifie l'existence et la taille de chaque source AVANT copie ;
#   - n'écrase JAMAIS un fichier existant (cmp par SHA-256 sinon échec) ;
#   - ne charge ni ne désérialise aucun .pt (copie octet + SHA-256 uniquement) ;
#   - n'inspecte pas le contenu des batches 35-40 ;
#   - n'effectue AUCUN upload.
#
# Usage :
#   ./scripts/kaggle/prepare_datasets.sh [--dry-run]
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) fail "argument inconnu: $arg" ;;
  esac
done

[ -d "$COENERGY_BATCH_DIR" ] || fail "répertoire source absent: $COENERGY_BATCH_DIR"

DEV_DIR="$KAGGLE_UPLOAD_ROOT/$DEV_DATASET_SLUG"
TEST_DIR="$KAGGLE_UPLOAD_ROOT/$TEST_DATASET_SLUG"

sha256_of() { sha256sum "$1" | awk '{print $1}'; }

# expand_range "1-28" -> "1 2 ... 28"
expand_range() {
  local a="${1%-*}" b="${1#*-}"
  seq "$a" "$b"
}

# copy_batch <num> <dest_dir>
copy_batch() {
  local n="$1" dest="$2"
  local src="$COENERGY_BATCH_DIR/batch_${n}.pt"
  local dst="$dest/batch_${n}.pt"

  [ -f "$src" ] || fail "fichier source manquant: $src"
  [ -s "$src" ] || fail "fichier source vide: $src"

  if [ -e "$dst" ]; then
    if [ "$(sha256_of "$src")" = "$(sha256_of "$dst")" ]; then
      log "  = batch_${n}.pt déjà présent et identique (non écrasé)"
      return 0
    fi
    fail "conflit: $dst existe avec un contenu différent — aucune écrasement autorisé"
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    log "  + copierait batch_${n}.pt ($(stat -c %s "$src") octets)"
  else
    cp --preserve=mode,timestamps --no-clobber "$src" "$dst"
    log "  + batch_${n}.pt copié"
  fi
}

# write_metadata <dir> <slug> <title> <subtitle>
write_metadata() {
  local dir="$1" slug="$2" title="$3" subtitle="$4"
  local body
  body="$(cat <<JSON
{
  "title": "$title",
  "id": "$KAGGLE_PRIMARY_ACCOUNT/$slug",
  "subtitle": "$subtitle",
  "description": "CoEnergy - Mesurer pour mieux rénover. Données de séries temporelles thermiques, tenseurs PyTorch bruts (.pt). Dataset privé, non public.",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ],
  "isPrivate": true,
  "keywords": []
}
JSON
)"
  if [ "$DRY_RUN" -eq 1 ]; then
    log "  + écrirait $dir/dataset-metadata.json"
  else
    printf '%s\n' "$body" > "$dir/dataset-metadata.json"
    printf '%s\n' "$body" > "$dir/manifests/dataset-metadata.json"
  fi
}

# write_split_manifest <dataset_dir> <slug> <json ranges...>
write_split_manifest() {
  python3 - "$@" <<'PY'
import datetime, hashlib, json, os, sys

dataset_dir, slug = sys.argv[1], sys.argv[2]
groups = json.loads(sys.argv[3])
out = {
    "dataset": slug,
    "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "source": "Batchs/batch_<n>.pt",
    "note": "Aucun contenu .pt n'a été désérialisé; seuls les octets ont été copiés puis hachés.",
    "groups": {},
}
for name, meta in groups.items():
    files = []
    total = 0
    for n in range(meta["first"], meta["last"] + 1):
        rel = f"{meta['subdir']}/batch_{n}.pt"
        path = os.path.join(dataset_dir, rel)
        size = os.path.getsize(path)
        total += size
        files.append({"batch": n, "path": rel, "bytes": size})
    out["groups"][name] = {
        "batches": [meta["first"], meta["last"]],
        "n_files": len(files),
        "bytes": total,
        "files": files,
    }
with open(os.path.join(dataset_dir, "manifests", "split.json"), "w") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
PY
}

write_checksums() {
  local dir="$1" subdirs="$2"
  # shellcheck disable=SC2086
  ( cd "$dir" && sha256sum $subdirs > manifests/SHA256SUMS )
  log "  + manifests/SHA256SUMS ($(wc -l < "$dir/manifests/SHA256SUMS") entrées)"
}

log "Source : $COENERGY_BATCH_DIR"
log "Cible  : $KAGGLE_UPLOAD_ROOT"
[ "$DRY_RUN" -eq 1 ] && log "Mode   : DRY-RUN (aucune écriture)"

log "== coenergy-development =="
if [ "$DRY_RUN" -eq 0 ]; then
  mkdir -p "$DEV_DIR"/{train,validation,manifests} "$TEST_DIR"/{raw,manifests}
fi

log "-- train (batches $DEV_TRAIN_RANGE)"
for n in $(expand_range "$DEV_TRAIN_RANGE"); do copy_batch "$n" "$DEV_DIR/train"; done

log "-- validation (batches $DEV_VALID_RANGE)"
for n in $(expand_range "$DEV_VALID_RANGE"); do copy_batch "$n" "$DEV_DIR/validation"; done

log "== coenergy-final-test =="
log "-- test (batches $TEST_RANGE) — copie/hachage uniquement, aucune inspection"
for n in $(expand_range "$TEST_RANGE"); do copy_batch "$n" "$TEST_DIR/raw"; done

if [ "$DRY_RUN" -eq 0 ]; then
  write_metadata "$DEV_DIR" "$DEV_DATASET_SLUG" \
    "CoEnergy development (batches 1-34)" \
    "CoEnergy thermique : train 1-28, validation 29-34"
  write_metadata "$TEST_DIR" "$TEST_DATASET_SLUG" \
    "CoEnergy final test (batches 35-40)" \
    "CoEnergy test final isolé : batches 35-40"

  write_checksums "$DEV_DIR" "train/*.pt validation/*.pt"
  write_checksums "$TEST_DIR" "raw/*.pt"

  write_split_manifest "$DEV_DIR" "$DEV_DATASET_SLUG" \
    '{"train":{"first":1,"last":28,"subdir":"train"},"validation":{"first":29,"last":34,"subdir":"validation"}}'
  write_split_manifest "$TEST_DIR" "$TEST_DATASET_SLUG" \
    '{"test":{"first":35,"last":40,"subdir":"raw"}}'

  # Vérification d'intégrité immédiate des deux datasets.
  ( cd "$DEV_DIR" && sha256sum -c manifests/SHA256SUMS >/dev/null ) \
    || fail "checksum invalide pour $DEV_DATASET_SLUG"
  ( cd "$TEST_DIR" && sha256sum -c manifests/SHA256SUMS >/dev/null ) \
    || fail "checksum invalide pour $TEST_DATASET_SLUG"

  log "Intégrité vérifiée (sha256sum -c)."
  log "Aucun upload effectué."
fi
