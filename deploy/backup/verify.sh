#!/bin/sh
# Checks a restored database and store against the manifest of BACKUP_SET: the alembic revision,
# the row count of every table, and the sha256 of up to VERIFY_SAMPLE objects (default 20,
# chosen at random). Exits 1 on any mismatch.
set -eu

: "${BACKUP_REMOTE:?Set BACKUP_REMOTE to an rclone path}"
: "${BACKUP_SET:?Set BACKUP_SET to the set to check}"
STORAGE_LOCAL_ROOT="${STORAGE_LOCAL_ROOT:-/storage}"
VERIFY_SAMPLE="${VERIFY_SAMPLE:-20}"
TAB="$(printf '\t')"

manifest="$(mktemp)"
trap 'rm -f "$manifest"' EXIT
rclone copyto "$BACKUP_REMOTE/$BACKUP_SET/manifest.tsv" "$manifest"
failures=0
fail() {
  echo "verify: $1" >&2
  failures=$((failures + 1))
}

want_alembic="$(awk -F "$TAB" '$1 == "alembic" {print $2}' "$manifest")"
have_alembic="$(psql -At -c 'select version_num from alembic_version')"
[ "$want_alembic" = "$have_alembic" ] || fail "alembic revision $have_alembic, manifest says $want_alembic"

checked_tables=0
while IFS="$TAB" read -r kind name count; do
  [ "$kind" = "table" ] || continue
  have="$(psql -At -c "select count(*) from \"$name\"")"
  [ "$have" = "$count" ] || fail "table $name has $have rows, manifest says $count"
  checked_tables=$((checked_tables + 1))
done <"$manifest"
[ "$checked_tables" -gt 0 ] || fail "the manifest lists no tables"

checked_objects=0
if [ "$(awk -F "$TAB" '$1 == "storage" {print $2}' "$manifest")" = "local" ]; then
  sample="$(mktemp)"
  trap 'rm -f "$manifest" "$sample"' EXIT
  awk -F "$TAB" 'BEGIN {srand()} $1 == "object" {print rand() "\t" $2 "\t" $3}' "$manifest" |
    sort -n | head -n "$VERIFY_SAMPLE" >"$sample"
  while IFS="$TAB" read -r _ sha path; do
    if [ ! -f "$STORAGE_LOCAL_ROOT/$path" ]; then
      fail "object $path is missing"
    else
      have="$(sha256sum "$STORAGE_LOCAL_ROOT/$path" | cut -d' ' -f1)"
      [ "$have" = "$sha" ] || fail "object $path has sha256 $have, manifest says $sha"
    fi
    checked_objects=$((checked_objects + 1))
  done <"$sample"
fi

if [ "$failures" -gt 0 ]; then
  echo "verify: FAILED with $failures mismatches" >&2
  exit 1
fi
echo "verify: ok: alembic $have_alembic, $checked_tables tables, $checked_objects objects sampled"
