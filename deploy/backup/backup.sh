#!/bin/sh
# One backup set: a pg_dump -Fc of the Platform database, a copy of the stored objects (local
# store only), a manifest, and an upload to BACKUP_REMOTE. Then it deletes sets older than
# BACKUP_KEEP_DAYS. The manifest is uploaded last: a set without a manifest is incomplete.
#
# Environment:
#   PGHOST PGUSER PGPASSWORD PGDATABASE  the Platform database
#   STORAGE_BACKEND                      local or r2 (default local)
#   STORAGE_LOCAL_ROOT                   where the local store is mounted (default /storage)
#   BACKUP_REMOTE                        an rclone path: offsite:bucket/logos, or a directory
#   BACKUP_KEEP_DAYS                     default 14
#   BACKUP_WORK_DIR                      scratch space for one set (default /work)
#
# Manifest (manifest.tsv, tab separated):
#   backup <stamp> | storage <local|r2> | alembic <revision>
#   table <name> <row count> | object <sha256> <path relative to the store>
set -eu

: "${BACKUP_REMOTE:?Set BACKUP_REMOTE to an rclone path}"
STORAGE_BACKEND="${STORAGE_BACKEND:-local}"
STORAGE_LOCAL_ROOT="${STORAGE_LOCAL_ROOT:-/storage}"
BACKUP_KEEP_DAYS="${BACKUP_KEEP_DAYS:-14}"
WORK="${BACKUP_WORK_DIR:-/work}"
TAB="$(printf '\t')"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
set_dir="$WORK/$stamp"
rm -rf "$set_dir"
mkdir -p "$set_dir"
# The lists of tables and objects go through files, not pipes, so a failing psql or find
# stops the script.
lists="$WORK/$stamp.lists"
trap 'rm -rf "$set_dir" "$lists"' EXIT

echo "backup $stamp: dumping $PGDATABASE"
pg_dump -Fc -f "$set_dir/platform.dump"

manifest="$set_dir/manifest.tsv"
{
  printf 'backup%s%s\n' "$TAB" "$stamp"
  printf 'storage%s%s\n' "$TAB" "$STORAGE_BACKEND"
  printf 'alembic%s%s\n' "$TAB" "$(psql -At -c 'select version_num from alembic_version')"
} >"$manifest"

# Counts come right after the dump. A write between the two shows as a small difference
# when a restore is checked; a restore drill runs against a quiet database.
psql -At -c "select tablename from pg_tables where schemaname = 'public' order by tablename" >"$lists"
while IFS= read -r table; do
  count="$(psql -At -c "select count(*) from \"$table\"")"
  printf 'table%s%s%s%s\n' "$TAB" "$table" "$TAB" "$count"
done <"$lists" >>"$manifest"

if [ "$STORAGE_BACKEND" = "local" ]; then
  [ -d "$STORAGE_LOCAL_ROOT" ] || { echo "storage root $STORAGE_LOCAL_ROOT is missing" >&2; exit 1; }
  echo "backup $stamp: copying objects from $STORAGE_LOCAL_ROOT"
  mkdir -p "$set_dir/objects"
  (cd "$STORAGE_LOCAL_ROOT" && find . -type f -not -path './.staging/*') | sed 's|^\./||' | sort >"$lists"
  while IFS= read -r path; do
    mkdir -p "$set_dir/objects/$(dirname "$path")"
    cp "$STORAGE_LOCAL_ROOT/$path" "$set_dir/objects/$path"
    sha="$(sha256sum "$set_dir/objects/$path" | cut -d' ' -f1)"
    printf 'object%s%s%s%s\n' "$TAB" "$sha" "$TAB" "$path"
  done <"$lists" >>"$manifest"
else
  echo "backup $stamp: objects live in the R2 bucket, off this host; only the database is dumped"
fi

# Everything but the manifest first.
rclone copy "$set_dir" "$BACKUP_REMOTE/$stamp" --exclude manifest.tsv
rclone copyto "$manifest" "$BACKUP_REMOTE/$stamp/manifest.tsv"
echo "backup $stamp: uploaded to $BACKUP_REMOTE/$stamp"

# Retention runs only after a successful upload, so a broken job never empties the remote.
rclone delete "$BACKUP_REMOTE" --min-age "${BACKUP_KEEP_DAYS}d"
rclone rmdirs "$BACKUP_REMOTE" --leave-root
date -u +%s >"$WORK/last_success"
echo "backup $stamp: done"
