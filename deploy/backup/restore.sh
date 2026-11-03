#!/bin/sh
# Restores a backup set into an EMPTY database and an empty local store, then runs verify.sh.
# Run it by hand on a rebuilt host:
#   docker compose -f deploy/docker-compose.prod.yml run --rm --no-deps backup sh /backup/restore.sh
# (mount the storage volume read-write for a local store.) The stack must be stopped except db.
#
# Environment: as backup.sh, plus BACKUP_SET (a set name; default: the newest complete set).
set -eu

: "${BACKUP_REMOTE:?Set BACKUP_REMOTE to an rclone path}"
STORAGE_BACKEND="${STORAGE_BACKEND:-local}"
STORAGE_LOCAL_ROOT="${STORAGE_LOCAL_ROOT:-/storage}"
WORK="${BACKUP_WORK_DIR:-/work}"

if [ -z "${BACKUP_SET:-}" ]; then
  BACKUP_SET="$(rclone lsf "$BACKUP_REMOTE" --files-only -R | sed -n 's|/manifest.tsv$||p' | sort | tail -n 1)"
fi
[ -n "$BACKUP_SET" ] || { echo "no complete backup set in $BACKUP_REMOTE" >&2; exit 1; }
export BACKUP_SET
echo "restore: set $BACKUP_SET"

mkdir -p "$WORK"
rclone copyto "$BACKUP_REMOTE/$BACKUP_SET/platform.dump" "$WORK/restore.dump"
trap 'rm -f "$WORK/restore.dump"' EXIT

tables="$(psql -At -c "select count(*) from pg_tables where schemaname = 'public'")"
[ "$tables" = "0" ] || { echo "restore: the database is not empty ($tables tables)" >&2; exit 1; }
pg_restore --no-owner --exit-on-error -d "$PGDATABASE" "$WORK/restore.dump"

if [ "$STORAGE_BACKEND" = "local" ]; then
  rclone copy "$BACKUP_REMOTE/$BACKUP_SET/objects" "$STORAGE_LOCAL_ROOT"
fi
sh /backup/verify.sh
