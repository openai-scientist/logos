#!/usr/bin/env bash
# Restore drill: migrate a scratch database, seed it, back it up to a local directory, drop
# everything, restore into an empty stack and check the result. Then it breaks the restored
# data on purpose and checks that verification fails. Exit code 0 only when the restore is
# faithful and both checks of the broken data fail.
set -euo pipefail
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1
# Without the profile, "down -v" skips the volumes that only the tool services use.
export COMPOSE_PROFILES=tools

PROJECT=logos-drill
C="docker compose -p $PROJECT -f docker-compose.drill.yml"
run() { $C run -T --rm "$@"; }

cleanup() {
  $C down -v --remove-orphans >/dev/null 2>&1 || true
  for volume in drill_db drill_storage drill_remote drill_work; do
    docker volume rm -f "${PROJECT}_${volume}" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT
cleanup

step() { printf '\n== %s\n' "$1"; }
die() { printf 'DRILL FAILED: %s\n' "$1" >&2; exit 1; }

step "build the images"
$C build app backup

step "start an empty database and migrate it"
$C up -d --wait db
run app alembic upgrade head
head_rev="$(run app alembic heads 2>/dev/null | awk 'NF {print $1}' | tail -n 1)"
[ -n "$head_rev" ] || die "could not read the alembic head"
echo "head: $head_rev"

step "seed rows and objects"
run backup psql -v ON_ERROR_STOP=1 -f /drill/seed.sql
run backup sh -c '
  mkdir -p /storage/datasets/a /storage/artifacts/b/c /storage/.staging
  printf "first dataset\n" >/storage/datasets/a/data.csv
  printf "second dataset\n" >/storage/datasets/a/more.csv
  printf "an artifact\n" >/storage/artifacts/b/c/result.json
  printf "name with a space\n" >"/storage/artifacts/b/file with space.txt"
  head -c 100000 /dev/urandom >/storage/artifacts/b/blob.bin
  printf "unfinished upload\n" >/storage/.staging/partial
'

step "back up to a local directory"
run backup sh /backup/backup.sh
set_name="$(run backup sh -c 'ls /remote | sort | tail -n 1' | tr -d '\r')"
[ -n "$set_name" ] || die "no backup set was written"
echo "set: $set_name"
run backup sh -c "cat /remote/$set_name/manifest.tsv"
run backup sh -c "grep -c '^object' /remote/$set_name/manifest.tsv | grep -qx 5" ||
  die "the manifest must list the 5 finished objects and skip .staging"

step "drop the database and the storage"
$C down
docker volume rm "${PROJECT}_drill_db" "${PROJECT}_drill_storage" >/dev/null

step "restore into the empty stack"
$C up -d --wait db
run -e BACKUP_SET="$set_name" backup sh /backup/restore.sh

step "alembic current equals head"
current_rev="$(run app alembic current 2>/dev/null | awk 'NF {print $1}' | tail -n 1)"
echo "current: $current_rev"
[ "$current_rev" = "$head_rev" ] || die "alembic current $current_rev is not head $head_rev"

step "positive control: a changed object must fail verification"
run backup sh -c 'printf x >>/storage/datasets/a/data.csv'
if out="$(run -e BACKUP_SET="$set_name" backup sh /backup/verify.sh 2>&1)"; then
  die "verification passed on a changed object"
fi
echo "$out"
echo "$out" | grep -q "object datasets/a/data.csv has sha256" || die "the failure does not name the changed object"

step "positive control: a deleted row must fail verification"
run backup psql -v ON_ERROR_STOP=1 -c "delete from users where email = 'drill-1@example.com'"
if out="$(run -e BACKUP_SET="$set_name" backup sh /backup/verify.sh 2>&1)"; then
  die "verification passed on a deleted row"
fi
echo "$out"
echo "$out" | grep -q "table users has 4 rows, manifest says 5" || die "the failure does not name the users table"

printf '\nDRILL PASSED\n'
