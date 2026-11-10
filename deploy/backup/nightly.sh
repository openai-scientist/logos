#!/bin/sh
# Runs backup.sh once a day at BACKUP_HOUR_UTC (default 3). A failed run is tried again after
# an hour; the healthcheck reports unhealthy when no run has succeeded for 36 hours.
set -u
hour="${BACKUP_HOUR_UTC:-3}"
hour=$(( ${hour#0} + 0 ))  # 08 and 09 are not octal numbers
WORK="${BACKUP_WORK_DIR:-/work}"
mkdir -p "$WORK"
touch "$WORK/started"

while true; do
  now="$(date -u +%s)"
  today="$(date -u +%Y-%m-%d)"
  next="$(date -u -d "$today $(printf '%02d' "$hour"):00:00" +%s)"
  [ "$next" -gt "$now" ] || next=$((next + 86400))
  echo "next backup in $((next - now)) seconds"
  sleep $((next - now))
  until sh /backup/backup.sh; do
    echo "backup failed; trying again in one hour" >&2
    sleep 3600
  done
done
