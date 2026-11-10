#!/bin/sh
# Smoke test of a deploy, run by the Deploy workflow after Dokploy starts the update.
#
# It polls PUBLIC_URL/api/v1/health/ready and PUBLIC_URL/api/v1/system/features until both
# answer, or SMOKE_TIMEOUT seconds pass. Readiness must answer 200. The features route needs a
# signed-in user, so 200, 401 and 403 all prove the API serves it; a 5xx or no answer does not.
# When the time runs out it pins PREVIOUS_IMAGE_TAG (read before the update), redeploys, and
# exits 1. It never prints the Dokploy key or the saved env of the stack.
#
# Environment:
#   PUBLIC_URL           address of the API as users reach it, without a trailing slash (required)
#   PREVIOUS_IMAGE_TAG   IMAGE_TAG saved before the update; empty or "latest" means no rollback
#                        is possible
#   DOKPLOY_URL, DOKPLOY_API_KEY, DOKPLOY_COMPOSE_ID   needed for a rollback
#   SMOKE_TIMEOUT        seconds to wait for both probes (default 300)
#   SMOKE_INTERVAL       seconds between two tries (default 5, at least 1)
#   SMOKE_SETTLE         seconds to wait before the first try, so the old stack is not probed
#                        (default 30)
#   SMOKE_DRY_RUN=1      print each Dokploy action in place of calling Dokploy
#   SMOKE_CURL           command that replaces curl (for tests)
set -eu

CURL=${SMOKE_CURL:-curl}
TIMEOUT=${SMOKE_TIMEOUT:-300}
INTERVAL=${SMOKE_INTERVAL:-5}
SETTLE=${SMOKE_SETTLE:-30}
[ "$INTERVAL" -ge 1 ] || INTERVAL=1

if [ -z "${PUBLIC_URL:-}" ]; then
  echo "PUBLIC_URL is required: set the repository variable PUBLIC_URL to the address of the API"
  exit 2
fi
BASE=${PUBLIC_URL%/}

status_of() {
  # shellcheck disable=SC2086
  code=$($CURL --silent --output /dev/null --write-out '%{http_code}' --max-time 10 "$1" 2>/dev/null) || code=000
  echo "$code"
}

probe_once() {
  ready=$(status_of "$BASE/api/v1/health/ready")
  features=$(status_of "$BASE/api/v1/system/features")
  echo "ready=$ready features=$features"
  [ "$ready" = 200 ] || return 1
  case "$features" in 200 | 401 | 403) return 0 ;; esac
  return 1
}

dokploy() {
  # shellcheck disable=SC2086
  $CURL --fail-with-body --silent --show-error --max-time 60 -H "x-api-key: $DOKPLOY_API_KEY" "$@"
}

rollback() {
  previous=${PREVIOUS_IMAGE_TAG:-}
  if [ -z "$previous" ] || [ "$previous" = latest ]; then
    echo "No previous IMAGE_TAG commit was saved, so no rollback is possible. Fix the stack by hand."
    return 1
  fi
  if [ "${SMOKE_DRY_RUN:-}" = 1 ]; then
    echo "DRY RUN: ROLLBACK to previous SHA $previous: pin IMAGE_TAG and call compose.deploy"
    return 0
  fi
  echo "ROLLBACK to previous SHA $previous"
  work=$(mktemp)
  # A rollback runs with `set -e` off. An env that was not read must never be written back: the
  # update replaces the whole saved env of the stack.
  dokploy "$DOKPLOY_URL/api/compose.one?composeId=$DOKPLOY_COMPOSE_ID" >"$work.raw" || return 1
  jq -r '.env // ""' "$work.raw" >"$work.src" || return 1
  rm -f "$work.raw"
  grep -q '^IMAGE_TAG=' "$work.src" || { rm -f "$work" "$work.src"; return 1; }
  grep -v '^IMAGE_TAG=' "$work.src" >"$work" || true
  echo "IMAGE_TAG=$previous" >>"$work"
  jq -n --arg id "$DOKPLOY_COMPOSE_ID" --rawfile env "$work" '{composeId: $id, env: $env}' >"$work.body" || return 1
  rm -f "$work" "$work.src"
  dokploy -X POST "$DOKPLOY_URL/api/compose.update" -H "Content-Type: application/json" \
    -d @"$work.body" >/dev/null || return 1
  rm -f "$work.body"
  dokploy -X POST "$DOKPLOY_URL/api/compose.deploy" -H "Content-Type: application/json" \
    -d "{\"composeId\":\"$DOKPLOY_COMPOSE_ID\"}" >/dev/null || return 1
}

sleep "$SETTLE"
elapsed=0
while :; do
  if probe_once; then
    echo "Smoke test passed"
    exit 0
  fi
  [ "$elapsed" -lt "$TIMEOUT" ] || break
  sleep "$INTERVAL"
  elapsed=$((elapsed + INTERVAL))
done

echo "Smoke test failed after ${TIMEOUT}s"
rollback || echo "The rollback did not finish. Fix the stack by hand."
exit 1
