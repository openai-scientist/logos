#!/bin/sh
# Stands in for curl in the smoke test: prints the status code that FAKE_READY or FAKE_FEATURES
# names, by the last argument (the URL). FAKE_LOG, when set, receives each URL called.
for url; do :; done
[ -z "${FAKE_LOG:-}" ] || echo "$url" >>"$FAKE_LOG"
case "$url" in
  */health/ready) printf '%s' "${FAKE_READY:-200}" ;;
  */system/features) printf '%s' "${FAKE_FEATURES:-401}" ;;
  *) printf '000' ;;
esac
