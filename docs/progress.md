# Progress

One line per finished step: step, exact verify command, result.

- M0 (in progress, stopped by the researcher 2026-10-18, NOT committed beyond the import commits):
  import done (`git rev-list --count import/<repo>` = 267/42/66/161, equal to origin/dev; 17/17 cited SHAs
  resolve; old repos unchanged: before/after rev-parse + status hash identical). `uv lock` OK with pins
  (drift: management 9 libs incl. pydantic 2.13.5→2.14.1; PI/i2h pytest 9.1.1→8.4.2; exd fastapi/pydantic
  patch). `docker compose -f deploy/docker-compose.dev.yml up -d` → 4× /health 200.
  Tests in workspace: management 1335 passed/92 skipped + 1 failed (schema export stale after pydantic
  drift; regenerated, contract unit tests 78 passed); idea2hypothesis 618 passed/1 skipped;
  experiment-design 991 passed/2 skipped; principal-investigator 1 failed
  (`tests/contract/test_vendor.py::test_vendor_matches_management`: vendored copy not updated to the
  regenerated schema). Extra skips in i2h/exd: tests that look for `management/docs/contract` "adjacent"
  (path changed by the monorepo layout). Open before commit: refresh PI vendor copy, fix the adjacent-path
  lookup, rerun `task verify:full`, set versions 1.0.0, commit.
