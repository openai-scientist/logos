# Decisions taken during implementation

Each entry: date, step, decision, reason, alternative. "Open" marks an item that needs the researcher.

## 2026-10-18 — M0

- D-M0-1. i2h imported whole at `stages/idea2hypothesis` (monorepo §4.2 import keeps history and paths).
  The researcher's 3b decision renames/splits it into `stages/objective` and `stages/hypothesis` as a
  separate step right after M1 (step "M1b"). Reason: import first, then refactor, each step green.
- D-M0-2. One lock with `[tool.uv] constraint-dependencies` pinning each library to the newest version any
  original `uv.lock` used. Without pins `uv lock` upgraded 22 libraries for management. Remaining drift
  (unavoidable, one version per library): see progress.md M0 line and `scripts/lock_drift.py`.
  pytest is 8.4.2 everywhere because management requires `<9` (others used 9.1.1).
- D-M0-3. i2h `requires-python` raised from `>=3.11` to `>=3.12` (monorepo §4.4).
- D-M0-4. Check "`git log --follow` shows old history" does not hold with `git subtree add` (git does
  not follow across the subtree merge). Replaced by: `git log import/<repo> -- <original path>` shows
  the old history (documented in docs/history/imports.md). The spec §4.2 already names this way.
- D-M0-5. management keeps `docker/Dockerfile` and its compose files for the old deploy; the monorepo
  image is `services/management/Dockerfile` (context = repo root). Dev stack: `deploy/docker-compose.dev.yml`
  (Postgres on host port 55432 to avoid clashing with a local Postgres).
- D-M0-6. Baseline of the original repos (temp clones at `origin/dev`, `-n 8`): management 1336 passed /
  92 skipped; experiment-design 992 / 1 skipped; principal-investigator 163; idea2hypothesis 618 passed,
  1 failed (`tests/unit/test_api_idle.py::test_wait_idle_returns_before_done_callback_cleanup`,
  subprocess `TimeoutExpired` under load; the failure exists before the import).

## 2026-10-18 — researcher decisions received mid-M0 (handoff 3b)

- Layout option A kept; add `task stage:<name>:dev` and path-scoped verify.
- i2h → `stages/objective` (package `objective`) + `stages/hypothesis` (package `hypothesis`) right after M1.
  New schemas `objective.contract/v1`, `hypothesis.registry/v1`, `hypothesis.map/v1`
  (these replace the names `discovery.hypotheses/v1` / `discovery.map/v1` of the discovery spec).
- exd drops its CLI; missing capabilities become API routes.
- From M1 on, code is written by `implementer` subagents; the main session reviews and accepts.
