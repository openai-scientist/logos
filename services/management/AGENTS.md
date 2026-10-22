# AGENTS.md

Conventions for working on the Platform (`services/management` in the Logos monorepo). `README.md` explains what the Platform does; this file says how to change it safely. The root `AGENTS.md` holds the rules for the whole repo.

## Verify

Run from `services/management`. Use `uv run` for everything. From the repo root, `task verify:fast P=management` runs import rules, ruff and these tests.

| Check | Command |
|---|---|
| Light: unit tests of what you changed (every edit, seconds) | `task test:light` (repo root) |
| Impact: quick tests of touched lanes (before a commit) | `task test:impact` |
| Feature: all tests of lanes the branch touches (before a push) | `task test:feature` |
| Critical: whole suite, both event loops (before a merge, ~75s) | `task test:critical` |
| Fast tests (no app, DB or network) | `uv run pytest tests/unit -q` |
| Lint | `uv run ruff check src alembic tests scripts` |
| Format | `uv run ruff format --check src alembic tests scripts` |
| Import rules | `uv run lint-imports` |
| Migrations | `uv run python -m alembic <command>` |

While editing, run the relevant file or feature owner, for example
`uv run pytest tests/unit/connections -q` or `uv run pytest tests/integration/research -q`.
These are scoped checks. The tiers pick lanes from what changed: a change under `src/management/<area>/` for a mapped
area (`src_areas` in `scripts/affected-lanes.json`) selects that area's lanes; other source (core,
db, identity, infra, `main.py`) selects every lane.
Run the critical tier once, with lint, format and import rules, before final handoff or commit;
do not run it serially. Tiers, markers, lane map and timings are in `docs/testing.md`.
Tests run on SQLite in memory. Tests marked `live` need a real service and are skipped unless a `PLATFORM_*` variable is set (see `README.md`).

## Feature layout and layers

Each feature is a package: `src/management/<feature>/` with `router`, `schemas`, `service` and `models`. A feature may split these into sub-packages (for example `connections/router/`).

Layers, high to low. A module imports only from lower layers. `lint-imports` enforces this.

1. `research`, `monitoring`
2. `datasets`
3. `connections`
4. `projects`
5. `integrations`
6. `identity`, `notifications`
7. `audit`, `access`
8. `core`, `db`, `infra`

Rules:

- No module imports the router of another feature, or of its own.
- Features on the same layer (joined by `|` above) do not import each other's services.
- Model modules are shared data. Any feature may import `management.*.models`.
- `management/main.py` mounts the routers. It is in no layer.
- Alembic owns the schema. App startup never creates tables.

## Tests

- `tests/unit/`: no app, no database, no network. Marker `unit`.
- `tests/integration/<feature>/`: one folder per feature. Use the harness from `tests/helpers/harness.py` and the fixtures in `tests/conftest.py`.
- `tests/e2e/`: flows that cross features, over HTTP or against real servers.
- Shared helpers go in `tests/helpers/`. Fakes go in `tests/fakes/`.
- No test file imports another test file. Move shared code to `tests/helpers/` or `tests/fakes/`.
- A test that needs a real external service carries the `live` marker and skips itself without its `PLATFORM_*` variable.
- Assert behavior. Do not skip or weaken a test to make it pass.

## Engine contract

The Platform owns the HTTP contract between itself and the research engines.

- Wire models, routes and artifact schema ids live in `packages/contract` (`logos_contract`). Management imports them straight from `logos_contract`; it keeps no copy and no re-export module.
- After any change to them, run `uv run python scripts/export_contract.py` and keep the result in `docs/contract/`. From the repo root, run `task verify:contract`.
- `tests/unit/research/contracts/test_export_is_current.py` fails when `docs/contract/` is stale.
- An additive change raises the minor `contract_version`. A breaking change needs the user's decision first.

## Settings and secrets

- Settings are in `src/management/core/config.py`. A new setting needs an entry in `.env.example` with a one-line comment and its code default.
- Never read or commit `.env` or `.env.local`. Use `.env.example`; production settings are in `deploy/.env.example` at the repo root.
- Secrets stored in the database go through `SecretBox` (`src/management/infra`). Never log or return them.

## Errors

- A failure the code can foresee answers with an `APIError` that has its own `code` and a message telling the user what to do, never a bare 500. Example: a secret sealed under an earlier `CONNECTION_SECRET_KEY` answers `409 MODEL_KEY_UNREADABLE`, "The saved API key for the stage model can't be read. An admin needs to enter it again."
- The frontend shows `message` to the user and branches on `code`, so keep messages in plain English and codes stable.

## Streaming

- Server-sent event responses send `Cache-Control: no-cache, no-transform`, so a proxy in front of the API (the web app rewrites `/api/v1`) does not compress and buffer the stream.

## Test data

- Seeded users and records use `@example.com` addresses so no email reaches a real person. Remove what you seeded when the check is done.

