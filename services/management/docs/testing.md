# Testing

How the Platform's tests are organised and which of them to run when. Commands run from the repo
root unless they start with `uv run` (those run from `services/management`).

## Layout

- `tests/unit/<area>`: no app, no database, no network.
- `tests/integration/<feature>`: the app on SQLite in memory, with fake servers.
- `tests/e2e`: flows across features, over HTTP or against real servers.

Each folder is a **lane** in `scripts/affected-lanes.json`. Every test file belongs to exactly one
lane (`tests/unit/test_affected_tests.py` checks this). `src_areas` maps a feature's source to
its lanes. A change to anything else (core, db, identity, infra, `main.py`, `tests/helpers`,
`tests/conftest.py`, the lockfile) selects every lane: these are on every request's path, so a
narrower choice would miss tests.

## Markers

| Marker | Meaning | Left out of |
|---|---|---|
| `slow` | waits on real deadlines or repeats a scenario at every stage | light, impact |
| `second_loop` | the asyncio run of a test that runs on asyncio and uvloop | light, impact |
| `db` | needs `PLATFORM_POSTGRES_TEST_URL` or `PLATFORM_MYSQL_TEST_URL` | light, impact |
| `live` | needs a real external service; skips itself without its variable | every tier |

## Tiers

| Tier | Runs | When | Command |
|---|---|---|---|
| light | unit lanes of your uncommitted changes (all unit tests for a shared change) | every edit | `task test:light` |
| impact | quick tests of every lane your uncommitted changes touch | before a commit | `task test:impact` |
| feature | every test, slow ones too, of the lanes the branch touches against `origin/main` | before a push | `task test:feature` |
| critical | the whole suite, both event loops | before a merge; CI | `task test:critical` |

A tier never narrows to nothing when source changed. A light run whose lanes have no unit tests
widens to those lanes, a deleted test owner runs the whole suite, and a failed git diff runs
everything. When a light or impact run's lanes hold only slow, db or live tests it passes with a
note to run a wider tier. CI runs the whole suite on every pull request.

Add `N=8` to use more workers (default 4). Extra pytest arguments go after `--`, for example
`task test:impact -- -k invite`.

Measured on a 16GB Mac with 4 workers (2026-10-22):

| Change | light | impact | feature | critical |
|---|---|---|---|---|
| `src/management/research/orchestrator.py` | 2s (65) | 26s (338) | 41s (481) | 78s |
| `src/management/connections/connectors/values.py` | 4s (146) | 14s (687) | 27s (722) | 78s |
| `src/management/core/config.py` (shared) | 6s (391) | 50s (1,482) | 74s (1,661) | 78s |

## Memory

FastAPI caches every endpoint and dependency function it sees (`fastapi.dependencies.models`,
4096 entries each). Each test builds a new app, so these caches kept about 180 apps and their
databases alive per worker, up to 4.5GB in all with 8 workers. The autouse fixture
`_release_apps` in `tests/conftest.py` clears them after every test, and
`tests/integration/harness/test_harness_releases_app.py` fails if an app outlives its test.
A full run with 4 workers now peaks at about 2GB.
