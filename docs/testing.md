# Testing

Which tests to run after a change, for every project of the workspace. One selector,
`scripts/lanes.py`, serves the `task test:*` commands and CI, so a green local run and a green
CI run test the same thing. Its map is `scripts/lanes.toml`.

## Tiers

| Tier | Runs | When | Command |
|---|---|---|---|
| light | the test files that import the changed code themselves | every edit | `task test:light` |
| impact | quick tests of everything the changed code can reach, as whole lanes | before a commit | `task test:impact` |
| feature | like impact for the whole branch against `BASE` (default `origin/main`), slow and db tests too | before a push; CI on a pull request | `task test:feature` |
| critical | every test of every project | before a merge; CI on `main`, the merge queue, tags, nightly | `task test:critical` |

light and impact read your uncommitted work: staged, unstaged and untracked files. Extra pytest
arguments go after `--`, for example `task test:impact -- -k invite`. Set `N` for more or fewer xdist
workers (default 4). A run of three test files or fewer uses one process, because starting
workers costs more than it saves.

While you implement, run light after each edit and impact once before a commit. CI runs the
feature tier on a pull request with one job per project (about 4 minutes; 20 or more on one
machine), so a draft pull request is the cheaper place to run it. A project whose whole run takes
more than about 3 minutes on CI has `shards` in `lanes.toml` (management 4, writing 3,
experiment-design, execution and eval 2): CI splits its run across that many jobs with
pytest-split, balanced by the test times stored in `<project dir>/.test_durations`. A missing or
stale file still runs; pytest-split then guesses the time of a test it does not know. Refresh a
file after large test changes, from the project's folder:

```text
uv run --package <project> pytest -m "not live and not bench" -n 4 --store-durations --clean-durations
```

Two commands explain and check the selection:

- `task lanes:why -- <path>...` prints the tests a change selects and the import chain to each.
- `task lanes:doctor` checks the map: every file of the repository is mapped, and every
  `data_deps` entry and root exists. CI runs it. It cannot see which files tests read; `--trace`
  (below) can.

## How tests are selected

The selector parses the imports of every module of every project (about 1s; the parse is cached
in `.cache/lanes/`). A changed module selects the tests that import it, directly or through
other modules. The graph also sees `importlib.import_module("literal")`, f-string prefixes of
it, `pytest_plugins`, package `__init__` modules and every `conftest.py` above a test.

- **light** follows imports only through packages (`__init__` re-exports). When no test imports
  the code itself, it takes the tests that reach it through a test helper; when there are none,
  it runs impact for that module.
- **impact** and **feature** follow every import, and run each reached test file's whole lane
  (its folder). They stop at a composition root (`management.main`): a test that reaches code
  only through the app (over HTTP) is selected by what it calls instead. When code under
  `src/management/<area>` changes, these run: lane `tests/<kind>/<area>`, the cross-area lanes
  `tests/unit` and `tests/e2e`, and every test that names a URL path the area serves, itself or
  through a helper. The selector reads the routes from `APIRouter(prefix=...)` and
  `@router.<method>("...")`, and the paths from the strings and f-strings in tests. A path that
  starts with a value from elsewhere (`f"{PROJECTS}/{id}/datasets"`) matches at any place in a
  route. A path built entirely at run time (from variables only) cannot be seen: name at least
  one word of the path in the test or its helper.
- Each changed module finds its tests on its own. A module that no test reaches runs its whole
  project and every project that depends on it.

Other paths:

| Change | Selects |
|---|---|
| `uv.lock`, when only entries of workspace projects differ from the base (local work: `HEAD`; a branch: its merge base) | those projects and their dependents |
| a shared root (`uv.lock` with any other difference or that does not parse, root `pyproject.toml`, `.importlinter`, root `Taskfile.yml`, `.github/**`, the selector) | every project |
| a project's `pyproject.toml` or `shared` path (management: `alembic/**`, `docker/**`, `scripts/**`) | that project and its dependents |
| a file a test reads at run time (`[data_deps]`) | the lanes listed for it |
| a data file under `src` | the tests of the modules in its nearest folder that has code |
| a data file under `tests` | the lanes in and below its folder, else the whole project |
| a deleted module | the modules that still import it by name, else its project (and, for source, its dependents) |
| docs, `*.md`, `deploy/**`, Dockerfiles (`ignore`) | nothing |
| anything else | every project |

The rule: an unknown path never means "skip". When a test starts to read a new file at run time,
add the file to `[data_deps]`. `python scripts/lanes.py run --trace ...` records the files tests
open and fails when a change to one of them would not select the test.

## Markers

| Marker | Meaning | Left out of |
|---|---|---|
| `slow` | runs the whole engine, waits on real deadlines, or repeats a scenario | light, impact |
| `second_loop` | management: the asyncio run of a test that runs on asyncio and uvloop | light, impact |
| `db` | needs `PLATFORM_POSTGRES_TEST_URL` or `PLATFORM_MYSQL_TEST_URL` | light, impact |
| `live` | calls a real model or service; needs keys or a variable | every tier |
| `bench` | the full recovery bench (`stages/execution/tests/bench`); `task bench:recovery` | every tier |

In light and impact, when every selected test of a project is left out by the markers, the run
passes with a note to run a wider tier. In feature and critical, collecting no test fails.

## CI

`.github/workflows/ci.yml` is the one CI workflow. It runs on a pull request into `dev` or
`main`, on a push to them, nightly and by hand, with six jobs:

| Job | What it does |
|---|---|
| `checks` | import rules, ruff, the lane map (`lanes.py doctor`), `check_text.py`, `check_encoding_commits.py`, `check_wheels.py`, `check_conventions.py`, `task verify:contract` |
| `plan` | the feature tier against the base branch on a pull request, critical on every other event; whether the recovery bench runs |
| `test (<project>)` | one job per selected project from the saved plan (`lanes.py run --plan plan.json --project P`) |
| `images (<image>)` | builds one Dockerfile per job, the runner's sandbox and the backup image included, all at once |
| `bench` | `task bench:recovery`, when the change touches the registry, `report/judge.py` or the bench, and on a manual run |
| `gate` | passes when every job succeeded or was skipped; the one check to require |

`.github/workflows/deploy.yml` runs after CI passes on `main`: it pushes the images and redeploys.

## Analysis, runner, execution and tables

`logos-analysis`, `logos-tables` and `logos-runner` have no `slow` or `db` tests, and
`logos-execution` has no `db` tests (their `live` and `bench` tests run in no tier); `lanes.toml`
maps them like the other projects. The registry tests of `logos-analysis` compare every family with R reference values in
`packages/analysis/tests/fixtures/<name>_reference.json` (`means`, `regression`, `tables`,
`survey`, `cluster`).

R is a regeneration tool, never a CI dependency: CI reads the committed JSON and never runs R.

Regenerate a fixture only when a family changes. From `packages/analysis`:

```text
"%LOCALAPPDATA%/Programs/R/bin/Rscript.exe" tests/fixtures/<name>_reference.R
```

Commit the `.R`, `.csv` and `.json` files together. The JSON records the hash of its generator and
a test fails when it does not match. The header of the `regression`, `survey` and `tables` scripts
gives the one-line command that writes the hash; the `means` and `cluster` scripts write it
themselves.

## Recovery bench

The bench checks the registry and the judge rules on simulated data: it asks whether a wrong
`supported` verdict is as rare as it should be and whether a true effect is found. It lives in
`stages/execution/tests/bench` (helpers `scenarios.py`, `run.py`, `gates.py`, `report.py` and the
tests in `test_recovery.py`). The quick tests (each gate on hand-made counts, seeds stable across
processes, a 5-seed run of two families with every report field) run in the normal lane. One test
is marked `bench`: it runs all 14 families on `LOGOS_BENCH_WORKERS` worker processes (default 4,
about 150MB each) and takes about 10 minutes; the counts are those of one process.

```text
task bench:recovery
```

Env: `LOGOS_BENCH_NULL_SEEDS` (default 1000, the `null` scenario) and `LOGOS_BENCH_SEEDS` (default
200, every other scenario). The test writes `.cache/bench/recovery.json` (per family and scenario:
counts, rates, each gate's p-value) and prints the gate table. Run it after a change to
`packages/analysis/src/logos_analysis/registry/` or to `report/judge.py`; the `bench` job of CI
runs it on a pull request or push that touches those paths or the bench.

| Gate | Data | Passes when |
|---|---|---|
| false supported | `null`, target (the primary, tested at its own alpha) `supported` | binomial test against alpha / 2 for a family with a signed effect (the direction is predicted), against alpha for the others (`greater`): p >= 0.01 |
| FWER | `positive`, any of the 2 null secondaries `supported` | binomial test against 0.05 (`greater`): p >= 0.01 |
| wrong direction | `reverse`, target row `supported` | none of the seeds |
| confounder adjusted | `confounded`, target `supported` | binomial test against alpha (`greater`): p >= 0.01 |
| equivalence | `equivalence`, target `supported` | rate >= 0.90 |
| survey coverage | `survey`, 95% interval covers the population value | binomial test against 0.95 (`less`): p >= 0.01 |

Power and the other rates go in the report only. A failed gate is a finding about the registry or
the judge: change the code, never the threshold, the seed rule or a scenario.

## Discovery

`logos-discovery` tests replay recorded JSON answers of each source through `httpx.MockTransport`
and never touch the network; a request the recording does not cover fails the test. The one `live`
test (`packages/discovery/tests/test_live.py`) calls the real sources with no model. It skips
itself unless `LOGOS_LIVE_DISCOVERY=1` and no tier runs it:

```text
LOGOS_LIVE_DISCOVERY=1 uv run --package logos-discovery pytest packages/discovery/tests/test_live.py -m live -q
```

## Management

Lanes: `tests/unit/<area>` (no app, database or network), `tests/integration/<feature>` (the app
on SQLite in memory with fake servers), `tests/e2e` (flows across features). `core`, `db`,
`identity` and `infra` are imported by almost every module, so a change there runs nearly every
lane.

Two fixtures in `tests/conftest.py` keep the suite fast and small:

- `_release_apps` clears FastAPI's per-function caches after each test. They held every app a
  test built (about 180 apps and their databases per worker);
  `tests/integration/harness/test_harness_releases_app.py` fails if an app outlives its test.
- `_sqlite_on_the_loop` runs each aiosqlite statement on the event loop instead of its worker
  thread (0.15 ms instead of 0.9 ms on Windows). It still yields to other tasks after each
  statement. Real concurrency (locks, races) is the job of the `db` tests on PostgreSQL.

## Speed

Windows Defender scans every file a test opens (1–20 ms each). Tests that write many small files
are slow on Windows for this reason, not for their logic. Add the repository and the uv cache to
Defender's exclusions, or use a Dev Drive, to remove most of that cost.
