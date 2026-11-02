# Logos: rules for agents and contributors

How to change this repository safely. `docs/architecture.md` explains what each part does and
how they fit; `docs/testing.md` explains which tests run when. The code is the source of truth:
when a doc and the code disagree, the code wins and the doc gets fixed.

One uv workspace, one lockfile (`uv.lock`), Python 3.12 or newer. Remote `origin` is
openai-scientist/logos; `main` is the default branch. Commit or push only when asked; never
rewrite history. Logos v1 (observational statistics) is parked on tag `logos-v1-parked`; do not
rebuild it here.

```text
packages/   contract (logos_contract), engine (logos_engine): shared libraries, no service
stages/     dataset, hypothesis, experiment-design, writing: one HTTP engine per stage
services/   management (the Platform), oversight (the AI PI)
eval/       scored benches with real models (logos_eval)
scripts/    workspace tooling (lanes.py: the test selector)
deploy/     Compose files of the whole stack
docs/       architecture.md, testing.md
```

## Verify

Run from the repository root.

| Command | When |
|---|---|
| `task test:light` | every edit: the tests that import what you changed (any project) |
| `task test:impact` | before a commit: quick tests of everything the change can reach |
| `task test:feature` | before a push: the branch against `origin/main`, slow tests too (CI on a PR) |
| `task test:critical` | before a merge: every test of every project (CI on `main`) |
| `task lanes:why -- <path>` | which tests a change selects, and why |
| `task test P=<project> -- -k name` | quick tests of one project while iterating |
| `task verify:fast P=<project>` | import rules, ruff and one project's quick tests |
| `task verify:contract` | after a contract change |
| `task lint-imports`, `task ruff` | import rules; lint of every project |

Projects: `management`, `logos-oversight`, `logos-dataset`, `logos-hypothesis`,
`logos-experiment-design`, `logos-writing`, `logos-contract`, `logos-engine`, `logos-eval`. The machine has little
memory: keep xdist at `N=2` (the default) and never run two suites at once.

## Hard rules

- **Secrets.** Never read, print or copy `.env` files or keys. Engines and the PI read no model
  or API key from the environment; keys come with the Platform request and live in memory only.
- **Traceable, not perfect.** Code rejects only broken provenance or contract (bad shape, unknown
  ids, unresolved evidence references, invented numbers shown as sourced). Any other content
  problem is retried, then kept as a finding or a known risk; it never fails a run.
- **A run ends; it does not stop.** A limit ends a stage on its best output with the gap
  recorded. Questions never block: use `ctx.assume`.
- **Numbers come from code**, never from model text.
- **Prompt and validator agree.** State every hard validator rule in the prompt of the step it
  checks, and enforce every hard prompt rule with a validator.
- **No fake output in `src/`.** A missing model, credential or source ends in a clear error;
  test doubles live under `tests/` only.
- **The wire is stable.** Keep every HTTP route, shape, status code and enum the frontend uses.
  Never edit the frontend repository (`ai-research-platform-fe`). State any change the frontend
  could notice in the commit message and the PR description, under "Frontend impact".
- **Code text stands alone.** Comments, docstrings and test names never cite a plan, a spec
  section, a rule id or a run nickname; write the rule out (`python scripts/check_text.py`).
- **One name per component** (directory, distribution, import, `engine_key` = `stage_key`, schema,
  event and env prefix). No old names: not `i2h`, not `exd`, not `experiment_plan`.
- **Share code only when two live copies exist.** Align the behaviour first, then move the code
  to `packages/*`. No engine-specific name in `packages/*`, the Platform or oversight.
- **Settings, not environment.** The environment holds infrastructure only (service key, runs
  root, port; the Platform's `Settings`). Every behaviour knob is a field with a default in a
  settings model, edited by an admin on the Platform. Never add a field without a consumer.
- **Tests assert behaviour.** Never skip or weaken a test to make it pass. A test that needs a
  real service carries the `live` marker and skips itself without its variable. Seeded users use
  `@example.com` addresses; remove what you seeded.

## Contract (`packages/contract`)

- Wire models, routes and schema ids live only in `logos_contract`. No service keeps a copy;
  stages take wire names from it, never as string literals.
- Any wire change raises `CONTRACT_VERSION` (`logos_contract/base.py`): minor for additive,
  major for breaking, and a breaking change needs the user's decision first.
- After a change run `cd services/management && uv run python scripts/export_contract.py`, commit
  the JSON in `services/management/contract/`, then `task verify:contract`.

## Engines (`packages/engine`, `stages/*`)

- Read the stage's `engine.py` first: it is the whole flow.
- A step uses only `ctx`. It never calls another engine, reads the Platform database or accepts
  its own result. Do not rebuild run store, outbox, budget or recovery in a stage.
- `ctx.emit` takes only `<engine_key>.*` names; declare every activity type in the spec.
- An agent (`run_agent`) must beat the cheaper option: plain code, then one call, then an agent.
  `decide` is never a gate.
- No CLI and no config file in an engine; the HTTP app is the entry point.
- **dataset**: a model never sees a data row and no row reaches a published artifact. Every JSON
  goes through `jsonsafe.to_jsonable`. `explore` stays off until Data Formulator runs in its
  docker sandbox.
- **hypothesis**: every card, gap and hypothesis references stored records (checked in
  `pipeline/contracts.py`). Cards are abstract-level. Literature support is a label, never a
  gate. `Findings.error` is for traceability only; content rules use `soft_error`/`expect`. A new
  science output field needs a check in `pipeline/contracts.py` and a line in
  `prompts/stages.yaml`. No `utils/` package and no catch-all helpers module.
- **experiment_design**: never invent evidence, computations, answers, acceptance or
  superiority. Statistics come only from `science/registry.py` calculators, each tested against
  independent reference values; no mixed-model power. Publication copies the exact reviewed
  Markdown bytes; status, approval and gaps travel in metadata. Agent proposals are not
  researcher intent; only recorded researcher replies are. Regenerate the statistics fixture with
  `uv run --with statsmodels tests/fixtures/stats_reference.py` and commit generator and fixture
  together. A new finding category goes into `contracts.py` `FINDING_CATEGORIES` and the contract
  `FindingCategory`.
- **writing**: a model never types a result: every number is a ledger mark (`{{key}}`) that code
  prints, and a typed numeral must appear in the package's own text. Verdicts come from each
  analysis's decision rule in code (`evidence.py`), never from a model. A citation names a source
  `sources.py` verified; an unconfirmed reference is quarantined, never cited. Claim statuses,
  IN/OUT labels and the claim ceiling come from code (`frame.py`, `argument.py`). A new hard rule
  goes into `paper.py` or `style.py` and the prompt of its step in `prompts.py`.

## Platform (`services/management`)

- Run its commands from `services/management`. Alembic owns the schema
  (`uv run python -m alembic ...`); never edit an applied migration; startup never creates
  tables. Never point a developer command at a production database.
- Respect the layers in `pyproject.toml` (`lint-imports`): no module imports a router; features
  on one layer do not import each other's services; model modules are shared.
- A new setting goes in `core/config.py` and in `.env.example` with a one-line comment.
  Database secrets go through `SecretBox`; never log or return them.
- A foreseeable failure answers an `APIError` with a stable `code` and a plain-English message
  that tells the user what to do; the frontend branches on `code`.
- SSE responses send `Cache-Control: no-cache, no-transform`.
- Tests: `tests/unit` (no app, database or network), `tests/integration/<feature>` (the harness
  in `tests/helpers/harness.py`), `tests/e2e` (across features). Shared helpers go in
  `tests/helpers/`, fakes in `tests/fakes/`; no test file imports another test file. Name at
  least one literal word of every URL path a test calls, so the test selector can link it to the
  router that serves it.

## Oversight (`services/oversight`)

- Add capability as a tool (`tools.py`) or a guard (`guards.py`), not as prompt text. Prompts
  state principles and decision formats only.
- Every rule that must hold is enforced in code and returns to the agent as an observation.
- The PI never ends a run; stage outcomes offer no `stop`.
- Store only `ConsultationRequest.redacted()`. Trace summaries are one line and never contain
  artifact content.
- Tests never touch the network: use `tests/helpers.py` (`ScriptedLLM`, `FakePlatform`,
  `FakeWeb`).

## Eval (`eval`)

Benches call real models and spend quota. Run one only when asked, and never while a live run
shares the same model gateway.
