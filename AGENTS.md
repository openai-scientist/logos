# Logos: rules for agents and contributors

How to change this repository safely. `docs/architecture.md` explains what each part does and
how they fit; `docs/testing.md` explains which tests run when. The code is the source of truth:
when a doc and the code disagree, the code wins and the doc gets fixed.

Logos is the code of OpenAI-Scientist, an agentic scientist that helps students and novice
researchers do data-driven research on existing tabular datasets. Five connected stages (dataset,
hypothesis, experiment design, execution, writing) keep questions, literature, analysis, results and
claims traceable. AI review agents question the work so the researcher can reflect; code verifies
it; the researcher approves the critical decisions. Judge a change against this purpose.

One uv workspace, one lockfile (`uv.lock`), Python 3.12 or newer. Remote `origin` is
openai-scientist/logos; `main` is the default branch. Commit or push only when asked; never
rewrite history. Logos v1 (observational statistics) is parked on tag `logos-v1-parked`; do not
rebuild it here.

```text
packages/   contract, engine, tables, discovery, analysis (logos_<name>): shared libraries, no service
stages/     dataset, hypothesis, experiment-design, execution, writing: one HTTP engine per stage
services/   management (the Platform), oversight (the AI PI), runner (computes next to the data)
eval/       scored benches with real models (logos_eval)
scripts/    workspace tooling (lanes.py: the test selector)
deploy/     Compose files of the whole stack
docs/       architecture.md, testing.md, known-limits.md, privacy.md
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
| `task bench:recovery` | after a registry or judge change (about 10 minutes) |
| `task bench:dataset` | after a change of the dataset stage's checks (generated tables, no model; about 50 minutes) |
| `task lint-imports`, `task ruff` | import rules; lint of every project |

Projects: `management`, `logos-oversight`, `logos-dataset`, `logos-hypothesis`,
`logos-experiment-design`, `logos-execution`, `logos-writing`, `logos-runner`, `logos-contract`, `logos-engine`,
`logos-tables`, `logos-discovery`, `logos-analysis`, `logos-eval`. The machine has little
memory: keep xdist at `N=4` (the default; four management workers peak at about 2.5GB) and never
run two suites at once.

## Commit messages

Every commit message has this structure (merge commits keep git's default subject):

```text
type(scope): imperative description, lowercase, no final period, at most 100 characters

What changed and why, in short paragraphs or "-" bullets wrapped at 100 characters.

Contract X.Y.Z (additive | breaking).        <- only when the contract changed
Frontend impact: none. | Frontend impact: <what the frontend can notice>
```

- `type` is one of `feat` (new behaviour), `fix` (a defect), `refactor` (same behaviour, new
  structure or removed code), `test`, `docs`, `ci` (CI, Taskfile, lanes, Compose), `chore`.
- `scope` is the one name of the component the change is mainly in (`engine`, `contract`,
  `dataset`, `hypothesis`, `experiment-design`, `execution`, `writing`, `management`, `oversight`,
  `runner`, `tables`, `analysis`, `discovery`, `eval`); use `harness` for a change across stages.
- One change per commit: do not mix unrelated work under one subject.
- The `Frontend impact:` line is always present.

## Hard rules

- **Secrets.** Never read, print or copy `.env` files or keys. Engines and the PI read no model
  or API key from the environment; keys come with the Platform request and live in memory only.
- **Traceable and conforming.** Code rejects broken provenance or contract. Each model output that
  enters a scientific object has one control: derive, bound, check or judge. A failed method check
  is recorded by code and lowers the grade or verdict where they depend on it; any other content
  problem is retried, then kept as a finding; none fails a run.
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
- **Compare before building.** Before you write a mechanism the repository does not have yet (a
  parser, a protocol client, a statistical method, a sandbox), look for an open-source
  implementation on GitHub and compare its approach with yours.

## Contract (`packages/contract`)

- Wire models, routes and schema ids live only in `logos_contract`. No service keeps a copy;
  stages take wire names from it, never as string literals.
- `CONTRACT_VERSION` (`logos_contract/base.py`) stays 1.0.0 until the product is finished: a wire
  change does not raise it. Keep a wire change additive; a breaking change needs the user's
  decision first.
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
- **discovery**: a model sees repository metadata only, never a data row. Coverage, ranks and ids
  come from code. A `manual` candidate is never imported; the Platform downloads only from
  `IMPORT_HOSTS`.
- **dataset**: a model never sees a data row and no row reaches a published artifact. One
  exception: for a source with a public license that sits on the cloud, a model may read at most
  `public_sample_rows` rows from the exploration part; an upload counts as such a source only when
  its licence is public, and local data always stay aggregate only.
  Every JSON
  goes through `jsonsafe.to_jsonable`. What a model reads goes through one view per object
  (`AGENT_VIEWS`); an object with no view is not readable. A table that may hold data rows is never
  read as documentation. A rule can cut a value only when the researcher confirms it. One exception:
  the model names a column's type, the limits come from the code's own sourced library, the code
  checks that the type fits the data, and the change touches at most `auto_fix_share_max` of the
  column's cells and can be undone; a change to an exposure or outcome also asks for a two-version
  sensitivity analysis. A rule from a
  codebook is a proposal, its values stay, and it yields a limit and a sensitivity request. The data
  card, the pair fitness and the screening read the table the recipe leaves and are computed again
  when the recipe changes. A pair ceiling is only `descriptive` or `association`: time order is
  asked after hypotheses exist.
- **hypothesis**: every card, evidence-map cell and hypothesis references stored records
  (checked in `evidence/` and `hypotheses.py`). Cards are abstract-level: code checks that each
  quote is in the abstract and each effect number is in its quote. PRISMA counts, the evidence
  map, gaps and the contribution type come from code, never from model text. Prior art is a
  label, never a reason to drop a hypothesis. The selection is the pinned `hypothesis.select_set`
  question. A new science output field needs a check in `evidence/` or `hypotheses.py` and a line
  in the system prompt of `engine.py`. No `utils/` package and no catch-all helpers module.
- **experiment_design**: never invent evidence, computations, answers, acceptance or
  superiority. Statistics come only from `science/registry.py` calculators, each tested against
  independent reference values; power for a model without a closed form comes only from the
  simulation diagnosis on the twin. The twin is built only from released aggregates, never from a
  relation with an outcome. The SAP and the preregistration are rendered from the plan and never
  parsed back; status, approval and gaps travel in metadata. The estimand and the lock are the
  researcher's pinned actions; agent proposals are not researcher intent, only recorded
  researcher replies are. Regenerate the statistics fixture with
  `uv run --with statsmodels tests/fixtures/stats_reference.py` and commit generator and fixture
  together.
- **execution**: the locked plan runs as it is. Code computes every confirmatory and robustness
  result before the agent acts, posts it to the Platform's envelope and keeps only its receipt:
  no estimate is in the workspace before `request_unseal`. Every verdict, flag, grade and next
  step comes from code (`report/judge.py`, `report/grade.py`) and the plan's locked
  interpretation table. A result has three layers, all from code and none from a model: the run
  status of each program (`computed`, `not_computed:<code>`, `blind_end`, `deviated`,
  `control_failed`), the verdict of each test, read only from the estimate, the locked decision
  rule and Holm, and the assessment of each claim (`supported`, `unsupported`, `inconclusive`,
  `invalid` with sub-codes) from the locked rule table in `report/assessment.py`. A program that
  did not compute has no verdict (the wire's `not_tested` copies its status) and its claim is
  never `unsupported`. No layer writes an earlier one: a flag, a validity condition (such as an
  unconfirmed timing) or a freshness label acts only on the grade and the assessment, never on
  the verdict. Before the unseal the agent may investigate blind: it runs only outcome-blind ops
  on the confirmation rows (`investigation.py`, through `logos_tables.firewall.blind_call`),
  never reads an outcome with another column, never changes the plan and never runs a
  confirmatory analysis. Each finding names a condition of its hypothesis or a rung of the
  if-then tree, and code classifies it: `within_plan` (a registered rung), `amendment` (the
  researcher approved it; a change record labelled `before_unseal`) or `limitation` (a gap). Code
  computes an amended main program again and seals it in the envelope as a second result beside
  the locked one, which stays final; after the unseal the amended result leads and the locked one
  is reported as a sensitivity analysis. The report closes with a hash before the unseal and
  never holds the run back. The agent explores only after the unseal; a subgroup finding is a
  candidate only above its permutation noise bar, and its tier comes from code (reserve rows,
  then the validation source). A post hoc analysis is labelled and never judged.
- **writing**: a model never types a result: every number is a ledger mark (`{{key}}`) that code
  prints, and a typed numeral must appear in the package's own text. Verdicts come from each
  analysis's decision rule in code (`evidence.py`), never from a model. A citation names a source
  `sources.py` verified; an unconfirmed reference is quarantined, never cited. Claim statuses,
  IN/OUT labels and the claim ceiling come from code (`frame.py`, `argument.py`). A new hard rule
  goes into `paper.py` or `style.py` and the prompt of its step in `prompts.py`.

## Runner and tables (`services/runner`, `packages/tables`, `packages/analysis`)

- Every computation over a table is a call of `logos_tables.ops`; a local file is reached only
  through a runner `table` job. An op that writes new keys or words into its answer adds them to
  `TABLE_WORDS` in `logos_runner/firewall.py`.
- Every op sets its `outcome_blind` flag (`OUTCOME_BLIND` in `logos_tables/ops.py`). A flagged op
  takes the sealed `outcomes` and reads each only alone or through its empty cells. While a lock's
  results are sealed (`TableAsk.blind_outcomes`), only a flagged op that declares every outcome
  answers on rows other than the exploration part, and the firewall withholds an answer that
  changes when an outcome's values are shuffled among its rows.
- The firewall is the last check before a result leaves the runner: a result that breaks a rule
  is not sent. Code never runs without isolation; a host without Docker answers
  `sandbox_unavailable`.
- Every registry family (`logos_analysis/registry`) is tested against R reference values;
  regenerate a fixture as `docs/testing.md` says.
- A change of how `logos_analysis/frame.py` encodes a table raises the `version` of the regression
  families (`registry/contract.py`) and adds its digest to `tests/test_encoding_version.py`.
  `eval/recompute/recompute.py` changes in its own commit, never with the encoding
  (`python scripts/check_encoding_commits.py`).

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

The benches in `eval/` call real models and spend quota. Run one only when asked, and never while
a live run shares the same model gateway. `task bench:recovery` is not one of them: it uses
simulated data and no model.

## Repository layer (`.github`, Taskfiles, Dockerfiles, ignore files, env examples)

One pattern for each kind of file. `scripts/check_conventions.py` (CI `checks`) enforces the
workflow, Taskfile, Dockerfile and ignore-file rules.

- **Workflows.** CI is one workflow, `ci.yml`; deploy is `deploy.yml`. A job name is lowercase,
  with a matrix value in parentheses (`test (<project>)`). Every step has a short sentence-case
  name. An action is used at its major tag (`actions/checkout@v4`). A new check is a step of
  `checks` or a job that `gate` needs, never a new workflow.
- **Taskfiles.** A task name is lowercase, `group:name` (`test:light`, `bench:recovery`). Every
  task has a `desc` that starts with a capital and says what it does and when to run it. No task
  only renames another task or chains existing ones.
- **Dockerfiles.** Every base image is pinned by digest. A Python image builds in two stages from
  the same `python:3.12-slim-bookworm` digest: `builder` runs `uv sync --frozen --no-dev
  --no-editable --package <project>` with uv copied from the one pinned uv image, `runtime`
  copies the environment. The last stage runs as a user that is not root (`USER app`); an image
  that must run as root is named in `ROOT_USER` of the check with its reason. A new Dockerfile
  goes into the `images` job of `ci.yml`, and into `deploy.yml` when it is deployed.
- **Ignore files.** `.gitignore` and `.dockerignore` keep env files (`.env`, `.env.*`,
  `*.env.local`; `.env.example` stays) and `plans/` out; `.dockerignore` keeps `.git` and caches
  out too. A pattern that can match nothing is removed.
- **Env examples.** `services/management/.env.example` lists every field of the Platform's
  `Settings`; `deploy/.env.example` lists every variable `deploy/docker-compose.prod.yml` reads.
  Each variable or group has one `#` line above it, and a placeholder is plainly fake.
- **Check scripts.** A check is `scripts/check_<what>.py`: a docstring with its command,
  `problem: ...` lines and a non-zero exit on any problem, and tests in `scripts/tests` with a
  case that shows it catches a violation.
