# Architecture

Logos is an AI research platform. A researcher states one research case; engines turn it into a
data card, evidence-linked hypotheses and a reviewed experiment plan; an AI Principal
Investigator (PI) makes the pipeline decisions a researcher does not want to make.

This file explains how the parts fit and where each one lives. The code is the reference for
every name, field, default and enum; this file points to it instead of copying it.

## Contents

1. [The system](#the-system)
2. [Projects](#projects)
3. [Who owns what](#who-owns-what)
4. [A run, end to end](#a-run-end-to-end)
5. [The engine contract](#the-engine-contract)
6. [The engine skeleton](#the-engine-skeleton-logos_engine)
7. [The stages](#the-stages)
8. [The Platform](#the-platform-management)
9. [Oversight: the AI PI](#oversight-the-ai-pi)
10. [Eval](#eval)
11. [Extending Logos](#extending-logos)
12. [Configuration and deployment](#configuration-and-deployment)

## The system

```text
browser ──HTTP/SSE──> Platform (services/management) ──HTTP──> engines (stages/*)
                          │   ▲                                    │
                          │   └──── callbacks: events, artifacts ──┘
                          └──HTTP──> oversight (the AI PI) ──callback──┘
```

- The **Platform** is the only service a person talks to. It owns users, projects, data, runs,
  gates, the token budget, model keys and the audit log. It never reads or judges science.
- Each **engine** does the science of one stage. It has no user surface and no CLI. The
  Platform drives it over the engine contract; it answers with events and artifact uploads.
- **Oversight** is the AI PI: the Platform consults it at pipeline decisions (charter, stage
  outcome, failure, close) and a separate Critic reviews each finished stage.
- `packages/contract` holds the wire models every service shares; `packages/engine` holds the
  run loop every engine shares. Services talk only over HTTP; no service imports another.

## Projects

One uv workspace, one lockfile. Python 3.12 or newer.

| Directory | Distribution | Import | Env prefix | Entry point |
|---|---|---|---|---|
| `packages/contract` | `logos-contract` | `logos_contract` | none | library |
| `packages/engine` | `logos-engine` | `logos_engine` | none | library |
| `stages/dataset` | `logos-dataset` | `logos_dataset` | `DATASET_` | `dataset-api` |
| `stages/hypothesis` | `logos-hypothesis` | `logos_hypothesis` | `HYPOTHESIS_` | `python -m logos_hypothesis.main` |
| `stages/experiment-design` | `logos-experiment-design` | `logos_experiment_design` | `EXPERIMENT_DESIGN_` | `experiment-design-api` |
| `stages/writing` | `logos-writing` | `logos_writing` | `WRITING_` | `writing-api` |
| `services/oversight` | `logos-oversight` | `logos_oversight` | `OVERSIGHT_` | `oversight-api` |
| `services/management` | `management` | `management` | Platform settings | `uvicorn management.main:app` |
| `eval` | `logos-eval` | `logos_eval` | none | `python -m logos_eval.run`, `python -m logos_eval.flaws` |

`scripts/` holds workspace tooling (`lanes.py`, the test selector; see `docs/testing.md`).
`deploy/` holds the Compose files of the whole stack (build context: the repository root).

**One name per component.** A stage's directory, distribution, import, `engine_key`,
`stage_key`, schema prefix, event prefix and env prefix all use the same name
(`experiment-design` / `logos_experiment_design` / `experiment_design` / `EXPERIMENT_DESIGN_`).

**Import rules** (`.importlinter`, `task lint-imports`): `packages/*` import no stage or service;
a stage imports no other stage; stages and services never import each other. The Platform's
internal layers are in `services/management/pyproject.toml` (see [layers](#layers)).

## Who owns what

| Concern | Owner | Where |
|---|---|---|
| Users, projects, roles, data, files, audit | Platform | `services/management/src/management/*` |
| Run state, gates, decisions, send-back, accept | Platform | `management/research/` |
| Token budget, model keys (bring your own key), pricing | Platform | `management/research/`, admin settings |
| System settings (admin-edited, per engine) | Platform stores; engine declares the schema | `/api/v1/admin/engines/{key}/settings` |
| Wire models, routes, schema ids, contract version | contract | `logos_contract` (`base.CONTRACT_VERSION`) |
| Run loop, run store, outbox, gates, pause, recovery, LLM client, agent loop, `decide` | engine skeleton | `logos_engine` |
| The science of a stage: steps, prompts, packs, its review loop | each stage | `stages/<name>/src/logos_<name>/` |
| Pipeline decisions of the PI; the Critic's stage review | oversight | `logos_oversight` |

Share code only when two live copies exist: align their behaviour first, then move the code to
`packages/*`.

## A run, end to end

1. **The research case.** Every run starts from one `ResearchCase` (`logos_contract.case`): the
   researcher's intent, problem, context, constraints, references, domains and dataset, plus the
   PI's charter. Each stage reads it from `inputs.params.case`; nothing else carries the aim. A
   settled case changes only through a researcher amendment (its `version` rises); engines and
   the PI never change it.
2. **The pipeline.** A case with a dataset runs `dataset_first`: `dataset` → `hypothesis` →
   `experiment_design` (the plan is a statistical analysis plan). A case without one runs
   `default`: `hypothesis` → `experiment_design`. Pipelines are routing, not different inputs;
   they are the `PIPELINES` setting (`management.core.config`).
3. **A stage run.** The Platform starts the engine with the case, the input artifacts of the
   earlier stages (the schemas in the engine's `input_schemas`), the models (`stage` and
   `review`, with keys), integration keys, settings and the tokens the run has left.
4. **Inside the engine.** Steps run in order: draft, independent review, revise. A step may send
   the run back along a declared edge, a bounded number of times. Events and artifacts flow back
   to the Platform through callbacks.
5. **Gates.** In `light` mode the engine opens at most two gates for the researcher. In `auto`
   mode it opens none; the Platform answers review gates by rule and the PI decides the rest.
6. **Stage end.** The Critic reviews the finished stage; the PI then accepts it, sends it back,
   or escalates to the researcher. On accept the Platform records open blocking findings as
   obligations (known risks) and passes them to the next stage as `guidance` lines.
7. **Close.** After the last stage the PI writes the closing report; it must name every open
   obligation.

**Modes.** `light`: the researcher answers the gates and accepts each stage. `auto`: the PI
decides. Nothing else (no copilot, full or batch mode).

**Rules every part keeps.**

- *A run ends; it does not stop.* A limit (revision loops, token cap, a turn ceiling) ends a
  stage early on its best current output, marked not fully reviewed, with the gap recorded. Only
  cancel or a technical failure stops a run.
- *Questions never block.* An agent question gets its declared default through `ctx.assume`,
  recorded as an assumption that is not researcher intent.
- *Traceable, not perfect.* Code rejects only broken provenance or contract: bad shape, unknown
  ids, unresolved evidence references, numbers shown as sourced that were not. Any other content
  problem is retried, then kept as a finding or a known risk. It never fails a run.
- *Numbers come from code.* Statistics, counts and power come from calculators and profilers,
  never from model text.
- *Prompt and validator agree.* Every hard rule stated in a prompt is enforced by a validator,
  and every validator rule is stated in the prompt of the step it checks.
- *Keys live in memory.* Engines and the PI read no model or API key from the environment or a
  file; keys arrive with each request and are never written to disk, logs or events.

## The engine contract

`logos_contract` (`packages/contract/src/logos_contract/`) is the single definition of the wire
between the Platform, the engines and the PI. Its modules: `base` (version, enums, schema ids),
`runs` (run requests, state, gates), `service` (capabilities, health), `paths` (routes),
`events`, `activity`, `review` (findings, revisions), `artifacts` (stage-to-stage files), `case`
and `pi`.

**Versioning.** `CONTRACT_VERSION` follows semantic versioning. An additive change raises the
minor version; a breaking change needs the user's decision and a major version. The Platform
rejects an engine of another major version (`ENGINE_CONTRACT_MISMATCH`). Receivers ignore unknown
fields, except the models that carry secrets (`ModelConfig`, `Models`, `RunCreateRequest`),
which reject them.

**Generated JSON.** `services/management/scripts/export_contract.py` writes a JSON Schema and an
example for every wire model to `services/management/contract/` (`schema/`, `examples/`, `pi/`,
`activity/`). `tests/unit/research/contracts/test_export_is_current.py` fails when the files are
stale. Run the export after every contract change, then `task verify:contract`.

**Routes an engine serves** (all but public health need `X-Service-Key`; requests carry
`X-Request-ID` and `traceparent`; bodies have no wrapper):

| Method | Path | Body → answer |
|---|---|---|
| GET | `/health` | `Health` (details only with a valid key) |
| GET | `/capabilities` | `Capabilities` |
| POST | `/runs` | `RunCreateRequest` → `RunCreateResponse`, idempotent by `stage_run_id` |
| GET | `/runs/{engine_run_id}` | `RunState` |
| GET | `/runs/{engine_run_id}/events?after=&limit=` | `EventPage` |
| POST | `/runs/{engine_run_id}/gates/{gate_id}` | `GateAnswer` → `RunState` |
| POST | `/runs/{engine_run_id}/pause`, `/resume`, `/cancel` | → `RunState` |

The engine calls back at the `callback_url` of the run
(`{platform}{api_prefix}/internal/engines/{engine_key}/runs/{stage_run_id}`): `/events`
(`EventBatch`) and `/artifacts` (multipart `meta` + `file`). It downloads input artifacts from
their opaque `download_url` with its service key.

**Delivery.** `source_seq` starts at 1 and rises by one per event. On `EVENT_GAP` the engine
resends from `delivered_seq + 1`; on `STAGE_CLOSED` it stops and cancels local work. An artifact is
uploaded before any event names its Platform id. Activity events use the engine's prefix, are
declared in capabilities, and never contain prompts, full model replies or credentials.

**Errors** are `{code, message}` with stable codes; validation details hold only `loc`, `msg`,
`type` and never echo submitted values.

**Review.** Only the `reviewing` phase uses `models.review`; the two models must differ. A review
passes when no finding is `blocking`. An exhausted revision allowance or a failed reviewer leaves
a gate (in `light`) or the open findings (in `auto`); it never publishes as reviewed.

**PI routes** (`logos_contract.pi`): the PI serves `GET /health`, `GET /capabilities`,
`POST /consultations` (202, idempotent by `consultation_id`) and `GET /consultations/{id}`; it
answers at the Platform's `/internal/pi/consultations/{id}/result` and reads artifacts from
`/internal/pi/artifacts/{artifact_id}`.

## The engine skeleton (`logos_engine`)

An engine declares what it is and writes the science; the skeleton does the rest: the run loop,
the run store, the contract routes, the event outbox, gates, pause and cancel, restart recovery,
the token meter and budget, the LLM client and the agent loop.

```text
stages/<name>/src/logos_<name>/
    engine.py    the EngineSpec: read this file to know what the engine does
    steps/       one module per step: run(ctx) -> StepResult (sync or async)
    settings.py  the settings model (admin-edited on the Platform)
    main.py      serve(spec, client_factory)
    ...          prompts, literature, packs: the science
```

**`EngineSpec`** (`logos_engine.spec`): `steps` (`Step(key, label, phase, run)`), `edges` and
`max_loops` for every back edge, `gates` (`GateSpec`: `payload`, `apply`, optional `selection`),
`output_schemas`, `primary_artifact`, `input_schemas`, `settings_model`, `integrations`,
`activity_types`. The smallest complete example is `logos_engine.testing.sample`; a two-step
engine with a gate, settings and a review is `packages/engine/tests/test_extension.py`.

**`RunContext`** (`logos_engine.context`) is a step's only door to the world: `ctx.llm(role)`,
`ctx.read_text/read_json/read_bytes(step, name)`, `ctx.input(schema_id)`, `ctx.params`,
`ctx.settings`, `ctx.integrations`, `ctx.emit("<engine_key>.<event>", payload)`, `ctx.assume(...)`,
`ctx.checkpoint()` (raises when the run is paused or cancelled; call it between slow units),
`ctx.usage`, `ctx.budget`, `ctx.upload(...)`, `ctx.publish_review(...)`,
`ctx.publish_revision(...)`. Blocking twins (`*_blocking`) serve sync steps.

**What the skeleton guarantees.**

- A step is skipped on resume when its manifest still matches the hashes of its outputs and the
  upstream outputs it read. A back edge archives the affected steps to `attempts/<n>/`.
- A revision (`inputs.revision`) reuses the steps before `revise_entry`; findings reach the entry
  step through `ctx.revision`.
- A run reuses a finished prior run (`prior_engine_run_id`) with the step list that run recorded.
- After a restart, or when a provider stays down past the retry budget, a running run is paused
  with reason `interrupted`; the Platform resumes it with keys (`409 CREDENTIALS_REQUIRED`
  without them).

**LLM calls** (`logos_engine.llm`). `OpenAIClient` is the one client: one retry policy (per-model
overrides arrive in `ModelConfig.extra`) and one usage policy. A call with no usage report is
charged the input of its successful identical retry plus `max_tokens`, else `max_tokens`, and an
`<engine_key>.usage.assumed` activity says so. A 4xx rejection costs nothing. `run_call` is the
harness for one structured call with validation and repair.

**Choose the cheapest layer that works.**

| Layer | Use it when | Tool |
|---|---|---|
| Deterministic | a rule or a calculation gives the answer | plain code |
| Reasoning | the content is open-ended: write, judge, search | `ctx.llm(...).complete`, `run_call`, `run_agent` |
| Decision | the answer is one of a few known options and no rule gives it | `decide`, a human gate, the PI |

- **`run_agent`** (`logos_engine.agent`) is for work whose next action depends on what the agent
  observes (search hits, files, tool output). It writes an append-only log per agent
  (`agent-<key>.log.jsonl`); a rerun folds the log, so no logged model or tool call runs twice.
  Tool errors go back to the model; limits end the agent with a `stopped` reason and never raise.
  Tool state that later calls need goes through `observe` (it is restored on resume).
- **`decide`** (`logos_engine.decide`) answers a typed choice among options code lists:
  TypeSafe when the run has that integration, else one call with the `review` model, else the
  option marked `safe`. It never raises for a provider failure and never blocks a run.

**Testing an engine.** `logos_engine.testing` has `EngineHarness` (the real HTTP app with a
`FakePlatform`), `FakeLLMFactory`, `TranscriptLLM` (replays a logged agent strictly) and the
sample engine.

## The stages

Each stage's `engine.py` declares its steps, edges, gates and outputs; its settings model lists
every knob with its default. The tables below give the shape; the code gives the details.

### dataset

Reads the researcher's uploaded table and publishes an SPSS-style data card and a research
brief that ties the case to one question. Code computes every number; a model sees the data card
only, never a data row, and no row is copied into a published artifact.

| Step | Does |
|---|---|
| `ingest` | reads CSV, TSV, XLSX, SAV, ZSAV, DTA, Parquet or a zip (with a codebook); writes `table.parquet` |
| `profile` | profiles every column; builds the card and the exploration split |
| `describe` | the model fills labels, concepts, ordinal order and roles; researcher edits win |
| `explore` | experimental and off by default (see below) |
| `propose` | candidate questions, concerns and complete-case counts, ordered by code |
| `brief` | the objective and the brief (`dataset.brief/v1`, primary), which names the SHA-256 of the card |

Gates (`light`): `data_card_review`, `question_choice`. Disclosure rules live in `card.py` and
`DatasetSettings`: values are listed only up to `max_levels`, levels under `min_cell` are merged,
near-unique text is `free_text`, and every attribute records its source.
`explore` runs a Data Formulator analyst on the exploration rows. It is off because Data
Formulator shows sample rows to its model and its local sandbox is not a security boundary.

### hypothesis

Turns the research case into evidence-linked, falsifiable hypotheses from real literature.

| Step | Does |
|---|---|
| `understand` | frames the topic and decomposes the problem |
| `search` | plans queries, collects literature (Semantic Scholar, OpenAlex); researcher references join as given papers |
| `screen` | scores and shortlists papers; unscored papers are excluded with a reason |
| `extract` | evidence cards from abstracts (`evidence_scope: "abstract"`) |
| `synthesize` | research gaps |
| `hypothesize` | generation and debate |
| `critique` | independent review; revises while blocking findings remain (bounded) |
| `verify` | novelty (a heuristic, labelled as such) and the argument map |
| `lock` | applies the researcher's decision and publishes |

Gates (`light`): `shortlist` after `screen`, `hypotheses` after `verify`. Outputs:
`hypothesis.hypotheses/v1` (primary), `hypothesis.evidence/v1`, `hypothesis.argument_map/v1`.
A missing model, credential or literature result ends in a clear error, never in template output.
The science modules are numbered by stage (`workspace.py` maps step outputs to `stage-NN/`
folders). Contract checks over the science are in `pipeline/contracts.py`: `Findings.error` is
only for traceability; content rules are soft, retried, and surface as review findings.

### experiment_design

Turns the hypotheses into an independently reviewed, researcher-readable experiment plan. It
does not run experiments.

| Step | Does |
|---|---|
| `understand` | snapshots the inputs verbatim, frames the question, infers the research type |
| `ground` | datasets, benchmarks, baselines and code with verified sources |
| `design` | the plan and its experiment index |
| `critique` | Methodologist and Skeptic, then a bounded revision or a reframe |
| `verify` | a fresh final check with code checks |
| `lock` | publishes the exact reviewed plan bytes (`experiment_design.exp_plan/v1`, primary) |

Gates (`light`): `resources_review` after `ground`, `plan_review` after `verify`. The science
workspace is a filesystem store with checksummed manifests and an event journal
(`persistence/store.py`). Routing between revise, reframe and stop is code first
(`steps/routing.py`); the TypeSafe judge chooses only between REVISE and REFRAME when both are
legal. Statistics come only from calculators in `science/registry.py`, each tested against
independent reference values. The run's case enters the plan inputs as a `## Research case`
section; its constraints bind the plan and the critics turn breaches into findings.

### writing

Writes a research article from an experiment result package and publishes it as Markdown, LaTeX
and PDF. The experiment runs outside Logos, by the researcher's own scripts; its results arrive
as one package (`platform.experiment_result/v1`, `logos_contract.artifacts.experiment_result`):
the locked protocol, the matrix of jobs, the runs and attempts, the results, the data of each
figure, provenance and quality. Large files stay outside the object, named by sha256.
`check_result_package` rejects what shape cannot: unknown ids, records that contradict
themselves, a package marked complete that is not. The package holds results, never verdicts.

Seventeen steps in four blocks, one per stage the researcher sees:

| Block | Steps |
|---|---|
| Data | `intake` (the package in eight parts, every reference checked at Crossref, arXiv or OpenAlex), `data_report` (the standard report frame of 51 fields, the profile, the claim ceiling), `evidence` (the ledger, quotable source sentences, values recomputed from the package) |
| Argue | `axis` (every statement with its type and status), `debate` (each critical question of each claim's scheme: answered by the record in code, else critic, proponent and judge), `toulmin`, `graph` (AIF), `evaluate` (ASPIC+ grounded labels, the strength each claim may take, the frozen graph) |
| Write | `journal` (the writing contract from the journal profile), `outline`, `contracts` (each paragraph and each sentence planned), `draft` (writers side by side), `readback` (the draft read back against the frozen graph) |
| Verify | `journal_fit` (style measured and aligned without changing meaning), `review` (method, evidence and writing reviewers), `revision` (only the touched sentences patched), `signoff` (final checks, back matter, PDF by tectonic) |

Gates (`light`): `lock_claims` after `evaluate`, `sign_manuscript` after `signoff`. Inside the
steps the researcher is asked, through `ctx.ask`, whether to start from the record, how strongly to
word the findings, and what the record cannot settle (an analysis outside the plan, an
inconclusive result, a deadlocked claim, a widened claim, reviewers who disagree); auto takes the
recommended answer. **The ledger** holds every number the paper may print under a key; a writer
prints it with `{{key}}` and code renders it, so no model types a result. **Obligations** are what
an honest report must contain, each with the ledger keys that show it is met. **Style**
(`style.py`) holds the rules of scientific writing code can check: claim strength against the
ceiling, causal words, "significant" without a test, an overstated null result, wordiness,
readability, abbreviations, title and abstract conventions. **The journal** is a `JournalProfile`;
only `generic` exists until the journal stages supply one.

## The Platform (`management`)

FastAPI, PostgreSQL (SQLAlchemy async, Alembic), files on a local volume or Cloudflare R2, email
through Resend. Swagger UI at `/docs` is the reference for every public route.

**Features.** Passwordless sign-in (emailed code or link; optional Google), cookie sessions with
CSRF tokens; projects with fixed roles (Project Manager, Researcher, Reviewer; Platform Admin
above), invitations, archive and restore; versioned datasets (CSV or XLSX upload, or import from
a data connection: PostgreSQL, MySQL, BigQuery, Google Sheets and Drive, Prometheus, InfluxDB);
project files; runs with gates, results and comments; notifications and run events over SSE; an
audit log of every change; admin pages for usage, settings, models and log monitoring.

**Rules that always hold.** A project has one active run (`409 RUN_ACTIVE`) and one active
Project Manager. An archived project is read-only. A non-member gets `404` for everything in a
project. Project status is derived from its data and runs, except `completed`. Datasets are
versioned, never overwritten. Connection credentials are sealed with `CONNECTION_SECRET_KEY`
(`SecretBox`) and never returned. A run's token budget covers every stage and every PI
consultation; when it is spent the run is `budget_exceeded` until a member raises it.

**Errors.** A foreseeable failure answers an `APIError` with a stable `code` and a plain message
that tells the user what to do. Public routes answer in an envelope (`success`, `message`,
`data`, `meta` or `error`); engine and PI callbacks use bare bodies.

### Layers

Each feature is a package `src/management/<feature>/` with `router`, `schemas`, `service` and
`models`. A module imports only from lower layers (enforced by `lint-imports`):

```text
research | monitoring
datasets
connections
projects
integrations
identity | notifications
audit | access
core | db | infra
```

No module imports a router. Features on one layer do not import each other's services. Model
modules are shared data. `main.py` mounts the routers and is in no layer. Alembic owns the
schema; startup never creates tables.

### Runs and engines

`ENGINES` maps an engine key to `{base_url, service_key, timeout_seconds}`. `PIPELINES` maps a
pipeline name to its ordered stages (`{stage_key, engine, loop_back_to}`). The Platform keeps no
code per engine: a new stage is configuration. The research flow lives in
`management/research/`: `orchestrator.py` (stage transitions), `stage_runs.py`, `healing.py`
(infra failures are healed so a run reaches its last stage), `pi/` (consultations and applying
decisions), `engines/` (the engine client and callbacks).

## Oversight: the AI PI

The Platform asks the PI (`services/oversight`) for the charter, the stage outcome, the failure
response and the closing report. The service answers `202`, runs the PI agent in the background
and posts a `ConsultationResult` to the callback.

- The **PI agent** starts from a briefing and investigates with tools: read artifacts and the lab
  notebook, search literature (OpenAlex), check datasets (Hugging Face Hub), write notes. It ends
  with `decide`.
- The **Critic agent** answers `stage_review` on another model, with read tools only. It checks
  charter fit, accepted risks, researcher directives and integrity; it does not re-review the
  science.
- **Guards in code** (`guards.py`) check every decision: an allowed action, known ids, an allowed
  send-back target, a blocked item accepted only as a named known risk, an answer to every
  serious Critic point, every researcher directive cited, every open obligation named at close.
  A violation returns to the agent as an observation. Capability is added as a tool or a guard,
  not as prompt text.
- The PI never ends a run. With blocking findings and no send-back allowed it accepts with one
  hand-off line per open finding.
- The service holds no run state; it keeps one redacted file per consultation so that
  `GET /consultations/{id}` can answer after a lost callback.

## Eval

`eval/` (`logos_eval`) holds scored benches that call real models: hypothesis cases and
`python -m logos_eval.flaws`, the recall of the experiment-design critics on plans with seeded
flaws (`eval/flaws/`). Never run a bench while a live run shares the same model gateway: the
extra load causes 503s that fail the run.

## Extending Logos

None of these needs an edit to the core (`packages/*`, the Platform, oversight). If one seems to,
stop and report it.

**Add a stage** named `my_stage`:

1. Create `stages/my-stage` (distribution `logos-my-stage`, import `logos_my_stage`) with
   `engine.py`, `steps/`, `settings.py`, `main.py` and `tests/`. Copy the Dockerfile of
   `experiment-design` and change the package name.
2. `main.py` calls `serve(spec, client_factory)`. The environment holds only infrastructure:
   `MY_STAGE_SERVICE_KEY` (required), `MY_STAGE_RUNS_ROOT`, `MY_STAGE_PORT`.
3. Add the service to `deploy/docker-compose.*.yml`, the engine to `ENGINES` and a stage to
   `PIPELINES`. Its `input_schemas` must be outputs of an earlier stage.
4. Add the project to `Taskfile.yml`, `.github/workflows/ci.yml`, `scripts/lanes.toml` and
   `.importlinter` (root packages, stage independence, the leaf rules of contract and engine).
5. Run `uv lock`, `task lanes:doctor` and `task verify:fast P=logos-my-stage`.

**Add a step**: write `steps/<key>.py`, add a `Step` to the spec (list order is run order),
declare any back edge in `edges` and `max_loops`, and call `ctx.checkpoint()` between slow units.

**Add a gate**: write `payload`, `apply` and (when the researcher picks items) `selection`; add a
`GateSpec` with `modes={light}`. At most two gates per run; `apply` returns `None` or a step key
from `edges[after_step]`. Inside a step, use `ctx.assume`, never a question.

**Add a setting**: add a field with a default to the stage's settings model and read
`ctx.settings.<field>`. The engine publishes the schema in its capabilities; an admin edits the
value on the Platform; a running run keeps the values it started with. Integrations are settings
too; their keys arrive with the request.

**Add an output**: name it `<engine_key>.<artifact>/vN`, list it in `output_schemas`, and let a
later stage read it through `input_schemas` and `ctx.input(schema_id)`. Only the contract's
`review.findings/v1`, `revision.diff/v1` and `revision.response/v1` may use another prefix. A
change to a published schema is a new version.

## Configuration and deployment

- **Infrastructure** comes from the environment: each engine reads only `<PREFIX>SERVICE_KEY`,
  `<PREFIX>RUNS_ROOT` and `<PREFIX>PORT`; oversight reads `OVERSIGHT_SERVICE_KEY`,
  `OVERSIGHT_STORE_DIR`, `OVERSIGHT_HOST`, `OVERSIGHT_PORT`. The Platform's settings are
  `management.core.config.Settings`, documented line by line in
  `services/management/.env.example` (production: `deploy/.env.example`).
- **Behaviour** is not environment: run budgets, revision limits, the PI Critic switch, engine
  settings and model keys are admin settings stored by the Platform (`/admin/settings`,
  `/admin/engines/{key}/settings`, `/admin/models`).
- **Local stack**: copy `services/management/.env.example` to `.env.local` there, then
  `task platform:up` and `task platform:migrate` start PostgreSQL and the API on
  `127.0.0.1:8080`; `deploy/docker-compose.dev.yml` runs the engines and oversight beside it. `DEFAULT_ADMIN_EMAIL` creates a first admin locally; without `RESEND_API_KEY`, emails
  (and sign-in codes) go to the API log.
- **Production** is one stack, `deploy/docker-compose.prod.yml`, deployed from the images that
  `.github/workflows/deploy.yml` pushes after CI passes on `main`. A `migrate` service runs
  `alembic upgrade head` before the API starts. The API sits behind a TLS proxy that must not
  buffer SSE streams; storage volumes are backed up with the database.
