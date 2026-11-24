# Architecture

Local Nodes report a capability manifest through `PUT /internal/runner/capabilities`. The Platform
stores it with a timestamp on each connected runner and passes the registered runner's manifest
to local dataset stages. Missing core computation families end the stage with
`LOCAL_NODE_CAPABILITY`; unsupported optional computations and fixed `not_computed` refusals
leave gaps. A null manifest preserves the Python runner's existing capability assumptions.

The dataset owner's Local Node release policy governs whether a signed aggregate waits on
Desktop. Standard automatically sends eligible Hypothesis exposure scans and supported Design
table checks (`relations`, `covariate_screen`, `collinearity`, and `unit_icc`) after the Rust gate.
Strict asks for each release, and the first Confirmation release requires Desktop review under
either policy. Logos verifies the signed result independently of whether Desktop review occurred.
Refused or unsupported jobs leave a gap.

The Logos Auto preset governs research actions. Routine reads and computations run automatically
by default. Hypothesis selection, defining the Design estimand and Plan Lock remain pinned to the
researcher. An away run can publish an unfinished Design with an estimand gap and no Plan Lock.

Logos is an AI research platform. A researcher states one research case; engines turn it into a
data card, evidence-linked hypotheses and a reviewed experiment plan; an AI Principal
Investigator (PI) makes the pipeline decisions a researcher does not want to make.

This file explains how the parts fit and where each one lives. The code is the reference for
every name, field, default and enum; this file points to it instead of copying it. What the
code does not do yet, or does only in part, is listed in `docs/known-limits.md`.

## Contents

1. [The system](#the-system)
2. [Projects](#projects)
3. [Who owns what](#who-owns-what)
4. [A run, end to end](#a-run-end-to-end)
   and [the project record](#the-project-record)
5. [The engine contract](#the-engine-contract)
6. [The engine skeleton](#the-engine-skeleton-logos_engine)
   and [public dataset discovery](#public-dataset-discovery-logos_discovery)
7. [The stages](#the-stages)
8. [The runner](#the-runner-servicesrunner) and [the seal](#the-seal)
9. [The Platform](#the-platform-management)
10. [Oversight: the AI PI](#oversight-the-ai-pi)
11. [Eval](#eval)
12. [Extending Logos](#extending-logos)
13. [Configuration and deployment](#configuration-and-deployment)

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
  outcome, failure, close).
- `packages/contract` holds the wire models every service shares; `packages/engine` holds the
  run loop every engine shares. Services talk only over HTTP; no service imports another.

## Projects

One uv workspace, one lockfile. Python 3.12 or newer.

| Directory | Distribution | Import | Env prefix | Entry point |
|---|---|---|---|---|
| `packages/contract` | `logos-contract` | `logos_contract` | none | library |
| `packages/engine` | `logos-engine` | `logos_engine` | none | library |
| `packages/tables` | `logos-tables` | `logos_tables` | none | library |
| `packages/discovery` | `logos-discovery` | `logos_discovery` | none | library |
| `packages/analysis` | `logos-analysis` | `logos_analysis` | none | library |
| `stages/dataset` | `logos-dataset` | `logos_dataset` | `DATASET_` | `dataset-api` |
| `stages/hypothesis` | `logos-hypothesis` | `logos_hypothesis` | `HYPOTHESIS_` | `python -m logos_hypothesis.main` |
| `stages/experiment-design` | `logos-experiment-design` | `logos_experiment_design` | `EXPERIMENT_DESIGN_` | `experiment-design-api` |
| `stages/execution` | `logos-execution` | `logos_execution` | `EXECUTION_` | `execution-api` |
| `stages/writing` | `logos-writing` | `logos_writing` | `WRITING_` | `writing-api` |
| `services/runner` | `logos-runner` | `logos_runner` | `RUNNER_` | `runner` |
| `services/oversight` | `logos-oversight` | `logos_oversight` | `OVERSIGHT_` | `oversight-api` |
| `services/management` | `management` | `management` | Platform settings | `uvicorn management.main:app` |
| `eval` | `logos-eval` | `logos_eval` | none | `python -m logos_eval.run` |

`packages/tables` reads the table formats (csv, xlsx, sav, dta, parquet, zip) and holds the
split and row-mask rules; the dataset stage and the runner both use it, so they see the same rows.
`packages/discovery` finds public datasets for a research problem (see
[Public dataset discovery](#public-dataset-discovery-logos_discovery)).
`packages/analysis` holds the registry of analysis families and the preparation of an analysis
frame (population filters, transforms, complete cases) from a table and its data card.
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
| Pipeline decisions of the PI | oversight | `logos_oversight` |

Share code only when two live copies exist: align their behaviour first, then move the code to
`packages/*`.

## A run, end to end

1. **The research case.** Every run starts from one `ResearchCase` (`logos_contract.case`): the
   researcher's intent, problem, context, constraints, references, domains and dataset, plus the
   PI's charter. Each stage reads it from `inputs.params.case`; nothing else carries the aim. A
   settled case changes only through a researcher amendment (its `version` rises); engines and
   the PI never change it.
2. **The pipeline.** A run that names none starts the pipeline of the `dataset_pipeline` setting
   when it has a dataset and of the `default_pipeline` setting when it has none; both default to
   `dataset_first`: `dataset` → `hypothesis` → `experiment_design` → `execution` (the plan is a
   statistical analysis plan). The deployed `default` pipeline is `hypothesis` →
   `experiment_design`. Pipelines are routing, not different inputs; they are the `PIPELINES`
   setting (`management.core.config`). In `dataset_first`, `experiment_design` may loop back to
   `hypothesis`, and `execution` to `hypothesis` or `experiment_design`. A run may also name a second dataset version of the project
   (`validation_dataset_version_id`, with a dataset version): the dataset stage gets it as a
   validation source (`ExtraSource`, role `validation`), and the run's engines may download that
   file, so a candidate can be replicated on it. It may name PDF files of the project
   (`documentation_file_ids`, with a dataset version): the dataset stage reads them as the
   documentation of the data (`ExtraSource`, role `documentation`), and a named file cannot be
   deleted.
3. **A stage run.** The Platform starts the engine with the case, the input artifacts of the
   earlier stages (the schemas in the engine's `input_schemas`), the project views when other runs
   of the project left records, the models (`stage` and `review`, with keys), integration keys,
   settings and the tokens the run has left (see [The project record](#the-project-record)).
4. **Inside the engine.** Steps run in order: draft, independent review, revise. A step may send
   the run back along a declared edge, a bounded number of times. Events and artifacts flow back
   to the Platform through callbacks.
5. **Gates.** In `light` mode a stage declares at most three gates and opens at most two in one run. In `auto`
   mode it opens none; the Platform answers review gates by rule and the PI decides the rest.
6. **Stage end.** The PI accepts the finished stage, sends it back,
   or escalates to the researcher. On accept the Platform records open blocking findings as
   obligations (known risks) and passes them to the next stage as `guidance` lines.
7. **Close.** After the last stage the PI writes the closing report; it must name every open
   obligation.

**Modes.** `light`: the researcher answers the gates and accepts each stage. `auto`: the PI
decides. These are the only two modes. Without a `permission_policy` in the request, `light` runs
the `milestones` preset with the researcher present: content and drafting actions run and join a
review item (`<engine_key>.inbox_item` event and `inbox.json`), while pinned actions, spending and
every action that records a statement as the researcher's own (a floor of `must_ask`) ask first.
Such a question (a `Checkpoint`) says what is decided, why, what approval does and the risk, and,
when an established method stands behind the decision, that idea with its source.
In a stage that sets `stage_review` (dataset and hypothesis, where a note can revise the output),
near its end (in the review step, after the independent review) a present researcher
at `milestones` gets one question that lists, in plain words, what the agent did for them and the
review findings still open. They accept, or send the stage back with a note: the note reaches the
stage's revise step as the researcher's instruction, is kept as the researcher's own put
(`researcher_notes`) and is asked again, at most `stage_review_max_rounds` times. A note past the
limit, or one that changes nothing, stays a gap. A stage with no review item, an away researcher,
`co_work`, `autopilot`, and the stages that do not opt in (experiment design and execution, whose
pinned lock and unseal questions are the review) get no such question, and nothing is then recorded as accepted by them.
A request that carries a policy keeps it, so a student can choose `co_work` and be asked before
every content action. `auto` runs `autopilot` with the researcher away.

**Rules every part keeps.**

- *A run ends; it does not stop.* A limit (revision loops, token cap, a turn ceiling) ends a
  stage early on its best current output, marked not fully reviewed, with the gap recorded. Only
  cancel or a technical failure stops a run. The project's stage time limit is one of these: the
  Platform asks the engine to finish (`/finish`), which closes the stage budget like the token
  cap. The stage fails with `STAGE_TIME_LIMIT` only when it has no primary output, or when the
  engine has not ended it `stage_finish_grace_seconds` after the request.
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

## The project record

A project keeps one append-only record of its research, so a later run can read what earlier runs
tried. The table is `project_records` (`management/research/models.py`). A record is never changed
or deleted while the project lives; a newer record replaces an older one by naming it in
`supersedes`. A record has a kind (`stage_outcome`, `test`, `decision`, `answer`, `assumption`,
`finding`, `note`), a source (`code`, `researcher`, `model`), the claim key and claim scope, the
hypothesis ids, the dataset snapshot and the split digest of its rows, and a payload of ids and
words. It never holds an estimate, an interval or a p value.

- **Writers** (`project_record.py`) append at the end of each stage run, at each decision and
  answer, and when the PI adds a note that passes the note validator. Each writer names its fact
  with a `dedupe_key`, so writing it twice adds nothing. `backfill_project` writes the records of
  stored runs that have none.
- **Views** (`project_views.py`) are pure functions of the records. `record_view` is the one place
  that decides what a stage may see of a record: it copies named fields, and it shows a verdict
  word or a grade only for a record made on another dataset snapshot than the viewing run's.
- **The artifact.** At the start of a stage run the Platform builds the views and stores them as
  one frozen input file, `platform.project_views/v1` (`ProjectViews`, `project_artifact.py`), so a
  replay reads the same copy. A run whose project has no record of another run gets no file. A
  failure to build the views never fails the run: the file is empty and says why in `gaps`. The
  views hold a brief, the claims by status (`contested`, `supported`, `not_supported`,
  `unresolved`), the `tried` counts of procedures per snapshot and rows, the open work and the
  records. The platform setting `project_brief_chars` (default 6000) caps the brief; the oldest
  detail is cut first and `brief_cut` counts it. `project_lesson_min_runs` (default 3) is the
  number of stage runs in which a kind of review finding recurs before the brief lists it as a
  lesson.
- **Tools.** The harness gives every agent task `project_brief` and `project_records` (the filters
  are claim key, hypothesis id and snapshot; twenty records a page). Oversight has the same two
  tools. They read the file alone.
- **`prior_tests`** (`logos_execution/data/subgroups.py`) sums the `tried` count of a procedure on
  the run's snapshot and the lock's split digest. Execution uses it to raise the noise bar of the
  subgroup scan and to widen the Bonferroni family of the reserve test.
- **`prior_unseals`** (`jobs/prior_unseals.py`) is a separate input of the experiment design and
  execution stage runs. It lists the claims (claim key and scope) that other runs of the same
  owner already unsealed on a dataset file with the same hash, with run ids and a count. It labels
  a plan (the lock question) and a verdict (`not_fresh`) and prevents nothing.

## The engine contract

`logos_contract` (`packages/contract/src/logos_contract/`) is the single definition of the wire
between the Platform, the engines and the PI. Its modules: `base` (version, enums, schema ids),
`runs` (run requests, state, gates), `service` (capabilities, health), `paths` (routes),
`events`, `activity`, `review` (findings, revisions), `artifacts` (stage-to-stage files), `case`
and `pi`.

**Versioning.** `CONTRACT_VERSION` stays 1.0.0 until the product is finished: a wire change does
not raise it. A wire change stays additive; a breaking change needs the user's decision. The
Platform rejects an engine of another major version (`ENGINE_CONTRACT_MISMATCH`). Receivers ignore
unknown fields, except the models that carry secrets (`ModelConfig`, `Models`, `RunCreateRequest`),
which reject them.

**Generated JSON.** `services/management/scripts/export_contract.py` writes a JSON Schema and an
example for every wire model to `services/management/contract/` (`schema/`, `examples/`, `pi/`,
`activity/`). Schema ids (`urn:research-contract:<name>`) carry no version; `manifest.json` holds
the contract version.
`tests/unit/research/contracts/test_export_is_current.py` fails when the files are
stale. Run the export after every contract change, then `task verify:contract`.

**Routes an engine serves** (all but public health need `X-Service-Key`; requests carry
`X-Request-ID` and `traceparent`; bodies have no wrapper):

| Method | Path | Body → answer |
|---|---|---|
| GET | `/health` | `Health` (details only with a valid key) |
| GET | `/capabilities` | `Capabilities` |
| POST | `/runs` | `RunCreateRequest` → `RunCreateResponse`, idempotent by `stage_run_id` |
| GET | `/runs/{engine_run_id}` | `RunState` |
| DELETE | `/runs/{engine_run_id}` | → last `RunState`; cancels a live run, removes the run directory and the run from the manager; later calls answer 404 |
| GET | `/runs/{engine_run_id}/events?after=&limit=` | `EventPage` |
| POST | `/runs/{engine_run_id}/gates/{gate_id}` | `GateAnswer` → `RunState` |
| POST | `/runs/{engine_run_id}/pause`, `/resume`, `/cancel` | → `RunState` |
| POST | `/runs/{engine_run_id}/finish` | `RunFinishRequest` → `RunState`; ends the stage on its best output with `gap` in the gaps (idempotent; 404 unknown run, 409 ended run) |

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
`POST /consultations` (202, idempotent by `consultation_id`), `GET /consultations/{id}` and
`DELETE /consultations/{id}` (removes the record and the folder; 404 when unknown); it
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
`ctx.usage`, `ctx.budget`, `ctx.upload(...)`, `ctx.publish_review(...)`. Blocking twins
(`*_blocking`) serve sync steps.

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
`FakePlatform`), `FakeLLMFactory`, `ReplayLLM` (replays recorded model replies) and the
sample engine.

## Public dataset discovery (`logos_discovery`)

`packages/discovery` finds public datasets for a research problem. It is shared code with no
engine-specific name: a stage calls `discover(ctx, problem, ...)` from a step. It returns `Candidates` (`logos_contract.artifacts.discovery`): the search brief, the
ranked candidates and the gaps.

**Sources.** Each source client in `sources/` searches one kind of repository and normalizes the
answer to a `Hit`: DataCite (an index of dataset DOIs), OpenML, the Dataverse installations in
`IMPORT_HOSTS` and the CKAN portals. DataCite hits carry no files. A resolver (`sources.resolve`)
reads the files of the record from the repository that holds it: Zenodo, Dryad, Figshare or a
Dataverse installation. A record in any other repository becomes a `manual` hit that names the
repository. A source that fails adds a gap and is skipped for the rest of the pass; it never
stops the search.

**Access.** `open`: the Platform can download the file; the researcher chooses it and it is
imported. `manual`: the candidate is shown with what access needs (a registration, a data use
agreement, a request) and is never imported. `token` is reserved and no source produces it. An
`open` candidate has one file in a format the Platform takes on upload (csv, tsv, xlsx, sav,
zsav, dta) and within the size limit.

**Steps of `discover`.** One model call writes the search brief (concepts with synonyms, and the
queries). Then code: search every source, resolve the DataCite hits, drop the files that are not
in an open format or are too large, dedupe by DOI, source URL or title (an open hit wins over a
manual one), and enrich the hits with the columns and counts the source publishes. One screen
call reads at most 40 hits and says, for each, which column measures each concept, how well the
dataset fits and why. Code computes the coverage (the share of concepts with a column), drops
`weak` hits, orders the rest (`rank.py`) and numbers them `C1`, `C2`, .... When no candidate is a
`strong` fit, one widening pass searches the concepts' synonyms and ranks the two passes
together.

**What a model sees.** Repository metadata only: title, a cut description, repository, access,
license, counts and column names and types. Never a data row. Coverage, order and ids come from
code, not from model text.

**The Platform import route.** An engine calls `ctx.import_dataset(DatasetImport)`, which posts to
`/internal/engines/{engine_key}/runs/{stage_run_id}/dataset-import`
(`management/research/jobs/dataset_import.py`). The Platform checks, in this order: the stage run
exists (`NOT_FOUND`) and is open (`STAGE_CLOSED`); the file URL uses https on the standard port
and its host is listed for the source in `IMPORT_HOSTS` (`IMPORT_HOST_NOT_ALLOWED`); the run has
no dataset yet (`RUN_HAS_DATASET`); the file extension is one the upload takes. The download then
fails with `IMPORT_DOWNLOAD_FAILED` (a transport or HTTP error) or `DATASET_TOO_LARGE`.

*Redirect rule.* The first host is a listed host. A listed host may redirect, at most three times,
to its storage host (Dataverse and Figshare serve files from cloud storage). A redirect to an
unlisted host is followed only over https and only when every address the host resolves to is
public. The check runs before every request, redirects included.

The file is stored as a dataset version of the run's project, owned by the run's creator, with
`source_type = "public"` and `source_details` (source, record id, DOI, source URL, license,
citation, file URL, import time). The run then has its dataset, and the Platform records the run
event `dataset.imported` (dataset id, version id, source, record id, filename, size). The answer
is the run's dataset input, as the stage would have received it.

**In the pipeline.** A run without a dataset starts its dataset stage (`dataset_first` is the
default pipeline). The stage's own flow is described in
`stages/dataset/src/logos_dataset/engine.py`.

## The stages

Each stage's `engine.py` declares its steps, edges, gates and outputs; its settings model lists
every knob with its default. The tables below give the shape; the code gives the details.

**Harness settings.** Every stage is a harness engine and merges `HarnessSettings`
(`logos_engine.harness.spec`) into its settings. `item_budget_share` and `item_max_attempts` bound
the repair of one contract item before it goes to the researcher. Items a stage groups under an
outcome (`ContractOutcome`: a key and a one-sentence goal) get one repair task for the group: the
agent may change any object of the group, and the task ends when every item of it is met or given
up with `cannot_repair` naming the item. Such a task gets the turns of one item for each red item,
at most `outcome_max_turns`, and `item_budget_share` for each item, at most
`outcome_budget_share`; its attempts count per outcome. `review_max_rounds` bounds the
independent review. A reviewer of the hypothesis, dataset or experiment design stage may read
stored records (cards and abstracts, the data profile, the dictionary, the decision rules) with
the one read-only tool `read_record`; `review_read_turns` and `review_read_tokens` bound those
reads, and 0 turns makes the review one call. `stage_review_max_rounds` bounds the times a
researcher may send a stage back at its end. With `review_enabled` off, the review does not run
and the run records that
nothing was reviewed. With `repair_enabled` off, a red item or a blocking finding gets no repair
task: it stays as the tools left it and the hand-off names the gap. Every agent task also gets the
read-only tools `project_brief` and `project_records` (see
[The project record](#the-project-record)).

**Method cards.** Each of the dataset, hypothesis, experiment design and execution stages keeps
`METHOD_CARDS` in its `rules.py`: for each contract item, the published standard behind it and, for
each requirement, whether code checks it, follows it as guidance, does it differently or lacks it.
`uv run --all-packages python scripts/conformance.py` prints the counts per step. It gives no
score.

### dataset

Turns the researcher's sources into a data card and a dataset snapshot whose fitness for the
question is computed. It runs on the stage harness (`logos_engine.harness`): code runs a prelude,
then an agent repairs one red contract item, or one outcome (a group of items), at a time with the
stage's tools, and the run ends when
no item is red or the budget is spent; what is still open is published as a gap. Code makes the
one call that repairs `dictionary` or `cleaning_recipe` and that brings a `not_fit` verdict to the
researcher, and no agent task starts for it. The `fitness` item of any other verdict is met once
code has computed it: nobody accepts for the researcher, who accepts in the question at the end of
the stage, and until then the card says not accepted. Code computes
every number; a model sees column names, labels and aggregates, never a data row, and no row is
copied into a published artifact. What a model reads goes through one view per object
(`AGENT_VIEWS` in `workspace.py`), for `read_object`, a repair task and the Data Auditor alike. An
object with no view is not readable: `pair_complete` holds true counts for code alone, and a model
reads `documents` only through `read_document`.

- **Prelude** (`prelude.py`): reads every source once, profiles every column, screens the primary
  table, reads the documentation that came with the data, and writes the first
  data card, dictionary, table model, quality profile, anomalies (structured missingness, text
  variants, a column that changes unit at one point of an ordered column) and the empty cleaning recipe with the table's hash. Each anomaly and screening result is a finding of the snapshot. A run with no dataset starts with
  no source.
- **Contract** (`items.py`, 12 items): `sources` (a hash for each source and a licence for each
  but the primary and a validation source; a validation source with no licence is a gap in the
  data card), then, once a source exists, `table_model`,
  `profile_quality`, `dictionary`, `cleaning_recipe`, `question_map`, `split`, `data_checks`,
  `fitness`, `disclosure`, `harmonisation` (a validation source only) and `gap_search` (a
  question requirement that no column covers).
- **Tools** (`tools/`): `describe_columns`, `set_dictionary_row`, `confirm_key_meaning`,
  `state_blank_meaning`, `answer_word`, `set_provenance`, `propose_check`, `replace_check`,
  `confirm_rule`, `record_no_rule`, `write_recipe_step`, `record_requirement`, `map_question`,
  `ask_population`, `define_outcome`, `propose_questions` (explore runs), `propose_join`,
  `harmonise_pair`, `set_source_attributes`, `confirm_source_attributes`, `set_survey_design`,
  `confirm_sensitive`, `accept_fitness`, `read_document`, `search_public_data` and
  `import_public_dataset`. Guards (`guards.py`) refuse
  what code can decide before anyone is asked. `set_dictionary_row` (`rows`), `propose_check`
  (`checks`) and `record_no_rule` (`entries`) take a list. Each entry is checked on its own, the
  good ones are stored, and the answer lists `accepted` and `refused` with the reason of each
  refused entry. A call that stores nothing is an error that names every reason.
- **Who may change a value** (`derived.py`, `tools/cleaning.py`): a rule can cut a value only when
  the researcher confirms it with `confirm_rule`. A rule from a codebook is a proposal: when it
  fails, its values stay and it is an `unconfirmed_rule` anomaly. For a question column that anomaly
  is a limit in the fitness reasons and a sensitivity request. A failing rule marked model or file
  is a plausibility finding and cuts nothing; one that fails on more than `check_fail_share_max`
  of the rows it reads is not kept at all, and the refusal gives the counts. A check that reads no
  row is not kept either. A levels check on a column of several answers per row reads each answer
  of a cell, and a range reads the cells of a text column that are numbers. The recipe never drops
  or selects rows and never sets a value of an exposure or an outcome to missing; a plan
  requirement answers such a value.
- **The question map and who it is about** (`tools/question.py`, `population.py`): a run with the
  researcher's own question maps that question word for word (case, spacing and punctuation
  aside). When a column of one answer per row lists labels that share a word with the question,
  code asks the researcher who the question is about (`ask_population`): the labels of the column
  whose matching labels hold the most rows, one label per option, and everyone in the table. The
  answer, not the model, sets the population row; everyone leaves no population row. An away
  researcher takes the first option, recorded as not confirmed. A population-only column is a
  filter: it anchors no rule between columns and is no question column of the screening.
- **Numbers after the recipe** (`derived.py`, `screen.py`): the counts and statistics the data card
  publishes about a column, the pair fitness and the screening findings read the table the recipe
  leaves. Code computes them and the split again when the recipe changes; it screens the table
  again only when what the screening reads (recipe, outcome, question columns) has changed, and
  a due screening runs once, before the next tool call that is not itself deferred. A column that no recipe
  step names holds the same values as the file. Two kinds of number read the table before any cut:
  the counts of a data check, which a cutting step cites, and the anomalies the prelude found.
- **Documentation** (`documents.py`): a table that may hold data rows is never read as
  documentation. Code reads the matched codebook and text files (txt, md, pdf). A matched codebook
  with several rows per variable keeps only its names and labels. From a text file code takes out
  every line shaped like a row and keeps a line that names a column. A text file that still reads
  as a table is not stored, and the data card records a gap. A rule marked codebook stands only on a passage code finds in this text.
- **Time order and pair ceiling** (`data/pair_fitness.py`): this stage publishes only `descriptive`
  or `association` as the ceiling of an exposure and outcome pair, because the researcher is asked
  the time order only after hypotheses exist. The timing of each pair stays `unknown`, and each
  tier of the timeline is `proposed` or `unknown`. A pair is `descriptive` when it has too little
  information per parameter or no count of it, an outcome that does not vary, an exposure with no
  contrast, or one column that copies or leaks the other; every other pair is `association`.
- **Where the table lives** (`tables.py`): every computation over a table is a call of
  `logos_tables.ops`. For a Platform file the engine answers it; for a local file a `table` job
  sends the calls to the researcher's runner, which answers them with the same code. A join with a
  local source is refused: its key values would have to leave the machine.
- **Public data** (`tools/public.py`): `search_public_data` runs one `discover()` search for a
  reason: `no_dataset` (the run came without data), `coverage_gap` (gap requirements of the
  question map) or `representativeness` (a self-selected or unknown sample); at most
  `discover_passes` searches per reason. A `no_dataset` search publishes `candidates.json` and
  `.md` at once; the others publish `data_suggestions.json` and `.md`, and never change the card.
  `import_public_dataset` imports only an open-access candidate with a file under
  `discover_max_bytes`, through the Platform import route; a licence that is not open asks the
  researcher first. The imported source is marked `origin: public`, `tentative`, and is read like
  any source. A run that ends with no dataset fails with `NO_DATASET_CHOSEN`. **Egress:** a model
  writes the repository queries from the case problem, the requirement labels and the card's
  title (metadata, never a value); the queries leave the machine.
- **Hand-off** (`handoff.py`, `story.py`): `data_card.json` (primary) and `.md`,
  `dataset_snapshot.json`, `story.json`
  and, when an explore run chose a question, `brief.json` and `.md`. The snapshot holds the
  sources, dictionary, recipe, question map, split, data checks, sensitive columns, table limits,
  findings, sensitivity requests, pair fitness and timeline. A dictionary row publishes no time
  axis: the timeline carries the time order.

Disclosure rules live in `card.py` and
`DatasetSettings`: values are listed only up to `max_levels`, levels under `min_cell` are merged,
near-unique text is `free_text`, and every attribute records its source.

### hypothesis

Runs a rapid review of real literature and ends in evidence-linked, falsifiable hypotheses. The
engine is a harness engine (`logos_engine.harness`): a model works toward a contract of items
with tools, code checks every item and tells the model what is missing (`engine.py` holds the
contract, the tools and the system prompt).

| Contract item | Module | Does |
|---|---|---|
| `protocol` | `evidence/protocol.py` | PECO question, eligibility criteria and search strings; locked before any search, amended in versions |
| `search_log`, `stopping` | `evidence/search.py` | search rounds over Semantic Scholar, OpenAlex and arXiv; the PRISMA counts come from code; the search stops when a round adds fewer than `saturation_k` eligible papers and `min_screened` records are screened, or after `max_search_rounds` rounds, or once the stage has spent `search_budget_share` of its tokens (an unmet rule is a gap) |
| `screening` | `evidence/screening.py` | a first screener per record, a second one near the threshold and on a sample, Cohen's kappa from code, a fixed set of exclusion reasons |
| `cards`, `appraisal` | `evidence/cards.py`, `evidence/appraisal.py` | abstract-level evidence cards (quotes and effect numbers checked against the abstract) and an appraisal of each card |
| `evidence_map` | `evidence/evidence_map.py` | exposure by outcome cells with study counts, gaps and testability, built by code |
| `hypotheses`, `selected_set` | `hypotheses.py` | each hypothesis sits on one cell and cites its cards; code sets the id, claim key, contribution type and prior effect range, and the hand-off keeps the id (`HypothesisEntry.id`) so a later stage names the hypothesis the same way; `check_prior_art` marks a hypothesis a replication and removes nothing; with a dataset, a column a confirmed order of the timeline places after the outcome is never a covariate, and `dictionary_columns` gives the agent the whole column list in one call; the selection holds at least `hypotheses_min` hypotheses on distinct exposure-outcome pairs (fewer when the pool or the dictionary offers fewer); the pool is only asked for two (`hypotheses_min` is a suggestion for it, and a pool with fewer pairs is green with the gap `fewer pairs than suggested`); code stores no hypothesis from the exploration scan: its pairs that clear the false discovery rate are candidates the agent may propose by `scan_rank` (origin `data`), and the question that asks for the set lists the ones nobody proposed; `select_set` picks distinct claims and one primary, and the researcher may be asked to approve it (the pinned `hypothesis.select_set` question) |

A dataset snapshot (`dataset.snapshot/v1`, optional) lets the protocol and the hypotheses name
columns of its dictionary. A snapshot with an empty split (the dataset stage stated none, as for a
small table) is a valid table with no exploration part: the run goes on, scans no row, and records
the gap `no_exploration_rows` once; only a snapshot that cannot be read fails the run at the first
read, with `INVALID_PARAMS`. The stage declares `BUDGETS` (1500 s for the stage, 120 s for a call,
300 s for a task) and enforces them while `enforce_budgets` is on: past the stage limit no task
starts, the items of the literature review still red are gaps that name the time limit, and the
run hands over. A contract item may name a call for that moment (`ContractItem.at_time_limit`):
the loop makes it once, before the red items become gaps. The selection of hypotheses names one, so
a stage that ends on time with a hypothesis still asks the researcher `hypothesis.select_set` on
the evidence held, with the scan candidates listed; an away researcher gets the hand-over of code.
`dataset.brief/v2` and the data card are read for the domains and the
dataset rule of the question. Outputs: `hypothesis.hypotheses/v2` (primary, `hypotheses.json`),
`hypothesis.evidence/v1` (`evidence.json`), `hypothesis.literature_base/v1`
(`literature_base.json`: protocol versions, search log, screening, cards, evidence map) and
`hypothesis.set/v1` (`hypothesis_set.json`: the selected set). `handoff.py` builds them from the
workspace. A missing model, credential or literature result ends in a clear error, never in
template output.

### experiment_design

Turns the selected hypotheses into an analysis plan that is locked before anyone looks at the
data, on the stage harness (`engine.py` is the whole flow). It does not run experiments.

The prelude reads the dataset snapshot and the hypothesis set. An agent repairs one contract item
at a time; each item is a check on the workspace (`items.py`):

| Item | Holds when |
|---|---|
| `estimands` | every hypothesis has an estimand the researcher approved (pinned `define_estimand`) |
| `protocols` | every hypothesis has the protocol fields of its claim type |
| `adjustment` | every causal claim has a diagram; the adjustment set is measured and blocks every backdoor path (d-separation) |
| `programs` | every hypothesis has a registry family that fits its outcome, with its fallbacks and plan filters |
| `decision_rules` | SESOI with source, direction, and a label that agrees with the diagnosed power (see the margin order below) |
| `robustness` | forks that compute, a negative control, an E-value for each linear, logistic or mean-difference claim (a gap naming the family for any other), a complete-case note; code adds two comparison forks to every hypothesis whose family adjusts (`adjustment.py`): `no_adjustment` and `wide_adjustment` (every column of the dictionary that may adjust, except a near copy of an outcome), which show how the estimate moves and are never the verdict; `confirm_timing` records whether the researcher, the file or a codebook confirmed which columns came first; every column of the wide set whose timing nobody confirmed is asked, and code adds a third fork, `timing_unconfirmed_set` (the planned set plus those columns): when its verdict differs from a `supported` main verdict, execution withholds `supported`, gives the fork's word and names the columns (`timing_withheld_reason`) |
| `design_diagnosis` | planted-effect recovery, permutation false-positive rate, power, bias, coverage and a golden output, on a twin, at alpha divided by the number of hypotheses of the family (the level of the worst Holm step); a heavy-tailed exposure or outcome needs a log transform or a recorded tail choice |
| `external_validation` | each hypothesis maps its variables to the validation columns; a harmonisation with no pair and no recorded absence leaves the item open as a gap and does not hold the lock |
| `forecasts` | one model forecast per hypothesis (`record_forecasts`): the probability, from 0.01 to 0.99, that its verdict is `supported`, with a one-line reason; it asks the student nothing and the lock keeps it (`Lock.forecasts`); no verdict, grade, gate or next step reads it |
| `lock` | the researcher locked the plan (pinned `lock_plan`) after the renders and the paper rehearsal passed |

The twin is built only from aggregates the data host releases through one table call
(`releases.py`, op `relations`): the engine answers it over the Platform's file when the run holds
one whose hash is the primary source's, and sends a runner `table` job otherwise. The release log
keeps the arguments of each call; an aggregate that relates a variable to an outcome is never
asked, so the effect stays unknown until the plan is locked. Power for a model without a closed
form comes only from the simulation on the twin; closed-form power comes from `science/`
calculators. A power or a bias counts against the plan only when it misses its bound by more
than `power_mcse_factor` Monte Carlo errors. A variable whose 1st-to-99th percentile range is
above `tail_ratio_limit` interquartile ranges is heavy-tailed.

For a Local Node dataset, the logged rehearsal release describes the main program and the
eligible columns of its planned robustness forks. It uses the main program's release population
and the same disclosure limits. Design records a reason when it cannot describe a fork's columns.
Execution replays the logged release and uses its card for the main program and the forks.

**Margin order.** The SESOI of a hypothesis comes from, in this order: a literature card the
hypothesis cites; the generic convention that code computes from the released spread of the
outcome (a standardised small effect, divided by the spread of the exposure for a slope), which
the researcher keeps with a yes or declines with a no; and only after a decline a value the
researcher gives (kinds `researcher` and `instrument`). While code can compute the convention
value and the researcher has not declined it, a typed value is refused. With no researcher
present, the convention value stays and the plan states that nobody confirmed it.
The executable program and its robustness forks carry the same SESOI source as the decision rule.

**Prior unseals.** The Platform sends `prior_unseals` to this stage (see
[The project record](#the-project-record)). The lock question names each claim that earlier runs
on the same dataset file already unsealed. It labels the plan and refuses nothing. Code builds the family structure, the interpretation table, the figure slots and the
paper rehearsal (`plan.py`, `report/`). The SAP and the preregistration are rendered from the plan
and never parsed back. With the researcher away, the pinned actions wait and the run ends with the
gap `ready_to_define_estimand` (or `ready_to_lock_plan` once the estimands exist).

Published files: `exp_plan.md` (the SAP, primary, `experiment_design.exp_plan/v1`), the experiment
index (its `plan_sha256` names those bytes), the analysis plan, the lock when locked, `sap.md`,
`preregistration.md`, the rehearsal, the release log and the design diagnosis. Settings
(`ExperimentDesignSettings`) hold alpha, min power, simulation counts, the time cap, the twin
fidelity tolerances, `power_mcse_factor` and `tail_ratio_limit`.

### execution

Runs the locked plan of experiment design on the real data and judges it. The stage is a harness
engine (`engine.py`); its agent, the Engineer, never sees a confirmatory number before it asks to
open the results, and every number, verdict and grade comes from code.

Inputs: the `DatasetSnapshot`, the `AnalysisPlan`, the `Lock` and the dataset files the Platform
holds (`platform.dataset/v1`, matched to the snapshot's sources by sha256). A primary source
without its file is a lock problem; a validation source without its file leaves the external
validation not computed, with the reason recorded.

**Prelude (code, before the Engineer acts).**

1. Lock check (`data/lockcheck.py`): the plan's content hash is the lock's spec hash and pin, the
   snapshot is the one the plan pins, the program and golden-output hashes recompute, the file's
   sha256 is the snapshot's, and the split rebuilt from the file has the lock's digest.
2. Rehearsal (`data/rehearsal.py`): each hypothesis's logged release is asked again with its
   logged arguments, its answer digest must be the logged one, and the twin rebuilt from it must
   give the plan's golden output. A release logged with a `rows` argument read only the named
   parts of the split (design reads every part but the confirmation part), and the rehearsal
   asks with the same rows. The card rebuilt here is the card every analysis of that
   hypothesis uses; a column it lacks (a negative-control outcome, a modifier) gets its description
   from one more release over that column alone (`extend_card`). A released card lists a whole-
   number rating only from its 1st to its 99th percentile; on the table every whole number of
   such a column is still a score (`frame.py`), so no answer at either end is dropped.
3. Dry runs (`data/dryrun.py`): the rows each program keeps at each step, missing cells, the
   registry diagnostics and the drift from the planned n, without any estimate.
4. The envelope: code computes every confirmatory program (the main program of each hypothesis)
   and every robustness program (forks, the negative control derived by a fixed rule) on the
   confirmation part, with a permutation p-value, and posts each result to the Platform
   (`CALLBACK_ENVELOPE`, `EnvelopeEntry`). The workspace keeps only the receipt and the result's
   sha256. Nothing is posted when the lock check or the rehearsal fails.
   Each main result also carries `second_path` (`second_path.py`): `logos_recompute` rebuilds the
   analysed rows from the raw file the Platform sent and fits the model its own way, and its
   numbers are compared with the first path's before the post. The status is `equal`, `differs` or
   `unproven` (a family the package does not cover, a file that was not sent, a program run with
   merged levels); the envelope holds the compared values and the receipt only the status. A
   `differs` costs the result a grade point and is a `second_path_gap` of the bundle. An
   `unproven` is also a gap, and the claim of that result is not confirmed: its assessment is
   `inconclusive` with the code `not_computed` and the reason `computed once: <why>`, and the
   student report lists it under "Computed once". A main result with an estimate that carries no
   second computation at all counts as `unproven`, and the amended result of a main program
   (`compute_amended`) has its own second computation. The verdict never reads either status.
   When the table repeats a unit (an id column with several rows), the linear and logistic
   regression families cluster their standard errors by that unit (CR1, and for the linear model a
   t reference on the units less one). A result with fewer than 30 units carries a bad
   `few_clusters` diagnostic, and `se_method` in the result and `results.md` names the method;
   the other families keep their own standard error.
   For each main program code also posts a missing-data sensitivity entry (`data/missingness.py`).
   When the share of rows with a missing cell on the program's variables is above
   `missing_data_sensitivity_at`, the table operation `impute_sensitivity` (called in process; the
   runner's `TableOp` list does not hold it) imputes the cells under missing at random
   `sensitivity_imputations` times, shifts the imputed outcome by each of `sensitivity_deltas`
   standard deviations of the outcome and pools with Rubin's rules. It runs for a linear
   regression without a survey design; otherwise the entry records a gap. A tipping point against
   the SESOI, or an imputation that failed, is a limitation that costs a grade point. The
   complete-case estimate stays the program's result.

**The blind investigation.** Before the unseal the Engineer may look at the confirmation rows as a
blind review does (`investigation.py`, `tools/investigation.py`). `investigate` (engine action
`execution.investigate`) runs one outcome-blind check of `logos_tables.blind_review` through
`logos_tables.firewall.blind_call`: `marginals`, `balance`, `positivity`, `sparsity`,
`missing_by`, `reliability` or `collinearity`, with every outcome of the sealed analysis declared
(`sealed_outcomes`: each program's outcome with every column a transform computes it from, such
as the source of a log or the items of a scale, and each negative control's variable), so an
outcome is read only alone or through its empty cells, and the guard shuffles each of them. When
the Platform did not send the primary file (a table on the researcher's machine), the check is a
runner table job on the confirmation rows whose `TableAsk.blind_outcomes` names the same columns,
so the runner's seal and guard apply. `record_finding` (`execution.record_finding`) names a check of the
same hypothesis and one condition of the hypothesis (`positivity`, `measurement:<column>`, or an entry the plan
declares such as `outcome_requirements:1`) or a rung of the if-then tree (`rung:<signal>`); code
classifies it `within_plan` when the rung is registered (its locked rule already ran on the dry
runs, and the finding carries what it did) and `limitation` otherwise, which becomes a gap.
`propose_amendment` (`execution.amend`, pinned: the researcher approves at every preset) turns a
limitation into an `amendment`: one change of the hypothesis's main program, `drop_covariate`
(the covariate leaves the adjustment) or `trim_to_overlap` (a population filter keeps the rows
where a numeric covariate lies inside the range every exposure arm covers on the confirmation
rows; code reads only the exposure and the covariate). Code computes the amended program with
the same rows, seed and merges and posts it as a second confirmatory entry, `<id>-amended`, whose
result carries the amendment; the locked result stays final, and neither enters the workspace,
which keeps both receipts. A hypothesis is amended once; a computation that fails, or a result with no estimate, is a
gap, nothing is posted and the locked result stays the primary one. The
change record, labelled `before_unseal`, goes into the deviation log. After the unseal
`handoff.all_results` holds the amended result under the main program's id, so verdict, flags,
grade and records read it; `judging.locked_plan` adds to the verdict its `amendment` and
`locked_plan`, the locked result with the verdict the same Holm family gives it, reported as a
sensitivity analysis that no flag or grade reads. The replicator computes both again. The
workspace object `investigation` holds the checks and findings; `request_unseal` closes it with
a SHA-256 over them before it asks the Platform. A spent `investigation_max_checks` refuses only
a new check: findings and amendments for the checks that ran are still taken until the unseal
closes the report. A closed investigation refuses more work and never holds the run back.

**The Engineer's tools.** `request_unseal` (action `execution.unseal`) opens the results once the
items `lock`, `rehearsal`, `confirmatory` and `robustness` are green: the Platform refuses an
unseal for an unknown lock (`LOCK_UNKNOWN`), with a main program missing (`ENTRIES_MISSING`) or
not later than the last confirmatory post (`UNSEAL_TOO_EARLY`), and closes the envelope
(`ENVELOPE_CLOSED`). A released result whose hash is not its receipt's is not used. Code then
judges, runs the external validation and reruns every program to compare hashes (the replicator).
A tool call that a stop cut is never run again, so the work step calls `judging.finish_derivation`
at every start: once the results are released, it runs the steps of that derivation whose object is
still missing. It posts nothing to the Platform. The harness gives this hook to any stage as
`HarnessSpec.recover`: it runs at the start of every work step, after the prelude and before the
contract is checked, and changes nothing when nothing is left to finish.
`rerun_program` computes again a program whose computation failed before the unseal; a posted
result is final, and a program that fails again is posted without an estimate, so its hypothesis
takes its `not_computed` row and the other hypotheses can still be opened. A plan whose main
programs use no family the subgroup scan accepts has nothing to explore: the `exploration` item
is not applicable. After the unseal, `explore` runs a subgroup scan (`data/subgroups.py`) on the
exploration part, or the confirmation part when the split has none: per modifier level, the
exposure-by-level interaction of a linear model with HC3 z, against a noise bar (the 95th
percentile of the largest |z| over `explore_permutations` outcome permutations). Each scan that
earlier runs of the project made on the same snapshot and rows (`prior_tests` of the project
views, see [The project record](#the-project-record)) shares the level: the bar is read at the
`1 - 0.05 / (1 + prior scans)` quantile. When more than `explore_max_failed_share` of the permuted
fits give no z, the bar is not trusted and the scan is no surprise. Under a survey design there is
no permutation, no bar and no candidate. An `explore` call without modifiers scans every
categorical covariate of the main program. Exploration stops
after `explore_max_procedures` procedures, or after `explore_noise_streak` procedures in a row
under their bar once every hypothesis the scan accepts has a procedure. `propose_candidate`
turns a scan above its bar into a candidate card with a credibility rating written by code
(`report/iceman.py`, an adaptation of the ICEMAN form for effect modification; the rating changes
no verdict and no tier); every such scan is proposed while the run has
room for candidates, because the adjustment is fixed in advance, and `set_aside` records why
not, in the tried ledger, only once it is full; `confirm_candidates` tests the candidates on the reserve part, Bonferroni over
`explore_max_candidates` plus the candidates that earlier runs tested on the same reserve rows,
whatever the round, so confirming one candidate at a time gains nothing
(tier `reserve`), then on the validation source (`replicated`); without a reserve part
the tier is `unsealed_untouched` or `unsealed_touched` by whether a release of the plan or the run
related the modifier to the exposure or the outcome. `post_hoc` computes a labelled variant of a
main program that is never judged; `deviate` (pinned) records a deviation.

**Exposure screen (code, `screening.py`, `data/screen.py`).** Right after the unseal, with no
choice of the agent, code fits every plan outcome on every other measured column of the
exploration rows (the confirmation rows when the split has none) that is a number or has two
values, but not an identifier, an outcome, a near copy of one or a column the dictionary places
after the outcome. The adjustment is fixed: the covariates of that outcome in the plan, without
those of the comparison forks. The screen holds the false discovery rate at `scan_fdr` over all
its tests (Benjamini-Hochberg), shared with the scans and screens that earlier runs made on the
same rows (`prior_tests`). A pair the plan already tests is listed and never a candidate; every
other pair under the level whose effect is above `scan_margin` standard deviations of the outcome
becomes a candidate card while the settings leave room. One refit, on the same rows, also adjusts
for up to five columns tied to both sides (a correlation from 0.1 to 0.9 with each, filled on at
least 80% of the rows). When it turns the sign or at least halves the estimate, the record says so
under `attenuated` and the tier tests adjust for those columns too; such a column may be a common
cause or a step on the causal way, and the record does not tell which. The
agent cannot drop one. Reserve
rows and the validation source decide the tier as for other candidates; a candidate is post hoc
and never a verdict. The record is the object `screen`.

**Judging (code, `report/`).** Holm adjusts the p values of every hypothesis of the
family, the primary included, so no verdict depends on the order of the family and no hypothesis
waits for another. There is no gate: the primary is only the one reported first (label `primary`,
the others `open`). A hypothesis with no p keeps its place in the family with p = 1. A bundle
saved by an earlier version may hold a `closed` label. The verdict, its wording and
its next step are the first row of the hypothesis's locked interpretation table whose conditions
all hold (`p_below_adjusted_alpha`, `sign`, `interval_within_sesoi`,
`equivalence_interval_within_sesoi`, `interval_outside_sesoi`), else its `otherwise` row; a
program with no estimate takes its `not_computed` row. Flags (`not_robust`, `bad_diagnostic`,
`negative_control_associated`, `permutation_disagrees`, `fallback_used`) never change a verdict;
a fork is judged at the same Holm factor as its main program, so
`not_robust` sees only the analysis choice the fork varies. A comparison fork (the key
`comparison`, from experiment design) is a comparison, not a robustness check: its flag says that
the result moves under another adjustment set, loses no point of the grade, and never changes the
verdict. When a comparison estimate lies outside the planned interval, `adjustment_flips` (off the
wire) states both sets and estimates and loses one point; the verdict still stands.
`permutation_disagrees` is not raised
when `1 / (permutation_k + 1)` is not below alpha, and only when the exact binomial (Clopper-Pearson,
95%) interval of the permutation p, from the draws that fitted, lies wholly on the other side of
alpha from the model p: one or two draws across alpha are Monte Carlo noise. The tier words
(`reserve`, `replicated`) say that chance is unlikely to explain the candidate and that confounding
is not tested. Each flag but `fallback_used` costs a point of the grade; a bad diagnostic
the estimate already allows for (unequal variance under HC3 or clustered standard errors) is
reported and costs nothing (`grade/3`: four points, minus one for
observational data, one for an exploratory label, one when the interval crosses the margin
(imprecision), one when the plan records the timing as unconfirmed, and one when a comparison set has
the other sign inside the planned interval (inconsistency; outside it, `adjustment_flips` already
costs the point); 4 A, 3 B, 2 C, else D). The grade counts method checks passed. It is not a GRADE
rating of the certainty of the evidence, it names no outside standard, and it does not read the
verdict: `inconclusive` and `supported` with the same weaknesses get the same letter.
`report/certainty_words.py` turns the letter and where the interval lies against the margin into a
plain sentence with no causal verb (`certainty_cell` of a verdict). The name `grade` stays on the wire. A causal claim gets
a `confounding_evalue` (`report/evalue.py`) for a coefficient, a mean difference or a log odds
ratio; any other metric gets a gap with the reason. The E-value is stated on a named contrast:
one standard deviation of a numeric exposure, or the contrast a categorical exposure was fitted
on. A difference in a continuous outcome is standardised by the outcome's standard deviation; an
odds ratio stands for the risk ratio when the outcome event is below 15% of the rows, and its
square root stands for it otherwise.

Two more labels come from code and change no verdict. A requirement of an earlier stage that
failed costs a grade point and is listed under `failed_musts` of the grade (`report/claims.py`):
dataset fitness not `fit`, an emulation of a target trial not held, a population requirement on
the outcome that stayed a limitation, and prior knowledge of the data not recorded. When the table
gives `write_paper` and a flag or a failed requirement says that the paper is not the next step,
`next_step_after_flags` and `next_step_after_failed_musts` change it (`revise_plan` for
`negative_control_associated`, `replicate` for `not_robust` or a failed requirement) and
`next_step_note` keeps the table's step and the reason. A verdict whose claim earlier runs of the
same owner already unsealed on the same dataset file carries `not_fresh` (the claim key, the
count and the run ids), from the `prior_unseals` the Platform sends (see
[The project record](#the-project-record)).

**The final claim.** After the interpretation, the item `claim_acceptance` has code ask the
researcher, once for each main hypothesis, to accept its final claim (`accept_claim`, action
`execution.accept_claim`, pinned at every preset). The question shows the claim, the verdict and
the assessment, and the researcher approves with one sentence of their own words that says what
the result shows and what it does not (the teach-back, stored beside the claim; the engine hands
the tool the words of the one who approved, `logos_engine.harness.answer_text`). Code never
writes or grades the sentence, and an approval that no researcher gave, or that has no sentence,
accepts nothing. The bundle holds `claim_acceptances` (`hypothesis_id`, `accepted`, `teach_back`,
`by`, `at`) and the result package carries, for each hypothesis, `assessment`, `second_path` and
`claim_acceptance`. A researcher who is away leaves the gap `ready_to_accept_claim`; the verdicts
and the assessments stand as code computed them. Every locked program (main, fork,
validation) has one verdict row with its run status in the bundle: a program with no verdict is a
row `not_computed` with the code `not_posted` and the reason the workspace holds
(`report/assessment.py:unposted_rows`). Every interval of `results.md` and the student report
carries its level (`report/render.py:interval_text`), and a verdict whose alpha or adjusted p
differs from the level of the intervals says which it read (`verdict_level_note`).

**Contract items**: `lock`, `rehearsal`, `dry_run`, `confirmatory`, `robustness`, `unseal`,
`verdicts`, `replication`, `exploration`, `packaging`, `replicator`, `interpretation`,
`claim_acceptance`. An item the Engineer cannot
repair (a failed lock check or rehearsal) ends the run on its best output with the gap recorded.

**Outputs**: `evidence_bundle.json` (`execution.bundle/v1`, primary: results, verdicts, grades,
diagnostics, robustness, deviations, the tried ledger, candidates, figure data per plan slot, the
replication package, the replicator report, the envelope log and the next step), `records.json`
(`evidence.records/v1`, rule `verdict/3` and `grade/3`, one record per main program, fork,
replication and candidate; the bundle verdict maps onto the record verdict: `contradicted` and
`equivalent` are `not_supported`, `inconclusive` is `insufficient`, `not_computed` is
`not_tested`) and `results.md` (besides the results, it teaches the researcher from fixed words
and the facts of the run: "How this study was done", "How to read these results" and "What you
can do next"). When the lock holds model forecasts, `results.md` adds a section "Model forecasts":
code scores each with the Brier score `(p - outcome) ** 2` (`report/forecast.py`), where `supported`
is 1, `contradicted`, `trivial` and `equivalent` are 0, and `inconclusive`, `not_computed` and a
hypothesis with no verdict are listed as not scored. Settings (`ExecutionSettings`): `min_cell`, `permutation_k`,
`drift_tolerance`, `differential_missing_flag`, the missing-data sensitivity knobs
(`missing_data_sensitivity_at`, `sensitivity_imputations`, `sensitivity_deltas`) and the
`explore_*` limits (`explore_max_failed_share` among them), `investigation_max_checks` and
`table_job_timeout_seconds`.

## The runner (`services/runner`)

The runner computes next to a file that stays on the researcher's machine. It is a worker with no
port: it only calls the Platform, with a project token (see [Local runner](#local-runner)). It
reads `RUNNER_PLATFORM_URL`, `RUNNER_TOKEN` and `RUNNER_HOME`; every limit of a job comes in the
job itself. Data the Platform holds is computed inside the engines: the dataset and experiment
design stages answer their table calls themselves.

**Job protocol** (models in `logos_contract.jobs`, routes in `logos_contract/paths.py`):

1. An engine posts a `JobRequest` to
   `/internal/engines/{engine_key}/runs/{stage_run_id}/jobs` (`CALLBACK_JOBS`) and polls
   `CALLBACK_JOB`, which answers a `JobState`. The Platform refuses a closed stage
   (`STAGE_CLOSED`) and a dataset version that is not the run's (`JOB_DATASET_MISMATCH`). The
   Platform sets the request's `disclosure` from the dataset version, never from the engine's body.
   A job is a `profile` or a `table` job; the analysis itself runs inside the engines.
2. The runner long-polls `RUNNER_CLAIM`; `204` means no job. A claimed job that is not finished in
   its `max_seconds` plus `job_claim_margin_seconds` goes back to the queue; after `job_max_claims`
   claims it finishes as `failed_technical`. A result is taken only for a claimed job.
3. The runner opens the registered file where it is, computes, and posts a `JobResult` to
   `RUNNER_RESULT`. A failure in a phase posts `failed_technical` with the error
   `<ExceptionType> in <phase>`.

**Registry** (`logos_analysis/registry`, in `packages/analysis`): 14 analysis families in three modules: means (mean
difference, rank difference, ANOVA, Kruskal, Pearson, Spearman), regression (linear, logistic,
ordinal, multinomial) and tables (chi-square, Fisher exact, two proportions, McNemar). Each
family returns an estimate with a 95% interval and its diagnostics. Every family is tested
against R reference values (`packages/analysis/tests/fixtures/*_reference.json`).

**Firewall** (`firewall.py`) is the last check before a result leaves. Every string must be an id
from the request, a column name, a level label that at least `min_cell` rows hold, a digest, a word
of the table operations or the fixed error form, so free text cannot carry a cell out. A result that
breaks a rule is not sent; the job fails technically.
While a lock's results are sealed (`TableAsk.blind_outcomes`), a call on rows other than the
exploration part answers only when its op is outcome-blind (`OUTCOME_BLIND` in
`logos_tables/ops.py`) and declares every sealed outcome; any other answers `not_outcome_blind`,
and the runner's firewall refuses a result in which such a call answered anything else. The blind
guard (`logos_tables.firewall.reads_outcome_jointly`) computes each answer again with every sealed
outcome's present values shuffled among its rows and withholds one that changes
(`outcome_read_jointly`): an answer that keeps an outcome's distribution and empty cells and no
relation with another column cannot change.

**Survey design.** The data card may record a survey design (`SurveyDesign`: a weight column, a
cluster column, strata columns). The profiler only flags possible weight, cluster and strata
variables (`possible_weight`, `possible_cluster`, `possible_strata`); only the researcher's reply
to the `set_survey_design` question sets the design. The card Markdown states the design, or the simple
random sample it assumes. With a design, four families (`SURVEY_FAMILIES` in
`logos_contract.artifacts`: mean difference, two proportions, linear and logistic regression) are
estimated by `registry/survey.py`: a weighted model with linearization variance over strata and
clusters, matched to R `survey` (`svyglm`). Any other family under a design is `not_computed` with
reason `design_unsupported` (`design_invalid` when the design columns do not fit the data).
Experiment design keeps a design run on those families: a validator and one prompt sentence are
both built from `SURVEY_FAMILIES`.

### Local runner

A runner can also run on the researcher's machine, next to a file that never leaves it.

- **Storage.** A `DatasetVersion` has `storage` `platform` (the Platform holds the file) or `local`
  (a `runner_id` names the runner that holds it). The Platform serves no file of a local version.
- **Tokens.** A project member with the Project Manager or Researcher role registers a runner in a
  project (`/projects/{project_id}/runners`; table `runners`). The token is shown once; the
  Platform stores only its SHA-256 digest. The runner sends it as `Authorization: Bearer`. A
  revoked runner is refused.
- **CLI.** `RUNNER_TOKEN` and `RUNNER_HOME` (the folder of the runner's dataset list) put the runner
  in local mode. `logos-runner add PATH --name NAME [--dataset-id ID] [--disclosure standard|strict]`
  registers a file (a new dataset, or a new version of one) and prints the dataset version id.
  `logos-runner run` (the default) claims and computes jobs.
- **Job kinds** (`JobKind`): `profile` (reads the file and returns the card's facts) and `table`
  (the dataset stage's calls of `logos_tables.ops` over a local file; the firewall lets through
  only column names, level labels that at least `min_cell` rows hold, digests, the operations'
  own words and the request's strings). Table answers never show the earliest or latest
  year; at `strict` their counts are rounded to 10 and their shares to two decimals.
- **Dataset stage in a full run.** A run with a dataset version uses the dataset pipeline. The
  first Dataset stage uses the same `JobRequest` path for local versions as `explore_dataset`;
  the intent changes the research brief, not the job queue. A Local Node claim adds optional
  `request.context` display metadata (`run_id`, stage and current step identity). It excludes the
  research question and all dataset contents.
- **Claim routing.** A local runner claims only the jobs of its own dataset versions. A result is
  taken only from the runner the job belongs to; any other caller gets 404.
- **Disclosure** (`logos_runner/disclosure.py`; set per dataset version at `add`, sent in the job as
  `JobRequest.disclosure`) is applied to a result of a local file after the firewall. `standard`
  shows the 1st and 99th percentile in place of the minimum and the maximum and adds the flag
  `top_coded`. `strict` rounds every count to 10, rounds mean and sd to two significant figures and
  shows no minimum, quantile or maximum; the profile report records each loss as a gap.
- **Runner offline.** A queued job of a local dataset whose runner is revoked, or has not called
  the Platform for `runner_offline_after_seconds`, answers `JobState.waiting = "runner_offline"`.
  The engine (`logos_engine/jobs.py`) then pauses the run with `PauseReason.runner_offline`; the
  saved job id survives. The Platform's sweep (`detect_lost_engine_runs`) resumes the stage once the
  runner calls again.
- **URL.** `RUNNER_PLATFORM_URL` must end in the API prefix, `/api/v1`.
- **Legacy code-connected runners.** Pairing-code creation and exchange have been removed. Existing runner records are retained: their `connection` remains `pairing_code`, and their runner token and signed-release path continue to work. New Local Nodes connect through the browser sign-in flow below.
- **Signed releases.** A runner with a `public_key` must send `JobResult.receipt`
  (`{body_json, signature}`) with every `done` result. `runners/releases.py` checks the Ed25519
  signature over `logos-local-node/receipt/v1\0` + `body_json`, the binding to the job, dataset
  version and snapshot, the signed `result` of one registered family (receipt v1: the rounded
  whole-snapshot count; receipt v2: `missingness_band`, one of `lt_5`/`5_20`/`gt_20` per column
  position; `distribution_band`, a fixed shape and tail label per requested column;
  `rank_correlation`, a Spearman coefficient in hundredths with at least 100 pairs rounded down
  to 10; never a column name), a `table` rebuilt from that result alone, and that
  `previous_hash` is the runner's last release. Differencing between releases and the sealed
  confirmation plan are enforced on the Node, which keeps the rows each release read. The release is kept in `runner_releases` (rows only added) and acknowledged with
  `{release_id, entry_hash, sequence}`; the same release sent again gets the same acknowledgement.
  `GET /internal/runner/releases/head` and `GET /projects/{project_id}/runners/{id}/releases`
  expose the chain. The Local Node repo's `docs/PLATFORM-CONTRACT.md` is the full contract.
- **Local dataset dictionary.** `POST /internal/runner/datasets` may carry `dictionary`
  (`LocalDictionary`: unit of observation and, per column alias `v1..vn`, a kind, role and
  sensitivity from fixed words). It needs one entry per column and is kept in the version's
  `source_details.dictionary`. A column whose name the researcher did not share arrives in
  `column_names` as its alias.
- **Local Node sign-in** (`management/node_auth`). The desktop app signs in with OAuth 2.0
  authorization code + PKCE S256 through the system browser and a loopback redirect: the web page
  `/devices/authorize` calls `POST /node-auth/authorize` (session + CSRF; only
  `http://127.0.0.1:<port>/callback`), the Node redeems the one-time code at `POST /node-auth/token`
  with its verifier and Ed25519 device key. `node_devices` holds one row per user and node;
  `node_tokens` holds access (1 h) and rotating refresh (30 d) tokens by digest, and a reused refresh
  token revokes its family. Signing in grants no project: `POST /node-auth/projects/{id}/connection`
  makes a runner bound to the device (`runners.device_id`), approved at once for a Project Manager
  and `pending` for a Researcher until `POST /projects/{id}/runners/{runner_id}/approve`. Runner routes
  accept the device's access token for all its approved runners; a device keeps one release chain
  across projects and a release that skips one is kept with `chain_gap`. `/users/me/node-devices`
  lists and removes devices; account deletion revokes them.
- **Release review.** A Local Node holding a Strict result, or its first Confirmation
  release even under Standard policy, for a person to review calls
  `POST /internal/runner/jobs/{job_id}/review`; the job keeps `running`, is never reclaimed, and
  answers `JobState.waiting = "node_review"` until the Node posts the result. The previous
  `release_review` value remains accepted for older Platform responses. This wait has no overall
  job timeout; runner-offline jobs still pause the engine and resume when the runner returns.
  For that first Confirmation release the desktop shows the full plan SHA-256 and
  asks the person to review the Platform plan before approval. Only a successful
  release seals the Node's snapshot to that plan. This reuses the same review wire
  protocol; it does not prove plan approval/preregistration on the Platform.
  Dataset review transitions publish `dataset.local_node_review` on the run event stream in
  the same transaction as the job state. The stage-scoped event contains the changed job's
  IDs and review state, plus `pending` for the whole Dataset stage run, so resolving one job
  cannot hide another hold. Dataset clients replay the stream and use the review snapshot only
  once when there is no recorded transition. Other stages still read the review snapshot at
  `GET /projects/{project_id}/runs/{run_id}/local-node-reviews`, optionally filtered by
  `stage_run_id`. Each snapshot item contains `job_id`, `dataset_version_id`,
  `stage_run_id` and `review_state` (`pending` or `resolved`). A terminal result accepted
  from the Node resolves that job's review whether the researcher approved or rejected it.
  This snapshot survives reconnects and uses the same project access as the run itself.
- **Local Execution receipts.** The Platform queues an Execution job on a local dataset after
  checking the accepted lock, its plan and the pinned snapshot. Receipt v2 families
  `execution_prelude` and `analysis_program` bind to the issued job, its Execution operation
  and row scope. The engine receives the answer rebuilt from the signed receipt. The project
  runner ledger exposes receipt metadata only for these jobs so estimates stay sealed until unseal.
  The Design release log pins each local result to its runner job through `node_job_id`.
  Execution rehearses that job through the same Local Node gate and checks the answer and golden
  hashes before computing a program. Older local plans need a new Design run and lock.

### Sandbox

`DockerSandbox` (`logos_analysis/sandbox.py`) starts one container per call: no network, a
read-only root, a non-root user, all capabilities dropped, limits on processes, memory and cpus,
a wall-clock limit, and optionally the gVisor runtime. The image is built from
`services/runner/sandbox/Dockerfile`. A host without Docker gives `sandbox_unavailable`; code never
runs without isolation. No runner job runs code: only the evaluation prompt arm
(`logos_eval/prompt_arm.py`) uses the sandbox.

### Discovery loop

- **Evidence.** An evidence record carries `claim_key` and `e_value`. The e-value is
  `kappa * p^(kappa - 1)` with `kappa = 0.5`, written only for a row on confirmation rows not used
  before (`confirmatory`).
- **Ledger.** Oversight (`logos_oversight/ledger.py`) multiplies the e-values of a claim key and
  claim scope across rounds, as described under [Oversight](#oversight-the-ai-pi). A claim is
  `promoted` when the product reaches `1 / alpha`. Records without a key or an e-value change
  nothing.

**Recovery bench** (`stages/execution/tests/bench`). A test, not a service: it runs the registry
and the judge (`report/judge.py`) on simulated analyses of three hypotheses (the target as the
primary, two true nulls, all three adjusted by Holm), per family and scenario (`null`, `positive`, `reverse`; `confounded` and `confounded_unadjusted` for
linear regression; `equivalence` and `survey` for mean difference), and gates the error rates with
one-sided binomial tests. Seeds are `zlib.crc32("<family>:<scenario>:<i>")`. It is marked `bench`,
left out of every test tier, and run with `task bench:recovery` (see `docs/testing.md`).

## The seal

When an experiment design stage is accepted, the Platform writes a seal
(`management/research/seal.py`, table `research_seals`, wire model `Seal`) from the published
plan, the experiment index, the case and the case's dataset block. The seal records the plan and
spec hashes, the case version, the dataset snapshot and card hashes and the split mask digest.

The case's `dataset` block (`CaseDataset`) binds a case to one dataset version: version id,
snapshot hash, data card hash, `storage` (`platform` or `local`). A run without it gets no seal.

A seal is always written `confirmatory`: no runner job reads the confirmation rows, because the
execution stage computes inside the engine and holds its results in the envelope until the unseal.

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
above), invitations, archive and restore; versioned datasets (upload of csv, tsv, xlsx, sav, zsav, dta or zip, or import from
a data connection: a relational database (PostgreSQL or MySQL), BigQuery, Google Sheets and
Drive, Prometheus, InfluxDB);
project files; runs with gates, results and comments; notifications and run events over SSE; an
audit log of every change; admin pages for usage, settings, models and log monitoring.

**Rules that always hold.** A project has one active run (`409 RUN_ACTIVE`) and one active
Project Manager. An archived project is read-only. A non-member gets `404` for everything in a
project. Project status is derived from its data and runs, except `completed`. Who may read,
contribute and manage is in `docs/permissions.md`. Datasets are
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
datasets | runners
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
pipeline name to its ordered stages (`{stage_key, engine, loop_back_to, settings}`; `settings`
overrides the admin's engine settings for that stage). The Platform keeps no
code per engine: a new stage is configuration. The research flow lives in
`management/research/`: `orchestrator.py` (stage transitions), `stage_runs.py`, `healing.py`
(infra failures are healed so a run reaches its last stage), `pi/` (consultations and applying
decisions), `engines/` (the engine client and callbacks).

**Evidence rounds.** A send-back out of a stage that published `evidence.records/v1` to another
stage starts a new round (`ResearchRun.round`, sent to engines as `RunCreateRequest.round`). The
Platform keys on the schema, never on an engine name. At `max_rounds` (a platform setting,
default 3) a researcher send-back out of such a stage answers `409 MAX_ROUNDS_REACHED`. A send-back to the same stage, and a rerun, keep the round;
`iteration` counts every send-back.

**Feature report.** Nothing is switched off silently. At startup the Platform logs one warning
for each feature that configuration leaves off (`feature <key> is <state>: <reason> Fix: <fix>`):
research engines, the AI PI, the analysis runner and data connections. `GET /system/features`
(any signed-in user) returns the same list with live checks added: an unreachable engine makes
`research_engines` degraded, and `evidence_loop` is on only when a stage that outputs
`evidence.records/v1` has a `loop_back_to`. It also lists each pipeline with its stages and
whether their engines answer. It never returns an address or a key. `GET /admin/settings/schema`
returns the JSON Schema and the defaults of the platform settings. Production defaults
`ENGINES`, `PIPELINES` and `PI_SERVICE` to the full stack.

**Export.** `GET /projects/{id}/runs/{id}/artifacts/export` streams a zip of an ended run
(`completed`, `failed`, `stopped`, or `budget_exceeded` without a pipeline, which cannot resume;
else `409 RUN_NOT_CLOSED`; more than 1 GiB of artifacts answers `409 EXPORT_TOO_LARGE`): every run
artifact under `stages/<NN>-<stage_key>/` and an `ro-crate-metadata.json` (RO-Crate 1.1, Workflow
Run Crate terms) with one `File` per artifact (percent-encoded `@id`, sha256, size, schema) and
one `CreateAction` per stage run. The input dataset appears by version id and sha256 only; its
bytes are never copied.

**Closing report.** The close consultation lists every artifact of the run. A result with a
`report` (`pi.report/v1`) is stored on the closing stage run as `report.json` and as `report.md`,
rendered by code (claims, unsourced claims, the evidence table, attempt counts).

## Oversight: the AI PI

The Platform asks the PI (`services/oversight`) for the charter, the stage outcome, the failure
response and the closing report. The service answers `202`, runs the PI agent in the background
and posts a `ConsultationResult` to the callback.

- The **PI agent** starts from a briefing and investigates with tools: read artifacts and the lab
  notebook, read the project views (`project_brief`, `project_records`), search literature
  (OpenAlex), check datasets (Hugging Face Hub), propose the next step and write notes. It ends
  with `decide`.
- The PI runs on the **harness core** (`logos_engine.harness`) without a stage run. The service
  supplies its own `HarnessHost` (`host.py`, `ConsultationHost`): outputs, the journal and events
  live in the consultation's folder, and the host opens no gate, so an action that must ask is a
  defect. `harness.py` holds a versioned workspace with two objects, the proposal and the notes;
  every tool call is an action with a level in the permission table; a journal keeps the decision
  log, refusals included. `facts.py` reads the computed facts a proposal is checked against (the
  claim keys, the claims with a supported verdict, whether the snapshot has an independent
  validation source, the next step the evidence bundle computed, the open blocking findings) and
  turns them into refusals. `notes.py` validates a note. The route and the job are unchanged.
- **`NextStepProposal`** (`logos_contract.pi`) is the PI's proposed next step for the claims it
  names, with the pinned question, a reason and its known risks. Contract items check it: it
  exists when the stage outcome has a computed next step and a claim; it names known claim keys;
  `replicate` needs a supported claim and an independent snapshot; a step that differs from the
  computed one needs a reason; every open blocking finding is a known risk. An independent
  reviewer model reads a proposal that the facts allow, and a confirmed blocking finding refuses
  it. `decide` is refused while an item is red.
- A **note** (`NoteDraft`: lesson, risk, observation or question) is at most four per
  consultation. A digit is allowed only inside a `{{record:ID}}` or `{{claim:KEY}}` token that names
  something the PI can read. A stored note is a `note` record of the project record.
- **Guards in code** (`guards.py`) check every decision: an allowed action, known ids, an allowed
  send-back target, a blocked item accepted only as a named known risk,
  every researcher directive cited, every open obligation named at close.
  At close every claim is checked against its source: a `result` must be a stored record id, a
  `ref` quote must be at least four words of the card's abstract (`logos_engine.quotes`), an
  empirical claim needs a result, and every primary record of the closing stage's latest records
  needs a claim. Code fills the grades, the evidence table and the counts.
  A violation returns to the agent as an observation. Capability is added as a tool or a guard,
  not as prompt text.
- The closing report fills `e_product`, `promoted` and the e-BH decision of each claim from the
  records it cites (`ledger.py`). The ledger groups records by claim key and `claim_scope` (a
  digest of the estimand's effect measure and summary measure and the population filters, set by
  code): records multiply only when both are equal. A record counts only when its run is the first
  to use the dataset file (`evidence_rows` names the rows); a record without `evidence_rows` changes
  nothing. e-BH (Wang and Ramdas 2022) runs over every claim group of the project at alpha
  (`oversight_evalue_alpha`) and keeps the false discovery rate without an independence
  assumption. It is evidence, not a verdict. When a records artifact cannot be read, the ledger
  states no product and promotes no claim.
- The PI is an advisor. It never ends a run and never sends a stage back: at a stage outcome it is
  offered `accept` only, and each open blocking finding is a known risk, an obligation and one
  hand-off line. Only the researcher sends a stage back.
- A harness stage publishes its review as one `review.findings/v1` at its close: its known risks
  are the only blocking findings, a repaired finding is not listed, and every other finding keeps
  the reviewer's severity. The Platform counts them in `quality` and carries them as obligations.
- The service holds no run state; it keeps one redacted file per consultation so that
  `GET /consultations/{id}` can answer after a lost callback.

## Delete, retention and privacy

- **Delete a project.** `delete_project_rows` removes the rows and writes one `pending_purges` row
  for each stage run (`engine_key`, `engine_run_id`) and each consultation (`engine_key` =
  `oversight`, the consultation id in `engine_run_id`) in the same transaction. The sweep
  (`research/purges.py`) calls `DELETE /runs/{id}` or `DELETE /consultations/{id}`. A 404 or a 2xx
  drops the row; an unreachable service keeps it for the next sweep. The audit rows of the project
  keep the action and the project id, and lose their details.
- **Retention.** The platform setting `engine_run_retention_days` (90) queues the stage runs of a
  research run that ended longer ago than that, once (`stage_runs.engine_purged_at`). The Platform
  record and the published artifacts stay. A rerun that names a purged `prior_engine_run_id` finds
  no directory (`open_prior` returns nothing) and starts from the first step.
- **Delete an account.** `DELETE /auth/me` answers 409 `ACCOUNT_OWNS_PROJECTS` while the user owns
  a project, and 409 `LAST_PLATFORM_ADMIN` for the last admin. Otherwise it ends the sessions,
  removes the memberships, notices and Google link, and blanks the user row (email, name, picture,
  Google subject) so rows that point at the id stay valid.
- **Privacy.** `docs/privacy.md` is the statement; `GET /privacy` (public) returns the same text
  from `management/core/privacy.py`. A test keeps them equal.

## Eval

`eval/` (`logos_eval`) holds scored benches that call real models: hypothesis cases built from
recent papers and the Stack Overflow survey cases (`so_survey.py`). Never run one while a live run
shares the same model gateway: the extra load causes 503s that fail the run. `task bench:dataset`,
`task bench:agent`, `task bench:latency` and `task bench:utility` also live here but call no
model; `task --list` says what each one measures. The recovery bench is
not here: it uses simulated data and no model (see [Discovery loop](#discovery-loop)).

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
4. Add the project to `Taskfile.yml` (`DIR_<project>`), `scripts/lanes.toml` and `.importlinter`
   (root packages, stage independence, the leaf rules of contract and engine), and its Dockerfile
   to the `images` job of `.github/workflows/ci.yml` and the image list of
   `.github/workflows/deploy.yml`.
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
`review.findings/v1` and `evidence.records/v1` may use another prefix. A
change to a published schema is a new version.

## Configuration and deployment

- **Infrastructure** comes from the environment: each engine reads only `<PREFIX>SERVICE_KEY`,
  `<PREFIX>RUNS_ROOT` and `<PREFIX>PORT`; oversight reads `OVERSIGHT_SERVICE_KEY`,
  `OVERSIGHT_STORE_DIR`, `OVERSIGHT_HOST`, `OVERSIGHT_PORT`; the runner reads
  `RUNNER_PLATFORM_URL` (ending in `/api/v1`), `RUNNER_TOKEN` and `RUNNER_HOME`. The Platform's settings are
  `management.core.config.Settings`, documented line by line in
  `services/management/.env.example` (production: `deploy/.env.example`).
- **Behaviour** is not environment: run budgets, revision limits, engine
  settings and model keys are admin settings stored by the Platform (`/admin/settings`,
  `/admin/engines/{key}/settings`, `/admin/models`).
- **Local stack**: for the Platform alone, copy `services/management/.env.example` to `.env.local`
  there, then `task platform:up` and `task platform:migrate` start PostgreSQL and the API on
  `127.0.0.1:8080`; it has no engines. For the whole stack, `docker compose -f
  deploy/docker-compose.dev.yml up -d --build` runs the Platform (migrated at start, API on
  `127.0.0.1:8080`), PostgreSQL (`127.0.0.1:55432`), the five engines and oversight, and reads
  optional settings from `.env.local` at the repository root. Add `-f
  deploy/docker-compose.e2e.yml` for an end-to-end run: the PI is off and a dataset upload may be
  256 MiB. Run one of the two at a time: both publish the API on port 8080.
  `DEFAULT_ADMIN_EMAIL` creates a first admin locally; without `RESEND_API_KEY`, emails (and
  sign-in codes) go to the API log.
- **Production** is one stack, `deploy/docker-compose.prod.yml`, deployed from the images that
  `.github/workflows/deploy.yml` pushes after CI passes on `main`. A `migrate` service runs
  `alembic upgrade head` before the API starts. The API sits behind a TLS proxy that must not
  buffer SSE streams.
- **Alerts** (`management/monitoring/webhook.py`). With `ALERT_WEBHOOK_URL` set, the Platform
  posts one JSON body (`kind`, `project_id`, `stage_id`, `time`, `message`) when `stage.stalled`
  or `stage.heal_exhausted` is recorded and when the API error-rate alert opens. The post runs
  after the commit that records the event, in its own task with a 5 second timeout, so it is sent
  once, a slow webhook never delays the sweep, and a failure is logged without the URL. The body
  holds no artifact content, project name or key. It is its own path, not the project
  integration queue, because that queue is per project. A host that is down sends nothing: the
  operator must also set an uptime check of `/api/v1/health/ready` from outside the host. This
  repository cannot set that check up.
- **Backup** (`deploy/backup/`, the `backup` service of the production stack). Every night at
  `BACKUP_HOUR_UTC` it writes one set: a `pg_dump -Fc` of the database, a copy of the stored
  files, and `manifest.tsv` (alembic revision, row count per table, sha256 per object). It
  uploads the set with `rclone` to `BACKUP_REMOTE`, manifest last, then deletes sets older than
  `BACKUP_KEEP_DAYS` (default 14). With `STORAGE_BACKEND=r2` the files are already off the host:
  the set holds the dump only and the manifest says `storage r2`. Production refuses to start
  with `STORAGE_BACKEND=local` unless `ALLOW_LOCAL_STORAGE=true`.
  `deploy/backup/restore.sh` restores the newest complete set into an empty database and store,
  then `verify.sh` checks it against the manifest. `task restore:drill` proves the whole path in
  a scratch Compose project (`logos-drill`) and proves that a changed object and a deleted row
  fail the check.
  The backup never holds `CONNECTION_SECRET_KEY`, and production refuses to start without it. It
  seals every saved model key and connection: keep it apart from the backup, or the backup opens
  them. Lose it and each key must be typed again.
  Engine run volumes (`*_runs`) and the oversight store are not backed up. A run whose volume is
  lost heals by a full rerun of its stage, and its sealed results stay in the Platform database.

### Local Dataset Outcome

A signed Local Node advertises `leakage_screen` only when its protected runtime supports it.
Before asking the researcher to approve an outcome with an exploration split, the stage
checks this capability. An unchanged local leakage failure after approval blocks another
identical question. A Dataset stage rerun refreshes the Node capabilities.

The job runs one `leakage` call over exploration, using the cleaned split and its recorded
mask digest. The Node verifies the digest before screening. The Platform checks receipt v2
against the Dataset job and exploration scope, then maps signed column positions back to the
requested registered columns. The flags carry no association values, levels or row data.
See the Local Node repository's `docs/PLATFORM-CONTRACT.md` for the wire contract.

### Local Hypothesis exposure scans

The Hypothesis stage sends `exposure_scan` to a Local Node that advertises the pinned
capability. Native requests carry the Dataset snapshot's exploration split and mask
digest. Batches keep the requested call order and are bounded by the Node capability
and pair budget. The stage reassembles batches before computing FDR or adjustment evidence.

The Node verifies the split before scanning and releases bounded, rounded, signed test
summaries with column positions. The Platform verifies the existing Hypothesis job scope
and restores names using the registered version. See the Local Node repository's
`docs/PLATFORM-CONTRACT.md` for the wire contract.

### Local data cards

A `profile` job on a paired Local Node releases a signed receipt v2 with family `data_card`.
The Platform validates its exact fields, enums, rounded counts, positions and registered column
count, then rebuilds `ProfileResult` from that receipt and the dataset version metadata. The
profile supplied by the Node is not stored. The verified card is kept in the nullable
`DatasetVersion.local_card` JSON column and returned as `local_card` on dataset version responses.
Category labels, user-missing codes and multi-response delimiters remain withheld. Every variable
carries `levels_withheld`; operations requiring levels leave fixed gaps. Quantiles remain null;
released mean and standard deviation can be used without estimating the missing quantiles.
The dataset prelude reads the card before requiring the quality, keys and fingerprint families;
a Node lacking those families ends with `LOCAL_NODE_CAPABILITY`. A Python runner with no
capability manifest retains its existing behavior.

A table job can release quality, key uniqueness and the frame fingerprint together in a signed
receipt v2 with family `prelude_core`. The Platform checks each answer's exact keys, rounded
counts, positional columns and fixed suppression reasons, and binds their order to the job's
calls. It rebuilds the quality profile, key reports and fingerprint using registered column
names, replacing the Node's unsigned table. Suppressed near-zero duplicates and near-complete
or near-unique columns remain null and leave fixed gaps; they do not create duplicate anomalies.
Timeliness stays hidden. With these core families and `data_card`, the dataset prelude completes
while unsupported optional computations become gaps.

Dataset version replacement preserves releases and run history. Dataset version responses expose
`superseded_by_version`; Local Node release lists also expose `stale`, computed against the latest
version of the same dataset when read. Registering a replacement warns unfinished stage runs in
the same transaction, once per run and replacement version. A run that starts a stage after the
replacement receives no retroactive event; dataset and release reads still expose their current
superseded or stale state. This warning never blocks or cancels research and requires no schema
migration.
