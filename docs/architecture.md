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
| `stages/dataset` | `logos-dataset` | `logos_dataset` | `DATASET_` | `dataset-api` |
| `stages/hypothesis` | `logos-hypothesis` | `logos_hypothesis` | `HYPOTHESIS_` | `python -m logos_hypothesis.main` |
| `stages/experiment-design` | `logos-experiment-design` | `logos_experiment_design` | `EXPERIMENT_DESIGN_` | `experiment-design-api` |
| `stages/execution` | `logos-execution` | `logos_execution` | `EXECUTION_` | `python -m logos_execution.main` |
| `services/runner` | `logos-runner` | `logos_runner` | `RUNNER_` | `runner` |
| `services/oversight` | `logos-oversight` | `logos_oversight` | `OVERSIGHT_` | `oversight-api` |
| `services/management` | `management` | `management` | Platform settings | `uvicorn management.main:app` |
| `eval` | `logos-eval` | `logos_eval` | none | `python -m logos_eval.run`, `python -m logos_eval.flaws` |

`packages/tables` reads the table formats (csv, xlsx, sav, dta, parquet, zip) and holds the
split and row-mask rules; the dataset stage and the runner both use it, so they see the same rows.
`packages/discovery` finds public datasets for a research problem (see
[Public dataset discovery](#public-dataset-discovery-logos_discovery)).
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
2. **The pipeline.** A case with a dataset runs `dataset_first`: `dataset` → `hypothesis` →
   `experiment_design` (the plan is a statistical analysis plan). A case without one runs
   `default`: `hypothesis` → `experiment_design`. Pipelines are routing, not different inputs;
   they are the `PIPELINES` setting (`management.core.config`). In `dataset_first`,
   `experiment_design` may loop back to `hypothesis`, and `execution` to `hypothesis` or
   `experiment_design`.
3. **A stage run.** The Platform starts the engine with the case, the input artifacts of the
   earlier stages (the schemas in the engine's `input_schemas`), the models (`stage` and
   `review`, with keys), integration keys, settings and the tokens the run has left.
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
`activity/`). Schema ids (`urn:research-contract:<name>`) carry no version; `manifest.json` holds
the contract version, so a version bump changes that one file.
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
default pipeline). The stage's own flow (discover, the `dataset_choice` gate, fetch) is described
in `stages/dataset/src/logos_dataset/engine.py`.

## The stages

Each stage's `engine.py` declares its steps, edges, gates and outputs; its settings model lists
every knob with its default. The tables below give the shape; the code gives the details.

### dataset

Turns the researcher's sources into a data card and a dataset snapshot whose fitness for the
question is computed. It runs on the stage harness (`logos_engine.harness`): code runs a prelude,
then an agent repairs one red contract item at a time with the stage's tools, and the run ends when
no item is red or the budget is spent; what is still open is published as a gap. Code computes
every number; a model sees column names, labels and aggregates, never a data row, and no row is
copied into a published artifact.

- **Prelude** (`prelude.py`): reads every source once, profiles every column, and writes the first
  data card, dictionary, table model, quality profile, anomalies (structured missingness, text
  variants) and the empty cleaning recipe with the table's hash. A run with no dataset starts with
  no source.
- **Contract** (`items.py`, 12 items): `sources`, then, once a source exists, `table_model`,
  `profile_quality`, `dictionary`, `cleaning_recipe`, `question_map`, `split`, `data_checks`,
  `fitness`, `disclosure`, `harmonisation` (a validation source only) and `gap_search` (a
  question requirement that no column covers).
- **Tools** (`tools/`): `describe_columns`, `set_dictionary_row`, `confirm_key_meaning`,
  `propose_check`, `record_no_rule`, `write_recipe_step`, `map_question`, `define_outcome`,
  `propose_questions` (explore runs), `propose_join`, `harmonise_pair`, `set_source_attributes`,
  `accept_fitness`, `search_public_data` and `import_public_dataset`. Guards (`guards.py`) refuse
  what code can decide before anyone is asked.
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
- **Hand-off** (`handoff.py`): `data_card.json` (primary) and `.md`, `dataset_snapshot.json`,
  and, when an explore run chose a question, `brief.json` and `.md`.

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
| `search_log`, `stopping` | `evidence/search.py` | search rounds over Semantic Scholar, OpenAlex and arXiv; the PRISMA counts come from code; the search stops when a round adds fewer than `saturation_k` eligible papers and `min_screened` records are screened, or after `max_search_rounds` rounds (an unmet rule is a gap) |
| `screening` | `evidence/screening.py` | a first screener per record, a second one near the threshold and on a sample, Cohen's kappa from code, a fixed set of exclusion reasons |
| `cards`, `appraisal` | `evidence/cards.py`, `evidence/appraisal.py` | abstract-level evidence cards (quotes and effect numbers checked against the abstract) and an appraisal of each card |
| `evidence_map` | `evidence/evidence_map.py` | exposure by outcome cells with study counts, gaps and testability, built by code |
| `hypotheses`, `selected_set` | `hypotheses.py` | each hypothesis sits on one cell and cites its cards; code sets the id, claim key, contribution type and prior effect range; `check_prior_art` marks a hypothesis a replication and removes nothing; `select_set` picks at least two with distinct claims and one primary, and the researcher may be asked to approve it (the pinned `hypothesis.select_set` question) |

A dataset snapshot (`dataset.snapshot/v1`, optional) lets the protocol and the hypotheses name
columns of its dictionary. `dataset.brief/v2` and the data card are read for the domains and the
dataset rule of the question. Outputs: `hypothesis.hypotheses/v2` (primary, `hypotheses.json`),
`hypothesis.evidence/v1` (`evidence.json`), `hypothesis.literature_base/v1`
(`literature_base.json`: protocol versions, search log, screening, cards, evidence map) and
`hypothesis.set/v1` (`hypothesis_set.json`: the selected set). `handoff.py` builds them from the
workspace. A missing model, credential or literature result ends in a clear error, never in
template output.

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
| `suggest` | a run with a data card: reference public datasets for replication, a missing construct and a larger sample (`data_suggestions.json` and `.md`) |

`suggest` runs after `lock`, outside the plan and its hash. One `discover()` search uses the
constructs of the selected hypotheses as fixed concepts (no widening); code derives a view per
purpose: `replication` (not the run's own dataset), `missing_construct` (a column for an
unmeasured construct) and `power` (more rows than the run, only when the final code checks found
a `sesoi-power` finding). Suggestions never gate, import or block the run (settings `suggest`,
`suggest_per_source`, `suggest_max_shown`).

Gates (`light`): `resources_review` after `ground`, `plan_review` after `verify`. The science
workspace is a filesystem store with checksummed manifests and an event journal
(`persistence/store.py`). Routing between revise, reframe and stop is code first
(`steps/routing.py`); the TypeSafe judge chooses only between REVISE and REFRAME when both are
legal. Statistics come only from calculators in `science/registry.py`, each tested against
independent reference values. The run's case enters the plan inputs as a `## Research case`
section; its constraints bind the plan and the critics turn breaches into findings.
With a data card the plan carries a code-rendered `## Analysis specification` table: the indexer types each analysis row (hypothesis, role, one of 14 families, variables, rows, alpha, a smallest effect of interest (SESOI) with its source, transforms, fallbacks; the index is `experiment_design.experiment_index/v2`), code writes the table into the plan before review and the index hash names those stored bytes. An analysis row with no registry family (`family` null) states a `method` in words; the
execution `code` step writes its analysis code. A family that does not fit the outcome's measurement level, a hypothesis without exactly one primary row, or a primary row outside the confirmation rows is a MAJOR finding. A primary row without a SESOI is a MINOR finding; a SESOI without a source, absent from the plan text, or larger than the minimum detectable effect of the confirmation rows is MAJOR. The run store keeps the input hypotheses (`hypotheses.json`); a primary row of a causal hypothesis that leaves a measured confounder out of its covariates is a MAJOR finding.

### execution

Computes the sealed analysis plan on the real data and judges each row. Only the `code` step calls
a model; every number is the runner's.

| Step | Does |
|---|---|
| `prepare` | needs `params.seal`; checks that the experiment index has the exact bytes the seal names, and builds the job request. Without a seal the run ends empty with a gap and queues no job |
| `code` | for each analysis row with no family (an agent row: `family` null, `method` set), a coding agent (`run_agent`; settings `code_max_turns`, `code_max_tokens`) writes the analysis code. It works on the synthetic copy only: `run_on_synthetic` queues an `agent_trial` job and gets the firewalled estimate or the error back. Code then calibrates the bundle (`calibration.py`) with three trials: a planted effect found in its predicted direction (`planted`), the reversed plant giving the opposite sign (`reversed`) and a null with no plant, where few permuted-exposure runs are significant (`null`). The Platform seals the bundles that pass (`CALLBACK_BUNDLE_SEAL`); a bundle that fails is not sealed and its row is `not_tested`. With no agent row the step writes nothing |
| `execute` | submits the job, with the sealed bundles, to the Platform and polls it; a technical failure is tried again as a new job (`job_attempts`), then the stage goes on with a gap |
| `judge` | applies the verdict rules to the runner's rows (`judge_rules.py`) |
| `publish` | writes `run.json` (`execution.run/v1`, primary), `records.json` (`evidence.records/v1`) and `results.md` |

Judge rules are pure code over the runner's numbers. A row is `not_tested` when the runner
returned nothing (`no_result`), did not compute it (`not_computed`), its negative control failed
(`negative_control_failed`: more than `negative_control_max_share` of the permuted runs were
significant) or its hypothesis is missing (`no_hypothesis`). Holm adjusts the p-values of the
computed primary rows; other roles keep their plain p-value. A `≈ 0` prediction is `supported`
when the 90% interval lies inside the margin. A `> 0` or `< 0` prediction is `supported` when the
adjusted p-value is below alpha, the interval excludes zero on the predicted side and the effect
reaches the SESOI; `trivial` when the interval lies inside the SESOI; `not_supported` in the
falsify zone or on a significant opposite effect. Any other prediction is judged as non-zero.
Otherwise the verdict is `insufficient`. Flags: `not_robust`, `bad_diagnostic`, `no_sesoi`,
`fallback_used`. Every verdict carries a fixed reason code.

`records.json` holds one record per judged row, a `not_tested` row too: the runner's numbers, the
verdict, the seal and hashes it rests on (`computed_by` is `registry`, or `sealed_agent_code` with the
`bundle_sha256` of the bundle that computed the row), a `claim_key` (`exposure|outcome|direction`), an
`e_value` (see [Discovery loop](#discovery-loop)), and an evidence grade by the rule `grade/1`
(`grade_rules.py`). A row starts at four points and loses one for an exploratory test, two for a
causal claim without adjustment for its confounders, one when not robust, one for a bad
diagnostic and one for a proxy outcome; each loss adds a reason, and a missing SESOI adds a reason
without a loss. Four points are A, three B, two C, fewer D; a `not_tested` row has no result to
rest on and is D. The file also lists every job attempt with its status and error, and the next
step code suggests (`next_step.py`), first match wins: every attempt failed for a technical reason
→ `rerun`; a primary row is `not_tested` → `refine` (send back to `experiment_design`); a primary
row is `not_supported` → `pivot` (send back to `hypothesis`); a primary `insufficient` row whose CI
is wider than twice its SESOI → `underpowered` (accept); otherwise `proceed` (accept). The PI may
depart from it only with a reason, and a loop-back must cite a `record_id`.

## The runner (`services/runner`)

The runner computes estimates next to the data. It is a worker with no port: it only calls the
Platform, with its own service key (`RUNNER_SERVICE_KEY`; the Platform setting is
`runner_service_key`; without one the runner routes refuse all calls) or, on a researcher's machine,
a project token (see [Local runner](#local-runner)). It reads `RUNNER_PLATFORM_URL`,
`RUNNER_SERVICE_KEY` and `RUNNER_WORKDIR` (or `RUNNER_TOKEN` and `RUNNER_HOME`); every limit of a
job comes in the job itself.

**Job protocol** (models in `logos_contract.jobs`, routes in `logos_contract/paths.py`):

1. The execution engine posts a `JobRequest` to
   `/internal/engines/{engine_key}/runs/{stage_run_id}/jobs` (`CALLBACK_JOBS`) and polls
   `CALLBACK_JOB`, which answers a `JobState`. The Platform refuses a closed stage
   (`STAGE_CLOSED`), a dataset version that is not the run's (`JOB_DATASET_MISMATCH`) and a seal
   or `spec_sha256` that is not the run's (`SEAL_MISMATCH`). The stored request carries the sealed
   index, the sealed data card and the sealed snapshot, never the engine's copies.
2. The runner long-polls `RUNNER_CLAIM`; `204` means no job. A claimed job that is not finished in
   its `max_seconds` plus `job_claim_margin_seconds` goes back to the queue; after `job_max_claims`
   claims it finishes as `failed_technical`. A result is taken only for a claimed job.
3. The runner downloads the dataset version from `RUNNER_DATASET` (only while the job is
   `running`), computes, and posts a `JobResult` to `RUNNER_RESULT`. The file is deleted when the
   job ends. A failure in a phase posts `failed_technical` with the error
   `<ExceptionType> in <phase>`.

**Registry** (`logos_runner/registry`): 14 analysis families in three modules: means (mean
difference, rank difference, ANOVA, Kruskal, Pearson, Spearman), regression (linear, logistic,
ordinal, multinomial) and tables (chi-square, Fisher exact, two proportions, McNemar). Each
family returns an estimate with a 95% interval and its diagnostics. Every family is tested
against R reference values (`services/runner/tests/fixtures/*_reference.json`).

**Firewall** (`firewall.py`) is the last check before a result leaves. An estimate that rests on
fewer rows or cells than the card's `min_cell`, or on too few residual degrees of freedom,
becomes `not_computed`. Every string must be an id from the request, a registry metric or the
fixed error form, so free text cannot carry a cell out. A result that breaks a rule is not sent;
the job fails technically.

**Survey design.** The data card may record a survey design (`SurveyDesign`: a weight column, a
cluster column, strata columns). The profiler only flags possible weight, cluster and strata
variables (`possible_weight`, `possible_cluster`, `possible_strata`); only a researcher edit at the
card gate (the `design` field) sets the design. The card Markdown states the design, or the simple
random sample it assumes. With a design, four families (`SURVEY_FAMILIES` in
`logos_contract.artifacts`: mean difference, two proportions, linear and logistic regression) are
estimated by `registry/survey.py`: a weighted model with linearization variance over strata and
clusters, matched to R `survey` (`svyglm`). Any other family under a design is `not_computed` with
reason `design_unsupported` (`design_invalid` when the design columns do not fit the data).
Experiment design keeps a design run on those families: a validator and one prompt sentence are
both built from `SURVEY_FAMILIES`. The execution run records `sampling` (`survey` or
`simple_random`) and `results.md` opens with a line that says which one was assumed.

**Dry run.** A `JobRequest` of kind `dry_run` tries the analysis spec before the seal. The Platform
needs no seal for it, takes the card and snapshot of the case, and never serves the dataset file
(`JOB_NO_DATASET`, `JOB_HAS_NO_DATASET`). The runner builds a synthetic table from the card
(`synthetic.py`, `synthesize(card, seed)`), runs the spec on it and returns only whether each row
runs, with a reason. Experiment design submits a dry run from `critique` (draft plan) and `verify`
(final plan) when the run has a data card (`steps/dry_run.py`; settings `dry_run`,
`dry_run_timeout_seconds`). A row that cannot run becomes a code finding with id
`dry-run-<experiment_id>`: MAJOR for a spec the runner cannot compute (missing variable or levels,
unsupported family or design, error), MINOR for a size or numeric failure that the synthetic copy
may not share with the data. A failed, timed-out or refused dry run leaves one MINOR
`dry-run-unavailable` finding; the step still finishes.

### Local runner

A runner can also run on the researcher's machine, next to a file that never leaves it.

- **Storage.** A `DatasetVersion` has `storage` `platform` (the Platform holds the file) or `local`
  (a `runner_id` names the runner that holds it). The Platform serves no file of a local version.
- **Tokens.** A project member with the Project Manager or Researcher role registers a runner in a
  project (`/projects/{project_id}/runners`; table `runners`). The token is shown once; the
  Platform stores only its SHA-256 digest. The runner sends it as `Authorization: Bearer`. A
  revoked runner is refused. A runner sets `RUNNER_SERVICE_KEY` (the cloud worker) or `RUNNER_TOKEN`
  (a local runner), never both.
- **CLI.** `RUNNER_TOKEN` and `RUNNER_HOME` (the folder of the runner's dataset list) put the runner
  in local mode. `logos-runner add PATH --name NAME [--dataset-id ID] [--disclosure standard|strict]`
  registers a file (a new dataset, or a new version of one) and prints the dataset version id.
  `logos-runner run` (the default) claims and computes jobs.
- **Job kinds** (`JobKind`): `execute`, `dry_run`, `profile` (reads the file and returns the
  card's facts), `count` (complete-case counts of variable sets), `explore` (the screen below) and
  `agent_trial` (sealed-code trials on the synthetic copy; no dataset file), and `table`
  (the dataset stage's calls of `logos_tables.ops` over a local file; the firewall lets through
  only column names, level labels that at least `min_cell` rows hold, digests, the operations'
  own words and the request's strings). Table answers never show the earliest or latest
  year; at `strict` their counts are rounded to 10 and their shares to two decimals.
- **Claim routing.** A local runner claims only the jobs of its own dataset versions; the cloud
  worker claims only those of Platform-stored files. A result is taken only from the runner the job
  belongs to; any other caller gets 404.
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
- **URL.** `RUNNER_PLATFORM_URL` must end in the API prefix, `/api/v1`; both Compose files set it.

### Coding agent: sandbox and seal

An agent row runs in `logos_runner/agent.py` through a `Sandbox` (`sandbox.py`). `DockerSandbox`
starts one container per call: no network, a read-only root, a non-root user, all capabilities
dropped, limits on processes, memory (`RUNNER_SANDBOX_MEMORY`) and cpus (`RUNNER_SANDBOX_CPUS`),
a wall-clock limit, and optionally the gVisor runtime (`RUNNER_SANDBOX_RUNTIME`). The image is
`RUNNER_SANDBOX_IMAGE` (built from `services/runner/sandbox/Dockerfile`). A host without Docker gives
`sandbox_unavailable`; code never runs without isolation. The input holds only the columns the row
declares (`undeclared_column` otherwise), and the firewall checks the estimate as for any row.

The Platform keeps the seal of the bundles (`BundleSeal`: each bundle's digest and its passing
calibration). It seals them only after the plan seal exists and before the first `execute` job of
the stage run (`BUNDLE_NO_SEAL`, `BUNDLE_AFTER_EXECUTE`), and it refuses an `execute` job with an
unsealed bundle (`BUNDLE_NOT_SEALED`). The runner returns `bundle_mismatch` when a bundle's code
does not match its digest.

### Discovery loop

- **Screen.** An `explore` job (`logos_runner/explore.py`) tries each variable pair of the card on
  the exploration rows only, with the first registry family that fits the outcome's measurement
  level, and adjusts the p-values across the screen with Holm. The result is a list of `Pattern`.
  The hypothesis stage does not read them.
- **Evidence.** An evidence record carries `claim_key` and `e_value`. The e-value is
  `kappa * p^(kappa - 1)` with `kappa = 0.5`, written only for a row on confirmation rows not used
  before (`confirmatory`).
- **Ledger.** Oversight (`logos_oversight/ledger.py`) multiplies the e-values of a claim key across
  rounds. A claim is `promoted` when the product reaches `1 / alpha` (alpha 0.05). Records without a
  key or an e-value change nothing.
- **Measured reviewers.** The flaw bench (`python -m logos_eval.flaws`) reports the precision of each
  critic. An admin copies it into the settings `reviewer_precision` and `reviewer_min_precision` of
  the experiment-design stage. A reviewer under its minimum has its blocking or
  MAJOR findings written as minor, with a `[downgraded: ...]` prefix. An empty minimum turns it off.

**Recovery bench** (`stages/execution/tests/bench`). A test, not a service: it runs the registry
and `judge_all` on simulated analyses of three primary rows (one target and two true nulls), per
family and scenario (`null`, `positive`, `reverse`; `confounded` and `confounded_unadjusted` for
linear regression; `equivalence` and `survey` for mean difference), and gates the error rates with
one-sided binomial tests. Seeds are `zlib.crc32("<family>:<scenario>:<i>")`. It is marked `bench`,
left out of every test tier, and run with `task bench:recovery` (see `docs/testing.md`).

## The seal

When an experiment design stage is accepted, the Platform writes a seal
(`management/research/seal.py`, table `research_seals`, wire model `Seal`) from the published
plan, the experiment index, the case and the case's dataset block. The seal records the plan and
spec hashes, the case version, the dataset snapshot and card hashes and the split mask digest.

The case's `dataset` block (`CaseDataset`) binds a case to one dataset version: version id,
snapshot hash, data card hash, `storage: platform`. A run without it gets no seal.

A seal is `confirmatory` until a confirmatory seal on the same logical dataset has a finished
`execute` job that is `done`: the confirmation rows are used up by the first analysis that was
allowed to look at them.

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

**Evidence rounds.** A send-back out of a stage that published `evidence.records/v1` to another
stage starts a new round (`ResearchRun.round`, sent to engines as `RunCreateRequest.round`). The
Platform keys on the schema, never on an engine name. At `max_rounds` (a platform setting,
default 3) the PI is offered no loop-back target from such a stage, and a researcher send-back
answers `409 MAX_ROUNDS_REACHED`. A send-back to the same stage, and a rerun, keep the round;
`iteration` counts every send-back as before.

**Feature report.** Nothing is switched off silently. At startup the Platform logs one warning
for each feature that configuration leaves off (`feature <key> is <state>: <reason> Fix: <fix>`):
research engines, the AI PI, the analysis runner and data connections. `GET /system/features`
(any signed-in user) returns the same list with live checks added: an unreachable engine makes
`research_engines` degraded, and `evidence_loop` is on only when a stage that outputs
`evidence.records/v1` has a `loop_back_to`. It also lists each pipeline with its stages and
whether their engines answer. It never returns an address or a key. `GET /admin/settings/schema`
returns the JSON Schema and the defaults of the platform settings. Production defaults
`ENGINES`, `PIPELINES` and `PI_SERVICE` to the full stack.

**Replay.** `POST /projects/{id}/runs/{id}/replay` queues again the stored, sealed request of the
latest finished `execute` job of each stage run whose result is `done` (superseded stage runs are
skipped; `RunnerJob.replay_of_job_id` names the source; a source with a replay waiting is not
queued twice; none answers `409 NOTHING_TO_REPLAY`; an active run answers `409 RUN_NOT_ENDED`). A
replay never counts as use of the confirmation data: the seal ignores replay jobs. `GET` on the
same path compares each replay with its source when read: per record, `reproduced` when the job
status, the split mask and every value of the row agree (floats within a relative 1e-9), else
`not_reproduced` with one `<path>: <old> -> <new>` line per difference, or `pending`; the item
carries the replay's result `status`. No stored result or record is rewritten.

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
  notebook, search literature (OpenAlex), check datasets (Hugging Face Hub), write notes. It ends
  with `decide`.
- **Guards in code** (`guards.py`) check every decision: an allowed action, known ids, an allowed
  send-back target, a blocked item accepted only as a named known risk,
  every researcher directive cited, every open obligation named at close.
  At close every claim is checked against its source: a `result` must be a stored record id, a
  `ref` quote must be at least four words of the card's abstract (`logos_engine.quotes`), an
  empirical claim needs a result, and every primary record of the closing stage's latest records
  needs a claim. Code fills the grades, the evidence table and the counts.
  A violation returns to the agent as an observation. Capability is added as a tool or a guard,
  not as prompt text.
- The closing report fills `e_product` and `promoted` of each claim from the records it cites
  (`ledger.py`).
- The PI never ends a run. With blocking findings and no send-back allowed it accepts with one
  hand-off line per open finding.
- The service holds no run state; it keeps one redacted file per consultation so that
  `GET /consultations/{id}` can answer after a lost callback.

## Eval

`eval/` (`logos_eval`) holds scored benches that call real models: hypothesis cases and
`python -m logos_eval.flaws`, the recall and precision of the experiment-design critics on plans
with seeded flaws (`eval/flaws/`). Never run a bench while a live run shares the same model gateway: the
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
`review.findings/v1`, `revision.diff/v1`, `revision.response/v1` and `evidence.records/v1` may use another
prefix. A
change to a published schema is a new version.

## Configuration and deployment

- **Infrastructure** comes from the environment: each engine reads only `<PREFIX>SERVICE_KEY`,
  `<PREFIX>RUNS_ROOT` and `<PREFIX>PORT`; oversight reads `OVERSIGHT_SERVICE_KEY`,
  `OVERSIGHT_STORE_DIR`, `OVERSIGHT_HOST`, `OVERSIGHT_PORT`; the runner reads
  `RUNNER_PLATFORM_URL` (ending in `/api/v1`) and either `RUNNER_SERVICE_KEY` with `RUNNER_WORKDIR`
  or `RUNNER_TOKEN` with `RUNNER_HOME`, plus the `RUNNER_SANDBOX_*` variables. The Platform's settings are
  `management.core.config.Settings`, documented line by line in
  `services/management/.env.example` (production: `deploy/.env.example`).
- **Behaviour** is not environment: run budgets, revision limits, engine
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
