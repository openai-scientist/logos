# Experiment Design

## Scope

Produce an independently reviewed, researcher-readable Experiment Plan from exact Markdown inputs.
Empirical execution is separate. Preserve all researcher inputs, historical exports, pilot files and
run evidence; do not migrate or reinterpret historical SQLite runs as the active filesystem workflow.

## Commands

Python 3.12+, uv, repository root `logos/` (the uv workspace):

- Dependencies: `uv sync --locked`
- Service: `EXPERIMENT_DESIGN_SERVICE_KEY=<secret> uv run experiment-design-api` (no CLI, no config file)
- Fast check: `task verify:fast P=logos-experiment-design`
- Targeted tests: `task test P=logos-experiment-design -- -k name`
- Full deterministic checks: `task test P=logos-experiment-design` (runs `-n 4`, `N=8` to override); never run them serially
- Style: `uv run ruff check .` and `uv run ruff format --check .`

The engine runtime comes from `logos_engine` (`packages/engine`). This project owns `engine.py` (the
`EngineSpec`), `steps/` and the science. The Platform owns every researcher action, the token budget and
the model keys; the engine is driven only through the engine contract. The environment holds only infra
(`EXPERIMENT_DESIGN_SERVICE_KEY`, `_RUNS_ROOT`, `_PORT`). Run settings (`ExperimentDesignSettings` in
`config.py`, read as `ctx.settings`, plus `stage_max_tokens`) come from the Platform; an admin edits them at
`/api/v1/admin/engines/experiment_design/settings` (table in `README.md`). Per-model settings
(`timeout_sec`, `max_retries`, `temperature`, `max_tokens`) arrive in `ModelConfig.extra` of the run request.

## Steps, gates and loops

`understand -> ground -> design -> critique -> verify -> lock`, declared in `engine.py`:

| Step | Phase | Science |
|---|---|---|
| `understand` | drafting | snapshot the typed inputs verbatim (stage 1); frame the question (stage 2); infer the research type |
| `ground` | drafting | resources step on every run (survey, select, acquire, validate, minimums) |
| `design` | drafting | the plan (stage 3) and its experiment index |
| `critique` | reviewing | Methodologist and Skeptic (stage 4), route, revision with rejoinders, or reframe |
| `verify` | reviewing | fresh final check (stage 5) with code checks, convergence and the route |
| `lock` | reviewing | stage 6 record, then stage 7 publication of the exact plan bytes |

- Back edges are bounded by `max_loops` (the refinement allowance).
- Gates: `resources_review` (after `ground`) and `plan_review` (after `verify`), both `light`. `auto` opens no gate. The agent opens no other gate.
- The workspace is the filesystem `RunStore` (`persistence/store.py`; stage folders, checksummed manifests, event journal), opened per step by `workspace.py` at `<runs_root>/<engine_run_id>/workspace/<engine_run_id>`. Steps return the files they made as outputs. Workspace state (`attempt`, `refinements`, `plan_*`, `stopped`) is the science state; the engine owns run state. Workspace `archive_from(stage)` and the engine attempt archive move together on a back edge. `workspace.py` forwards journal activity with `ctx.emit`.

## Runs end; they do not stop (R1)

A limit never stops a run for good. Token cap, specialist turn or token ceiling, a route `STOP`, an
exhausted refinement bound and any workflow error end the run on its best current document with
`review_complete=false` and the reason recorded as a gap (`workflow.stop` in the workspace journal).
`lock` then publishes the plan with its open findings and the gate shows them. The only failure is a run
that ends before any plan exists (`no_plan`). Cancel ends a run too.

## Assumptions (R3)

Questions the agents raise never block the run. `steps/common.py:assume` picks the default option, calls
`ctx.assume`, records `assumption.recorded` and a system `researcher.response` in the workspace journal
(the reply says it is not researcher intent), and the step goes on or reruns the agent with the reply.
After `MAX_SYSTEM_ANSWERS` defaults the agents may not ask again. A researcher changes an assumption with
a comment at `plan_review`.

## Recovery

The engine rebuilds its runs at start and pauses an interrupted run (`interrupted`); the Platform resumes
it with keys. A step valid in the engine manifest is skipped; workspace manifests make the rerun cheap and safe.

## Design rules

- Small components, direct control flow; reuse existing utilities. Contracts hold small typed runtime/review/calculation records, not a structured scientific plan body.
- Persistence owns atomic filesystem artifacts, manifests, checkpoints, source snapshots and append-only events; it imports no providers or workflow.
- Agents are bounded workspace agents (goal plus an index of role-scoped documents; read, search, source, and calculate for design, methodologist, revision only; then submit). Drafting roles also get the full text of required documents up front; review roles read them and run check before submit. Agents choose HOW. Science owns the statistical algorithms; steps own workflow and legal routes.
- Publication copies exact reviewed Markdown bytes without model calls or rendering. The index is extracted after design and revision, checked before final review and copied at publication.
- Methodology is open-ended; calculator coverage is not an allowlist or universal power gate. A method without a calculator can be proposed, with its uncertainty stated.
- Keep TypeSafe/JEV provider dependency and public configuration.
- Routing (`steps/routing.py`): code enumerates the legal routes and picks one when a rule decides it (a sole option, a needed question, a progress route DESIGN/CHECK/PRESENT while no MAJOR fix is open, a single legal refinement); a defect found only by a code check is revised. The judge (TypeSafe JEV) only chooses REVISE or REFRAME when both are legal. STOP is legal only when no other route is. Validate returned options; never claim the judge is deterministic; label rule-decided routes automatic with no fabricated judge call. A review stopped by its budget is never presented as complete.

## Authority and scientific honesty

- The run's case (`inputs.params.case`, a settled `ResearchCase`) enters `hypotheses.md` as a `## Research case` section (`inputs.py`); a missing or draft case fails with `VALIDATION_ERROR`. Its constraints bind the plan, and intent `test` asks for a confirmatory design. These are prompt rules the critics turn into findings, not code rejections (spec §17).
- Supplied hypotheses/constraints and actual confirmed replies are authoritative. One input may state several hypotheses; the single plan covers each with its own claim and decision rule, and only the researcher excludes or defers one.
- Agent proposals and questions are not researcher intent. Record exact replies, identity, UTC time, current attempt and document or source/question bindings. Stale replies/reviews cannot bless a revised document.
- A reply to a critic or final-check question queues a revision with that stage's objections, then fresh rejoinders and a final check; a framing question reruns framing, a design question reruns the designer, each with the reply.
- Independent critics get the same draft with fresh work and no pending peer results. Final check gets the revised document, original objections and a code-computed unified diff. After each revision both critics record per objection: resolved, rebuttal accepted, or maintained with grounds; maintained ones go to the final check.
- Evidence search covers supplied documents only; source spans must exist in supplied text.
- Never invent evidence, numerical computations, answers, acceptance or superiority.
- Statistics are computed only by calculators in `science/registry.py` enabled by the active pack (runs without a selected profile keep the legacy calculators). Each calculator needs a test against independent reference values. Do not add mixed-model power.
- Computation findings cite accepted own-task tool evidence; prior-task support is not a reviewer's own computation.
- Manifest completion follows atomic artifact writes. Validate artifact and input checksums/dependencies before reuse; a checkpoint alone cannot establish completion. Checksums prove identity, not scientific truth. Archive affected stages to attempts before revision, preserving cumulative usage and actual response events.
- Completeness and acceptance are distinct. Pending acceptance alone permits publication. Incomplete drafts publish with disclosed gaps and open findings (after `plan_review` where the mode has one). Material unresolved defects, failed calls or limit stops cannot produce complete/approved flags. Publication is neither researcher acceptance nor execution permission. Markdown stays exact; status, approval and gaps go in publication metadata and researcher view headers.

### Budget and usage

- The engine owns the token count (`ctx.usage`) and the stage budget (`ctx.budget`, cap `stage_max_tokens`); each specialist task is `ctx.budget.child(task, task_max_tokens)`. The client reports provider usage.
- Unknown usage follows the one policy of `logos_engine.llm` (`settle_attempts`, charged by `OpenAIClient`, the same in every engine). Unknown usage (timeout, connection error, 408, 504, 524, 2xx without usage) is charged a ceiling when an identical retry succeeds (the retry's input tokens plus `max_tokens`), else the request's `max_tokens`; the engine emits `experiment_design.usage.assumed`. 4xx rejections count zero. Each specialist and structured call is logged by the engine's agent log (charged once per attempt); `agents/tools.py` keeps no token journal of its own.
- The judge's known tokens are charged to the review role. JEV usage may be unknown and is bounded by the JEV call limit. Cached input counts; reserve fresh final-check allowance.
- Defaults: 2000000 LLM tokens (engine stage cap; the Platform owns the run token budget), 24 JEV calls, two total refinements/reframes (`review_policy.max_auto_revisions`), 12 turns and 120000 tokens per specialist. Admin run settings: `stage_max_tokens`, `jev_max_calls`, `task_max_turns`, `task_max_tokens`. A specialist at a ceiling ends the run incomplete (R1).

## Working agreements and verification

- Use `rg`/`rg --files`; never read secrets or `.env`. Keep typed public APIs, domain names and Ruff. Never invoke Astra without explicit user request. No unauthorized commit/push/reset/stash/branch changes.
- Tests use fake external providers and independent calculator references. Flow tests run the real engine through `logos_engine.testing.EngineHarness` with the scripted model in `tests/support/scripted_llm.py`.
- Shared contracts/runtime/storage/science/step changes require the full deterministic tests; before handoff run tests, lint and format checks. Mutation-check changed authority/scientific guards, then restore exactly.
- Regenerate the statistics fixture with `uv run --with statsmodels tests/fixtures/stats_reference.py`. `tests/unit/science/test_stats.py` checks the generator SHA-256 in `tests/fixtures/stats_reference.json`, so edit generator and fixture together.
- Live verification requires explicit authorization and passing deterministic prerequisites: the production service, an empty new `runs_root`, fresh provider calls and exactly the specified inputs. Never inject answers or force state. Record request, run ID, final phase and artifacts.

## Service and contract

- A new finding category goes into `contracts.py` `FINDING_CATEGORIES` and the contract `FindingCategory` (`packages/contract`), then `export_contract.py` and `docs/fe-contract-changes.md`.
- The provider client is `logos_engine.llm`: transient failures (408, 429, 5xx, some 400s) retry up to `max_retries` (4) with backoff of 2, 5, 15, 30 s at the default `retry_base_delay`, within `retry_budget_sec` (60 s). An outage that outlasts it raises `ProviderUnavailable` and the runner pauses the run; it does not end `design` as `no_plan`.
- `experiment-design-api` (`logos_experiment_design.main`) is `logos_engine.runtime.serve(spec, client_factory)`. Wire models and routes come from `logos_contract` (`packages/contract`, workspace dependency); keep no copy. Typed inputs are `logos_contract.artifacts.HypothesesArtifact` and `EvidenceArtifact`; use the schema constants, never string literals.
- The engine key equals the stage key: `experiment_design` (formerly `exd` and `experiment_plan`).
- `tests/contract/test_wire_models.py` validates `logos_contract` against the schema files in `services/management/docs/contract` (read-only).
