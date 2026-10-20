# Experiment Design

## Scope

Produce an independently reviewed, researcher-readable Experiment Plan from exact
Markdown inputs. Empirical execution is separate. Preserve all researcher inputs,
historical exports, pilot files and run evidence; do not migrate or
reinterpret historical SQLite runs as the active filesystem workflow.

## Commands

Python 3.12+, uv, repository root `logos/` (the uv workspace):

- Dependencies: `uv sync --locked`
- Service: `EXPERIMENT_DESIGN_SERVICE_KEY=<secret> uv run experiment-design-api`. There is no CLI and no config file.
- Fast check: `task verify:fast P=logos-experiment-design`
- Targeted tests: `task test P=logos-experiment-design -- -k name`
- Full deterministic checks: `task test P=logos-experiment-design` (runs `-n 8`); never run them serially
- Style: `uv run ruff check .` and `uv run ruff format --check .`

The engine runtime comes from `logos_engine` (`packages/engine`). This project owns `engine.py`
(the `EngineSpec`), `steps/` and the science. The Platform owns every researcher action, the USD
budget and the model keys; experiment_design is driven only through the engine contract. The environment holds
only infra (`EXPERIMENT_DESIGN_SERVICE_KEY`, `_RUNS_ROOT`, `_PORT`). Run settings (`ExperimentDesignSettings`
in `config.py`, read as `ctx.settings`, plus `llm_token_cap`) come from the Platform; an admin edits them with
`/api/v1/admin/engines/experiment_design/settings` (table in `README.md`). Per-model settings (`timeout_sec`,
`max_retries`, `temperature`, `max_tokens`) arrive in `ModelConfig.extra` of the run request.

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

Back edges are declared with a bound in `max_loops` (the refinement allowance). The gates are
`resources_review` (after `ground`; `light`) and `plan_review` (after `verify`; `light`).
`auto` opens no gate. Questions the agents raise are recorded as assumptions only. The agent
opens no other gate.

## The workspace

The agents, calculators and publication rules work on the filesystem `RunStore`
(`persistence/store.py`): stage folders, checksummed manifests, an event journal. Each step opens
the workspace of its run (`workspace.py`, `<runs_root>/<engine_run_id>/workspace/<engine_run_id>`),
does its part and returns the files it made as step outputs. The workspace state (`attempt`,
`refinements`, `plan_*`, `stopped`) is the science state; the engine owns the run state. A workspace
`archive_from(stage)` and the engine attempt archive move together on a back edge.
`workspace.py` forwards the journal activity to the Platform with `ctx.emit`.

## Runs end; they do not stop (R1)

A limit never stops a run for good. Token cap, specialist turn or token ceiling, a route `STOP`,
an exhausted refinement bound and any workflow error end the run on its best current document with
`review_complete=false` and the reason recorded as a gap (`workflow.stop` in the workspace
journal). `lock` then publishes the plan with its open findings and the gate shows them. The only
failure is a run that ends before any plan exists (`no_plan`). Cancel ends a run too.

## Assumptions (R3)

An agent question never blocks the run. `steps/common.py:assume` picks the default option, calls
`ctx.assume`, records `assumption.recorded` and a system `researcher.response` in the workspace
journal (the reply tells the agents it is not researcher intent), and the step goes on or reruns
the agent with the reply. After `MAX_SYSTEM_ANSWERS` defaults the agents may not ask again.
A researcher changes an assumption with a comment at `plan_review`.

## Recovery

The engine rebuilds its runs at start and pauses an interrupted run (`interrupted`); the Platform
resumes it with keys. A step that is valid in the engine manifest is skipped; the workspace
manifests make a rerun of the rest cheap and safe.

## Ownership and workflow

Small components with direct control flow; reuse existing utilities. Contracts hold small typed
runtime/review/calculation records, not a structured scientific plan body. Persistence owns atomic
filesystem artifacts, manifests, checkpoints, source snapshots and append-only events; it imports no
providers or workflow. Agents are bounded workspace agents: each gets a goal and an index of
role-scoped documents, then uses read, search, source and (design, methodologist, revision only)
calculate before submit. Drafting roles also get the full text of their required documents up
front; review roles read them themselves and run check before submit. They own bounded scientific
reasoning and specialist tools. Science owns the existing supported statistical algorithms. Steps
own the workflow and legal routes. Publication copies exact reviewed Markdown bytes without model
calls or rendering. The index is extracted after design and revision, checked before final review
and copied at publication; the reviewed plan bytes stay exact.

Code enumerates the legal routes and picks one when a rule decides it (`steps/routing.py`): a sole
option, a needed question, a progress route (DESIGN, CHECK, PRESENT) while no MAJOR fix is open, or
a single legal refinement; a defect found only by a code check is revised. The judge (TypeSafe JEV)
only chooses REVISE or REFRAME when both are legal. STOP is legal only when no other route is.
A review stopped by its budget is never presented as complete. Agents choose HOW.
Validate returned options; never claim the judge itself is deterministic. Rule-decided
routes are labelled automatic and require no fabricated judge call. Methodology is
open-ended; calculator coverage is not an allowlist or universal power gate. A method
without a calculator can still be proposed, with its uncertainty stated.
Keep TypeSafe/JEV provider dependency and public configuration.

## Authority and scientific honesty

Supplied hypotheses/constraints and actual confirmed replies are authoritative. One input
may state several hypotheses; the single plan covers each with its own claim and decision
rule, and only the researcher excludes or defers one. A reply to a question
raised by the critics or the final check queues a revision with that stage's objections, followed
by fresh rejoinders and a final check; a framing question reruns framing with the reply, a design
question reruns the designer with it.
Agent proposals and clarification questions are not confirmed researcher intent.
Record exact replies, identity, UTC time, current attempt and relevant document or
source/question bindings. Stale replies/reviews cannot bless a revised document.
Independent critics receive the same draft with fresh work and no pending peer
results. Final checking receives the revised document, original objections and a code-computed
unified diff of the revision. After each revision both critics record, per objection,
resolved, rebuttal accepted or maintained with grounds; maintained ones go to the final
check. Evidence search covers supplied documents only.

Never invent evidence, numerical computations, answers, acceptance or superiority.
Statistics are computed only by calculators in `science/registry.py` enabled by the active
pack. Runs without a selected profile retain the legacy calculators.
Each calculator needs a test against independent reference values. Do not add mixed-model power.
Computation findings cite accepted own-task tool evidence; prior-task support does
not become a reviewer's own computation. Source spans must exist in supplied text.

Manifest completion follows atomic artifact writes. Validate artifact and input
checksums/dependencies before reuse; checkpoint alone cannot establish completion.
Archive affected stages to attempts before revision while preserving cumulative
usage and actual response events. Checksums prove identity, not scientific truth.
The engine owns the token count (`ctx.usage`) and the cap (`ctx.limits.llm_token_cap`); `budget.py`
reads both. The client reports provider usage. An LLM attempt with unknown usage (timeout,
connection error, 408, 504, 524, 2xx without usage) is charged a ceiling when an identical retry
succeeds (the retry's input tokens plus `max_tokens`), else the request's `max_tokens`, and a
`usage.assumed` activity says so; 4xx rejections count zero tokens. The judge's known tokens are
charged to the review role. JEV usage may be unknown and
is bounded by the JEV call limit. Cached input counts; reserve fresh final-check allowance.
Default limits: 2000000 LLM tokens (an engine safety cap; the Platform owns the USD budget), 24 JEV
calls, two total refinements/reframes (`review_policy.max_auto_revisions`), 12 turns and 120000
tokens per specialist. An admin changes them with the run settings `llm_token_cap`, `jev_max_calls`,
`task_max_turns` and `task_max_tokens`. A specialist at a ceiling ends the run
incomplete (R1).

Reviewed scientific completeness and researcher acceptance are distinct. Pending
acceptance alone permits publication. Incomplete drafts publish with disclosed gaps and open findings
(after the `plan_review` gate where the mode has one). Material
unresolved defects, failed calls or limit stops cannot produce complete/approved flags. Publication is neither
researcher acceptance nor execution permission. Markdown remains exact; status,
approval and gaps belong in publication metadata and researcher view headers.

## Working agreements and verification

Use `rg`/`rg --files`; never read secrets or `.env`. Keep typed public APIs, domain names
and Ruff. Never invoke Astra without explicit user request. No unauthorized
commit/push/reset/stash/branch changes.

Tests use fake external providers and independent calculator references. Flow tests run the real
engine through `logos_engine.testing.EngineHarness` with the scripted model in
`tests/support/scripted_llm.py`. Shared contracts/runtime/storage/science/step changes require the
full deterministic tests; before handoff run the tests, lint and format checks. Mutation-check
changed authority/scientific guards, then restore exactly.

Regenerate the statistics fixture with
`uv run --with statsmodels tests/fixtures/stats_reference.py`.
`tests/unit/science/test_stats.py` checks the generator SHA-256 in
`tests/fixtures/stats_reference.json`, so edit the generator and fixture together.

## Service and contract

A new finding category goes into `contracts.py` `FINDING_CATEGORIES` and the contract
`FindingCategory` (`packages/contract`), then `export_contract.py` and `docs/fe-contract-changes.md`.
The provider client retries about 52 s (`runtime/llm.py`); a longer 503 ends `design` as `no_plan`.

`experiment-design-api` (`logos_experiment_design.main`) is `logos_engine.runtime.serve(spec, client_factory)`. Wire
models and routes come from `logos_contract` (`packages/contract`, workspace dependency); experiment_design keeps
no copy. The typed hypothesis inputs are `logos_contract.artifacts.HypothesesArtifact` and `EvidenceArtifact`; use
the schema constants, never string literals. The engine key equals the stage key: `experiment_design`
(formerly `exd` and `experiment_plan`).
`tests/contract/test_wire_models.py` validates `logos_contract` against the schema files in
`services/management/docs/contract` (read-only).

Live verification requires explicit authorization and passing deterministic
prerequisites: the production service, an empty new `runs_root`, fresh provider calls and
exactly the specified inputs. Never inject answers or force state. Record request, run ID,
final phase and artifacts.
