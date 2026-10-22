# Experiment Design

Experiment Design (`experiment_design`) turns researcher hypotheses into an independently reviewed,
researcher-readable experiment plan. It is an engine on the shared skeleton `logos_engine`
(`packages/engine`): this project declares the steps and writes the science; the skeleton owns the
run loop, the run store, the HTTP routes, events, gates, pause/cancel and restart recovery.
It does not run experiments. Rules for contributors are in [AGENTS.md](AGENTS.md).

## Install

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```
uv sync --locked
```

## The six steps

`src/logos_experiment_design/engine.py` declares them; `src/logos_experiment_design/steps/` holds one module
each.

| Step | Label | Work |
|---|---|---|
| `understand` | Understand | Snapshot the typed hypothesis inputs verbatim, frame the question, record assumptions. |
| `ground` | Ground | Datasets, benchmarks, baselines and public code with verified sources. Runs on every run. |
| `design` | Design | The plan: protocol, measurements, analysis, seeds, compute. |
| `critique` | Critique & Refine | Independent Methodologist and Skeptic, then a bounded revision or reframe. |
| `verify` | Verify | A fresh final check of the plan against sources, answers and objections. |
| `lock` | Lock | Freeze the exact plan bytes with their hash and publish. |

Back edges: `critique -> critique` (run the queued revision), `critique -> understand` (reframe),
`verify -> critique` (a revision, or a researcher change request) and `verify -> understand`
(reframe), and `ground -> ground` (a researcher comment on the resources). The bound of the
revision and reframe edges is the refinement allowance (`review_policy.max_auto_revisions`,
default 2). A used-up bound never stops the run: it goes on with its best plan, marked not
reviewed, and the gap is recorded.

### Modes and gates

| Mode | Gates |
|---|---|
| `auto` | none |
| `light` | `resources_review` (after `ground`) and `plan_review` (after `verify`, before `lock`) |

A comment at `resources_review` reruns `ground` with the comment. A comment at `plan_review` sends
the plan back through `critique` (one extra pass beyond the automatic bound). When the review did
not pass, the `plan_review` prompt lists the open findings.

### Assumptions

An agent question never blocks the run. The run picks the default option, records it with
`ctx.assume` (question, options, default, reason) and tells the agents it is not researcher
intent. Assumptions are listed in the primary artifact metadata and in `publication.json`.

## Platform service

`experiment-design-api` serves the research-engine HTTP contract from `logos_engine`. The Platform starts runs,
answers gates, pauses, resumes and cancels them, and owns the token budget and the model keys. Keys
arrive in the run request (or the resume body) and live only in memory.

```
EXPERIMENT_DESIGN_SERVICE_KEY=<secret> uv run experiment-design-api
```

| Variable | Meaning |
|---|---|
| `EXPERIMENT_DESIGN_SERVICE_KEY` | Required. Clients send it in the `X-Service-Key` header. |
| `EXPERIMENT_DESIGN_PORT` | Listen port. Default `8000`. |
| `EXPERIMENT_DESIGN_RUNS_ROOT` | Directory of run folders. Default `runs`. |

Run settings are not environment variables. The Platform sends them with each run; an admin edits
them with `/api/v1/admin/engines/experiment_design/settings`. They are the fields of
`ExperimentDesignSettings` (`config.py`) and the engine's `stage_max_tokens`:

| Setting | Meaning |
|---|---|
| `stage_max_tokens` | Safety cap of LLM tokens per run. Default `2000000`. |
| `jev_max_calls` | JEV calls per run. Default `24`. |
| `task_max_turns` | Turns per specialist. Default `12`. |
| `task_max_tokens` | Tokens per specialist. Default `120000`. |
| `jev_model` | Model name for the JEV router. Default: the router's own. |
| `retry_base_delay` | Base delay in seconds between LLM retries. Default `2.0`. |
| `resource_scout` | `true`: a tool-calling scout searches the Hub, GitHub and PyPI for resources in `ground`; it falls back to the survey chain when it stops by limit or error. Default `false`. |
| `resource_scout_max` | Candidates the scout may return. Default `25`. |

Per-model settings (`timeout_sec`, `max_retries`, `temperature`, `max_tokens`) come from
`ModelConfig.extra` in the run request. The wire models and routes come from `logos_contract`
(`packages/contract`); the engine key, the stage key and the schema and event prefix are all
`experiment_design` (contract 2.0.0). Formerly the engine was called `exd` and its stage `experiment_plan`.

## How to add a step

1. Write `steps/<name>.py` with `def run(spaces, ctx) -> StepResult` that calls
   `guarded(spaces, ctx, _body)`; `_body(run)` does the science in the run workspace and returns
   the files it made as `StepResult.outputs`. Return `next=<step key>` only along a declared edge.
2. Add `Step(key, label, phase, partial(<name>.run, spaces))` to `build_spec` in `engine.py`.
   Declare its edges, the bound of each back edge in `max_loops`, any gate and any new output in
   `output_schemas`.
3. Cover it in `tests/integration/engine/test_flow.py` with the scripted model.

## Input and output

The Platform sends an `hypothesis.hypotheses/v1` artifact (required), plus `hypothesis.evidence/v1` and
`review.findings/v1` (optional). The hypotheses document must validate as
`logos_contract.artifacts.HypothesesArtifact`; an invalid evidence or findings document is skipped with a
warning. The inputs are rendered as Markdown with a heading `## H<n>: <claim>` for each hypothesis,
cited evidence cards under it, and blocking or major review findings as a "Known issues" list.
Examples of that Markdown: [hypotheses.example.md](tests/fixtures/hypotheses.example.md) and
[hypotheses.ml.example.md](tests/fixtures/hypotheses.ml.example.md).

The primary artifact is `experiment_design.exp_plan/v1` (`exp_plan.md`, the exact reviewed Markdown). The engine
also uploads the draft plan shown at the gates, `experiment_design.resources/v1` and `experiment_design.experiment_index/v1`.
Status, approval, gaps and assumptions travel in the artifact metadata, never inside the plan.

Each run is a directory `$EXPERIMENT_DESIGN_RUNS_ROOT/<engine_run_id>/`: the engine's own files (`run.json`,
`steps/`, `attempts/`) and `workspace/<engine_run_id>/`, the science workspace with one folder per
workflow stage (`stage-01/` to `stage-07/`), its manifests and its journal. Examples of finished
plans: [docs/examples](docs/examples).

## Test

```
task verify:fast P=logos-experiment-design   # import rules, ruff and this project's tests (-n 4; N=8 to override)
task test P=logos-experiment-design -- -k name
uv run pytest -m live                  # opt-in; calls real providers and needs keys
```

Flow tests use `logos_engine.testing.EngineHarness` (the real HTTP app and a fake Platform) with a
scripted model (`tests/support/scripted_llm.py`).
