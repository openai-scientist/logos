# logos-engine

One skeleton for every stage engine. Import name: `logos_engine`.
An engine declares what it is and writes the science. The skeleton owns the run loop, the run
store, the HTTP routes of the contract, the event outbox, gates, pause/cancel and restart recovery.

## What an engine author writes

```
stages/<name>/src/logos_<name>/
    engine.py    # the EngineSpec: read this file to know what the engine does
    steps/       # one module per step: def run(ctx) -> StepResult   (sync or async)
    ...          # prompts, literature, packs: the science
    __main__.py  # serve(SPEC, client_factory)
```

1. **`engine.py`**: build an `EngineSpec` (see `testing/sample.py` for a 3-step example).
   - `steps=[Step(key, label, phase, run, retryable=False)]`
   - `edges={"review": ["write"]}` and `max_loops={("review", "write"): 2}` for every back edge.
     A step may return `StepResult(next=...)` only to a target listed in `edges`.
   - `gates=[GateSpec(key, kind, after_step, modes, payload, apply)]`. `modes` is a subset of
     `{light}`; at most two gates in `light`. `auto` never opens a gate.
     `payload(ctx)` returns `(prompt, [GateOption...])` for a question gate or
     `(prompt, [output names])` for an `artifact_review` gate (uploaded as drafts).
     `apply(ctx, answer)` returns `None` or a step key from `edges[after_step]`.
     `selection(ctx) -> GateSelection | None` (optional) tells the Platform which ids the researcher
     may pick here (`key`, nouns, `valid_ids`); the Platform checks membership and never opens the artifact.
   - `output_schemas={"report.md": "<engine_key>.report/v1"}`, `primary_artifact="report.md"`,
     `input_schemas`, `profiles`, `integrations`, `activity_types`.
2. **Steps** use only `ctx`: `ctx.llm("stage"|"review")`, `ctx.read_text/read_json/read_bytes(step, name)`,
   `ctx.write(name, value)`, `ctx.input(schema_id)`, `ctx.params`, `ctx.integrations`,
   `ctx.emit("<engine_key>.<event>", payload)`, `ctx.assume(question, options, default, reason)`,
   `ctx.checkpoint()` (call it between slow units: it raises when the run is paused or cancelled),
   `ctx.usage.add(role, input_tokens, output_tokens)`, `ctx.attempt`, `ctx.mode`, `ctx.limits`.
   Contract-owned schemas: `output_schemas` may also use `review.findings/v1`, `revision.diff/v1`
   and `revision.response/v1` (the Platform reads them); any other non-`<engine_key>` id is a
   `SpecError`. `ctx.review_completed(round, passed, artifact_id, error=None)` emits the contract's
   `review.completed` lifecycle event (`ctx.emit` stays `<engine_key>.*` only).
   `await ctx.upload(name, schema_id, body, primary=False) -> artifact_id` (async steps) or
   `ctx.upload_blocking(...)` (sync steps) uploads now through the normal publish path and returns
   the Platform id, e.g. to set `reviewed_artifact_id` in findings. The same name and body return
   the same id; the schema must be `<engine_key>.*` or a contract schema.
   `await ctx.publish_review(round, (name, schema, body), findings, passed, error=None) -> findings_id`
   uploads the draft and the `review.findings` that name it (an anchor without an artifact gets the
   draft), then emits `review.completed`. `await ctx.publish_revision(round, before_id, after_id,
   diff, response)` uploads the unified diff and the per-finding answers of a revision. Sync steps
   use `publish_review_blocking` and `publish_revision_blocking`. The stage keeps only its mapping
   from its own findings to the contract `Finding`.
   A step returns `StepResult(outputs={name: bytes | str | dict | list}, next, review_complete, gaps)`.
3. **`client_factory(role, model_config, usage, settings) -> client`**: builds the engine's LLM client
   from the `ModelConfig` and the run's settings (the engine's settings model) the Platform sent.
   `OpenAIClient(..., usage=usage)` charges the meter: one retry policy (`LLMConfig`, overridden per
   model by `ModelConfig.extra`: `timeout_sec`, `max_retries`, `temperature` (none is sent unless set),
   `max_tokens`, `deadline_sec` (one deadline for a call: requests and waits; default
   `retry_budget_sec` + `timeout_sec`)) and one
   usage policy for every engine. Reported input (cached included) and output count. A call
   without a report (timeout, connection error, 408/504/524, a 2xx without usage) is charged the
   input of its successful identical retry plus `max_tokens`, else `max_tokens`, and
   `<engine_key>.usage.assumed` says so (declare it in `activity_types`). A 4xx rejection counts 0.
   `complete(..., metered=False)`: the client charges nothing; the caller charges every attempt in
   `reply.attempts` (or `exc.attempts` on an error), as `charge` does for the agent loop and
   `decide`. A call's attempts belong to the call, so one client serves threads. `complete(...,
   max_attempts=n)` caps the tries of one call; `Reply.finish_reason` is the provider's.
4. **Run it**: `serve(SPEC, client_factory)`. Infra comes from `<ENGINE_KEY>_RUNS_ROOT`,
   `_SERVICE_KEY` (required), `_PORT`; run settings, including the token cap `stage_max_tokens`, come
   from the Platform.

## Rules the skeleton enforces

- A run ends. Limits (revision loops, token cap) end it early with `review_complete=false` and the
  gaps listed. Only cancel or a technical failure stops it for good (R1).
- Questions never block a run. `ctx.assume` records the default and nothing more (R3).
- A step is skipped on resume when its manifest still matches the hashes of its outputs and of the
  upstream outputs it read. A back edge copies the affected steps to `attempts/<n>/` and reruns them.
- A revision (`inputs.revision`) reuses the steps before `revise_entry`; its findings and notes reach
  the entry step through `ctx.revision`. A note that needs an earlier step to rerun is a redo, not
  a revise.
- A run reads its prior run (`prior_engine_run_id`) only when that run has finished, and with the
  step list the prior run recorded. A prior run still running is not reused (`run_not_reused`,
  reason `prior_running`).
- Keys live in memory only. After a restart a running run is `paused` with reason `interrupted`; the
  Platform resumes it with keys (`409 CREDENTIALS_REQUIRED` without them).

## Test an engine

`logos_engine.testing` has `EngineHarness` (real HTTP app + `FakePlatform`), `FakeLLMFactory` and the
sample engine. Run the package tests with `uv run --package logos-engine pytest packages/engine -n 4`.

## Agents

Use an agent only when the next action depends on observations from a real environment (search
hits, files, tool output). If the steps are known in advance, write a pipeline; if one prompt
answers, use `ctx.llm(...).complete(...)`. An agent costs turns and must beat that.

```python
from logos_engine import AgentLimits, Finish, Tool, Trace, observe, run_agent, run_agent_blocking


def search(ctx, args: SearchArgs):  # sync is fine (runs in a thread); async too
    hits = corpus.search(args.query)
    observe("papers", [h.id for h in hits])  # what the agent has now seen
    return {"hits": [...]}  # JSON-able; raise or return {"error": ...} to tell the model


def only_seen(out: Picked, trace: Trace) -> list[str]:  # code check; [] accepts
    return [f"unknown id {i}" for i in out.ids if i not in trace.seen("papers")]


result = await run_agent(  # sync step: run_agent_blocking(ctx, ...)
    ctx,
    "picker",
    role="stage",
    system=SYSTEM,
    task={"topic": topic},
    tools=[Tool("search", "Search paper titles", SearchArgs, search)],
    finish=Finish(Picked, only_seen),
    limits=AgentLimits(max_turns=12, max_tokens=150_000, max_calls_per_turn=8),
)
if result.stopped != "finished":  # "turns" | "tokens" | "rejected" | ...: never raises (R1)
    ...  # the step falls back or records a gap
```

- The model ends the run with the built-in `finish` tool (name reserved; arguments = `Finish.schema`).
  `Finish.check` problems go back as the tool result and the model may retry within the limits.
- Tool errors (exceptions, bad arguments, unknown tool) go back to the model as `{"error": ...}`;
  the run is never failed by them. Only pause/cancel (`RunInterrupted`) propagates.
- `observe(key, values)` finds the running agent through a context variable; outside an agent it
  is a no-op. `Trace.calls` lists every call; `Trace.seen(key)` the observed values.
- The client from the factory must have `complete(messages, tools) -> Reply` (OpenAI chat shapes,
  `ToolCallingLLM`); `ctx.llm_tools(role)` raises `SpecError` otherwise. A client that takes
  `metered` is called with `metered=False` and the loop charges `Reply.attempts`; any other client
  must not meter these calls itself: the loop adds `Reply.usage` to `ctx.usage`. A reply with
  `usage=None` is charged the client's `max_tokens` (`cfg.max_tokens`, else 8192) and an activity
  says so. `charge(host, role, reply_or_exc, budget, agent=..., llm=...)` is that one rule.
- **The log.** Every agent writes one append-only file in the step directory,
  `agent-<key>.log.jsonl`: a record for each model call, tool call, context clear and stop. The
  state of the loop (messages, trace, counters) changes only by applying records, so a rerun
  after a pause, an outage or a dead process folds the log and goes on: no logged model call or
  tool call runs again, `limits.max_turns` and `max_tokens` count the whole task, and an accepted
  answer comes back with no model call (`metrics["replayed"]`). A line cut by a crash is dropped
  (lines split on LF only; a record may hold U+2028). Every record is flushed; `tool_begin`,
  `suspend`, `done` and `abort` are also synced. A tool with `mutates=True` that was cut mid-call
  is not run again: the model is told the outcome is unknown. A cancelled task (`CancelledError`)
  suspends like a pause. `key` names the log (default: `name` plus a hash of system, task, tools and
  finish; other inputs start a fresh segment in the same file). A back edge archives the logs
  under `attempts/<n>/`; an adopted step keeps its logs.
- `resume`: `"auto"` (default) continues a logged run, replays the logged accepted output (its
  check does not run again: a check may keep counters or write events), and returns a run that
  stopped at a limit (`turns`, `tokens`, `rejected`, `no_progress`) the same way, with no model
  call. A failed model call or a bug starts over. `"finished"` only replays logged ends;
  `"never"` always starts over.
- **Tool state goes through `observe`.** A fold restores the trace, not the tool's own memory.
  `Call.observed` holds what each call observed, in order; `restore=fn(trace)` runs after a fold,
  before any tool, so a tool set rebuilds what later tools or the caller need (papers seen, URLs).
  Caches and counters may be lost on resume only at the price of more tokens, never of another
  check result.
- The agent's token budget is a child of `ctx.budget` capped at `limits.max_tokens`; a resume
  counts what the log already spent, and a task that spent its cap makes no new call.
- `ContextPolicy(clear_over=tokens, keep_turns=2)`: when the projected prompt passes `clear_over`,
  tool results older than `keep_turns` turns become `{"stored": "r<turn>.<n>", ...}`, except
  `finish` and `Tool(keep=True)` results. The agent gets a `recall(id)` tool that reads the full
  text from the log (no tool runs again, no API call). Default: off. The clear is a log record, so
  a resume sends the same messages.
- `AgentResult` has `stopped` (`finished`, `turns`, `tokens`, `error`, `rejected`,
  `no_progress`), `reason` (one readable line) and `metrics`. `no_progress` is three identical
  finish rejections in a row, or three turns of only repeated calls. `max_rejections` gives
  `rejected`.
- Hosts: `ctx` (a `RunContext`) or `StandaloneHost(llm, budget=, usage=, logs=)` for code outside
  an engine run; `run_agent_blocking` works with both. `logs=MemoryLogStore()` or
  `DirectoryLogStore(path)` keeps the log. `llm=` replaces `ctx.llm_tools(role)`; `call_options`
  go with every call (for example `{"max_attempts": 2}`). `AgentObserver.after_call_error` sees
  a failed model call.
- Activities (declare them in `activity_types`): `<engine_key>.agent.tool`
  `{agent, turn, tool, args (truncated), ok}`, `<engine_key>.agent.turn` (tokens, cached tokens,
  `finish_reason`), `<engine_key>.agent.done`
  `{agent, stopped, turns, tokens}` plus `reason, rejections, tool_calls, tool_errors,
  memo_hits, recalls, cleared, truncated_replies, resumed, replayed, cached_tokens, wall_ms`, and
  `<engine_key>.agent.usage_assumed`. `agent.done` never raises a pause.
- Tests: `FakeLLMFactory(tool_replies={"stage": [tool_reply(("search", {...})), ...]})`; the sample
  engine runs a tiny agent in `collect` when `SampleHooks(agent=True)`. A log is also a regression
  test: `TranscriptLLM(records, strict=True)` replays its replies and fails at the first turn
  whose request differs (messages, tools, `tool_choice`).
- The module exports `AgentLimits` (`logos_engine.Limits` is the run's limits).

## Decisions

`decide` answers a typed choice among options that code lists, when no rule can rule and a human
gate is not wanted. Three layers, and when to use each:

| Layer | Use it when | Tool |
|---|---|---|
| Reasoning | the content is open-ended: write, judge, search | `ctx.llm(...).complete`, `run_agent` |
| Deterministic | a rule or a calculation gives the answer | plain code |
| Decision | the answer is one of a few known options and no rule gives it | `decide` (TypeSafe), a human gate, the PI |

Use code first. Use `decide` only for the choice a rule cannot make. Use a gate when the
researcher must own the answer; `decide` is never a gate and never blocks a run.

```python
from logos_engine import Question, decide, decide_blocking

ROUTE = Question(
    "Edit the plan or redo the framing?", {"REVISE": "...", "REFRAME": "..."}, safe="REVISE"
)
out = decide_blocking(
    ctx, "route", {"findings": findings}, {"next": ROUTE}
)  # async: await decide(...)
out["next"].choice  # "REVISE" | "REFRAME"; also .probabilities, .confidence, .source
```

- Providers, in order: TypeSafe when the run has the `typesafe` integration (up to 3 calls, an
  illegal choice is an error and is retried), then one LLM call with the `review` role (the answer
  tool restricts each choice to the option keys; up to 2 repairs), then the `safe` option with
  `source="default"` and confidence 0. It never raises for a provider failure (R1).
- `safe` is declared in code and must be a key of `options` (`SpecError` otherwise).
- `confidence` from the LLM is the model's own number, clipped to 0..1, and is not calibrated. Read it;
  do not branch on it until the bench measures it.
- Optional `model=` names the TypeSafe model; `max_attempts=` (at most 3) caps its calls. `Decision.attempts`
  tells how many TypeSafe calls were made, so a stage can keep its own allowance.
- Tokens go to `ctx.usage` as the `review` role. A TypeSafe call with no valid usage is charged
  `TYPESAFE_CEILING_TOKENS` and `<engine_key>.decision.usage_assumed` says so.
- Activity `<engine_key>.decision` (declare it in `activity_types`): name, question keys, choice,
  confidence, source, `state_sha256`, `options_sha256` and the last provider problems. The hashes make a decision
  replayable; the state itself is not sent.
- The TypeSafe SDK is the optional extra `logos-engine[typesafe]`, imported when first used.
  Tests replace `_typesafe_client` of the module `logos_engine.decide` (import it with
  `importlib.import_module`: the package attribute `decide` is the function).
