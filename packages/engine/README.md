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
   The client reports tokens with `usage.add`.
4. **Run it**: `serve(SPEC, client_factory)`. Settings come from `<ENGINE_KEY>_RUNS_ROOT`,
   `_SERVICE_KEY` (required), `_LLM_TOKEN_CAP`, `_PORT`.

## Rules the skeleton enforces

- A run ends. Limits (revision loops, token cap) end it early with `review_complete=false` and the
  gaps listed. Only cancel or a technical failure stops it for good (R1).
- Questions never block a run. `ctx.assume` records the default and nothing more (R3).
- A step is skipped on resume when its manifest still matches the hashes of its outputs and of the
  upstream outputs it read. A back edge copies the affected steps to `attempts/<n>/` and reruns them.
- Keys live in memory only. After a restart a running run is `paused` with reason `interrupted`; the
  Platform resumes it with keys (`409 CREDENTIALS_REQUIRED` without them).

## Test an engine

`logos_engine.testing` has `EngineHarness` (real HTTP app + `FakePlatform`), `FakeLLMFactory` and the
sample engine. Run the package tests with `uv run --package logos-engine pytest packages/engine -n 4`.
