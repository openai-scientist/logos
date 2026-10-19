# Extending Logos

How to add a stage, a step, a gate, a setting or an output schema.
You do not edit the core to do any of this. The core is `packages/contract`, `packages/engine/src`,
`services/management/src` and `services/oversight/src`.

The worked example is a real, passing attempt:

- `packages/engine/tests/test_extension.py`: a new engine `extension_demo` with 2 steps, a settings
  model, one gate with a selection, and a review. It uses only the public `logos_engine` API.
- `services/management/tests/integration/research/test_extension_stage.py`: the Platform runs that
  stage after `hypothesis` using only `ENGINES` and `PIPELINES`. The admin settings API shows its schema.

Two things are out of scope here. The number of model roles is fixed at two (`stage`, `review`). A new
integration or capability is a field in the settings model of the stage (see "Add a setting").

## Add a stage

Pick a name. Use one name everywhere (spec 9.6). Example: `my_stage`.

| Where | Value |
|---|---|
| directory | `stages/my-stage` (kebab-case) |
| distribution | `logos-my-stage` |
| import | `logos_my_stage` |
| `engine_key` = `stage_key` | `my_stage` |
| schema and event prefix | `my_stage.*` |
| env prefix | `MY_STAGE_` |

1. **Layout** (spec 12.3):

   ```
   stages/my-stage/
     pyproject.toml   depends on logos-contract and logos-engine (workspace sources)
     Dockerfile       copy stages/experiment-design/Dockerfile, change the package name
     src/logos_my_stage/
       engine.py      build_spec(): returns the EngineSpec
       main.py        serve(build_spec(...), client_factory)
       steps/         one module per step: def run(ctx) -> StepResult
       prompts/       YAML prompts
       settings.py    the settings model
       <domain>/      the science of the stage (packs, literature, ...)
     tests/           unit/ integration/ contract/ fixtures/
   ```

2. **`engine.py`**: build an `EngineSpec`. Read `packages/engine/README.md` for every field. The example
   test shows the smallest useful one.
3. **Service**: `main.py` calls `serve(spec, client_factory)`. The environment has only infrastructure:
   `MY_STAGE_SERVICE_KEY` (required), `MY_STAGE_RUNS_ROOT`, `MY_STAGE_PORT`. No key or threshold is read
   from the environment.
4. **Compose**: add a service to `deploy/docker-compose.dev.yml` (build context is the repo root, copy
   the `experiment-design` block). Add its service key to the shared `keys` block.
5. **Platform settings**: add the stage to `ENGINES` (base URL and service key) and to `PIPELINES` (a
   `{"stage_key": "my_stage", "engine": "my_stage"}` entry; `loop_back_to` lists earlier stages). The
   Platform needs no code change. Its `input_schemas` must be output schemas of an earlier stage.
6. **Taskfile**: in `Taskfile.yml` add the project to `PROJECTS`, add `DIR_logos-my-stage`, add it to the
   `case` list in the `test` task and to the loop in `verify:contract`. Add the project to the
   matrix and the Dockerfile list in `.github/workflows/ci.yml`.
7. **`.importlinter`**: add `logos_my_stage` to `root_packages`, to the `independence` contract (stages
   never import each other) and to the `forbidden_modules` of the contract and engine leaf rules.
8. Run `uv lock`, then `task verify:fast P=logos-my-stage`.

## Add a step

1. Write `steps/<key>.py` with `def run(ctx: RunContext) -> StepResult` (sync or `async def`).
2. Add `Step("<key>", "Label", Phase.drafting, run)` to `steps=[...]` in `engine.py`. The order of the
   list is the order of the run.
3. Read earlier outputs with `ctx.read_text/read_json/read_bytes(step, name)`. Return new outputs in
   `StepResult(outputs={name: value})`.
4. Call `ctx.checkpoint()` between slow units. It raises when the run is paused or cancelled.
5. To loop back, declare the edge in `edges` and a limit in `max_loops`. A step may return
   `StepResult(next=...)` only to a declared target. When the limit is spent, the run goes on with
   `review_complete=False`.

## Add a gate

1. Write `payload(ctx)`, `apply(ctx, answer)` and, if the researcher picks items, `selection(ctx)`.
2. Add `GateSpec(key, kind, after_step, modes=frozenset({InteractionMode.light}), payload, apply, selection)`
   to `gates=[...]`.
3. A gate opens only in `light`. At most two gates open in `light`. `auto` never opens one; the Platform
   answers `artifact_review` gates by code.
4. `apply` returns `None` to go on, or a step key from `edges[after_step]` to send the run back.
5. Do not ask the researcher a question in a step. Use `ctx.assume(...)`: it records a default and goes on.

## Add a setting

1. Add a field with a default to the settings model of the stage (a pydantic `BaseModel`). Every field
   needs a default.
2. Read it in a step as `ctx.settings.<field>`, or in `client_factory` through its `settings` argument.
3. Nothing else changes. The engine sends the schema in its capabilities. The admin edits the value at
   `/api/v1/admin/engines/my_stage/settings`. The Platform checks the value against the schema and
   sends it with each new run. A running run keeps the values it started with.
4. An integration or a new capability is also a settings field. Declare a required key with
   `integrations=[...]` in the spec. Keys arrive in the request from the Platform; never read one from
   the environment.

## Add an output schema

1. Name it `<engine_key>.<artifact>/vN`, for example `my_stage.report/v1`.
2. Add `output_schemas={"report.md": "my_stage.report/v1"}` to the spec. Set `primary_artifact` to the one
   main file.
3. A schema of another prefix is a `SpecError`. The only exceptions are the contract schemas
   `review.findings/v1`, `revision.diff/v1` and `revision.response/v1`.
4. A later stage reads it by listing the id in its `input_schemas` and calling `ctx.input(schema_id)`.
5. Publish a review with `ctx.publish_review(...)`. It uploads the draft and the findings and emits
   `review.completed`.
6. A change to a published schema is a new version (`v2`). Wire changes the frontend can see go in
   `docs/fe-contract-changes.md`.

## Never do this

From the responsibility table (spec section 3) and the engine rules:

- A stage does not call another engine, read the Platform database, or accept its own result.
- A stage does not import another stage, a service, or the Platform. It talks to the Platform only
  through `ctx` and the HTTP contract.
- An engine does not hold state of the run lifecycle, the USD budget, model keys or user data. The
  Platform owns them.
- Do not read a key, a threshold or a model name from the environment or a file. Keys come with the
  request. Thresholds are settings.
- Do not write numbers into a plan or result from LLM text. Numbers come from code.
- Do not state a hard rule in a prompt without a validator in code that enforces it (and the reverse).
- Do not add an engine-specific name to the core (`packages/*`, Platform, oversight). If you think a
  core edit is needed, stop and report it: it is a finding, not a patch.
- Do not share code across stages until two live copies exist. Align them first, then move the code to
  `packages/*`.
- Do not use `ctx.emit` for a name outside `<engine_key>.*`. Use `ctx.review_completed` for the
  contract lifecycle event.
