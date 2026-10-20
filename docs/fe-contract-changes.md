# Frontend contract changes

For the `ai-research-platform-fe` team. The frontend talks only to the Platform (`services/management`,
prefix `/api/v1`). Baseline: management `origin/dev` at `07c3786` and frontend `origin/dev` at `e215116`
(2026-10-18). Every entry says what changed, why, the old and new shape, where the frontend uses it,
and what to do. Additive changes are marked "additive, optional".

Pinned by tests: `services/management/tests/contract_fe/` (fails if a route or shape the frontend uses
changes).


## 2026-10-20: in `auto` nothing waits for a human except the budget

No new field or route. Values and behaviour change in `interaction_mode=auto` only; `light` is unchanged.

1. **A stage failure belongs to the PI.** `GET .../pi` `authority.failure` is `"pi"` in auto (was
   `"researcher"`). The failure consultation offers only `rerun` (no `stop`). The PI reruns the stage
   at most twice per iteration. When the stage fails a third time, no consultation is created: the run
   stays `failed` and a `decision.recorded` event with `payload.action: "end"`, `payload.policy:
   "auto_failure_bound"`, `payload.reason` ("stage failed 3 times; the run ends with its failure
   report") and `actor: "system"` is added. Show `run.failure_message` as before.
2. **Auto fallback.** When a PI result cannot be used (hard escalation `integrity | charter_conflict |
   cannot_decide`, or applying it failed) or the PI cannot answer after one retry, the Platform decides:
   a failed stage is rerun, a stage outcome is accepted over the items the review does not block, with
   the open blocking findings in the hand-off as known risks. The consultation ends `applied` (no
   `awaiting_researcher`, no `pi.recommendation` event). The `StageDecision` has `actor: "system"`,
   `reason: "auto fallback: <why>"` and `decided_by: "auto-fallback:<consultation id>"`.
3. **Non-blocking `attention.required`.** New `reason` values `auto_fallback` (with `code` and
   `detail`), `failure_bound` and, in auto, `pi_overrides_critic`. They carry `blocking: false`, no
   `gate_id`, and send no notification: nothing waits on them. Show them as information. When the
   fallback itself fails, the old hand-over (`awaiting_researcher`, `reason: "apply_failed"`) remains.
4. **A consultation the PI never answers** (consultation `queued` or `sent` for 20 minutes, any kind) is failed
   with `failure.code: "pi_timeout"`, then asked again once, then the fallback applies (auto only).
5. **Both modes.** The sweep (every 60 s) starts again a stage whose engine could not be reached, and
   resumes an engine run that an engine restart left paused with reason `interrupted`. A run the
   researcher paused is not resumed.
6. **`POST .../pi/consultations/{id}/retry`** on a failed `failure` consultation whose stage failed
   too often answers `409 CONSULTATION_NOT_RETRYABLE`.


## 2026-10-20: three new `FindingCategory` values (additive, contract 2.0.0)

`Finding.category` accepts `benchmark_choice`, `metric_validity` and `selective_reporting`, next to the
existing values. The experiment design critics use them for the validity lenses they now check
(benchmark choice, metric validity, selective reporting; data leakage keeps `leakage`). Existing
values and shapes are unchanged. A frontend that maps category to a label or colour needs a case
for each new value, or a fallback for unknown values.


## 2026-10-20: the PI never stops a run after a stage outcome (contract 2.0.0)

A `stage_outcome` PI decision no longer offers or returns `stop`: `allowed` holds `accept` and,
when an iteration is left, `send_back`. An auto run whose PI has no send-back left and whose stage
still has open problems now accepts and carries them as known risks in `handoff`, so it ends
`completed` with known risks instead of `stopped` by the PI. `stop` remains only for the `failure`
consultation (an engine produced no result). The enum value `stop` is unchanged.

## 2026-10-20: `quantities` on each hypothesis of `hypothesis.hypotheses/v1` (contract 2.0.0)

Additive, optional. Each hypothesis in the published hypotheses artifact may carry `quantities`, a list
of `{name, value, unit?, provenance, ref?, why?}`. `value` is a string as written (`"0.2"`, `"60"`,
`"20%"`). `provenance` is `source` (`ref` is an evidence card id), `calculated` (`ref` says what
computed it) or `chosen` (`why` is a justification of at least four words). The hypothesis stage fills
the list from its `chosen_values` and from the numbers of the statement, prediction and falsification
criteria that a card states. Old artifacts without the field stay valid (it defaults to `[]`).
Frontend: nothing breaks; you may show the list next to a hypothesis, with the provenance.

## 2026-10-20: `charter_status` may be `skipped` (auto mode)

Additive. In an `auto` run, a failed charter consultation is retried once by the Platform (about 30 s
later, run by the PI sweep). If the retry fails too, the run goes on without a charter: `charter_status`
is `"skipped"` (was `none | pending | settled`), `charter` stays `null`, and the first stage starts.
New run event `pi.charter_skipped` and a non-blocking `attention.required` with `reason:
"charter_skipped"` and `blocking: false` (no gate, no notification). Alembic revision `20261020_0036`.
`light` mode is unchanged: it waits for the researcher. Frontend: treat `skipped` like `settled`
for gating (nothing waits); `PUT .../pi/charter` still works on a skipped run and stores charter v1.

## 2026-10-20: finding locator `item:` replaces `hypothesis:` (contract 2.0.0)

A finding's `anchor.locator` that points at one item of a stage artifact now reads `item:<id>[/field]`
(was `hypothesis:<id>[/field]`). The engines write only `item:`. The Platform and oversight read both
forms, so stored findings keep working. Frontend: when you build a comment finding for an item, send
`item:H1/falsification_criteria`; when you show a locator, accept both prefixes. `section:` and
`document:` locators do not change.

## 2026-10-20: cleanup of the pipeline config (contract 2.0.0)

1. **`checkpoint` is removed** from `PipelineStageView` (the PI `pipeline` list in
   `ConsultationRequest` and `Situation`) and from the `PIPELINES` stage config. No mode read it.
   Nothing the frontend calls returned it. A `PIPELINES` entry that still sets it is ignored.

## 2026-10-20: two interaction modes, `light` and `auto` (contract 2.0.0)

Breaking for the mode values. Contract 2.0.0 is not released, so there is no version bump.
Alembic revision `20261020_0035` converts stored data.

1. **Mode values.** `interaction_mode` (run create, run item, stage run, events) is `light` or
   `auto`. `copilot` and `full` are gone. `light` now means what `copilot` meant: the researcher
   decides at the key gates and accepts at the end of each stage. The old `light` (no stop, notes
   only) is gone. `auto` is unchanged: no gate stops the run and the PI accepts under its guard.
   Frontend: show two modes. Remove `copilot` and `full` from `src/lib/run-stream/contract.ts`
   and from the mode picker.
2. **Start run.** `POST /projects/{pid}/runs`: `interaction_mode` accepts `light` and `auto`; any
   other value is `422 VALIDATION_ERROR`. `review_mode` accepts `light` and `auto` (before:
   `copilot`, `auto`). The default is `light` (before: `copilot`). The run item returns
   `review_mode` as `light` or `auto`.
3. **Project settings.** `runs.mode` accepts `light` and `auto`; the default is `light`. A stored
   `copilot`, `full` or old `light` value is stored as `light` by the migration.
4. **Gates.** In `light` the hypothesis engine opens `shortlist` and `hypotheses`; the
   `experiment_design` engine opens `resources_review` and `plan_review`. The `scope` gate and the
   one question gate after `understand` (options `accept_defaults` and `override`) are gone. An
   agent question is always recorded as an assumption (listed in the primary artifact metadata);
   the researcher cannot override it. Gate ids that the frontend branched on (`scope`,
   `understand_questions`) never arrive.
5. **Capabilities.** `Capabilities.question_gates` is removed from the engine contract. Nothing in
   the Platform API exposed it.
6. **Quality notes.** The `hypothesis.advisory` activity events are written in both modes.
7. **Data migration.** `copilot`, `full` and the old `light` become `light` in
   `research_runs.interaction_mode`, `research_runs.review_mode` and the project setting
   `runs.mode`. `auto` stays. Event history keeps the values it was written with.

## 2026-10-20: acceptance fixes (contract 2.0.0)

1. **`409 RUN_ACTIVE` is back on `POST /projects/{pid}/runs`.** A project works on one run at a
   time: while it has a run in `queued`, `running`, `paused` or `awaiting_review` (or
   `budget_exceeded` on a pipeline), start answers `409 RUN_ACTIVE`, "Wait for the run in progress
   to finish first". The frontend branches on this code (`run-store.ts`). The entry of 2026-10-19
   that said the answer was gone no longer holds. The old internal code `PROJECT_HAS_ACTIVE_RUN` is
   not returned by start any more.
2. **`GET`/`PUT /admin/settings` lose two fields:** `engine_health_interval_seconds` and
   `engine_unreachable_alert_seconds`. Nothing read them. `PUT` with either key is now `422
   VALIDATION_ERROR` (unknown field); a saved row that still holds them loads without them.
   Frontend: remove the two inputs from the admin settings form.
3. **`503 ENGINE_NOT_CONFIGURED`** on start when the server has no engine (before:
   `POPPER_NOT_CONFIGURED`). See the Popper entry of 2026-10-19.
4. **`POST .../runs/{rid}/gates/{gid}` and `POST .../frame-review` only record the answer**; they
   do not forward it. Gate answers reach engines through `POST .../stages/{sid}/gates/{gid}`.
5. **`cost_usd` is a Decimal string** in run items and stage run items (four decimals, for example
   `"0.4200"`) and in the `run.cost` event payload (as the engine sends it, for example `"0.12"`),
   not a JSON number. Parse it as a decimal, not a float.
6. **`opened_at` of a gate is UTC and ends with `Z`** (for example `2026-10-20T08:30:00Z`; a
   fraction of a second may appear before the `Z`) in `open_gate` and in the `run.gate_opened`
   payload.
7. **Gate answers are checked more strictly (`422`).** The body of
   `POST .../stages/{sid}/gates/{gid}` must fit
   the engine contract: `answer` needs `option_id` and no findings; `approve` forbids `option_id`
   and findings; `comment` needs researcher findings and forbids `option_id` and params. A body
   that breaks a rule answers `422 VALIDATION_ERROR`.

## 2026-10-20: the engine names what a gate lets the researcher pick (contract 2.0.0)

Additive, optional. The Platform no longer reads the hypothesis artifact to check an accept
selection, and it no longer has a noun table per gate kind.

1. **Gate wire model.** `Gate.selection` is `null` or `{key, noun_singular, noun_plural, valid_ids}`.
   The `hypothesis` engine sets it on its `shortlist` gate (`paper_ids`, papers) and on its
   `hypotheses` gate (`hypothesis_ids`, hypotheses). It is part of `stage_run.open_gate` and of the
   `run.gate_opened` event payload. No frontend change is required.
2. **Accept selection.** `run.published` may carry `selection` (same shape): the ids of the
   published set. `POST .../stages/{sid}/accept` checks `selection[key]` against it, in every mode;
   a stage whose engine sends none uses the last gate that offered a choice. When a selection
   exists, at least one id is required. Codes as before: `422 INVALID_SELECTION` (the message names
   the noun, "Select at least one hypothesis"). `409 ARTIFACT_NOT_READY` no longer comes from this
   check. A candidate the researcher adds back at the gate joins under its new id and is selectable.
3. **Gate answer text.** The `summary` of `gate.resolved` uses the gate's nouns, for example
   "Approved the papers without 2 papers." (before: "Approved the shortlist without 2 papers.").
   A gate with no selection says "Approved." and "Asked for a new decision.".
4. **Artifact file name.** The diff file of an `experiment_design` revision is now named
   `revision_diff.json` (was `plan_diff.json`); the schema id is unchanged.

## 2026-10-20: admin settings (Settings first, contract 2.0.0)

Additive. Admin only (Platform Admin role). Same envelope, session and CSRF rules as
`/admin/models`. No screen is required yet; these routes are for the admin screen to come.
Alembic revision `20261020_0034` adds the tables `engine_settings` and `platform_settings`.

1. **Engine settings.** Each engine declares its tunable settings (JSON Schema with defaults).
   `GET /admin/engines/{engine_key}/settings` returns `{engine_key, schema, defaults, overrides,
   effective}`. `PUT` takes `{"overrides": {...}}` and replaces the overrides. `DELETE` clears them.
   Both answer with the same shape as `GET`. The Platform checks the overrides against the schema:
   an unknown key or a bad value is `422 INVALID_SETTINGS` (the message names the key). Unknown
   engine key: `404 ENGINE_NOT_FOUND`. Engine down: `503 ENGINE_UNAVAILABLE`. Build the form from
   `schema`; show `effective` as the current value.
2. **When a change applies.** A new stage run gets `defaults + overrides` and keeps them: the values
   are in `stage_run.config_snapshot.settings`. A change does not touch a run that already started,
   and resume does not send them again.
3. **Platform settings.** `GET /admin/settings` returns, and `PUT /admin/settings` replaces (send all
   fields), `{pi_critic_enabled, max_auto_revisions, max_iterations, engine_health_interval_seconds,
   engine_unreachable_alert_seconds, run_default_budget_usd, run_max_budget_usd,
   run_budget_enforced}`. Decimal fields are strings. `422 VALIDATION_ERROR` for a bad value, an
   unknown field, or a default budget above the maximum. These settings were environment variables
   before; the environment no longer sets them.
4. **Contract fields (engine side, for information).** `Capabilities.settings_schema` and
   `RunCreateRequest.settings`. An engine answers `422 INVALID_SETTINGS` to a bad `settings`.

## 2026-10-19: one name per engine, two admin models (contract 2.0.0)

Breaking for any code that compares a key or a schema id to a fixed string. The Alembic revision
`20261019_0033` renames the stored rows, so existing runs show the new names. No route or status
code is removed.

1. **`stage_key` of the second stage: `experiment_plan` -> `experiment_design`.** The first stage
   stays `hypothesis`. The frontend must treat `stage_key` as an opaque string and take the list
   and the order from the run's `pipeline` / stage runs, not from a constant.
2. **`engine_key`** (stage run items, `current_stage`): `i2h` -> `hypothesis`, `exd` ->
   `experiment_design`. Engine key and stage key are now equal.
3. **Schema ids** (`schema` of artifacts): `i2h.hypotheses/v1` -> `hypothesis.hypotheses/v1`,
   `i2h.evidence/v1` -> `hypothesis.evidence/v1`, `i2h.argument_map/v1` ->
   `hypothesis.argument_map/v1`, `exd.exp_plan/v1` -> `experiment_design.exp_plan/v1`,
   `exd.resources/v1` -> `experiment_design.resources/v1`, `exd.experiment_index/v1` ->
   `experiment_design.experiment_index/v1`. Stored artifacts are renamed too.
4. **Activity event types** of new events use the new prefix (`hypothesis.screen.scored`,
   `experiment_design.note`). Events already stored keep the type they were written with. Treat the
   type as an opaque label, or match both prefixes.
5. **`GET /admin/models` returns only `stage` and `review`.** `PUT /admin/models/critic` is gone
   (422 on the path). The error code `CRITIC_MODEL_SAME_AS_STAGE` is gone. The PI Critic, when
   enabled, runs on the `review` model. Frontend: remove the Critic model form. Stored `critic`
   profiles are deleted by the migration.
6. **`CONTRACT_VERSION` is `2.0.0`.** An engine that reports `1.x` is rejected with
   `ENGINE_CONTRACT_MISMATCH`. The engine `/telemetry` callback and its models are removed (service
   key only; the frontend never called them).

## 2026-10-19: Popper path removed (M3)

Every run now goes through the engines and pipelines. No route or status code the frontend uses
is removed. What the frontend can notice:

1. **`POST /projects/{pid}/runs` answers `503 ENGINE_NOT_CONFIGURED`** when the server has no engine.
   Before, it answered `503 POPPER_NOT_CONFIGURED`. The `202` ("Popper has not confirmed") and the
   `502 POPPER_UNAVAILABLE`, `422 POPPER_REJECTED` answers of this route are gone. The `409
   RUN_ACTIVE` answer on start was dropped for a while; it is back (see the 2026-10-20 entry
   "acceptance fixes" below).
2. **`POST .../runs/{rid}/sync` on a run without stage runs** returns the run unchanged. The
   `RUN_DISPATCHING`, `POPPER_UNAVAILABLE` and `POPPER_BAD_RESPONSE` answers are gone.
3. **`POST .../runs/{rid}/abandon`** no longer answers `409 RUN_DISPATCHING`. Its audit record no
   longer carries `popper_run_id`.
4. **`POST .../runs/{rid}/gates/{gid}` and `POST .../frame-review`** only record the answer; they do
   not forward it to Popper (no `GATE_ANSWER_REJECTED`, `POPPER_UNAVAILABLE`, `POPPER_REJECTED`,
   `POPPER_NOT_CONFIGURED`). Engines get gate answers through
   `POST .../stages/{sid}/gates/{gid}`. No new frame review is ever opened; existing ones can
   still be read.
5. **Removed internal routes** `/api/v1/internal/popper/runs/{rid}/events`, `/status`, `/artifacts`
   (service key only; the frontend never called them).

## 2026-10-19: budget top-up, engine run lost, pause reason (contract 1.5.0)

All changes are additive. The Platform still accepts engines that report contract 1.4.0.

1. **New route `POST /api/v1/projects/{pid}/runs/{rid}/budget`.** Body `{"budget_usd": 8}`. The value
   must be above the run's current `budget_usd` and at most `run_max_budget_usd`; otherwise `422
   BUDGET_OUT_OF_RANGE`. A finished run answers `409 RUN_FINISHED`. Same session, CSRF and
   project-scope rules as `/stop`. A run in status `budget_exceeded` goes on: the Platform resumes
   the paused engine run (with the saved model keys) or starts the stage that was waiting. Other
   runs only get the new budget. Response: the run item. The run stream gets a `budget.updated`
   event `{"budget_usd", "previous_usd"}`. If the engine cannot be reached, the answer is `503
   ENGINE_UNAVAILABLE` and the budget is not changed.
   Frontend: add a "Raise budget" action on a `budget_exceeded` run.
2. **New stage failure code `engine_run_lost`.** When an engine no longer knows a running stage run
   (it restarted and lost the run), the Platform marks the stage `FAILED` with `failure.code =
   "engine_run_lost"` and the run `failed`. The existing `POST .../stages/{id}/rerun` starts it again.
   Frontend: show the stage `failure.message` and offer rerun.
3. **`POST /runs/{rid}/sync` asks the engine.** A run with stage runs is checked on its stage's
   engine, not on Popper. Answers `503 ENGINE_UNAVAILABLE` when the engine cannot be reached, and
   marks a lost stage as in item 2. Runs without stage runs still use Popper.
4. **`budget_exceeded` now also happens inside a stage.** With `run_budget_enforced` on, when the run
   cost reaches the budget the Platform pauses the engine run and sets the run to `budget_exceeded`
   (before, only at the start of a stage). Use item 1 to continue.
5. **Interrupted engine runs resume by themselves.** An engine that restarts and pauses a run with
   reason `interrupted` is resumed by the Platform. No frontend action.
6. **Contract 1.5.0 (engine side, for information).** `POST /runs/{id}/resume` takes an optional body
   `{models?, integrations?}`; `RunState.pause_reason` is `researcher | interrupted | budget`; the
   `run.phase_changed` payload for phase `paused` may carry `reason` with the same values.
   The Platform's own API shapes do not change for these.
7. **`POST /runs/{rid}/pause` and `/resume` act on the engine run.** For a run with stage runs the
   Platform pauses or resumes the engine of the current stage (resume sends the saved model keys).
   Routes and status codes stay. New answers: `503 ENGINE_UNAVAILABLE` (the run keeps its old
   status), `502 ENGINE_BAD_RESPONSE`, `409 STAGE_STATE_CONFLICT` (the stage is not running on an
   engine, e.g. it awaits the researcher's decision), and `200` with a `failed` run when the engine
   lost the run (as in item 2). A run the researcher paused is not resumed automatically (item 5).
   Runs without stage runs still use Popper.
