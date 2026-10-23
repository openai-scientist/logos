# Frontend contract changes

For the `ai-research-platform-fe` team. The frontend talks only to the Platform (`services/management`,
prefix `/api/v1`). Baseline: management `origin/dev` at `07c3786` and frontend `origin/dev` at `e215116`
(2026-10-18). Every entry says what changed, why, the old and new shape, where the frontend uses it,
and what to do. Additive changes are marked "additive, optional".

Pinned by tests: `services/management/tests/contract_fe/` (fails if a route or shape the frontend uses
changes).


## 2026-10-22: research case replaces topic (breaking)

Why: a run was started from one `topic` and its aim lived in six places (spec §19). Now each run has one
research case: what the researcher wants, the problem, the limits, and (later) the PI's charter. Every stage
reads it from the same place. Contract 4.0.0.

1. **`POST /api/v1/projects/{pid}/runs`: `topic` is removed.** Old body: `{topic, domains, dataset_version_id?,
   review_mode, interaction_mode?, token_budget?}`. New body: `{problem?, intent, context?, constraints?,
   references?, domains, dataset_version_id?, review_mode, interaction_mode?, token_budget?}`.
   - `problem`: string, 12..2000 characters after trimming, or `null`/absent. A blank string counts as absent.
     The research problem. Required unless `intent.kind` is `explore_dataset`.
   - `intent` (required): `{kind: "test" | "compare" | "explain" | "explore_dataset", text: 12..2000 characters}`.
     `text` says what the researcher will do with the result. `explore_dataset` means "find which questions this
     dataset can answer" and needs `dataset_version_id`.
   - `context`: string, up to 4000 characters, default `""`.
   - `constraints`: up to 20 strings of 1..500 characters, default `[]`.
   - `references`: up to 30 of `{citation: 3..500 characters (a DOI, a URL or a title), note?: up to 500}`,
     default `[]`.
   - `domains` keeps its rule: at least one without a dataset; optional with one. The Platform trims them and
     drops repeats that differ only in case.
   - Extra keys are refused, so a client that still sends `topic` gets `422 VALIDATION_ERROR`.
2. **Errors on create (all `422`).** `CASE_PROBLEM_REQUIRED` (no problem, and the intent is not `explore_dataset`;
   the message says to state the problem or choose `explore_dataset` with a dataset). `CASE_DATASET_REQUIRED`
   (`explore_dataset` without `dataset_version_id`). `VALIDATION_ERROR` for any other bad field (length, unknown
   `intent.kind`, empty constraint, missing `intent`, no domain without a dataset). A dataset version of another
   project is still `404 NOT_FOUND`; the case is checked first, so that answer needs a valid case.
3. **Run item (`GET .../runs`, `GET .../runs/{rid}`, and every route that answers a run).** `topic` is removed.
   New: `title` (string: the problem text, or `Explore dataset <dataset name>` while an `explore_dataset` run has
   no problem yet) and `case` (the research case):
   `{version, status: "draft" | "settled", intent: {kind, text}, problem: {text, source: "researcher" |
   "dataset_proposed"} | null, context, constraints, references: [{citation, note}], domains, dataset_version_id,
   charter: {...} | null}`. The old `topic` text for a dataset run without text ("Research questions the dataset X
   can answer") is gone; use `title`.
4. **The case settles, then never changes.** `status` is `draft` while the run can still learn its problem and
   `settled` after. Without a dataset it settles when the PI settles the charter, or at once when the PI is off.
   With a dataset it settles when the researcher accepts the `dataset` stage: the Platform copies the brief's
   objective into `problem` (`source: "researcher"` when the researcher typed or refined it, `"dataset_proposed"`
   when it is a question the dataset stage proposed) and `version` goes up. `problem` can therefore change once, at
   that accept. FE: show `case.problem` after each refresh of the run; do not cache it from creation. Refresh the run
   on the events `decision.recorded` (action `accept`) and `pi.charter_settled`.
5. **New errors.** `409 CASE_PROBLEM_MISSING` on `POST .../stages/{sid}/accept` of the `dataset` stage when its
   brief is missing or unreadable; the stage stays `COMPLETED` (redo it, then accept). `409 CASE_NOT_SETTLED` if a
   stage other than the first would start on a draft case (the Platform starts stages itself, so the FE should not
   see it). `409 CASE_SETTLED` on `PUT .../runs/{rid}/pi/charter` once the case is settled (the message points to
   the amendments route, see 13).
6. **`GET .../runs/{rid}/pi`.** `charter` is now `case.charter`: `{objectives, scope_in, scope_out,
   success_criteria, kill_criteria, risk_posture, assumptions, profile: {domain, research_type}}`. It no longer
   has `question`, `motivation`, `constraints`, `version`, `author`, `post_hoc` or `reason`; the question is
   `case.problem`, the limits are `case.constraints`, and the author and reason are in the notebook note and in the
   `pi.charter_settled` event. `PUT .../pi/charter` answers `{charter_status, charter}` in the same shape and its
   body is the same `Charter` without `question`, `motivation` and `constraints` (the Platform ignores those keys if a client still sends them).
7. **Run events.** `pi.charter_settled` payload is `{version, author, consultation_id?}`: `version` is the case
   version, and `post_hoc` is removed (a settled case takes no new charter).
8. **Stage `config_snapshot.inputs.params`** (shown in stage details) has `case` instead of `topic`, `objective`
   and `domains`. `params.dataset` and `params.guidance` stay; `guidance` now holds only PI directives, hand-offs
   and known risks.
9. **Old runs.** A migration builds a case for every existing run: problem from the old objective, else the topic
   (not the generated dataset text); intent `explain` with the text "Not stated (run created before research
   cases)", or `explore_dataset` for a dataset run that had no objective; the old charter without its question,
   motivation and constraints; domains trimmed, without repeats, at most 10. A run without a dataset is `settled`
   unless it had no stage run and its charter was pending. A run with a dataset stays `draft` (its problem is in
   the dataset brief): accepting its dataset stage settles it as usual; if it accepted that stage before this
   change, the Platform settles it from that brief on its next sweep (within minutes of the deploy), or when its
   next stage starts, whichever comes first. Until then such a run has `case.problem` = `null` (explore runs) or
   the old objective, and `title` = `Explore dataset <name>` for explore runs.

10. **The PI reads the chosen question (spec §19.1 rule 4).** For an `explore_dataset` run with the AI PI on, no
    charter is asked at the start: the `dataset` stage starts at once on the draft case and `charter_status`
    stays `pending`. When the researcher (or the PI, in auto) accepts the `dataset` stage, the Platform sets
    `case.problem` from the brief (the case stays `draft`), asks the PI for the charter, and does **not** start
    the next stage. The next stage appears as a stage run with `status: "PENDING"`, no engine run and
    `case_version: null`; it starts when the charter settles (PI decision, `endorse`, or `PUT .../pi/charter`) or is
    skipped (auto, after two failed tries). Then the case becomes `settled` in one version, with the charter.
    A run whose case already has a problem keeps today's order: charter first, then the first stage.
    - `PUT .../pi/charter` before the question is chosen answers `409 CHARTER_WAITS_FOR_PROBLEM`.
    - A failed consultation: light mode shows `needs_you` and the researcher uses `POST .../pi/consultations/{id}/retry`
      as at the start; auto retries once and then skips the charter.
    - `POST .../runs/{rid}/stop` while the stage waits stops that stage run (`STOPPED`). `POST .../stages/{sid}/rerun`
      on it asks the PI for the charter again and holds the stage again; the response `new_stage_run_id` is the
      new waiting row.
    - The Critic and the PI outcome consultations of the `dataset` stage see a stand-in charter built from the case
      (as for a skipped charter).
11. **One clarification round (rule 8), light mode.** The PI's charter may have `open_questions` (up to 5 strings;
    `case.charter.open_questions`, and in the consultation result). New optional field on
    `POST .../pi/consultations/{id}/endorse`: `answers: [{question, answer}]` (up to 5; `question` must be one of the
    charter's `open_questions`, `answer` 1..2000 characters). With `answers` the charter is **not** settled: the
    answers go into `case.clarifications` (case `version` + 1, still `draft`), the consultation becomes
    `endorsed`, and the PI is asked for the charter once more. The response is
    `{consultation_id, status: "endorsed", next_consultation_id}`; the next charter is final (its `open_questions`
    are dropped even if the PI asks again) and is endorsed as usual. Endorsing without `answers` is allowed: the
    charter settles as it is, `open_questions` included. Errors (`422`): `CLARIFICATION_NOT_ASKED` (the result has no
    open questions, or the round is used), `CLARIFICATION_UNKNOWN_QUESTION`, `CLARIFICATION_DUPLICATE`.
    `case.clarifications` is `[{question, answer}]`, empty by default. New run events: `pi.charter_questions_answered`
    `{consultation_id, answered, unanswered: [question], version}`, `pi.charter_questions_unanswered`
    `{consultation_id, questions}`, `pi.charter_questions_dropped` `{consultation_id, reason:
    "clarification_round_used" | "auto_never_asks", questions}`.
12. **Auto mode asks nothing.** A charter with `open_questions` is applied with each question moved to
    `assumptions` as `"Unasked: <question>"`, and `open_questions` is empty (event `pi.charter_questions_dropped`,
    reason `auto_never_asks`).
13. **Amendments (rule 5): `POST .../runs/{rid}/case/amendments`.** Body `{changes, reason}`. `reason` is at least
    12 characters. `changes` is an object that replaces fields by name: `problem` (the text; the source becomes
    `researcher`), `intent` (`{kind, text}`), `context`, `constraints`, `references`, `domains`, and the charter
    fields `objectives`, `scope_in`, `scope_out`, `success_criteria`, `kill_criteria`, `risk_posture`, `assumptions`,
    `open_questions`, `profile`. Not allowed: `dataset_version_id`, `status`, `version`, `amendments`,
    `clarifications`, or any other name. Needs a Manager or Researcher role, an active run (`409 RUN_FINISHED`
    otherwise) and a settled case (`409 CASE_NOT_SETTLED` on a draft). The whole new case is validated; any problem
    (also: empty `changes`, a reason that is too short, nothing actually changed) is `422 CASE_AMENDMENT_INVALID`
    with a message that names the field. On success: case `version` + 1, a new item in `case.amendments`
    (`{version, fields, reason, at}`, oldest first), run event `case.amended` `{version, fields, reason}`, an audit
    entry `run.case_amended`, and a notebook note for the PI. Answer: `{case, amendment}`. A stage run that has
    started keeps the case it started on and is not restarted; the next stage run to start gets the new case.
    `PUT .../pi/charter` on a settled case stays `409 CASE_SETTLED`; its message now points to this route.
14. **Run item: `case_gaps` and `quality`.** `case_gaps`: the optional parts of the case left empty, a list of
    `"context" | "constraints" | "references" | "domains"`. Hint only; it never blocks a run. `quality`:
    `{blocking, major, minor, obligations_open}`. The three finding counts are the open findings of the latest
    review of each accepted stage, summed; they are all `null` when one of those reviews cannot be read (unknown is
    never shown as 0). `obligations_open` counts the obligations whose status is not `controlled`. `quality` is
    sent on single-run reads and on every route that answers one run; **in the run list (`GET .../runs`) it is
    `null`** because it reads review files. `case_gaps` is in the list too. Status does not change: a completed
    run can still have open findings.
15. **Stage items (`GET .../stages`, and `current_stage` of a run).** New `case_version` (int or `null`): the case
    version this stage run started on, from its `config_snapshot`; `null` while it has not started. New `quality` on
    `GET .../stages` items (same shape as the run's): the open findings of the stage run's latest review and the
    obligations aimed at its stage; `null` until the stage run is `COMPLETED` or `ACCEPTED`. `current_stage` has
    `case_version` only.
16. **Review fixes.**
    - (a) A `dataset` stage redone after the case settled (send-back to itself) and accepted with another question
      changes `case.problem` through an amendment the Platform writes: `fields: ["problem"]`, reason "The dataset
      stage was redone and accepted with another research question; …", `version` + 1. Run event `case.amended`
      with `actor: "system"`. Same question: nothing changes.
    - (b) `risk_posture: "confirmatory"` needs `case.intent.kind` `test` or `compare`.
      `PUT .../pi/charter` answers `422 CHARTER_POSTURE_INVALID` otherwise. An amendment that breaks the rule
      (either field) answers `422 CASE_AMENDMENT_INVALID`.
    - (c) `case_version` of a stage run is `null` until its engine run starts (also for a scheduled rerun row, which
      before showed the old version).
    - (d) The run's `domains` are now always `case.domains` (an amendment of `domains` shows in both).
    - (e) Labels that showed the old `topic` now show the case problem, and are `null`/empty for an `explore_dataset`
      run before its question is chosen: admin overview `recent_runs[].topic`, the run label in the activity feed,
      the email field `run_topic` and the integration field `run_name`.
17. **A paper the researcher named stays on the shortlist.** In hypothesis `review.json`, a paper named in
    `case.references` is `decision: "kept"` even when the reviewer scored it below the bars or rejected it. Its
    `reason` starts with "named by the researcher; the reviewer would leave it out (<old decision>): " and then
    gives the reviewer's reason. Its scores stay as the reviewer gave them. The shortlist row has
    `given_by_researcher: true`. A named paper with no abstract stays `prefiltered`. A named paper the reviewer
    left out of its reply (`unscored`, no scores) stays `unscored` with `given_by_researcher: true`; the run
    warns about it. The enum does not change.
18. **`via: "doi_title"` on a reference record.** In hypothesis `search_meta.json`, a `references` record may have
    `via: "doi_title"` (and a `doi` field): no source had the DOI, so the DOI's title was searched instead.

FE: replace the topic field of the create-run form with `intent` (kind and text), `problem` (optional for
`explore_dataset`), and optional context, constraints and references; show `title` where `topic` was; read the
aim from `case`; handle the three new error codes; drop `question`, `motivation`, `constraints` from the charter
view and the charter editor. Then: show a waiting `PENDING` stage as "waiting for the charter" (10); let the
researcher answer `open_questions` when endorsing (11); add an amendment form for a settled case (13); show
`case_gaps` as hints and `quality` as a note on a finished run (14); show `case_version` on each stage run (15).

## 2026-10-22: monitoring telemetry coverage (additive; one default changes)

Why: handoff section 9 — the Log Monitoring page should show more than HTTP request rows. Management only;
engines report through a new internal endpoint when they adopt it.

1. **New event types in `GET /admin/log-monitoring/events` and the `log-event` stream**, each with
   `event_type`, `source` and allowlisted `attributes`: `api.exception` (`error_class`, `fingerprint`),
   `api.validation_failed`, `auth.session_rejected|access_denied|csrf_rejected|origin_rejected`
   (`error_code`), `engine.request.completed|failed` (`operation`, `target`, `error_code`),
   `integration.worker.started|stopped`, `integration.delivery.completed|retry_scheduled|failed`
   (`provider`, `attempts`, `error_code`, `retry_in_seconds`). Sources: `api`, `engine`, `worker`.
   Unknown types should render as plain log rows.
2. **Changed default:** without `service_id`, the log stream now includes every service of the
   environment (e.g. `integration-worker`, engine keys), not only `platform-api`. Periodic samples
   (`resource.sampled`, `integration.queue.sampled`) are hidden from both feeds unless asked for with
   `event_type=`.
3. **Metrics:** `cpu_percent`, `memory_percent`, `queue_depth` points are now filled — the mean of the
   API workers' 30 s samples in the bucket (per-worker mean, not a fleet total); `null` for a bucket
   without a sample. `metric_availability.<name>` is `available: true, source: "resource.sampled"` when
   the window has samples, otherwise `SOURCE_NOT_CONFIGURED` as before.

What to do: nothing required; show the new metrics when `available` is true.


## 2026-10-22: admin audit log history and stream; monitoring metrics stream (breaking for monitoring SSE)

Why: the System audit log page needs the whole retained history and live events, and the Log Monitoring
charts should come from the stream instead of a REST refetch after every signal. Handoff:
`capstone-projects/docs/journals/frontend-api-handoff-7-system-audit-log-streaming.md` sections 4-8.

1. **New, additive: `GET /api/v1/admin/audit-log/events`** (Platform Admin). Keyset history, newest first,
   no default time window. Query `project_id, action, resource_type, actor_user_id, request_id, from+to`
   (both, with timezone; `to` exclusive), `before` (cursor), `limit` 1-100. Response
   `{items, next_before, has_more, generated_at}`; each item is the `GET /audit` item plus `cursor`, with
   `details` sanitized (secret-like keys dropped). A cursor only works with the filters it came from.
   Errors: `422 INVALID_TIME_RANGE | INVALID_AUDIT_CURSOR | INVALID_AUDIT_ACTION`, `409 AUDIT_CURSOR_EXPIRED`
   (reserved until audit retention exists). **`GET /api/v1/admin/audit-log/events/{id}`**: one item, `404 NOT_FOUND`.
2. **New, additive: `GET /api/v1/admin/audit-log/stream`** (SSE). Filters as above without `request_id/from/to`;
   `limit` (snapshot only), `after` or `Last-Event-ID`. Events: `audit-snapshot`
   `{items, next_before, has_more, baseline_cursor, generated_at}` (no `after`); `audit-event`
   `{delivery: replay|live, cursor, item}`; `stream-ready {cursor, replayed}`; `resync-required
   {reason: BACKLOG_LIMIT|CURSOR_INVALID|CURSOR_EXPIRED, message, latest_cursor}` then close;
   `session-ended`/`access-ended`. Delivery is at-least-once: dedupe by `cursor`. Snapshot `next_before`
   works as REST `before`. Setup errors: `422 INVALID_AUDIT_CURSOR`, `429 AUDIT_STREAM_LIMIT`,
   `503 AUDIT_STREAM_UNAVAILABLE`.
3. **Breaking: monitoring stream `log-event`** is now `{delivery: "live", item: MonitoringEvent}` (was the bare event).
4. **Breaking: monitoring stream `alert-updated`** is now one event per changed alert,
   `{delivery: "live", item: MonitoringAlert}` (was `{service_id, alerts[], refresh_required}`). Upsert by
   `item.id`; resolved and acknowledged alerts are sent once when they change.
5. **Additive: monitoring stream.** New query `metrics_interval_seconds` (60|300|900) and
   `metrics_window_seconds` (default 5400, max 86400 and 500 points); bad values answer
   `422 INVALID_METRICS_INTERVAL | INVALID_METRICS_WINDOW`. With `service_id`, `metrics-snapshot` (same shape
   as REST metrics) follows `service-snapshot` and every change, at most once a second; replace the chart
   with it. New `stream-ready {metrics_service_id, generated_at}` ends the initial events.
   `refresh-required` is `{scope, service_id, reason, message}`; on a log backlog (`scope: "events"`) no partial
   `log-event`s are sent: refetch the event page.
6. **Additive: REST monitoring.** Metrics points gain `request_count`, `error_count`, `latency_sample_count`;
   the response gains `environment` and `metric_availability` (all six metrics, `{available, reason_code,
   source}`). Events gain `event_type`, `source`, `attributes`; `GET .../events` takes `event_type` and `source`.

Deploy order: items 3-4 break the current admin monitoring page. Ship the frontend parser in the same release;
rolling the backend back requires rolling the frontend back too.

## 2026-10-22: content events of the hypothesis stage (additive, optional, contract 3.3.0)

Why: the run studio draws what each step found while the run works (the goal, every query's hits, the screened
papers, each knowledge card, the clusters and gaps, every debate turn, the hypotheses, the argument map). The engine
already wrote all of it to its stage files; it now also sends it as activity events. Nothing else changes.

1. **New activity events `hypothesis.<kind>`** in `GET .../runs/{rid}/events` and the SSE stream, `class: "activity"`.
   Kinds and payloads: `services/management/docs/contract/activity/schema/hypothesis.<kind>.json`, with an example in
   `activity/examples/`. Every payload has `key` (the item, such as `card:card-W1`) and `scope` (the engine stage it
   belongs to, such as `stage-06`). An item sent again with the same `key` and `scope` replaces the earlier one.
2. **`hypothesis.content.reset` `{scope}`.** The engine is doing that stage again (a retried step, a resumed run, a new
   search): drop the items of that scope; the new ones follow.
3. **Unchanged.** `hypothesis.progress`, `hypothesis.review.finding`, every lifecycle event, gates and artifacts.

FE: `src/lib/run-stream/pipeline-adapter.ts` maps the kinds onto the run studio scenes.

## 2026-10-22: project spending counts tokens

Why: management from `ai-research-platform-be` main (passwordless sign-in, integrations, notices, spending)
is merged here, and its monthly spending follows the token budget instead of USD.

1. **`GET /api/v1/projects/{pid}/spending/usage`.** `currency: "USD"` becomes `unit: "tokens"`.
   `totals.spent` (money string) becomes `totals.tokens` (int); `totals.average_cost_per_run` becomes
   `totals.average_tokens_per_run` (int or null); `totals.input_tokens`/`output_tokens` are ints.
   `budget.limit` and `budget.remaining` (money strings) become `budget.token_limit` and `budget.remaining`
   (ints). Each `by_model` item loses `cost` and gets `tokens` (int); its token counts are ints. A month is
   `partial` only when the ledger began inside it.
2. **Spending settings.** `spending.limit` (USD text) is replaced by `spending.token_limit` (int, 1 to
   1,000,000,000, default 40,000,000 tokens a month). Saving `limit` answers `422 VALIDATION_ERROR`. Stored
   limits were dropped, so every project shows the default.
3. **Unchanged.** `409 PROJECT_BUDGET_EXCEEDED`, `capped`, `warn_at`, `at_limit`, the alert notices and the
   activity feed entry (`spending.token_limit` is its field name).

FE: show the spending screen and its setting in tokens and rename the fields above.

## 2026-10-21: targeted revision (additive)

Why: a researcher can ask a stage to change specific places of its last result, instead of starting the stage again. All changes are additive and optional.

1. **`POST .../stages/{sid}/send-back` takes `mode` and `findings`.**
   - `mode`: `"revise"` or `"redo"`, optional. Without it: `revise` when `findings` is not empty, otherwise `redo` (today's behaviour).
   - `findings`: up to 20 of `{locator (1..200), issue (1..2000), suggestion?, severity: blocking | major | minor (default major), category (default other)}`. Extra keys are refused. The Platform sets the ids (`R1`, `R2`, ...), anchors them to the target stage's published artifact and marks the author (`researcher` for a person).
   - A revision asks the engine to change that artifact where the findings point; the engine reuses its prior run. A redo is unchanged.
   - The decision payload and the `iteration.started` event carry `mode` and `findings`.
2. **Four new error codes.** `422 REVISION_EMPTY` (mode `revise` with no findings and an empty note). `409 REVISION_NOT_POSSIBLE` (the target has no published artifact or no engine run to revise; redo it instead). `409 REVISION_NOT_SUPPORTED` (the target engine cannot revise; redo it instead). `422 FINDINGS_NEED_REVISE` (mode `redo` sent with findings; findings are answered only in a revision). All other codes stay.
3. **`GET /api/v1/projects/{pid}/runs/{rid}/artifacts/{aid}/diff?against={other_id}`.** Same access as the artifact list. Shows what changed from `against` (earlier) to `aid` (later). Both must belong to the run (`404 NOT_FOUND` otherwise) and have the same schema (`422 ARTIFACT_SCHEMA_MISMATCH`). Text and markdown answer `{kind: "text", unified, truncated}`. JSON answers `{kind: "json", changes: [{path, before, after}], truncated}`: `path` is a JSON pointer, a list is compared by index, an added key or item has `before: null`, a removed one has `after: null`, and changes are sorted. The output is cut at 200 changes or 200 KB; `truncated` says so.
4. **`previous_artifact_id` on the stage item** (`GET .../stages`): the primary artifact published by the stage run's `prior_stage_run_id`, or `null`. Use it as `against`.
5. **Run event `iteration.summary`.** When a stage run of iteration 2 or later reaches `COMPLETED`: `{iteration, stage_key, open: {blocking, major, minor}, answered: {fixed, declined, needs_redo}, needs_redo_ids, previous: {open: {blocking, major, minor}} | null}`. `open` counts the findings of the stage's last review. `answered` counts how the engine answered the findings sent in the send-back (`rebutted` is `declined`, `not_fixed` is `needs_redo`). `previous` is the same `open` for the stage's earlier completion in the run.
6. **`recovery.advice: string | null`** on the run item (list and detail), for the latest stage when it is completed or accepted. By the first rule that applies: `A redo is needed: R1, R2`; `Converged: no major findings remain`; `This iteration did not reduce the major findings; consider stopping or a redo`; otherwise `null`. Display only: `state` and `action` do not change.
7. **New finding category `framing`.** `FindingCategory` (in review findings and in send-back `category`) accepts `"framing"`; experiment design already used it and it was lost on the wire. FE: show it like the other categories.
8. **`Finding.open: bool` (default `true`).** `false` marks a finding the revision fixed or the critics resolved. Experiment design sends its fixed critic findings with `open: false` (before, it listed them as `major` or `minor`, and `iteration.summary` counted them as open). `iteration.summary.open` and `previous.open` count only findings with `open: true`. FE: show a closed finding as resolved, or hide it from the open list; old reviews without the key read as open.
9. **`Capabilities.revises: bool` (default `false`).** An engine says whether it can revise its accepted artifact; the Platform answers `409 REVISION_NOT_SUPPORTED` for a target whose engine cannot. Engine side only; the FE sees no new field.
10. **Two `iteration.summary` fixes.** `answered` now reads every revision response of the stage run (the last outcome per finding id wins), so ids answered in an earlier round still count after a later automatic round. `previous_artifact_id` (item 4) follows `prior_stage_run_id` back to the nearest row that published an artifact, so a rerun of a failed revision names the accepted artifact instead of `null`.
11. **Auto-mode review-gate rule removed.** The Platform no longer has a rule that answers an engine `artifact_review` gate in `auto`. It never ran: engines open no gate in `auto`. So the run events `decision.recorded` with `policy: "review_gate"` (decided by `policy:review_gate`) and the `attention.required` reason `review_gate_failed` are no longer defined; no live run could produce them. No route or field changes. In `light` nothing changes: the researcher answers every gate.

## 2026-10-21: data card decisions (additive, optional, contract 3.1.0)

Why: the dataset engine can ask the researcher a question while it describes the data. The answers are stored on the card.

1. **`dataset.data_card/v1` body.** New optional `decisions`: a list of `{question, variables, option, label, note, by}`
   (`by` is `researcher` or `agent`; `note` is the text the researcher typed). New optional `Variable.blank_means`
   (`"0"` when an empty cell means zero). The card markdown has a "Decisions" section.
   FE: show `decisions` where the card is shown. No change is required; old cards stay valid.

## 2026-10-21: one token budget, no USD (contract 3.0.0)

Why: the budget is in tokens (input + output) for the run, each stage and each agent. Money fields are gone.

1. **Run item.** `budget_usd`, `cost_usd`, `cost_unknown` are removed. New: `token_budget` (int, the run total) and
   `tokens_used` (int). `POST .../runs` takes optional `token_budget` (int) instead of `budget_usd`.
   FE: `fetch-runs.ts` RunItem and CreateRunRequest, `run-details.tsx`, `run-studio.tsx`, `manager-dashboard-data.ts`,
   `budget-usage-card.tsx` (shown as `1.2M`, `400K`).
2. **`POST .../runs/{rid}/budget`.** Body `{"token_budget": 8000000}` is the new total. It must be above
   max(`token_budget`, `tokens_used`) and at most `run_max_token_budget`. The FE has no "Raise budget" action yet.
3. **Platform settings.** `run_default_token_budget` (4,000,000) and `run_max_token_budget` (20,000,000) replace
   `run_default_budget_usd`, `run_max_budget_usd`. `run_budget_enforced` is removed. Project setting `runs.budget`
   is now `runs.token_budget` (int).
4. **Model profiles.** Price fields are removed. The API answers `422` if a client sends them.
5. **Admin.** `GET /admin/usage/projects` items have `tokens_used`, `token_budget` (no `cost_usd`, `budget_usd`).
   The overview has no `money_metrics`; `metrics.token_usage` is measured.
6. **Events.** `budget.updated` payload is `{token_budget, previous_token_budget}`. Stage runs and PI
   consultations carry `tokens_used`.

## 2026-10-20: dataset-first runs and more dataset formats (additive, optional)

Why: a researcher can start a run from an uploaded table (SPSS-style) and an optional objective. The
run uses pipeline `dataset_first`: stages `dataset` → `hypothesis` → `experiment_design`.

1. **Upload formats.** `POST .../datasets` and `.../versions` accept `.csv .tsv .xlsx .sav .zsav .dta
   .zip` (a zip holds one data file plus, optionally, a codebook). Non-CSV files are stored as uploaded;
   `original_filename` keeps the real extension. `row_count` and `column_names` are filled for every
   format. A broken SPSS/Stata/zip file answers `422 INVALID_DATASET` (zip: encrypted, more than 20 files,
   a path leaving its folder, too large unpacked, or no data file). The `415` message lists the accepted
   extensions. FE: `csv-file-input.tsx:42` accept list and `workspace-ui.tsx:164` check.
2. **Project file types.** `data.types` accepts and defaults to `["CSV", "Excel", "SPSS", "Stata"]`
   (was `["CSV", "Excel"]`). `Parquet` and `JSON` are unchanged. The `SETTING_UNSUPPORTED` message text
   changed (code unchanged).
3. **Download and preview.** `GET .../versions/{id}/download` sends the real media type and filename
   (was always `text/csv`). `GET .../versions/{id}/preview` reads TSV, SPSS, Stata and zip versions too;
   cells stay strings (a system-missing number is `""`).
4. **Start a run from a dataset.** `POST .../runs` gains `dataset_version_id: string | null`
   (optional). With it, `topic` is optional (when given, still 12..2000 characters); without it,
   `topic` stays required (`422` "Topic is required"). With a dataset, `domains` may be empty. An unknown version or one of another project →
   `404 NOT_FOUND`; a member without data access → `403 DATASET_ACCESS_DENIED`; `422 PIPELINE_NOT_FOUND`
   when the server has no `dataset_first` pipeline. A run without topic shows `topic` =
   `"Research questions the dataset <name> can answer"`. `RunItem.dataset_version_id` is now filled.
   FE: `fetch-runs.ts:11-16` `CreateRunRequest`, `start-run-dialog.tsx:399-422` (the mock select).
5. **New stage `dataset`** with two light-mode gates: `data_card_review` (kind `artifact_review`, drafts
   `data_card.md` and `data_card.json`; approve, or comment — `params.edits` may carry
   `[{"name", "field", "value"}]` with `field` in `label, description, measure, order, role,
   missing_values`) and `question_choice` (kind `question`, one option per proposed research question
   plus `rewrite`). Artifacts: `dataset.data_card/v1`, `dataset.data_card_markdown/v1`,
   `dataset.brief/v1`, `dataset.brief_markdown/v1`, and `dataset.explore_report/v1` (only when the
   admin turns the experimental Data Formulator explore step on; off by default).
6. **Eight new `FindingCategory` values** (contract 2.0.0, additive): `variable_validity`,
   `measurement_level`, `missing_data`, `confounding`, `multiplicity`, `split_discipline`,
   `effect_size`, `small_cells`. The experiment design critics use them when they review a statistical
   analysis plan of a dataset run. A frontend that maps category to a label needs a case or a fallback.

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
8. **`POST /runs/{rid}/abandon` closes the stage and also accepts `budget_exceeded` runs.** The run
   ends `failed` as before. Its open stage run (PENDING, RUNNING or COMPLETED) now ends `FAILED`
   with failure code `ABANDONED`, so rerun can start it again; the engine is asked to cancel it
   (best effort). A run stopped on its budget can be abandoned (before: `409 RUN_FINISHED`).
   A run that ended (`failed`, `stopped`, `completed`) no longer changes status when a late stage
   change arrives. New stage failure codes from the sweeps: `ENGINE_EVENTS_LOST` (the engine run
   ended but its final events never arrived) and `ENGINE_UNREACHABLE` (engine unreachable for over
   one hour). `POST .../stop` no longer answers an error when the engine says 404 or 409.
9. **`POST .../stages/{sid}/send-back` works on an ACCEPTED stage, including after the run
   completed; `POST .../stages/{sid}/rerun` works on a STOPPED stage.** Send-back accepts an
   ACCEPTED stage of the current iteration when the run is `completed` or no stage of the iteration
   is PENDING or RUNNING (before: only a COMPLETED stage). A finished run (`completed`, `failed`,
   `stopped`) goes back to `running`. Rerun accepts `FAILED` or `STOPPED` (a `stopped` run goes back
   to `running`). Both answer `409 PROJECT_HAS_ACTIVE_RUN` when another run of the project is
   active; send-back answers `409 STAGE_STATE_CONFLICT` for an ACCEPTED stage while a later stage
   is PENDING or RUNNING. Routes and shapes stay.
10. **Self-healing: `recovery` on the run, three new events, actor `system` on reruns.** Every
    run item (list and detail) has an optional `recovery`: `{state: healing | needs_you | none,
    reason, attempt, max_attempts, next_try_at, action}`. `action` is the one recommended step:
    `wait`, `rerun`, `raise_budget`, `accept`, `answer_gate` or `redo` (a completed run: state
    `none`, action `redo`). A stage that fails for a transient reason (provider down, engine lost,
    events lost, engine unreachable, first `ENGINE_ERROR`) is rerun by the Platform after 1, 10 and
    60 minutes. While it waits the run stays `running` (the new stage run is PENDING). Each such
    rerun records a decision with actor `system` and a plain-words reason. Run events:
    `stage.healing` (`attempt`, `max_attempts`, `next_try_at`, `code`, `reason`),
    `stage.heal_exhausted` (`attempts`, `code`; the run then ends `failed` and `recovery` says
    `needs_you`, action `rerun`) and `stage.stalled` (`minutes_since_last_event`, `step_key`; the
    stage has shown nothing for 20 minutes while its engine still works; once per stage). In auto
    mode the PI failure flow runs only after the automatic reruns are used up.

11. **Rerun keeps finished steps (engine activity events).** When a stage is rerun with the same inputs, settings and engine code, the engine copies the finished steps of the prior run and emits the activity `<engine_key>.run_reused` (payload `prior_engine_run_id`, `steps`). When the code changed since that run it reruns every step and emits `<engine_key>.run_not_reused` (payload `prior_engine_run_id`, `reason: "code_changed"`). A researcher rerun while an automatic rerun waits (`recovery.state == "healing"`) starts that rerun at once instead of returning 409.

12. **Review fixes for self-healing.** (a) `POST .../stages/{sid}/rerun` takes an optional `fresh: true`: the engine starts from step 1 and keeps no finished steps (the decision payload records `fresh`). When the rerun starts a waiting automatic rerun, `new_stage_run_id` is that row's id. (b) `recovery.action` can also be `endorse_charter` (a light run waits for the researcher to endorse the PI charter) or `answer_pi` (another PI question waits for the researcher), with `state: "needs_you"`. (c) A failed stage's `failure` can carry `heal_blocked: {code, message}` when the Platform could not plan an automatic rerun; `recovery.reason` then says why. (d) The run list reads `recovery` for the whole page in a fixed number of queries. (e) The activity `<engine_key>.run_not_reused` has the reason `unknown_code` when the prior run recorded no code version (besides `code_changed`).

13. **Hypothesis admin settings lose the `llm_*` knobs; every engine charges usage the same way.** `GET`/`PUT /admin/engines/hypothesis/settings`: the settings schema no longer has `llm_timeout_sec`, `llm_max_retries`, `llm_retry_base_delay_sec`, `llm_temperature` and `llm_max_tokens`. These come from the model (`timeout_sec`, `max_retries`, `temperature`, `max_tokens` in `ModelConfig.extra`) and the engine default. A value an admin saved for a removed key is dropped (logged) in `overrides`, `effective` and the settings sent with a run; it never fails a run, and a `PUT` that names one still answers `422 INVALID_SETTINGS`. New activity `<engine_key>.usage.assumed` (payload `role`, `tokens`, `bound`: `ceiling` or `max_tokens`) in every engine when the provider reported no usage.

14. **Dataset upload: text corrected, zip data file limit, no route or shape change.** The OpenAPI text of `POST .../datasets` and `POST .../datasets/{id}/versions` now lists every accepted file (`.csv`, `.tsv`, `.xlsx`, `.sav`, `.zsav`, `.dta`, `.zip`); the 415 text for an unsupported type is the same list. An upload whose zip holds a data file above 1 500 000 000 bytes unpacked now answers `413 DATASET_TOO_LARGE` at upload (before: the upload was accepted and every run failed). A zip preview now uses the same data file as the upload (before, it could show a `__MACOSX` or hidden file), and answers `413 DATASET_TOO_LARGE` for a data file above that size.

15. **PI consultation trace: new step `usage_assumed`; no route or shape change.** A consultation's `trace` (each `{actor, tool, summary}`) can hold a step with `tool: "usage_assumed"` when the model provider reported no usage for a call and the call was charged at a bound. Its `summary` reads `"<tokens> tokens charged at a bound (<ceiling|max_tokens>): no usage was reported"`. The tokens are in `usage` as before (input tokens).

16. **Experiment-design admin setting `context_clear_over`; no route or shape change.** `GET`/`PUT /admin/engines/experiment_design/settings`: the settings schema has a new integer key `context_clear_over` (default `0`, minimum `0`). `0` keeps every tool result in a specialist's prompt, as before. A positive value is a token count: when a specialist's projected prompt passes it, tool results older than its last two turns leave the prompt, and the specialist can read them again by id. The activity `experiment_design.agent.done` then counts them in `cleared` (and `recalls`).

17. **Plain model calls are logged and replayed like agents; no route, event or shape change.** Every structured model call of a step (dataset `describe`/`propose`, hypothesis JSON calls, experiment-design structured calls, `decide`) now writes an agent log in the step and emits no progress activity (`<engine_key>.agent.usage_assumed` still comes when the provider reported no usage). A step rerun after a pause or outage returns the logged answers without a model call, so a resumed stage costs fewer tokens and gives the same decisions. `decide` keeps its answer in the step whichever provider gave it (TypeSafe included), so a rerun on the same state makes no TypeSafe call, charges no tokens and emits no second `<engine_key>.decision` event. In the dataset artifacts `describe.json` (`log.replies`) and `questions.json` (`log.replies`), `replies` now lists only accepted replies; a rejected reply and its problems stay in the step's agent log. `log.repairs` still lists the problems, one string per error. The `describe dataset` entry of `describe.json` `replies` holds the accepted fields (`unit_of_observation`, `description`), not the raw reply. A dataset repair now asks for the whole corrected answer; the valid items of the first answer are kept when the repair leaves them out, breaks them or fails.
