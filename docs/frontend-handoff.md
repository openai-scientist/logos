# Frontend handoff

What the frontend can read from the backend and what it still does wrong. No HTTP route, status
code or existing enum value changed. Every field below is additive.

## Dataset packages (BE-1)

Routes below are under `/api/v1/projects/{project_id}/datasets/{dataset_id}`. Mutations require
the CSRF header; reads require access to raw project data. JSON uses the standard response envelope.

- `POST /versions/package` accepts multipart `files` (repeat for several files, or send one ZIP)
  and returns 201. `data` is the existing version item plus `layout: "package"`, `descriptor`,
  and `package_sha256`. ZIPs may have `datapackage.json`, Kaggle `dataset-metadata.json`, or
  neither. Without roles the largest table by bytes is `primary`, others are `aside`. A package
  has at most 19 resources, so the descriptor fits within the 20-member ZIP limit.
- `GET /versions/{version_id}` returns a version item with `layout`. Package data also includes
  `descriptor`, `package_sha256`, `resources`, and `combine`. A resource is `{name, path, format,
  mediatype, bytes, sha256, md5, row_count, column_names, schema, role, key, position}`; counts,
  columns and schema may be null for non-table files. `combine` is `{status: "ok", primary:
  {label, rows}, parts, rows, columns}` or `{status: "refused", reason, message, details}`.
  Stack parts have `role`, `label`, `rows`; lookup parts also have `key`, `matched_rows`,
  `unmatched_rows`, and `columns_added`.
- `PATCH /versions/{version_id}/package` accepts `{resources?: [{name, role, key?}], metadata?:
  {name?, title?, description?, version?, licenses?, contributors?, keywords?, sources?,
  homepage?, doi?, "logos:relations"?}}`. Resources are a partial update and exactly one table
  must remain `primary`. It returns the GET shape. A used package returns 409 `PACKAGE_IN_USE`;
  a refused combination is retained and reported in `combine`.
- `GET /versions/{version_id}/resources/{name}/preview?limit=100&reveal=false` returns
  `{dataset_id, version_id, columns, rows, truncated, masking_applied, masked_cells,
  masking_available, detection_status, classification_stored}`. Limit is 1–500. The existing
  dataset-level personal-column decisions apply across resources.
- `GET /versions/{version_id}/export?format=datapackage` returns a ZIP with root
  `datapackage.json` and resources. It checks descriptor and resource hashes; 409
  `PACKAGE_INTEGRITY_ERROR` means a stored object or recorded digest does not match.

The version row's descriptor JSON and `descriptor_key` identify the current descriptor.
Descriptors are write-once at
`projects/{p}/datasets/{d}/{version}/descriptors/{package_sha256}.json`; resources are under
that version's `resources/` directory. PATCH writes a descriptor and changes the DB pointer;
older descriptor objects remain for cleanup. Export places the current descriptor at the ZIP
root. Approval and data-use classification are dataset-wide and cover every resource. Intake,
Workspace and runs for packages are not part of BE-1. Explore supports package resources as described below.

## Data agent chat (data Workspace)

Paths below are relative to `/api/v1/projects/{project_id}/workspaces/{workspace_id}`. The
workspace must belong to the project. Reads require an active project member; mutations require
contributor access, a writable project, and the normal session/CSRF headers. Successful JSON is
`{success: true, message, data, meta: {request_id, pagination}}`; errors are
`{success: false, message, error: {code, details, reason?}, meta: {request_id}}`.

| Method and path | Body | Success `data` and status |
|---|---|---|
| GET `/sessions` | — | 200: the workspace's sessions, oldest first; another researcher's design conversations and tutors are not listed. |
| POST `/sessions` | `{mode?: "guided"\|"together"\|"auto", role?: "guide"\|"demo"\|"tutor"\|"assistant"\|"critic"}` | 201: session; `mode`, when given, becomes the workspace's mode; role defaults to `assistant`. |
| POST `/sessions/{session_id}/turns` | `{text}` (1–20000 characters) | 202: `{turn_id}`. |
| POST `/sessions/{session_id}/messages` | `{text}` (1–20000 characters) | 202: `{turn_id, queued: true}`; delivered before the next model call. Start a turn when idle. |
| POST `/sessions/{session_id}/approvals` | `{decisions: [{call_id, approve, prediction?, response?, answer?}]}`; at least one decision | 202: `{turn_id}` for the resumed turn. `response` is `choose`, `answer`, `clarify`, `delegate`, or `defer`; for `choose`, `answer` is an offered option label. `answer` alone is also accepted. |
| POST `/sessions/{session_id}/mode` | `{mode, reason?}` | 200: updated session; the mode is the workspace's, so every session takes it, and a running turn uses it at its next tool call. |
| POST `/sessions/{session_id}/cancel` | — | 200: session after the running turn has ended. |
| GET `/events?after={seq}` | — | 200: `text/event-stream`, described below. |
| GET `/data/progress` | — | 200: `{phases, critique, critique_limitations, constraints, readiness, verification, label, coverage, clean_version}`. Fields other than `phases` may be null or empty before data is loaded. |

Each session is `{id, workspace_id, mode, role, status, turn_id}`. A workspace can have multiple
sessions, all in the workspace's one mode; GET `/sessions` discovers them after reload, oldest
first, with no automatic selection. A session is `idle`, `running`, or `waiting_approval`; `turn_id` can be null. Replay
the workspace stream to restore waiting calls and prior messages; the session list does not
contain them. The stream contains records from all sessions in the workspace, so use `turn_id`
to group agent events. The stream's record does not add `session_id` to each turn event.

Guided waits for every data change and decisions, and asks for a prediction before approving a
non-question change. Together permits format changes and waits for value, row and outcome
changes and decisions. Auto also permits an evidenced value change, but waits for an
unevidenced value change, row/outcome changes and decisions. Questions that require a researcher
wait regardless of mode; method questions may run without waiting. See `needs_approval` and the
question's `responses`; do not assume all tool calls pause.

Usual errors include 401 for no active session, 403 for access/CSRF, 404 `NOT_FOUND` for a
workspace or session outside the project, 422 validation errors and `PREDICTION_REQUIRED`,
`NOT_A_QUESTION`, `ANSWER_NOT_OFFERED`, 409 `SESSION_BUSY`, `NOTHING_WAITING`, or `NOT_RUNNING`,
and 503 `AGENT_UNAVAILABLE` when no usable model is configured. Project budget/frozen errors may
also refuse a turn or resume. A 202 only starts background work; completion or failure arrives
on the stream.

The stream begins `retry: 3000`. A persisted frame is `event: record`, `id: <seq>`, and
`data: <JSON record>` with `{id, seq, study_id, workspace_id, kind, object_id, object_kind,
version, status, refs, based_on, labels, payload, actor: {kind, user_id, label}, created_at}`.
The sequence is per workspace. `?after=N` replays strictly after N; a valid `Last-Event-ID`
header takes precedence. `event: delta` has no id and its data is the transient agent event
(`type: "message.delta"`, `text` plus the common fields below); it is never persisted or
replayed. Replace accumulated deltas with `message.done.text` when it arrives. `: keep-alive`
is a comment every 15 seconds of silence; `event: session-ended` has `{code}` when access ends.

Agent event payloads share `{v, type, summary, turn_id, role, model}`. Other workspace records
need not have these fields. Render `summary` and preserve unknown `kind`/payload fields:

| Record kind | Payload fields and use |
|---|---|
| `turn.started` | `mode`, `text`, `input_sha256`, `instructions_sha256`, `tools`. |
| `message.done` | `text`, `claim`; complete answer. Live `message.delta` has `text`. |
| `tool.started` | `tool`, `call_id`, `title`, `why`, `labels` (`reads_outcome`, `changes_data`, `decision`), `arguments`, `phase`; some shell calls omit arguments. |
| `tool.finished` | `tool`, `call_id`, `status` (`ran`, `refused`, `withheld`, `failed`), `duration_ms`, `sent_sha256`, `refs`, optionally `result`, `result_sha256`, `discarded`, `execution_status`, `output_status`. Results are disclosure-filtered. |
| `approval.requested` | `call_id`, `tool`, `title`, `why`, `reason`, `arguments`, `labels`; change calls may have `preview`, guided calls may have `question`. `preview` may be null or absent. |
| `approval.requested` for `ask_researcher` | Also `question`, `kind`, `context` (`seen`, `refs`), `options` (`label`, `consequence`, `recommended`), `explanation`, `responses`; `arguments` also carries `safe_default`, `scope`, `blocks`. Submit the exact `call_id` and selected label. |
| `approval.decided` | `call_id`, `tool`, `decision` (`approved`/`rejected`), `elapsed_ms`, optional `prediction`, `response`, `answer`. |
| `turn.finished` | `status`: `done`, `waiting_approval`, `failed`, `cancelled`, `incomplete`, `paused`, or `interrupted`; optional `error`, `reason`, `provider`. |
| `usage` | `calls_started`, `calls`, `requests`, `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `reasoning_effort`, `total_tokens`, `timing`, `spans`, `retries`. |
| `critic.answer_unchecked` | `summary`, `question`, `limitation`; `critic.answer_contradiction` adds `answer`, `text`, `evidence`. A critique itself is an object record with `object_kind: "critic.critique"`, `payload.data` containing `state`, `model`, `dataset_version` and either `reason`, `limitation` or `blind_analysis`, `findings`, `disagreements`, `text` and counts. Refresh progress for critique state. |
| `phase.entered`, `phase.summary` | `summary`, `phase`, `by`, `number`; entered adds `from_phase`, `reason`, and summary adds `text`, `open`, `counts`. Refresh `/data/progress` for current phase, exit conditions and limitations. |

Other records include `ask.answered`, `nudge.fast_approval`, `session.mode_changed`,
`user.message.queued`/`user.message.delivered`, `plan.updated` and seal/disclosure notices.
The data toolkit includes `data_findings`, `data_coverage`, dictionary/role and timing tools,
`data_add_chart`, document/search/intake tools, `data_propose_step`, `data_preview_step`,
`data_approve_step`, `data_reject_step`, feature/pattern/verification tools,
`propose_phase_change`, and sandbox tools; use `tool` and `title`, not a closed list.

Harness observation: a scripted `ask_researcher` produced `approval.requested` with `call_id:
"q1"`, question `What is one row?`, options `one client` (recommended) and `one call`, each
with its consequence, followed by `turn.finished` with `waiting_approval`. Posting a `choose`
decision for `one client` produced `approval.decided` with `decision: "approved"`,
`response: "choose"`, `answer: "one client"`, then tool events, `message.done`, `usage`, and
`turn.finished` with `done`. The critic was unavailable in this run (`critic.answer_unchecked`).
Data-change previews, independent critic results and phase changes above are source-derived,
not observed in this particular run; actual local-stack model execution was not performed.

## Handoff defects fixed at the source

| Where | Field | Meaning |
|---|---|---|
| Dataset split | `n_reserve` | Rows held in reserve. Absent when 0. Exploration, confirmation and reserve add up to the rows. |
| Research ledger and decisions | kind `relative_time`, subject `<column>@<reference>` | The order the researcher typed: `before`, `concurrent`, `after` or `unknown`. |
| Experiment result, protocol specification | `document_artifact_id` | The locked plan document `exp_plan.md`, listed in `artifacts` with kind `protocol`. |
| Plan document | "(computed after the lock)" | Stands where a number is not computed yet. No raw `{{ref:...}}` mark. |
| Design diagnosis, `power` | `label`, `label_rule` | `adequate`, `marginal` or `low`, with the rule. |
| Design diagnosis, `null` | `label`, `label_rule` | `calibrated`, `above_level` or `below_level`, with the rule. |
| Evidence bundle | `claim_rejections` | Claims the researcher rejected, with their words; `accepted` is false. Not counted in `claim_acceptances`. |
| Experiment result, verdict | `claim_acceptance` | A rejection shows `accepted: false`, `by: "user"` and the researcher's words. |
| Stated limits | `item: "unseal"` | The researcher did not open the results and typed why. |

## Stage reports (new routes)

All under `/projects/{project_id}/runs/{run_id}/research-package`, with the access rules of the
research package. `stage` is `hypothesis`, `experiment_design` or `execution`. A stage
appears once an accepted run of it published a story; Execution does not have to be done.

| Route (GET) | Returns |
|---|---|
| `/stories` | `stages[]`: `stage`, `title`, `label`, `choice`, `steps[]` with the count of each kind of item. |
| `/stories/{stage}` | The stage report: `title`, `label`, `choice`, `choice_note`, `steps[]`, `not_drawn[]`. |
| `/stories/{stage}/steps/{step}` | One step of that report. |
| `/stories/{stage}/figures/{file}` | A figure as SVG, PNG or the CSV of its rows. The file names are in `figures[].files`. |
| `/stories/{stage}/tables/{file}` | A table as CSV. The file name is in `tables[].csv`. |
| `/stories/{stage}/report` | One self-contained HTML page. |
| `/stories/{stage}/export` | A zip: `report.html`, `figures/`, `tables/`, `code/`. Audited as a data delivery. |

How to lay a report out without inferring anything:

- A step holds `figures`, `tables`, `code`, `limitations`, `decisions` and `evidence`, in order.
- A figure has `number`, `chart`, `caption`, `shows`, `matters`, `rows_label`, `unit`, `rows` and
  `files`. `not_drawn` gives the reason when there is no drawing; `files` may still hold the CSV.
- `chart` is one of `bar`, `distribution`, `interval`, `curve`, `scatter`, `heatmap`, `flow`,
  `tree`, `diagram`, `table`. It is empty on stories saved earlier.
- `choice` is `assistant` when the assistant picked the figures that carry the steps, else `none`.
  Show `choice_note` either way.
- `label` is set on exploratory runs. Show it on the page.
- `rows_label` says whether the numbers come from exploration or confirmation rows. Execution
  writes no result in a story before the results are unsealed.
- Text is ready to read: no `{{...}}` marks, no record ids.
- The figure, table, report and export routes answer with the file itself, not the JSON envelope.

The stage story artifact (`stage.story/v1`) gained `steps`, `tables`, `code`, `evidence` and
more figure fields, all optional. Old stories still validate.

## Ask Data Formulator (data Workspace)

`POST /projects/{project_id}/workspaces/{workspace_id}/data/ask`, body `{"question": "..."}`
(1 to 4000 characters), write access and CSRF as for the other data routes. A side branch outside
the phases: the answer is kept nowhere and enters no finding, pattern or handoff.

| Field | Meaning |
|---|---|
| `status` | `ok` or `error`. An explorer failure or timeout is `error` with a short `message`, still HTTP 200. |
| `question`, `code`, `rows`, `row_count`, `columns`, `chart`, `refined_goal`, `df_version` | The answer (`ok` only). `rows` holds at most 200 rows. `chart` may be empty. |
| `part` | `all` (every row, outcome column left out) or `exploration` (the exploration rows, with the outcome). |
| `rows_read`, `with_outcome` | How many rows the explorer read, and whether the outcome column was in them. |
| `label` | `khám phá` when the outcome was read; show it beside the answer. Else `null`. |
| `rows_hidden`, `message` | `rows_hidden` (bool, default `false`) is `true` when the answer is the table itself: `row_count` equals `rows_read` and every result column is a column of the table (a copy, a column subset, a reorder, a sort). Then `rows` is `[]` and `message` is "This answer is the table itself; ask for a summary, a grouping or a chart."; `row_count`, `columns` and `chart` stay, `status` stays `ok`. Show the message, not an empty table. A filter, a top N, a grouping or a new column keeps its rows. |
| `explanation` | `string` or `null`: one or two plain-language sentences about the result, in the language of the question, e.g. "Class 2 has the most wines (71); class 3 the fewest (48)." (max 600 chars). Show it under the result. `null` when none was produced (the model call failed or timed out; the answer itself is still `ok`) and always `null` when `rows_hidden` is `true`. Also on every `Step`. |

Errors: 503 `FORMULATOR_OFF` when the explorer is not configured, or no model is (the admin's "explore" model, else the stage model); 409
`NOT_SEALED` or `DATA_REFUSED` when the table cannot be read yet (there are no checks yet).
After the seal each ask is one look at the outcome in the study record. Asking needs no outcome:
after checks run with `outcome: null`, every ask reads every row and every column
(`part: "all"`, `with_outcome: false`, no look). Once an outcome is declared and before the seal,
its column is left out of what the explorer reads.

### Load flow: name, add data, load, ask, seal (all under `.../workspaces/{workspace_id}/data`)

1. Create the Workspace with a name and `kind: data` (existing route).
2. Add data: a dataset version of the project, from the existing dataset routes (upload, import
   from a connection, or an existing version). Before loading, show its schema:
   `GET /schema?dataset_version_id={uuid}` answers `{dataset_version_id, columns: [{name,
   type}], rows, column_count}`; `type` is `integer`, `number`, `boolean`, `datetime` or `text`
   (inferred from the first rows). Never a row. Errors: 404 `NOT_FOUND`, 409
   `DATASET_FILE_MISSING` (file gone from storage: upload again), 409 `PARENT_UNREADABLE`, 422
   `PLATFORM_STORAGE_REQUIRED`.
3. Load: `POST /checks` `{dataset_version_id, outcome: string | null, positive?: string | null}`
   (202, `{id, kind: "checks", status: "queued"}`). The outcome is optional. Same 404/409/422
   errors as the schema, refused before the job starts.
4. Follow the job: `GET /jobs/{job_id}` every second or two, `{id, kind, status, result, error}`.
   `status` is `queued` (checking), `finished` (ready; `result` has `dataset_version`, `findings`,
   `skipped`, `looks`, `recommendation`, `seal`) or `failed` (`error` is the backend's message,
   shown as is; for an unexpected failure only the exception's type name, e.g. `ValueError`).
   404 when the job is unknown. Ask Data Formulator as soon as it is `finished`.
5. Declare the outcome later (needed before the seal): `POST /outcome` `{outcome: column}`
   answers 200 `{dataset_version, outcome}` at once (no job). 409 `DATA_REFUSED` when the column
   is not in the table or another outcome is already declared, or when no checks ran yet.
   Re-running `POST /checks` with the same version and an outcome also declares it, but runs the
   whole suite again; use `/outcome`. It does not set the `positive` class.
6. Seal (optional, later): `POST /seal` (202 job), body `{"method": "none"}`. `method` is
   required and is one of `none`, `random`, `tail_by_order`, `by_time`, `by_group`;
   `fraction` is optional, defaults to `null`, and must be at least 0 and less than 1;
   `columns` is an optional list of strings, default `[]`. A missing or invalid body returns
   422 `VALIDATION_ERROR`. Without a declared outcome it answers 409
   `OUTCOME_REQUIRED` ("Choose the outcome column before sealing...") and starts nothing: show the
   outcome picker in the seal dialog, call `/outcome`, then seal again.

Data routes that load a stored raw version, including `GET /progress`, return 409
`DATASET_FILE_MISSING` with "The file of this dataset version is no longer in storage; upload it
again." if its file is missing. Background jobs report the failure in their job error.

### Threads: keep the questions and ask follow-ups

All under `.../data/threads`; read routes need project read access, mutations need write access and
CSRF. A thread is one line of exploration; a step is one question and its answer. A step may have a
`parent_step_id`: the question is then asked as a follow-up on that step's answer, and several steps
may share one parent (branches). A step without a parent is asked of the Workspace's table.

| Route | Answer |
|---|---|
| `GET /threads` | `[Thread]`, newest first |
| `POST /threads` `{title?: string<=200}` | `Thread` (201); the title defaults to `Thread N` |
| `GET /threads/{thread_id}` | `{thread: Thread, steps: [Step]}`, steps oldest first |
| `PATCH /threads/{thread_id}` `{title}` | `Thread` |
| `DELETE /threads/{thread_id}` | 204; its steps go with it |
| `POST /threads/{thread_id}/ask` `{question: 1..4000, parent_step_id?: uuid}` | `Step` (201) |

`Thread` = `{id, title, created_at, created_by, step_count, last_step_at | null}`.
`Step` = `{id, thread_id, parent_step_id | null, question, status, message | null, code | null,
rows (<=200), rows_hidden (bool), row_count | null, columns, chart | null, refined_goal | null, explanation | null, part, rows_read,
with_outcome, label, df_version | null, created_at, created_by}`, with the meaning of the fields of
`/ask` above. An explorer failure or timeout is still a stored step (HTTP 201) with `status`
`error` and a short `message`; it cannot be followed up (409 `PARENT_NOT_ANSWERED`). A thread or step
that is not in the Workspace of the path is 404. Each ask, a follow-up too, reads the table again
under the seal's rules, so after the seal it is one more look at the outcome. Errors as for `/ask`
(503 `FORMULATOR_OFF`, 409 `NOT_SEALED` / `DATA_REFUSED`). The model's key and Data Formulator's
dialog (kept only to ask follow-ups) are never returned. `POST /ask` stays as it is, stateless.

## Project Explore (Data Formulator over the project's library)

Data Formulator moves out of the data Workspace into a page of the project. An analysis **session**
holds the loaded data (one to five dataset versions, or none yet) and its questions directly: there
is no thread. Each question is a step; a step with a `parent_step_id` follows up on that step's
answer, and several steps may share a parent, so the steps of a session form a tree. All routes
are under `/api/v1/projects/{project_id}/explore`. Reading (sources, sessions) needs a member who
may preview datasets (a Reviewer is refused with 403 `DATASET_ACCESS_DENIED` while the project
hides data from reviewers); creating, renaming, deleting and asking need the role that may
contribute (Project Manager or Researcher) and CSRF. The workspace routes `/data/ask` and
`/data/threads` still work, but the frontend should stop using them. All `.../explore/threads`
routes are gone.

| Route | Answer |
|---|---|
| `GET /sources` | `[Source]`: every platform-stored dataset version, latest first within a dataset |
| `GET /sessions` | `[Session]`, the most recently active first |
| `POST /sessions` `{title?: string<=200, dataset_version_ids?: [uuid] (0..5, distinct)}` | `Session` (201); may start empty; title defaults to `Session N` |
| `GET /sessions/{session_id}` | `{session: Session, steps: [Step]}`, steps oldest first; build the tree from `parent_step_id` |
| `PATCH /sessions/{session_id}` `{title?, dataset_version_ids?}` | `Session`; changing the data keeps the steps, and each keeps the tables it read |
| `DELETE /sessions/{session_id}` | 204; its steps go with it |
| `POST /sessions/{session_id}/ask` `{question: 1..4000, parent_step_id?: uuid}` | `Step` (201); reads the session's data as it is now |

`Session` = `{id, title, created_at, created_by, last_activity_at, dataset_version_ids: [uuid],
step_count}` (`last_activity_at`: the later of the session and its last step).
An ask in a session with no data is 409 `SESSION_HAS_NO_DATA`: load versions with the session's
PATCH first. A `parent_step_id` that is not a step of this session is 404 `NOT_FOUND`; one that is
an error step is 409 `PARENT_NOT_ANSWERED`. Threads that existed before this change were each
turned into a session (title and data kept) with their steps.

`Source` = `{dataset_id, dataset_name, version_id, version_label, rows, columns (count),
source_kind (raw|intake|published), readable (bool), reason | null, sealed_in: [{workspace_id,
workspace_name}]}`. `reason` when not readable: `DATASET_FILE_MISSING` (raw file gone from storage)
or `PARENT_UNREADABLE` (an intake whose raw file, or a published version whose file, is gone).
For a package, `Source` additionally has `layout: "package"` and `resources: [{name, role, row_count}]` (non-tabular resources have a null row count). `readable` is false with `DATASET_FILE_MISSING` if any tabular resource is missing.

Versions kept on a runner (not on the platform) are not listed. An upload gives a raw version and
its intake: both are sources.

For a package, `GET /sessions/{session_id}/data` returns one item per tabular resource: `{dataset_version_id, dataset_name, table, row_count, part, columns: [{name, dtype, hidden}], preview}`. Table names are unique slugs of resource names across the session; non-tabular aside files are skipped. Missing files yield an item with `error: "DATASET_FILE_MISSING"` instead of preview fields. Ask and analyze read the same tables; explanations and insights use the saved results. A session still accepts up to five versions, with a maximum of ten total tables (409 `TOO_MANY_TABLES`). A sealed package is refused with 409 `PACKAGE_SEALED_UNSUPPORTED`.

`Step` = the Workspace step (`id, session_id, parent_step_id | null, question, status (ok|error),
message | null, code | null, rows (<=200), rows_hidden, row_count | null, columns, chart | null,
refined_goal | null, explanation | null, part, rows_read, with_outcome, label, df_version | null,
created_at, created_by`) plus `tables: [{dataset_version_id, name, part, rows_read, with_outcome}]`,
what each table read. `name` is the table name the code of the answer uses (from the dataset's
name). At the step level `part` is `exploration` when any table was, `rows_read` is the sum and
`with_outcome` is true when any table carried an outcome. A follow-up (`parent_step_id`) and
branches work as in the Workspace; a failed or timed-out explorer is a stored step with `status`
`error` (HTTP 201) that cannot be followed up. Data Formulator's dialog and the model's key are
never returned. An answer that is only a table read shown again has `rows: []` and `rows_hidden:
true`.

What a question may read (the seal is never weakened):

- a version sealed in no data Workspace: every row and column, `part: "all"`, no Look (an outcome
  column that a Workspace declared for it before sealing is left out);
- a version sealed in exactly one data Workspace: that Workspace's exploration rows only
  (`part: "exploration"`), with the outcome (`with_outcome: true`, `label: "khám phá"`); each read
  is a Look (check `explore_project`) in that Workspace's study record;
- a version sealed in several Workspaces: 409 `SEALED_IN_SEVERAL`, the message names the
  Workspaces. Nothing is read. Tell the user to explore inside one of them or pick another version.

Errors: 404 `NOT_FOUND` (session, step or version not in this project), 403, 409 `SESSION_HAS_NO_DATA`,
`DATASET_FILE_MISSING` / `PARENT_UNREADABLE` / `SEALED_IN_SEVERAL` / `PARENT_NOT_ANSWERED`, 422
(more than five or repeated versions; a version not stored on the platform: 422
`PLATFORM_STORAGE_REQUIRED`), 503 `FORMULATOR_OFF`.

## Explore model (admin, Models & Providers)

Data Formulator (project Explore and the workspace ask) has its own model connection, the role
`explore`, shown next to "Stage model" and "Review model". Its usage and rate limits are apart from
the research stages. Same routes and shapes as `stage` / `review` (platform admin; PUT and POST need
the CSRF header and a recent sign-in):

| Route | Notes |
| --- | --- |
| `GET /api/v1/admin/models` | `{stage, review, explore}`, each a profile or `null` (`explore: null` = not configured; the other two are unchanged). |
| `PUT /api/v1/admin/models/explore` | Body `{provider: "openai_compatible", base_url, model, api_key?, extra?}`; answers the profile (`provider, base_url, model, extra, has_api_key, credential_version, credential_state, updated_at`). A new `api_key` is a new key version. `explore` may use the same model as stage or review (no "must differ" rule). |
| `POST /api/v1/admin/models/explore/test` | Body `{base_url?, model?, api_key?}`; answers `{ok, latency_ms, message}`. |
| `GET /api/v1/admin/models/explore/credentials`, `POST .../explore/credentials/revoke` | Key history (no values) and revoke. |

Project Explore and the Workspace ask (its model gateway calls too) use this model when it is saved
(with a key in force); otherwise they fall back to the server's data-agent model, then the stage
model. Research runs never need `explore`.

## Workspaces, Runs and links (new routes)

All under `/api/v1/projects/{project_id}`. Reading needs the project; writing needs a member who
contributes. Every answer has the usual `{success, data}` envelope.

### The model the screens follow

- A **module** is a kind of Workspace: `data` (Dataset Workspace), `question` (Hypothesis),
  `design` (Experiment Design), `execution`. Show the modules as the main sections.
- A **Workspace** is one research line in a module ("Chuẩn bị dữ liệu Bank"). It keeps what must
  outlive one sitting: its data files, its seal, its recipe, its decisions, its history.
- A **Run** is one piece of work in a Workspace: the exact versions it read (with their hashes)
  and what it made. A finished Run never changes; a correction is a new Run.
- A **link** hands a finished Run's output to another module, after a Project Manager approves
  it and its requester accepts.

### Screens and their routes

| Screen | Route |
|---|---|
| Project by module | `GET /modules`: each module, its Workspaces, their Run count, open Run and five latest Runs as `summary` (`reads` → `made`) |
| Project history | `GET /history?brief=true`: every Run, latest first, as `summary` plus `workspace`; without `brief`, full items |
| A Workspace's Runs | `GET /workspaces/{w}/runs` (full items) |
| One Run | `GET /workspaces/{w}/runs/{run_id}?after=&limit=`: the item, its records a page at a time (`next_after`), live outputs and metrics while it runs |
| Start a Run (preview) | `POST /workspaces/{w}/runs/preview`, same body as starting; writes nothing |
| Start a Run | `POST /workspaces/{w}/runs` |
| Finish a Run | `POST /workspaces/{w}/runs/{run_id}/finish` `{status, reason}`; `reason` is required unless `completed` |
| PM inbox | `GET /links?for_me=decide` (submitted requests, managers only) |
| My answers to give | `GET /links?for_me=answer` (my approved requests) |
| One link | `GET /links/{id}`: every version of it, each item's `current_status` |

### Starting a Run

```json
{
  "title": "Chuẩn bị dữ liệu Clinic",
  "purpose": "why, in the researcher's words",
  "inputs": [
    {"dataset_version_id": "…", "role": "primary"},
    {"dataset_version_id": "…", "role": "stack"},
    {"dataset_version_id": "…", "role": "lookup", "key": "patient_id"}
  ],
  "aim": "explore | predict_or_test | describe | prepare_for_others",
  "outcome": "y",
  "until": "intake | understand | survey | diagnose | treat | explore | verify | handoff",
  "mode": "guided | together | auto"
}
```

- `inputs`, `aim`, `until` belong to a `data` Workspace. Other modules take their inputs through
  links (422 `NOT_A_DATA_WORKSPACE`).
- Roles: one `primary` table; `stack` files have the same columns and add rows (a `source_file`
  column names each row's file); `lookup` tables add columns by `key`.
- The files are fixed when the Workspace opens. A later Run sends the same `inputs` or none
  (409 `INPUTS_FIXED`, 409 `INPUT_NOT_IN_WORKSPACE`).
- Show the preview before starting. `combination.parts` gives each file's rows and, for a lookup,
  `matched_rows`, `unmatched_rows`, `columns_added`. A combination that would change the data is
  refused with 422 `INPUTS_DO_NOT_COMBINE` and `error.reason`: `stack_columns_differ`,
  `stack_types_differ`, `source_column_taken`, `lookup_key_missing`, `lookup_key_not_unique`,
  `column_clash`.
- Other refusals: `AIM_REQUIRED`, `INPUT_REQUIRED`, `ONE_PRIMARY`, `KEY_REQUIRED`, `INPUT_TWICE`,
  `UNKNOWN_PHASE`, `VERSION_NOT_OPENABLE`, `RUN_OPEN`.
- The answer is the Run plus `work`: `opened`, `checks_job_id`, `session_id`, `turn_id`. With
  `until`, the agent works in that session; follow the Workspace stream and answer its cards as
  for any turn. Without `until`, no agent runs.
- If a step fails after the Run opened, the Run ends `failed` with `reason` (the error code
  first) and the error is returned.

### A Run item

`number`, `title`, `purpose`, `trigger` (`user`, `turn`, `link`, `publish`), `status` (`running`,
`completed`, `failed`, `stopped`, `abandoned`), `reason`, `started_at/by`, `finished_at/by`,
`datasets` (each `dataset_name`, `kind`, `number`, `sha256`, `output_sha256`, `rows`, `role`, and
for the primary of a data Workspace its `revision`), `datasets_at_end`, `plan` (`until`, `aim`,
`outcome`, `mode`, `combination`), `inputs` (pins), `lineage`, `conditions` (a PM's conditions
that bind it), `environment`, `outputs` (`objects`, `published_datasets`), `metrics`.

A publication made with no Run open gets its own Run (`trigger: publish`), already completed, so
it can be linked at once.

### Notices

`link_requested`, `link_decided`, `link_answered` carry `workspace_id` (the source Workspace) and
`subject_id` (the link's id): open `/links/{subject_id}`. `note` holds the state and reason.
`decision.self_approved` is true when a manager approved their own request: show it.

`design_submitted` (to the Project Managers, `note` is the design's title) and `design_decided` (to
who submitted it, `note` is `approved` or `returned: <reason>`) carry `workspace_id` (the design
Workspace) and `subject_id` (the design's id). `GET /workspaces/{w}/design/reviews` lists the
submitted designs across Runs, with `can_approve` for the caller.

### Activity

`GET /projects/{p}/activity` also lists the steps of the stages: `stage_run.*`, `handoff.*` and
`design.*`, all in the category `research`. Their `resource` has `type` `stage_run`, `handoff` or
`design`, with the `stage`, `workspace_id` and `run_id` to open it by.

### The critic's check of an answer

An answer of fact goes back to the agent at once; the independent critic checks it in the
background, in the data Workspace (against its documents and the library's findings) and in the
question Workspace (against the project's documents and the pinned data handoff) alike, with the
same records (the question Workspace's registry: `GET /workspaces/{w}/question/evidence`).
`ask.resolved` now carries the researcher's `answer`. Show its state from the Workspace stream: `critic.answer_checking` (under way, with
`check_id`), then `critic.answer_checked`, `critic.answer_contradiction` (with `text` and
`evidence`) or `critic.answer_check_failed`; `critic.answer_unchecked` when no independent critic
exists. Each record's `summary` is the sentence to show. The researcher's answer is never
changed; a contradiction makes the agent ask again in new words.
The critic's check is its own turn in the same stream: its `turn.started`, tool and
`turn.finished` records carry `role: "critic"` and their own `turn_id`. Group them under the
answer they check, not as a turn of the assistant.

The Evidence Registry (`GET /workspaces/{w}/data/evidence?type=&verification=&stale=`) backs
"Xem bằng chứng": each entry has `claim`, `type`, `source`, `method`, `version`,
`verification`, `limitation`, `stale`, `values` and `warnings`; `counts` covers every entry.

## Finish DSW and HWS with a handoff

**HWS.** Every HWS Run ends with the independent review; there is no flag. The review starts by
itself in the background when the Workspace enters its last phase (Critique), and the assistant
waits for it before the handoff. `POST /question/critique` runs it on demand, within a budget of
rounds per Run (`WORKSPACE_FINAL_REVIEW_MAX_ROUNDS`, default `3`; outside a Run it has no round
limit). A round after the first runs only on work that changed since the last review (a question
or hypothesis revised or added, or a last round that did not end): otherwise `409
REVIEW_UNCHANGED`; a spent budget answers `409 REVIEW_LIMIT`. Both say what to do instead. The handoff
is published one way only: `POST /workspaces/{w}/runs/{run_id}/finish` with
`status: "completed"`. `POST /question/handoff` is gone; `GET /question/handoff` still previews the
document. A review that is `not_independent` (no critic model, or the assistant's own) lets the
Run complete, carried as a limitation.

The review is blind first: the critic reads the brief, the documents and its own literature
searches, and its analysis is committed as a `question.blindreview` object before it reads the
assistant's work. Show, from `/question/progress` (the Critique phase's `objections`) or the
critique object:

- each finding's `check` (`support`, `chain`, `refutable`, `confounder`, `claim`, `measure`,
  `feasible`, `other`, and two code counts: `missed_study`, `screening`), `severity`, `blocking`
  (absent means true), `clear_when`, `evidence` (the ids it rests on), `by` (absent: the critic;
  `code`: a fact code counted) and `code` (what code's own check found);
- `status: "rejected"` with `rejected_why` for a finding code rejected (it cites nothing on the
  record): show it struck through, never as work;
- the critique's `agreement` (`n`, `agreed`, `kappa`, `disagreed`): the critic's blind screening
  of a sample of the review's papers against the review's decisions.

Only open, blocking, unanswered findings stop the completion (`REVIEW_RECHECK_REQUIRED`,
`REVIEW_BLOCKED`); every other finding is carried as a limitation.

**DSW.** The critic runs by itself from Explore and Verify gates on it, as before. A DSW Run may
complete with `handoff: true` and `revision`; the publication route still works inside a Run.

- Read `pending_rechecks` and `open_blockers` from the Workspace `/data/progress` or `/question/progress`. Show proposed blockers awaiting evidence separately from confirmed blockers requiring a fix. The assistant can read the report and record an evidence-backed recheck. Findings dismissed with evidence need no change. Nonblocking findings stay in the report.
- Use `restatement` for a guided-mode summary or to record what changed after the independent review. The server returns `REVIEW_REQUIRED`, `REVIEW_RECHECK_REQUIRED`, `REVIEW_BLOCKED` or `REPAIRS_REQUIRED` when the corresponding condition remains open.
- Use `outputs.products[]` for the versioned handoff reference and hash in both workspaces. DSW additionally returns `outputs.published_datasets`. Retry the same completion request to read the saved result. Use the existing Link action to send the finished product for approval.

### HWS literature

Every paper a search finds is kept on the record (`question.searchrun` `records`) and has a
status: `included`, `excluded` or `not_screened`. The Literature phase's `prisma` adds
`not_screened`. The agent reads papers page by page (`question_read_papers`) and screens them in
batches (`question_screen`, which replaces `question_add_source`); a card names the paper it was
made from (`paper`).

## Explore Workspace (new routes)

A Workspace of kind `explore` (`POST /workspaces` `{kind: "explore", name}`) asks questions of a
version a data Workspace published. Pin that version's `data.handoff` object as an input
(`POST /workspaces/{w}/inputs`), then ask. All under `/api/v1/projects/{project_id}`.

| Route | Returns |
|---|---|
| `POST /workspaces/{w}/explore/cells` `{question, input_id?, parent_cell_id?}` | The new cell. `parent_cell_id` asks a follow-up of that cell, answered or not (a failed cell is followed with its error). |
| `GET /workspaces/{w}/explore/cells` | Every cell, newest first. |
| `GET /workspaces/{w}/explore/cells/{cell_id}` | One cell. |

Refusals: 409 `EXPLORE_NO_INPUT` (nothing pinned), 422 `EXPLORE_INPUT_REQUIRED` (several inputs:
send `input_id`), 409 `WRONG_WORKSPACE_KIND`, 503 `EXPLORER_OFF` or `EXPLORE_SANDBOX_OFF`. A failure after the question
reached the explorer is a cell with `status: "error"`, answered with 200.

A cell holds:

- `status` (`ok` or `error`), `question`, `parent_cell_id`, `input_id`, `dataset_version_id`,
  `language`, `created_at`.
- `result`: `columns`, `rows` (at most 500) and `rows_total`. Every number was computed by the
  Platform's own re-run of the code, never by the model.
- `code`, `output_variable`: the code that ran.
- `effects`: what the code did to the data. `effects[]` items have `kind` (`rows_dropped` or
  `cells_blanked`), `line`, `code`, counts, `marks` (values only the dropped rows hold) and
  `sample` (dropped rows the researcher may open). Also `grain`, `support` (`agrees`: the `n` the
  code wrote matches the rows counted again) and `limits`.
- `reading`: `summary` `{key, params, text}`, `flags` and `flag_notes[]` `{key, params, text}`,
  `small` (small groups), `x`, `y`, `n_column`.
- `chart` (Vega-Lite) and `chart_problems` (empty when the chart keeps the honesty rules).
- `model_saw`, `usage` (model calls and tokens of this question). The dialog with the model
  stays on the record for follow-ups and is not sent.
- `findings_here[]` `{finding_id, kind, column, limitation, statistic {name, value}, rows,
  readings, text, ask_again?}`: what the data Workspace found on a column this code reads and
  published undecided (from the version's label). Show them beside the answer: the code read the
  column as it is. A code (`end_code`, `missing_word`, `zero_at_end`) carries `ask_again`
  `{missing_values}`: the body to add to `POST .../explore/cells` (with `parent_cell_id`) for a
  button "ask again with these as missing".
- On error: `error_key`, `error_params`, `error_text`.

Every `text` is in the project's language (`general.language`, English by default); keys and
params are the same in every language. `shown_language` names the language of the texts.

### The loop with the data Workspace

| Route | Returns |
|---|---|
| `POST /workspaces/{w}/explore/cells` also takes `missing_values[]` and `keep_values[]`, each `{column, values[]}` | Ask again treating those values as missing, or keeping them (the buttons of an open issue). The cell keeps them in `asked_with`. |
| `POST /workspaces/{w}/explore/cells/{cell_id}/issues` `{effect_index, message}` | 201 with the data issue `{object_id, status, message, evidence, seen_in, sent}`. It goes to the data Workspace that published the version as a request of kind `data_issue`, with `evidence` `{column, values, counts, rows, effect_kind, code_line, dataset_version_id}`. The same column and values while the first is open are counted on it: 200, `sent: false`, `seen_in` grows. |
| `GET /workspaces/{w}/explore/issues` | The data issues this Workspace sent that are still open. |
| `POST /workspaces/{w}/explore/inputs/{input_id}/advance` | Pins the newest version the data Workspace handed on in place of the input and runs every cell that read it again, without the model: `{input_id, version, cells[], skipped[]}`. |

- `effect_index` points into `effects.effects[]`. Only `rows_dropped` with `marks` and
  `cells_blanked` can be reported: else 422 `EXPLORE_EFFECT_NOT_REPORTABLE`.
- Every cell now carries `issues_here[]` `{object_id, status, column, values, rows, seen_in, text}`:
  open data issues on the version it read, whose column its code names and whose values it does
  not handle. Show their buttons "ask again, treat as missing" and "ask again, keep them".
- A cell run again has `version` 2 or more, `replayed_from` `{version, dataset_version_id}` and
  `diff` `{answer_changed, rows_read, effects_change[] {kind, column, before, after, text},
  data_changed, text}`. The list shows each cell once, at its newest version.
- The data Workspace sees the issue among its requests (`data_issue`, with a `preview`
  `{key: "data_issue.preview", params}`) and approves or rejects it as any request; a rejected
  issue reaches no cell any more.
- Refusals: 409 `EXPLORE_INPUT_CURRENT` (no newer version), 403 `DATA_USE_DENIED` before the
  model is asked when the project may no longer use the dataset.

### Sealed versions, the confirmation part, nominations

A version published after the data Workspace sealed its data carries `source_details.seal_part`
`{seal_id, rows, confirmation_rows, exploration_digest, split_duplicate_groups}`: the part of
each row, followed from its parent row and stored beside the table. Explore reads only its
exploration rows until the confirmation part is opened.

| Route | Returns |
|---|---|
| `POST /workspaces/{w}/explore/inputs/{input_id}/open-confirmation` `{reason}` | 201 `{seal_id, dataset_version_id}`. The reason (any, not empty) is kept in the Study Record for good; it cannot be closed again. |
| `POST /workspaces/{w}/explore/nominations` `{cell_ids[], statement, target_workspace_id, message}` | 201 with the nomination and its `link_id`: a link to a `question` Workspace that a manager approves and the requester accepts, as every link. |

- Every cell carries `part` and `part_text`: `exploration` (the exploration rows of a sealed
  version), `all_opened` (every row, the confirmation part opened), `all_unsealed`, or
  `all_untraced` (every row of a sealed version whose part cannot be traced: published before
  the part was written, or a part that no longer matches its record; read, never refused). Each
  question and each cell run again is one look (`explore.look` in the stream).
- A nomination holds `statement`, `claim_level: "exploratory"` (never "confirmed"), `looks`
  (the looks taken at the same content), `confirmation` (`sealed`, `opened`, `untraced` or
  `unsealed`) and
  `cells[]` with each `question`, `summary`, `part`, `looks` and `correction`: Benjamini-Hochberg
  `{method, m, column, p_values, adjusted, label: "corrected"}` when the result has a p value
  column, else `{method: null, m, label: "uncorrected"}`. The link's item preview shows the
  statement, the claim level, the looks, the confirmation state and each cell's correction label.
- Refusals: 422 `REASON_REQUIRED` (an empty reason), 409 `ALREADY_OPENED`, 409
  `EXPLORE_NOT_SEALED`, 422 `EXPLORE_CELL_NOT_ANSWERED`. A sealed version is never refused for
  its seal: `EXPLORE_SEALED_VERSION` and `EXPLORE_SEAL_BROKEN` are gone.

## Execution Workspace (new routes)

Experimental Design locks one design per hypothesis; the hypotheses of one input are a family.
Execution carries out the whole family as it was locked, reads it by the family's rules and packs
the research package of the four Workspaces. All under `/api/v1/projects/{project_id}`.

### From Experimental Design

| Route | Returns |
|---|---|
| `POST /workspaces/{design_ws}/design/families/{family_key}/hand-on` | 201 `{id, version, kind: "design.handed", family_key, combine, clean_sha256, sealed, members[]}`: the locked family as one object. A design not part of a family hands on alone: use its design id as `family_key`. |

Refusals: 409 `NOT_LOCKED` (a member not approved), `LOCK_BROKEN` (a Protocol no longer matches
its lock hash), `RUN_FUNCTION_CHANGED`, `FAMILY_INCOMPLETE` (a primary hypothesis with no locked
design), `FAMILY_DATA_DIFFERS` (members locked on different data versions). Then finish the Run
and send a link to an Execution Workspace (`POST /links`) as for every Workspace: the item's
`preview` lists the members (`member`, `title`, `level`, `primary`, `lock_hash`).

The design input now takes a question without a hypothesis: a `hypotheses[]` item with
`kind: "question"`, no `prediction` or `falsification`, and `answered_when` (what answers it).
A hypothesis keeps `kind: "hypothesis"` (the default) with both.

### The Execution Workspace

`POST /workspaces` `{kind: "execution", name}`; the accepted link pins the family. Accepting
starts nothing. `POST /workspaces/{w}/runs` `{title, handoff_link_id}` starts the Run that
carries out the family of that link, and everything below is read and written with
`?run_id=<that Run>`. A family has one Run at a time and none after a completed one: 409
`FAMILY_HAS_RUN`; 409 `HANDOFF_UNAVAILABLE` when the link is not accepted or its family no longer
pinned. After a stopped Run a new one starts empty, and its seal says `opened_before`. Phases (on
`GET /workspaces/{w}/phases`): `receive`, `run`, `confirm` (not applicable when no member
confirms), `read`, `package`.

The Run goes on by itself. Starting it starts the development runs; once they end
the assistant looks into them; opening the seal runs the confirmations, reads the family, and
asks the assistant to analyse and draft; an independent review reads the drafts and the
assistant takes up its points; a second review reads the conclusions. The phases move on as the
record holds: there is no card to approve a move. What is left to the researcher, and needs a
button: open the seal (with the reason), approve a deviation, write a conclusion per hypothesis,
assemble the package. The `runs` and `read` routes stay, for a run that failed. In `guided` mode
(`agent.mode` of the configuration) nothing of this starts by itself: see "Held steps" below.

Held steps. In `guided` mode no work starts by itself in any Workspace: the Execution steps, the
question's final review, the data critique, the assistant's repair of a failed dry run. Each is
recorded once as `workspace.ready` (`key`, `summary`); `GET /workspaces/{w}/ready` lists those
still waiting (key to summary) and `POST /workspaces/{w}/continue` with `{"key"}` starts one
(`workspace.continued`; 409 `NOTHING_READY` when none waits under the key).

One mode. A Workspace has one mode, `agent.mode` of its configuration: every session's `mode`
shows it, `POST .../sessions` with a `mode` and `POST .../sessions/{s}/mode` publish it as the
Workspace's own, and a mode changed in the configuration reaches running turns at once.

In every Workspace with an open Run the agent may propose a lasting change of the Workspace's
configuration with `propose_setting`: a question card (`setting`, `reason`, `evidence`, `options`
each with `label`, `value`, `consequence`, `recommended`) answered as any question. Only `choose`
publishes the next version of the Workspace's configuration, under the researcher's name; the
outcome is recorded as `configuration.proposed`.

| Route | Returns |
|---|---|
| `GET /workspaces/{w}/execution` | `{family, data_readable, runs[], seal, seal_warnings[], deviations[], reading, conclusions, drafts, analyses[], requests[], reviews[], asked[], package}`. A run with `fork` is an analysis locked beside the main one. `seal_warnings[]`: `{design, text}`, what the sealed rows cannot show, known once the development runs end: show it beside the button that opens the seal. `drafts`: the assistant's draft per hypothesis, never the researcher's conclusion. `analyses[]`: the assistant's own, always `exploration`, with `result` or `failure` and `reproduced`. `requests[]`: what it asked of the design or data Workspace. `reviews[]`: each independent review `{state, stage, model, points[]}`, `stage` being what it read (`drafts`, `conclusions`); a point is `{id, on, text, evidence, taken_up_by[]}`, open while `taken_up_by` is empty. `asked[]`: the turns the platform asked of the assistant (`moment`: `developed`, `failed`, `read`, `reviewed`; `turn_id`, `session_id`): the text of such a turn starts with `[platform]`, so do not show it as the researcher's words. An analysis may hold `result.tables[]`: `{title, columns, rows[], x?, y?}`, a curve to draw when it names `x` and `y` (each row carries `n`). `family`: `object_id`, `version`, `key`, `combine`, `data`, `members[]`, `confirms[]` (design ids that confirm on the sealed rows), `parts` (per design: `development`, and `sealed` for a confirmation). Before a link: `{family: null, note}`. |
| `POST /workspaces/{w}/execution/runs` `{part, designs?}` | 202 `{started[]}`. `part` is `development` (default) or `sealed`; empty `designs` means every design that runs this part. The designs run in parallel; a frozen result is never run again (an empty `started`). A `running` run carries its `deadline`: past it with no end, it shows `interrupted` and may be started again. |
| `POST /workspaces/{w}/execution/seal` `{reason}` | The opening `{seal_id, designs, reason, opened_before}`; then every confirmation runs on the sealed rows. Once per family. |
| `POST /workspaces/{w}/execution/deviations` `{design, what, why, changes_test}` | 201 the deviation, with `after_results` read from the record (not asked). |
| `POST /workspaces/{w}/execution/read` | The reading, frozen: `{readings[], forks[], not_computed[], results}`, once every run and fork run is in. `forks[]` says whether the main conclusion `holds`. A reading carries `units` (independent units scored on the sealed rows), `fragile[]` (locked analyses that reach another conclusion: show both) and `notes[]` (what limits this result). |
| `POST /workspaces/{w}/execution/conclusions` `{member, text}` | 201 the researcher's conclusion for one hypothesis. |
| `POST /workspaces/{w}/execution/package` `{title}` | 201 `{object_id, version, stale[], sha256, files[]}`. When the conclusions were not reviewed yet, the reviewer reads them first, so it can take minutes. |
| `GET /workspaces/{w}/execution/package/contents` | The contents of the research package as data (below): the assembled package's (`assembled: true`), or before it what the four Workspaces hold so far (`assembled: false`). 404 before a link. |
| `GET /workspaces/{w}/execution/package.zip` | The research package: `contents.json` (the same contents), `figures/{design}/{id}.csv` and `tables/{design}/{id}.csv` (the rows of each one delivered), `analyses/{n}-{i}.csv` (the tables of an analysis beside the plan), `promises.csv`, `report.md`, `readings.json`, `deviations.json`, `results/`, `plans/`, `forks/`, `analyses/`, `protocols/`, `code/`, `products.json`, `ro-crate-metadata.json`, `SHA256SUMS`, `verify.py` (rechecks the package without LOGOS). No row of data: the data are named by hash. |

- A run in `runs[]`: `{design, part, status, job_id}`; `status` is `running`, `done` or
  `interrupted` (started before a restart: start it again). A done run holds `failure` (a sentence
  to show, or null), `result` (`items[]` each `{key, kind, metric, evidence, compared, reference,
  label}`, `not_computed[]`), `result_sha256`, `check` (`status`: `passed`, `failed`, `mismatch`,
  `leak`; `problems[]`), `environment`, `seconds`, `at`.
- A reading: `{design, member, part, key, item, level, reasons[], decision, why_no_conclusion}`.
  `level` is `confirmation`, `exploration` (a lead: say so) or `not_usable`; `reasons` say why.
  `decision`: `conclusion` (`better_meaningful`, `better_size_unclear`, `equivalent`, `worse`,
  `inconclusive`), `text`, `interval`, `estimate`, `p`, `p_adjusted`, `alpha`, `adjusted_by`,
  `read_with`. Show the interval beside the conclusion; the conclusion follows the adjusted tests.
  `sensitivity` (a difference read against a margin only, else null): `{true_difference, se,
  alpha, power, type_s, exaggeration, note}`, what the design could have seen if the true
  difference were the margin. Show it beside a significant result: a low `power` with a large
  `exaggeration` says the estimate likely overstates the effect.
- The package contents (`schema: logos.research-package.contents/1`) hold values, closed keys
  and numbers, never a sentence written for a screen: the words and the language are the front
  end's. Texts the Workspaces wrote (a question, a reason, a quote) are carried as written, with
  the platform's ids replaced by the names the contents give (`paper 2`, `gap 1`,
  `hypothesis 1`) or removed. A section that is missing has `state: not_delivered` and `why`
  (`typed_in`: a question typed in by hand has no literature; `not_published`: the data version
  has no hand-off; `changed`: a document no longer matches the hash it was handed on with).
  - `question`: the question Workspace's hand-off: `question`, `hypotheses[]` (with `grounds`
    naming papers), `papers[]` (`kept`, `why`, `quote`, `quote_checked`, `stance`,
    `risk_of_bias`), `gaps[]`, `search` (queries, counts), `considered[]`, `review`, `ethics`,
    `limitations`.
  - `data`: what the plan read (`rows`, `outcome`, `columns`, `sealed`) and the data hand-off:
    `quality`, `readiness`, `dictionary`, `constraints`, `cleaning[]` (each approved step with its
    `reason` and whether a person reviewed it), `decisions`, `limitations`, `findings`.
  - `designs[]`: each locked plan: `estimand`, `rule` (`smallest_difference` and its basis),
    `validation`, `configs[]`, `choices[]` with what was ruled out, `variables`, `readings`
    (the sentence prepared for each conclusion), `rivals`, `if_then`, `forks`, `diagnosis`,
    `sample_size`, `leakage`, `plan_review`, `guidelines`.
  - `results[]`: each tested result with `estimate`, `low`, `high`, `conclusion`, `plan_says`
    (the plan's prepared sentence for it), `level` and `level_reasons`, `p`, `p_adjusted`,
    `units`, `fragile`, `sensitivity`. `loss_only` of a reading (`reading.readings[]`): no gain of
    the margin could exist on these rows, so show no power for a gain.
  - `figures[]` and `tables[]`: each one the plan promised, `{design, id, key, title, state,
    rows[], references[]}` or `{state: not_delivered, why, detail}`. `key` says how to draw it
    (`flow`, `effect`, `folds`, `configs`, `robustness`, `pr_curve`, `roc_curve`, `calibration`,
    `decision_curve`, `residuals`, `forecast`, `groups`, `describe`, `balance`, `clusters`);
    every row carries `part` (`development`, `sealed`). `references[]` are lines to draw (zero,
    the smallest difference, the share of cases, the diagonal). Counts are aggregates over at
    least the disclosure minimum; a smaller count is null.
  - `promises[]`: everything the plan promised (figures, tables, forks, secondary metrics,
    testable rivals, subgroups) with `state` `delivered`, `not_delivered` or `not_applicable`,
    `where` and `why` (`not_applicable`: `same_as_the_main_analysis` or `nothing_to_read`).
    Show what was not delivered: it is part of the result.
  - `explorations`: every analysis beside the plan with `part`, `after_the_reading`, `planned`,
    `items[]`, `tables[]` and `counts` by each of these; always `level: exploration`.
  - `literature[]`: a result set beside a paper the question kept: `{member, paper, title, doi,
    quote, relation, why}`, `relation` being `agrees`, `differs`, `extends` or `not_comparable`.
  - `reporting[]`: what the study's reporting guidelines ask, read by code: `{topic, asked_by
    (guideline to item), state, where}`, `state` being `held` or `missing`. `held` says the
    package has it, not that it is well said.
  - `deviations`, `seal`, `reviews[]` (as above), `drafts`, `conclusions`, `limitations[]` (`source`: plan,
    data, dry_run, diagnosis, sample_size, level, request, review, question), `trace` (ids and
    hashes of every product and run).
- A package's `stale[]` names the products that changed after the package (a newer design
  version): show it as a warning, never hide it.
- Refusals: 409 `NO_FAMILY`, `SEAL_CLOSED` (a sealed run before the opening), `NOT_A_CONFIRMATION`,
  `NOTHING_TO_CONFIRM`, `NOT_READY` (a confirmation has not run on its development rows with its
  code check passed), `RUNS_OPEN` (read before every result is in), `NOT_READ` (a conclusion or a
  package before the reading), 404 `NOT_FOUND` (an unknown design or hypothesis), 409
  `WRONG_WORKSPACE_KIND`.
- A seal opened here is spent for the project: a later design on the same data sees EX-ED-07
  and may only explore.
- The assistant (`POST /workspaces/{w}/sessions`, as in every Workspace) reads the family and its
  reading, analyses beside the plan, drafts and explains; a deviation it proposes is an
  approval card (`approval.requested`, tool `execution_propose_deviation`). It never opens the
  seal, writes a conclusion or assembles the package: those stay buttons of
  the researcher.

## What the agent saw: the exposure ledger (new route)

The agent of a data Workspace sees the data within the permission of its dataset: a dataset
classified `public` or `internal` is `open`, any other
`strict` (results pass the disclosure checks, as before). A Workspace whose kind reads no dataset
(the question Workspace) holds no row and is always `open`: it reads its record, the literature,
the documents and what an upstream Workspace handed on. Whatever the scope, every tool result
that reached the model is one line of the ledger.

| Route | Returns |
|---|---|
| `GET /workspaces/{w}/exposures` | `{scope, n, reads_outcome, by, exposures[]}`: `scope` now (`open` or `strict`); each line `{seq, at, turn_id, call_id, tool, status, scope, part, reads_outcome, refs, rows_shown, sent_sha256, sent_bytes, result_sha256, discarded}`, oldest first. `part`: `features` (every row, outcome out), `exploration`, `unsealed` (every row with the outcome, before any seal) or null (code in the sandbox: not known). `rows_shown` is null when the tool cannot know it. Never a value of the data. |

- A `tool.finished` with `status: "refused"` carries `refusal`: the words the agent read (what
  was wrong and the way on). A screen may show it under the refused step.
- The record also holds `exposure` lines (kind `exposure`, right after each `tool.finished`);
  they come on the Workspace's stream like every record: a screen that does not show them skips
  that kind.
- `rule.seal_blocked` is gone: an agent's look at the outcome before the seal runs, is recorded
  (`rule.look_recorded`) and makes a later seal late, so the claim stays exploratory. The critic
  still waits for the seal.

## The words of the record are English

The data Workspace, the agent runtime and the dataset stage now write every sentence in English:
a record's `summary`, a tool's `title`, a quality label, a limitation, a coverage error's `name`, a
column's `label` (`sourced`, `no source`). They are what the agent reads back, so the core keeps
one language. Records written before keep their words (the Study Record is append-only).

- Show a record's `summary` and a tool's `title` as written; to show another language, translate
  from the record's `kind` and fields (`tool`, `arguments`, `status`, `column`, `role`, ...), never
  by matching the English sentence.
- Explore cells are the exception that already does this on the server: `text` beside each `key`
  in the project's language (`shown_language`).

## Frontend defects, not fixed here

- It never calls the research package, report or export routes.
- It renders the experiment result only in Writing.
- It replaces images in markdown artifacts with their alternative text.
- It derives power labels itself; read `power.label` and `power.label_rule`.
- It counts claim acceptances instead of showing the sentence and any rejection.
- It shows demo copy on any run and shows raw ids.

## Status

| Phase | Handoff | Adopted | Verified live in the frontend |
|---|---|---|---|
| 1. Handoff defects | written | no | no |
| 2. Stage reports | written | no | no |
| 3. Workspaces, Runs and links | written | no | no |
| 4. Explore Workspace | written | no | no |

### Project Explore: timing, cancellation and data preview

Steps include `started_at` (ISO datetime, nullable for old steps) and `duration_ms`
(integer, nullable for old steps). A session with the default title takes its first
question as its title, trimmed to 80 characters; a custom title is retained.

`POST /sessions/{id}/ask` accepts an optional UUID `request_id`. To stop an active
request, `POST /sessions/{id}/ask/{request_id}/cancel` returns HTTP 202 with
`data: {cancelled: true}`. The ask returns HTTP 409 `ASK_CANCELLED` and stores no
step; an unknown or finished request returns 404 `ASK_NOT_RUNNING`. Cancellation
is local to the server process handling the ask.

`GET /sessions/{id}/data` returns a `data` array of `{dataset_version_id,
dataset_name, table, row_count, part, columns: [{name, dtype, hidden}], preview}`.
The preview contains at most 50 rows. Outcome columns are hidden from preview;
sealed versions expose exploration rows only and record a Look. A table that
cannot be read instead contains `dataset_version_id`, `dataset_name`, `table`,
and `error` (such as `SEALED_IN_SEVERAL` or `DATASET_FILE_MISSING`).

### Project Explore: reports and chart insights

All routes below are under `/api/v1/projects/{project_id}/explore`, use the normal `data`
response envelope, and mutations require the CSRF header. `POST /sessions/{id}/analyze` accepts
`{question, parent_step_id?: UUID, max_steps?: 1..8}` (default 6) and returns HTTP 202 with a
Step whose `kind` is `report`, `status` is `running`, `progress` is `[]` and `report` is null.
Poll `GET /sessions/{id}/steps/{step_id}` while running. A second report in the same session
returns 409 `REPORT_RUNNING`; a session without data returns 409 `SESSION_HAS_NO_DATA`.

Every step now includes `kind: answer | report`, `progress`, `report` and `insight`. Progress is
an array of `{at, type: explore | chart | summary | report | error, label}`. A completed report
is `{title, summary, blocks}`, with markdown `{type: markdown, text}`, chart `{type: chart,
chart_id, title, chart, rows, row_count, columns, code, insight}`, and table `{type: table, title,
rows, row_count, columns}` blocks. Chart rows are capped at 200 and table rows at 50. To cancel,
`POST /sessions/{id}/steps/{step_id}/cancel` returns 202 `{cancelled: true}` and the step becomes
`cancelled`, retaining its progress and any charts already produced; otherwise it returns 404
`STEP_NOT_RUNNING`. On server restart an unfinished report becomes `error` with message
`interrupted`. Runs and cancellation are local to the management process.

`POST /sessions/{id}/steps/{step_id}/insight` accepts `{chart_id?: string}` and returns
`{title, takeaways: string[]}`. Omit `chart_id` for an answer; provide a report chart's ID for a
report. The result is cached in `step.insight` or the corresponding chart block. Missing charts
and models unable to interpret an image return 422 `INSIGHT_UNAVAILABLE`.

Report reads follow the same version and Look checks as ask; for a sealed version the report
receives only exploration rows and the outcome column is removed. The explorer runs one sandbox
at a time. While a report is running, a concurrent ask fails promptly with 409 `EXPLORER_BUSY`;
another session's report can be accepted and then finish as `error` with message
`EXPLORER_BUSY` if the explorer was occupied. Retry after the current run completes.

## Explore detailed explanations

Successful Explore answers retain `explanation` and add `explanation_status` (`pending`,
`ready`, or `failed`) and `explanation_detail`. Older steps and non-answer steps have null
fields. Poll `GET /sessions/{session_id}/steps/{step_id}` while pending. When ready, detail
contains `language`, Markdown `result`, `why` and `meaning`, `caveats` (strings), and `method`
(items with `title`, Markdown `detail`, nullable `formula` and nullable two-integer
`code_lines`). A failure leaves the answer intact. POST
`/sessions/{session_id}/steps/{step_id}/explain` starts a rewrite and returns the pending step;
an existing run returns 409 `EXPLANATION_RUNNING`.
The detail uses the same result and seal rules as the answer; inspect `part` and `with_outcome`
on the step to understand which data was available.


### Dataset version layouts and package previews

Every dataset version item includes `layout` (`file` or `package`) and `resource_count` (the number of package resources; `1` for a file version). Counts come from package metadata without reading table rows. The ordinary version preview returns the primary resource for a package and includes its name in `resource`; masking and audit rules also apply. Single-file download returns `409 USE_PACKAGE_EXPORT` for packages; use the package export endpoint. Bulk download excludes packages. Workspace checks and schema inspection return `409 PACKAGE_NOT_SUPPORTED` for packages; opening a raw package as a workspace version remains `409 VERSION_NOT_OPENABLE`.

### Data Package relation suggestions

All paths below start with `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions`.
`GET /{version_id}/relations/suggest` requires dataset read access and returns the usual
`data` envelope. A non-package version returns 409 `NOT_A_PACKAGE`. The data shape is:

```json
{
  "primary": "order-items",
  "resources": [
    {"name": "order-items", "role": "primary", "key": null, "via": null,
     "cardinality": null, "coverage": null, "unique_on_lookup": null,
     "confidence": "none", "reason": null},
    {"name": "orders", "role": "lookup", "key": "order_id", "via": "order-items",
     "cardinality": "many-to-one", "coverage": 1.0, "unique_on_lookup": true,
     "confidence": "high", "reason": null}
  ],
  "stacks": [],
  "sampled": false
}
```

`role` is `primary`, `stack`, `lookup`, or `aside`; `key`, `via`, `cardinality`, `coverage`,
`unique_on_lookup`, and `reason` may be null. Cardinality is `one-to-one`, `many-to-one`,
`one-to-many`, or `many-to-many` in the direction from `via` to the resource. Coverage is a
number from 0 to 1. `confidence` is `high`, `check`, or `none`; `check` stays aside until
confirmed. Reasons include `column_clash`, `one_to_many`, and `not_tabular`. A sampled result
never proposes a high-confidence lookup. Resources are ordered for combination, with lookup
dependencies before their consumers. `stacks` lists candidate groups as
`[{"head":"sales-january", "resources":["sales-january", "sales-february"]}]`, even when
the group's head is not the selected primary.

`POST /package` returns the version's existing fields plus `descriptor`, `package_sha256` and
`relations` in `data`. Without declared roles or foreign keys it applies the detected primary,
stacks and high-confidence lookups; sampled stacks and check-level suggestions stay aside.
Declared roles or foreign keys take precedence. To change an unused package, send CSRF-protected
`PATCH /{version_id}/package` with, for example:

```json
{"resources": [
  {"name": "orders", "role": "lookup", "key": "order_id", "position": 1},
  {"name": "customers", "role": "lookup", "key": "customer_id", "position": 2}
]}
```

Each changed resource needs its name and role; `key` is used for lookups. `position` is an
optional zero-based resource position in `[0, resource_count)`, and positions supplied in one
request must be distinct. The server sorts requested positions together with existing positions
and renumbers all resources. Put a provider before a lookup that needs its column. The PATCH
response and `GET /{version_id}` include `resources` with their actual positions and `combine`:
`{"status":"ok", "primary":..., "parts":..., "rows":..., "columns":...}` or
`{"status":"refused", "reason":..., "message":..., "details":...}`. Combine keeps its
existing checks for missing or non-unique keys, column clashes and incompatible stacks.

### Explore session titles

Session items include `title_source` (`default`, `data`, `auto`, or `user`), `first_question` (up to 160 characters, or null), and `dataset_names` (in loaded order). New empty sessions use `New analysis`; loading data names the session until an answer generates a title in the background. A non-empty `PATCH /projects/{project_id}/explore/sessions/{session_id}` title is user-owned and never replaced; send `{"title":""}` to reset to the current data/default title and allow the next answer to generate one. `POST /projects/{project_id}/explore/sessions/{session_id}/title/regenerate` returns 202 and regenerates from the first successful question; it returns 409 `TITLE_IS_USER` for user titles or `TITLE_NO_ANSWER` when no answer exists. Refresh session data to see the asynchronous result.
