# Frontend handoff

What the frontend can read from the backend and what it still does wrong. Except for the codes
renamed and the fields removed below, no HTTP status or enum value changed and every field is
additive.

## Codes renamed to words

The old codes are gone from every answer; a record saved before the change keeps the old one, so
show an unknown code as text. **Problem and refusal codes** (`code`, `error.reason`,
`details.field` of the Design Workspace):

| Old | New |
| --- | --- |
| `BR-ED-02` | `EXPLORATION_ONLY` (told, blocks nothing) |
| `BR-ED-03` | `DECISION_INVALID` |
| `BR-ED-05` | `COLUMN_UNKNOWN` |
| `BR-ED-08` | `SHUFFLED_OUTCOME_SCORES` (told beside chance, blocks nothing) |
| `BR-ED-10` | `DEVIATION_INVALID` |
| `BR-ED-11` | `SUBMISSION_NOT_READY` |
| `BR-ED-16` | `SCORER_CHANGED` |
| `BR-ED-17` | `DRY_RUN_REQUIRED` |
| `BR-ED-19` | `RETRY_LIMIT_REACHED` (no longer raised) |
| `EX-ED-01` | `INPUT_NOT_OFFICIAL` |
| `EX-ED-02` | `VERSION_NOT_SUPPORTED` |
| `EX-ED-03` | `DATA_FACT_MISSING` |
| `EX-ED-04` | `COLUMN_FORBIDDEN` |
| `EX-ED-05` | `CHOICE_NOT_ALLOWED` |
| `EX-ED-06` | `LEVEL_ABOVE_CEILING` (told, blocks nothing) |
| `EX-ED-07` | `SEALED_ROWS_SPENT` |
| `EX-ED-08` | `SMALLEST_DIFFERENCE_MISSING` |
| `EX-ED-09` | `PRECISION_TOO_LOW` (no longer raised) |
| `EX-ED-11` | `TOO_FEW_ROWS` (no longer raised) |
| `EX-ED-12` | `DRY_RUN_FAILED` |
| `EX-ED-13` | `OVER_RUN_BUDGET` (told, blocks nothing) |
| `EX-ED-14` | `CRITIQUE_BLOCKING` |
| `EX-ED-15` | `CRITIC_NOT_INDEPENDENT` |
| `EX-ED-16` | `NOT_SUBMITTED` |
| `EX-ED-17` | `SEALED_HELD` |
| `EX-ED-19` | `STANDARD_RULE_FIXED` |
| `EX-ED-21` | `CHANGED_SINCE_LOADED` |
| `EX-ED-22` | `NOT_YOUR_DESIGN` |
| `EX-ED-24` | `RUN_FUNCTION_MISMATCH` |
| `EX-ED-29` | `POWER_TOO_LOW` (no longer raised) |
| `EX-ED-30` | `ADJUSTMENT_SET_INVALID` |
| `EX-ED-31` | `INPUT_INVALID` |
| `EX-ED-32` | `FAMILY_READING_FIXED` |
| `EX-ED-34` | `GROUPS_UNBALANCED` (no longer raised) |
| `EX-ED-36` | `SUBGROUP_INVALID` |
| `EX-ED-37` | `GROUPS_NOT_RUNNABLE` (no longer raised) |
| `EX-ED-38` | `OWN_METHOD_INVALID` |

**Steps of a design** (`steps[].step`, the chat's `screen.step`): `S1` to `S9` are `estimand`, `variables`, `rows`, `analysis`, `rule`, `power`,
`robustness`, `dry_run`, `lock`. The seven steps `B0` to `B6` are gone:
only design standard `ed-1.2` exists, and no design of the Workspace was made on an older one.

**Platform refusals** (`error.reason`): the module number in front is gone, for example
`M01.REAUTH_REQUIRED` is `REAUTH_REQUIRED`, `M10.NO_CAP` is `NO_CAP`.

**Old research runs**: their tables are dropped (migration `20261220_0142`). A notification no
longer has `run_id`, and the notices about an old run are gone with it. `DATASET_IN_USE` and
`PACKAGE_IN_USE` now mean one thing: a Workspace works on the data.

## Dataset packages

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
Workspace and runs for packages are not part of dataset packages. Explore supports package resources as described below.

## Data agent chat (data Workspace)

Paths below are relative to `/api/v1/projects/{project_id}/workspaces/{workspace_id}`. The
workspace must belong to the project. Reads require an active project member; mutations require
contributor access, a writable project, and the normal session/CSRF headers. Successful JSON is
`{success: true, message, data, meta: {request_id, pagination}}`; errors are
`{success: false, message, error: {code, details, reason?}, meta: {request_id}}`.

| Method and path | Body | Success `data` and status |
|---|---|---|
| GET `/sessions` | — | 200: the workspace's sessions, oldest first; another researcher's tutor is not listed, nor their older conversations about one plan. |
| POST `/sessions` | `{role?: "guide"\|"demo"\|"tutor"\|"assistant"\|"critic"}` | 201: session; role defaults to `assistant`. |
| POST `/sessions/{session_id}/turns` | `{text}` (1–20000 characters) | 202: `{turn_id}`. |
| POST `/sessions/{session_id}/messages` | `{text}` (1–20000 characters) | 202: `{turn_id, queued: true}`; delivered before the next model call, also while a card waits (then once it is decided). Start a turn when idle. |
| POST `/sessions/{session_id}/approvals` | `{decisions: [{call_id, approve, response?, answer?}]}`; at least one decision | 202: `{turn_id}` for the resumed turn. `response` is `choose`, `answer`, `clarify` or `defer`; for `choose`, `answer` is an offered option label. `answer` alone is also accepted. |
| POST `/sessions/{session_id}/cancel` | — | 200: session after the running turn has ended. |
| GET `/events?after={seq}` | — | 200: `text/event-stream`, described below. |
| GET `/data/progress` | — | 200: `{phases, critique, critique_limitations, constraints, readiness, verification, label, coverage, clean_version}`. Fields other than `phases` may be null or empty before data is loaded. |

Each session is `{id, workspace_id, role, status, turn_id}`. A workspace can have multiple
sessions; GET `/sessions` discovers them after reload, oldest
first, with no automatic selection. A session is `idle`, `running`, or `waiting_approval`; `turn_id` can be null. Replay
the workspace stream to restore waiting calls and prior messages; the session list does not
contain them. The stream contains records from all sessions in the workspace, so use `turn_id`
to group agent events. The stream's record does not add `session_id` to each turn event.

One way of working: co-work. The agent goes on by itself and stops only for what is the
researcher's: a value change with no evidence, a row or outcome change, a decision, a question only
they can answer. Format changes, evidenced value changes and method questions run without a card.
There is no mode to choose: `mode` left the sessions, the Runs and `turn.started`, `prediction` left
the approvals, and the setting `agent.mode` is gone (422 when sent). See `needs_approval` and the
question's `responses`; do not assume all tool calls pause.

Usual errors include 401 for no active session, 403 for access/CSRF, 404 `NOT_FOUND` for a
workspace or session outside the project, 422 validation errors,
`NOT_A_QUESTION` and `ANSWER_NOT_OFFERED`, 409 `SESSION_BUSY`, `NOTHING_WAITING`, or `NOT_RUNNING`,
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
| `turn.started` | `text`, `input_sha256`, `instructions_sha256`, `tools`. |
| `message.done` | `text`: the complete answer, as the agent wrote it. A record id it left in the text stays there: `refs` of the record names each object of the study whose id stands in the text (`{kind, id, version}`; the text may hold the id without what follows `~`), so show such an id as a source, by the name of the object. It has no `claim` and no `terms` any more (older ones do): a level stands on a result, never on a message. Live `message.delta` has `text`. |
| `tool.started` | `tool`, `call_id`, `title`, `why`, `labels` (`reads_outcome`, `changes_data`, `decision`), `arguments`, `phase`; some shell calls omit arguments. |
| `tool.finished` | `tool`, `call_id`, `status` (`ran`, `refused`, `withheld`, `failed`), `duration_ms`, `sent_sha256`, `refs`, optionally `result`, `result_sha256`, `discarded`, `execution_status`, `output_status`. Results are disclosure-filtered. |
| `approval.requested` | `call_id`, `tool`, `title`, `why`, `reason`, `arguments`, `labels`; change calls may have `preview`. `preview` may be null or absent. For a change to the data, `preview.question` (or `preview.steps.<id>.question` on a card of several) is the change as a question only the owner can answer: show it first. |
| `approval.requested` for `ask_researcher` | Also `question`, `kind`, `context` (`seen`, `evidence`, `unsure`), `options` (`label`, `consequence`, `recommended`), `responses`; `arguments` also carries `scope`, `blocks`. Submit the exact `call_id` and selected label. `options` may be empty (an open question: show the box for their own words), hold one option (a yes to confirm), or have none recommended. A question may come a second time: nothing refuses it. Show `arguments` only behind a detail. `refs` of the record names the objects whose ids stand in the card, as for `message.done`. |
| `researcher.shown` | A card to read, nothing to answer: `headline`, `evidence` (`says`, `source`, `ref`, and `not_found` with `why`, a sentence for the person, when a number of it is in no record: show `why` beside the sentence; the reasons of a question, in `context.evidence`, carry the same), `picture` (`form`, `title`, `unit`, `items`, `source`) or null, `unsure`, `undo`; draw the picture. The agent writes some; code writes the others, which have a `key`: `how_read:…` after the checks of an upload (how each column was read, and in `unsure` the question when two readings fit), `groups:…` and `comparison:…` (the first picture; `picture.reads` is the version of the data read; a later `comparison:` card takes the place of the one before it, whose figures no longer hold), `objection:…` (the critic disagrees with a change they approved). |
| `approval.decided` | `call_id`, `tool`, `decision` (`approved`/`rejected`), `elapsed_ms`, optional `response`, `answer`. |
| `turn.finished` | `status`: `done`, `waiting_approval`, `failed`, `cancelled`, `incomplete`, `paused`, or `interrupted`; optional `error`, `reason`, `provider`, and `resume_at`: when the platform goes on with a turn that was cut off, by itself (no longer inside `provider`). |
| `usage` | `calls_started`, `calls`, `requests`, `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `reasoning_effort`, `total_tokens`, `timing`, `spans`, `retries`. |
| `critic.answer_unchecked` | `summary`, `question`, `limitation`; `critic.answer_contradiction` adds `answer`, `text`, `evidence`. A critique itself is an object record with `object_kind: "critic.critique"`, `payload.data` containing `state`, `model`, `dataset_version` and either `reason`, `limitation` or `blind_analysis`, `findings`, `disagreements`, `text` and counts; a round that broke is one too, `state: "failed"` with its `reason`. Each of `disagreements` has `where`, `text`, `harm`, `evidence`, `important`, `rule`, `clear_when`, `status` and `answer` (`answer`: `fixed`, `limit` or `disagree`, `reason`, `by`, `evidence`); the list only grows. `GET /data/critique` gives `points` beside it, each as it stands now (`id`, its number there; `text` as the critic puts it now): show these. Answer one with `POST /data/critique/disagreements/{index}/decision` (`answer`, `reason`; `409 POINT_NOT_OPEN` on a closed one). Refresh progress for critique state. |
| `phase.entered`, `phase.summary` | `summary`, `phase`, `by`, `number`; entered adds `from_phase`, `reason`, and summary adds `text`, `open`, `counts`. Refresh `/data/progress` for current phase, exit conditions and limitations. |

Other records include `ask.answered`, `nudge.fast_approval` (older Studies only),
`user.message.queued`/`user.message.delivered`, `plan.updated` (`steps[]`: `task`, `why`, `needs_decision`, `tool`; a step has no `state` any more,
since a tool that ran does not say a step is done) and seal/disclosure notices.
The data toolkit has few, wide tools (`data_describe_columns`, `data_settle_context`,
`data_declare_outcome`, `data_propose` writes the recipe, `data_decide` is the card of a change,
`data_take_in` the card of a public dataset), `propose_phase_change` and sandbox tools; use `tool`
and `title`, not a closed list.

A Design move forward with nothing open, and a Design decision that repeats a value the researcher
approved, are recorded without an approval card, as in the other kinds. The `answer` of
`GET .../data/handoff/questions` also holds `by` and `sure`: `sure: false` marks a column the agent
filled in without evidence of when it is written, so show the whole table once with those marked.

Harness observation: a scripted `ask_researcher` produced `approval.requested` with `call_id:
"q1"`, question `What is one row?`, options `one client` (recommended) and `one call`, each
with its consequence, followed by `turn.finished` with `waiting_approval`. Posting a `choose`
decision for `one client` produced `approval.decided` with `decision: "approved"`,
`response: "choose"`, `answer: "one client"`, then tool events, `message.done`, `usage`, and
`turn.finished` with `done`. The critic was unavailable in this run (`critic.answer_unchecked`).
Data-change previews, independent critic results and phase changes above are source-derived,
not observed in this particular run; actual local-stack model execution was not performed.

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
| `label` | `exploratory` when the outcome was read; show it beside the answer. Else `null`. |
| `rows_hidden`, `message` | `rows_hidden` (bool, default `false`) is `true` when the answer is the table itself: `row_count` equals `rows_read` and every result column is a column of the table (a copy, a column subset, a reorder, a sort). Then `rows` is `[]` and `message` is "This answer is the table itself; ask for a summary, a grouping or a chart."; `row_count`, `columns` and `chart` stay, `status` stays `ok`. Show the message, not an empty table. A filter, a top N, a grouping or a new column keeps its rows. |
| `explanation` | `string` or `null`: one or two plain-language sentences about the result, in English, e.g. "Class 2 has the most wines (71); class 3 the fewest (48)." (max 600 chars). Show it under the result. `null` when none was produced (the model call failed or timed out; the answer itself is still `ok`) and always `null` when `rows_hidden` is `true`. Also on every `Step`. |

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
   `columns` is an optional list of strings, default `[]`; `by_group` with none uses the column
   declared the unit, and is refused when none is. A missing or invalid body returns
   422 `VALIDATION_ERROR`. Without a declared outcome the seal is made all the same and the job
   result carries `notes` (one sentence: the seal hides only the outcome, so choose it before
   reading further): show it beside the outcome picker and call `/outcome`.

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

An upload gives a raw version and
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
  (`part: "exploration"`), with the outcome (`with_outcome: true`, `label: "exploratory"`); each read
  is a Look (check `explore_project`) in that Workspace's study record;
- a version sealed in several Workspaces: 409 `SEALED_IN_SEVERAL`, the message names the
  Workspaces. Nothing is read. Tell the user to explore inside one of them or pick another version.

Errors: 404 `NOT_FOUND` (session, step or version not in this project), 403, 409 `SESSION_HAS_NO_DATA`,
`DATASET_FILE_MISSING` / `PARENT_UNREADABLE` / `SEALED_IN_SEVERAL` / `PARENT_NOT_ANSWERED`, 422
(more than five or repeated versions; a version not stored on the platform: 422
`PLATFORM_STORAGE_REQUIRED`), 503 `FORMULATOR_OFF`.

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
  it and a member who may write in the other module accepts.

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
| The page a study ends with | `GET /workspaces/{w}/runs/{run_id}/closing` (see below) |
| PM inbox | `GET /links?for_me=decide` (submitted requests, managers only) |
| Answers to give | `GET /links?for_me=answer` (the approved requests; any member who may write accepts, whoever asked; only who asked or a manager declines, else 403 `NOT_REQUESTER`). `requested_by` and `response.by` name both people |
| One link | `GET /links/{id}`: every version of it, each item's `current_status` |

### Accepting a newer version while a Run is open

An approved link carries `closes`: a sentence when accepting it ends the Run open in the target,
null when none is open, and `closes_run_id`; the answer to the decision carries both. Show `closes`
whole above the button that accepts, and send `closes_run_id` back with `accept`. When another Run is
open by then, the answer is 409 `STALE`: its message is the new `closes`; read the link again and ask
the person to confirm. Accepting is one call, which
may take a while: the assistant's turn, the runs in the sandbox and the reviews there stop, an open
card closes, and the old Run ends as `stopped` with the reason "Replaced by a newer version: ...".
Its results and its closing page stay readable; `response.replaced_run_id` names it. The new Run is
`response.target_run_id`. Rows already opened stay counted as opened. 409 `TARGET_RUN_OPEN` is gone.
A request the replacement stopped answers 409 `RUN_REPLACED`. When accepting fails, show the message:
503 `RESULTS_NOT_KEPT` (the Run stays open with its work stopped: accept again or go on in it), 409
`STALE` (above), or the reason the link can no longer be
accepted, with the Run closed if its work had already stopped. A replaced Run keeps its package:
`GET .../execution/package.zip?run_id=` and `.../execution/package/contents?run_id=`. The contents of
a package list what ran for other versions of the plan under `coverage.earlier`
(`{plan, version, runs[], analyses[]}`), also said in `limitations`.
When the data version a package rests on was withdrawn since, `package.withdrawn` of the Execution
state holds the sentence to show, and the zip holds it as `DATA-WITHDRAWN.txt`; both still open.

### Stop here: the page a study ends with

A person may finish a Run as `stopped` in any phase of any Workspace; an open card does not hold it,
only a turn that is running does (409 `RUN_BUSY`, whose message says how to clear it). A turn that
died no longer counts as running. Offer "stop here" at every phase, and show the page before
(`kept: false`, as it stands now) and after (`kept: true`, frozen when the Run ended).

`{question, answered, answer, why_not_answered, level, numbers[], person_says[], other_looks[],
not_done[], could_change_it[], run, kept}`. Show `answer` first and whole, with `level` beside it:
it already says when it is a first look or "Not answered yet". `level` is null when there are
several answers: each says its own in `answer`. `numbers[]` hold `estimate`, `low`,
`high`, `unit`, `size_that_matters` and `source` (`stage`, `analysis`, `where`, `run`).
`person_says[]` (`what`: `conclusion` or `reason to stop`) are the person's own words: quote them,
apart from what the record shows. `other_looks[]` are runs that may say otherwise. Only the person
ends a Run: the assistant offers, and has no tool for it.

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
  "until": "intake | understand | survey | diagnose | treat | explore | verify | handoff"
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
- The answer is the Run plus `work`: `opened` (then `warnings`: the version was withdrawn or replaced), `checks_job_id`,
  `session_id`, `turn_id`. With
  `until`, the agent works in that session; follow the Workspace stream and answer its cards as
  for any turn. Without `until`, no agent runs.
- If a step fails after the Run opened, the Run ends `failed` with `reason` (the error code
  first) and the error is returned.

### A Run item

`number`, `title`, `purpose`, `trigger` (`user`, `turn`, `link`, `publish`), `status` (`running`,
`completed`, `failed`, `stopped`, `abandoned`), `reason`, `started_at/by`, `finished_at/by`,
`datasets` (each `dataset_name`, `kind`, `number`, `sha256`, `output_sha256`, `rows`, `role`, and
for the primary of a data Workspace its `revision`), `datasets_at_end`, `plan` (`until`, `aim`,
`outcome`, `combination`), `inputs` (pins), `lineage`, `conditions` (a PM's conditions
that bind it), `environment`, `outputs` (`objects`, `published_datasets`), `metrics`.

A publication made with no Run open gets its own Run (`trigger: publish`), already completed, so
it can be linked at once.

### Notices

`link_requested`, `link_decided`, `link_answered` carry `workspace_id` (the source Workspace) and
`subject_id` (the link's id): open `/links/{subject_id}`. `note` holds the state and reason.
`decision.self_approved` is true when a manager approved their own request: show it. A plan
works the same: a manager may always approve their own, `versions[].self_approved` is true and
`limits` says the approval is not an independent check. `submit_blockers` of a submitted plan
is what its approval would be refused for: the error has the problem's `code`, and its `field`
(`sealed`, `critique`) as `reason`.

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
changed; the agent judges a contradiction: it asks again in new words, or carries it as a limitation.
The critic's check is its own turn in the same stream: its `turn.started`, tool and
`turn.finished` records carry `role: "critic"` and their own `turn_id`. Group them under the
answer they check, not as a turn of the assistant.

The literature survey of a question Workspace runs in the background from the first question on, and
starts again for the question the assistant would recommend when that is another one; its searches,
papers and findings are records of the study with `actor_label` `reader:<model>`, and
`question.survey` closes it. `question_survey` in the stream is the assistant waiting for it: say
that papers are being read.

The Evidence Registry (`GET /workspaces/{w}/data/evidence?type=&verification=&stale=`) backs
"Xem bằng chứng": each entry has `claim`, `type`, `source`, `method`, `version`,
`verification`, `limitation`, `stale`, `values` and `warnings`; `counts` covers every entry.
A column meaning with a quote reads `unchecked`: code found the quote in `source.quote`, the
assistant judged what it means. Show its `limitation` with it.

## Finish a Data or Question Workspace with a handoff

**Question Workspace.** Every Question Workspace Run ends with the independent review; there is no flag. The review starts by
itself in the background when the Workspace enters its last phase (Critique), and the assistant
waits for it before the handoff. `POST /question/critique` runs it on demand, within a budget of
rounds per Run (`WORKSPACE_FINAL_REVIEW_MAX_ROUNDS`, default `2`; outside a Run it has no round
limit). A round after the first runs only on work that changed since the last review (a question
or hypothesis revised or added, or a last round that did not end): otherwise `409
REVIEW_UNCHANGED`; it says what to do instead. With the budget spent, or after two rounds in a row
that never completed, the work gets
`state: "unavailable"`, with `reason`, in place of a round (no `409 REVIEW_LIMIT` any more). The handoff
is published one way only: `POST /workspaces/{w}/runs/{run_id}/finish` with
`status: "completed"`. `POST /question/handoff` is gone; `GET /question/handoff` still previews the
document. A review that is `not_independent` (no critic model, or the assistant's own) lets the
Run complete, carried as a limitation. A review that fails twice in a row, in Data or in Question,
reads `state: "unavailable"`: its absence holds nothing more (a standing `blocks` point of an
earlier reading still does), the version or the package goes out, and it
carries "no independent review" among its limitations. A first failure (`failed`) can be started
again; changed work, or the researcher's `POST /data/critique`, gets a new try. Both come from the
record, so a restart changes neither.

The review is blind first: the critic reads the brief, the documents and its own literature
searches, and its analysis is committed as a `question.blindreview` object before it reads the
assistant's work. Show, from `/question/progress` (the Critique phase's `objections`) or the
critique object:

- each finding's `number`, `harm`, `stands` (how it stands, in words; the critic closes it) and
  `asks` (it still waits for an answer), over every reading of the review; its `check` (`support`, `chain`, `refutable`, `confounder`, `claim`, `measure`,
  `feasible`, `other`, and one code count: `screening`; `missed_study` in older records), `severity`, `blocking`
  (absent means true), `clear_when`, `evidence` (the ids it rests on), `by` (absent: the critic;
  `code`: a fact code counted) and `code` (what code's own check found). The first reading, of the
  open questions, is a `question.critique` with `early: true`; its points are points of this review;
- `status: "rejected"` with `rejected_why` for a finding code rejected (it cites nothing on the
  record): show it struck through, never as work;
- the critique's `agreement` (`n`, `agreed`, `kappa`, `disagreed`): the critic's blind screening
  of a sample of the review's papers against the review's decisions.

Only open, blocking, unanswered findings stop the completion (`REVIEW_RECHECK_REQUIRED`); every
other finding is carried as a limitation.

**Data Workspace.** The critic runs by itself from Explore and Verify gates on it, as before. A Data Workspace Run may
complete with `handoff: true` and `revision`; the publication route still works inside a Run.

- `open_blockers` of `/data/progress` and `/question/progress` are points of the review (below) that
  break an integrity rule and have no answer. `pending_rechecks` is gone.
- Use `restatement` for the researcher's own summary or to record what changed after the independent
  review. The server returns `REVIEW_REQUIRED` or `REVIEW_RECHECK_REQUIRED` when the corresponding
  condition remains open; `REVIEW_BLOCKED` is gone.
- Use `outputs.products[]` for the versioned handoff reference and hash in both workspaces. Data Workspace additionally returns `outputs.published_datasets`. Retry the same completion request to read the saved result. Use the existing Link action to send the finished product for approval.

### One review in every Workspace

All four Workspaces have the same review, with points of one shape: `{id, where, text, harm,
evidence[], level, answer, reason, by, closed, why, asks, stands}`.

- `level`: `blocks` (an integrity rule), `important`, `minor`. `answer`: `fixed`, `limit` or
  `disagree`, always with `reason`. `closed`: what the reviewer said when it read again after that
  answer (`null`: it did not), with `why`. Only the reviewer closes a point.
- Show `stands` word for word: it says how the point stands. `asks` (true or false) is whether an
  answer is owed by the assistant. The researcher's answer stands over the assistant's: one they
  said is fixed and the reviewer still finds has `asks: false`, and they answer it again. Show the important points where the open work is listed and the minor ones
  in one list at the end.
- The assistant answers with the tool `answer_review` in every Workspace.
- `final_review.started` and `.ended` records come for all four kinds. `subject` names the plan
  in Design; `run_id` may be null.
- On a link, `settled[]` items may carry `review` (points answered in an earlier Workspace), and
  their `lines` may then be empty.

### Question Workspace literature

When a new Data link is accepted, the Run it starts goes on with the papers, the protocol, the
screening, the purpose, the questions with the one chosen, the hypotheses and the decisions of
the work before; this version gets its own review. A hypothesis that rests on what was computed on the data before is named
by the Hypothesis phase's `grounded` exit; `data.look_again` is gone. With `public_sources`
`selected_only` no earlier paper goes on.

Every paper a search finds is kept on the record (`question.searchrun` `records`) and has a
status: `included`, `excluded` or `not_screened`. The Literature phase's `prisma` adds
`not_screened`. The agent reads papers page by page (`question_read_papers`) and screens them in
batches (`question_note_papers`); a card names the paper it was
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
  `created_at`.
- `result`: `columns`, `rows` (at most 500) and `rows_total`. Every number was computed by the
  Platform's own re-run of the code, never by the model.
- `code`, `output_variable`: the code that ran.
- `effects`: what the code did to the data. `effects[]` items have `kind` (`rows_dropped` or
  `cells_blanked`), `line`, `code`, counts, `marks` (values only the dropped rows hold) and
  `sample` (dropped rows the researcher may open). Also `grain`, `support` (`agrees`: the `n` the
  code wrote matches the rows counted again) and `limits`.
- `reading`: `summary` `{key, params, text}`, `flags` and `flag_notes[]` `{key, params, text}`,
  `small` (small groups), `x`, `y`, `n_column`.
  The flag `small_left_out`: groups below the data record's smallest count are named in `small`, and
  their rows are in neither `rows` nor `chart`.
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

Every `text` is in English.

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
exploration rows until the confirmation part is opened with a reason in an Explore Workspace of the
project, or until Execution has read the result of every final check that opened it unseen.

| Route | Returns |
|---|---|
| `POST /workspaces/{w}/explore/inputs/{input_id}/open-confirmation` `{reason}` | 201 `{seal_id, dataset_version_id}`. The reason (any, not empty) is kept in the Study Record for good; it cannot be closed again. |
| `POST /workspaces/{w}/explore/nominations` `{cell_ids[], statement, target_workspace_id, message}` | 201 with the nomination and its `link_id`: a link to a `question` Workspace that a manager approves and a member accepts, as every link. |

- Every cell carries `part` and `part_text`: `exploration` (the exploration rows of a sealed
  version), `all_opened` (every row, the confirmation part opened), `all_unsealed`, or
  `all_untraced` (older cells only: every row of a sealed version whose part could not be told).
  A question on such a version is now refused, 409 `EXPLORE_TABLE_UNREADABLE`, with how to go on:
  publish the data again, or seal its intake in a new Data Workspace (rows in another order than
  the seal's cannot be followed), or try again when the file store did not answer. Project Explore reads
  the same rows of a sealed publication (`part: "exploration"`) and refuses alike, 409
  `PARENT_UNREADABLE`. It reads the raw file of a sealed intake as that intake (its exploration
  rows, with a look), and every row (`part: "all"`) once the rows kept aside may be read.
- Every row of a sealed publication read by an older cell, an older project Explore step, or a data
  Workspace opened on it counts as an opening: no check on those rows confirms any more. So does a
  project Explore step that read the outcome on every row of the raw file, before the seal or
  after it. What a deleted session
  or the 50-row preview showed is not recorded, so it cannot be counted.
- A second data Workspace on a table another one sealed is proposed that split: `recommendation`
  of its checks has its `method`, `fraction` and `columns`, and `reason` says why. Sealing with
  them, or reading the outcome with no seal, keeps the very same rows: with the same outcome
  they stay unseen until the first final check, which opens them for both, so only that one
  confirms. With another outcome, under another split, or with none, each may still run and shows its result, and a plan on rows the
  other study read is an exploration: "another study of this project already saw these rows".
- A data Workspace on a sealed publication (opened, stacked, looked up or checked) is refused, 409
  `ROWS_KEPT_ASIDE`, until the rows kept aside may be read; the message says how to go on.
- Each question and each cell run again is one look (`explore.look` in the stream).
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

### A correction in Data and the open plans

One table is current for the whole study. When Data publishes a corrected version, every plan of
Design that is not locked reads it by itself: a `design.refreshed` record (`actor_kind`
`platform`) whose `summary` says how many values of the outcome changed. Its decisions stay, its
dry run is to be made again, and the assistant goes on. Nobody attaches the file, hands the
question on again or approves the correction a second time; show the record as a note, not as a
request. A new plan from a question built on the version before reads the current one too. A plan
stays on its version when it is locked, or when the new one keeps other rows sealed: a
`design.data_kept` record then says why in its `summary`, and so do the plan's `limits`. While
another Workspace has an open turn, say that it works; do not give the person the turn.
When the correction may have changed the unit of the outcome, the smallest size that matters stays
and one of `limits` says so until somebody sets it again.

### A question corrected after Design accepted it

A plan stays valid on the exact version of the question it accepted: work that goes on in the
Question Workspace stops nothing. Only a question withdrawn there does: 409 `QUESTION_WITHDRAWN`,
whose `message` says how to go on. When a newer version is handed on, `stale.question` is true and
one of `limits` starts with "A newer version of the question exists." and names what changed. It is
on the plan, on the page the Project Manager approves (`brief`) and in the
report of a plan that ran on the older one. Show it as a note, never as a block.

When the researcher accepts the link of the newer version, the plan goes on with it by itself; no
second plan is made. Every choice is open again: `opened_again[]` of the design,
`{field, label, was, by}`, with `by` "the researcher", "the assistant" or "the platform" (filled in
from the question). The assistant proposes them all in one call and the person confirms them on one card (`preview.card` of `approval.requested`,
title "The question changed: confirm the choices of the plan"; each of `changes[]` is
`{what, from, to}`, `from` naming who had made it). On the form, offer `was` as the suggestion and
send the fields taken as they stand in `confirmed[]` of `PUT .../decisions`. The assistant alone
never closes a choice the person had made. The page the manager approves lists what nobody confirmed
(`limits`, "Not confirmed since the question changed:"). The plans of one question move together:
when one was submitted, they all move once the manager returned or approved it. A plan the newer
question no longer asks for is closed (`closed` in the list of designs) and stays to be read. A
locked version stays as history, and the plan goes on as its next version. When they cannot go on
with the newer question, the same limit says why (`design.data_kept` with `of: "question"`).

A plan with no rows kept aside confirms on every row, once. When a finished run of any plan read its
outcome on these data before the manager approves it, it is locked all the same, as an exploration;
`limits` says why.

### From Experimental Design

| Route | Returns |
|---|---|
| `POST /workspaces/{design_ws}/design/families/{family_key}/hand-on` | 201 `{id, version, kind: "design.handed", family_key, combine, clean_sha256, sealed, members[]}`: the locked family as one object. A design not part of a family hands on alone: use its design id as `family_key`. |

The locked members are handed on; a hypothesis with no locked plan is named in the object's
`summary` and in the report's limitations, and still counts in the correction. Refusals: 409
`NOT_LOCKED` (no member is approved), `LOCK_BROKEN` (a Protocol no longer matches its lock hash),
`RUN_FUNCTION_CHANGED`, `FAMILY_DATA_DIFFERS` (members locked on different versions of their data or question). Then
finish the Run
and send a link to an Execution Workspace (`POST /links`) as for every Workspace: the item's
`preview` lists the members (`member`, `title`, `level`, `primary`, `lock_hash`). In every link the
`preview` of an item opens with `brief`: `decides` (what is decided, in words), `reading` (what the
work before says of it), `limitations` `{count, first}`, `if_you_agree` and
`if_you_do_not`. Show these first; ids and hashes go behind "see everything".

`GET .../design/designs/{design_id}/handoff` and `GET .../design/families/{key}/handoff` are gone
(404), with the experiment index and the result package sections they returned. Nothing read them:
Execution runs the locked Protocol of `design.handed`. For a plan as a file use
`GET .../design/designs/{design_id}/export/json`. The routes `.../design/handoff/{link_id}`, by
which Design takes an accepted link, stay.

The design input now takes a question without a hypothesis: a `hypotheses[]` item with
`kind: "question"`, no `prediction` or `falsification`, and `answered_when` (what answers it).
A hypothesis keeps `kind: "hypothesis"` (the default) with both.

`protocol.received[]` (also in `designs[]` of the package contents): everything the question asked
for and what the plan does with it, `{kind, asked, state, plan}`. Show it on the design as soon as
there is a plan. `kind`: `outcome`, `comparison`, `baseline`, `size`, `rival`, `quantity`,
`supports`, `refutes`, `undecided`, `decision`. `state`: `kept`; `changed` (the critique item
`code:promise` waits for the researcher); `undecided` (not settled yet); `limit` (cannot be done
here, goes with the conclusion); `stated` (words only, the independent reviewer compares them).
`plan` is what the plan holds or how it does it, or null. Absent from designs made by hand and
from those locked before this.

New `kind`s of `received[]`: `claim`, `direction`, `rows`, `answered_when`, `population`,
`contrast`, `confounder`. They are read against `hypothesis.asked`, which code copies from the
Question snapshot into each design input item (`claim_kind`, `level`, `confirm_on`, `outcome`,
`population`, `contrast`, `answered_when`, `rivals[]`, `confounders[]`, `direction` as `> 0`,
`< 0`, `!= 0` or `≈ 0`). A design field filled otherwise (a confirmation on unseen rows planned as
an exploration, another side, another size) is `changed` and waits for the researcher through
`code:promise`, as before; data that cannot reach it are `limit`. The design input also fills
`direction`, `population` and `answered_when` from the question when the fields leave them out.
`asked.sesoi` is the size the question set: the plan is read against it even when the input's
`sesoi_suggestion` says another. Population and `answered_when` are `stated` with
both texts, for a person to compare; the two groups compared the other way round are a change of `direction`. A design
made from an input that holds no `asked` gets it again from the question snapshot it pinned; when
that cannot be read, `received[]` holds `{kind: "question", state: "limit"}`: the plan was not
read against the question.

`GET .../designs/{id}` adds `brief`: the plan on one page, for the person who locks it (null before
the first decision). It has the blocks of `/document` (`pairs`, `list`, `table`, `text`) in the
sections `does`, `reads` (what would change the answer), `unsure` (at most three weak points) and
`lock`; `chosen` (what the assistant chose, and whether the researcher was asked), `unsure_more`,
`rivals`, `limits` and `remarks` follow with `folded: true`: show each closed, with its count. The
size the question set is in `does` with who gave it, never in `chosen`. A section with nothing in it is left out. Show it first at the lock step, with the
full plan one click away.

Three things about the level are kept apart: `protocol.level_asked` (what the input asked for;
absent when not recorded), `protocol.ceiling.level` (what the data allow) and `protocol.level`
(what the plan has). `choices[]` says who set each: `set_by` may now be `platform`, a value code
filled in or lowered that no person chose. Never show it as the researcher's. When a typed input
(no `asked`) wanted a confirmation the plan does not reach, `received[]` holds a `rows` item:
`limit` when nobody chose the exploration, `changed` when the researcher did (their choice, so no
`code:promise` waits). A value the assistant proposed and the researcher approved is
`agent_accepted`; one it chose with nobody asked is `agent`, and its `design.decided` event has
`approved_by: null`. Show both as the assistant's. In the Design Workspace's session most values and
every phase move now run without an approval card: read them at the lock. A
field saved unchanged keeps who set it, so `accepted` need not be sent again. In the study's
`effort`, `decided` counts `platform` apart from `person`.

From an accepted link (`POST .../design/handoff/{link_id}/input` and `.../designs`) the platform
also fills `data.workspace_id`, `data.clean_version_id`, `data.sha256` and `data.rows` from the
data handoff the Question snapshot was built on when they are left out; a value sent is still
checked (409 `INPUT_DATA_MISMATCH`). The form asks only for `source`, `unit` and
`dictionary[]`.

An answer to `code:promise` holds for the changes it was given to: `design.critique_answered`
keeps `text_sha256` (the item's text then), and a new change opens the item again. An answer
`limit` with no `reason` is taken, never refused: the item's reason reads "accepted without a
stated reason" and the response adds `note` asking for one. A rival with no `id` is named
`code:rival:r<hash of its statement>`, so adding or dropping another rival moves no answer.

Rivals in the design input are items: `{statement, check, id, source, prediction, why_not}`.
`source`: `hypothesis`, `question` or `threat`; `id` where it was named. `check.kind` adds
`model` with `arm` (another model, told apart when it is in the matrix). Each rival the plan does
not tell apart is a critique item `code:rival:<id>` (verdict `fix`, never blocking): test it, or
answer it as a limit with the reason (`why_not` given at input answers it already).

### Who the study waits for

`GET /workspaces/{w}/phases` adds `waiting`, for every kind: `{on, line, what, why, next, since,
long, answer[]}`. `on` is `you`, `me` (the assistant or the platform) or `nobody`. Show `line` as it
is, above the conversation; code writes it from the record. With a plan submitted, it is the project manager who
approves it or returns it (`on: you`, part `lock`); "read the plan, then lock it" is said only when
the lock would be accepted. `long` is true once the work took three
minutes: `line` then says which work, why and what comes next. With `on: you`, each item of
`answer` is something to act on, by its `by`:

- `card`: the open card `call_id` of `session_id`, in `workspace_id` (it may be another Workspace
  this one waits on);
- `screen`: a `part` of this Workspace's page: `lock`, `handoff`, `inputs`, `seal`, `conclusions` or
  `package` (`critique` is gone: a change of the question is an approval card);
- `message`: words to the assistant in `session_id` (null: a new conversation).

A change of what the plan answers (its outcome, groups, population, level, size, or the review's
`code:promise`) is one approval card. Its `preview.card` holds `title` (also the card's `title`),
`changes[]` (`what`, `from`, `to`), `why`, `recommended` and what `approve` and `decline` do. A
declined one is not asked again until the researcher writes. `GET .../designs` adds `replaced_by`:
an open draft a later package of its question took the place of; show it apart from the plan.

### The tutor beside a plan

A design Workspace has the tutor Data and Question have, in place of the chat bound to one plan.

| Was | Now |
|---|---|
| `POST .../design/designs/{id}/ask` `{text, screen}` (404 now) | `POST .../workspaces/{w}/ask` `{text, screen: {..., object_id: "<id of the open plan>"}}`: 202 `{turn_id, session_id}` |
| `GET .../design/sessions/waiting?design_id=` | the same without `design_id` (ignored when sent); each item is `{id, turn_id}`: the assistant's cards only |
| 409 `USE_DESIGN_ASK` | gone; 409 `USE_WORKSPACE_ASK` |
| 409 `APPROVAL_WAITING` from the chat | gone: the tutor asks for no approval; while it answers, 409 `SESSION_BUSY` |

`screen.object_id` is optional and new: send the id of the plan on the page, so the tutor knows
which one "this" is and what stops it. The other parts of `screen` are as before. There is one
conversation per researcher and Workspace, not one per plan, its events have `role: "tutor"` and no
`design_id`, and its text opens with the researcher's own words. The tutor changes nothing: to have
the plan changed, the code of the run written or a rehearsal made, write to the assistant
(`POST .../sessions/{id}/turns`). It makes no new `suggestions`, and a
plan has no `drafts` any more.

A rehearsal a person starts that fails goes to the Workspace's assistant, not to the chat of the
plan: its turn (`role: "assistant"`) opens with "[platform] The rehearsal the researcher started".

Sessions made by the old chat stay in `GET .../sessions` for their owner and their events, which
have `design_id`, stay on the stream. They can only be read: a turn or an approval sent to one
answers 409 `USE_WORKSPACE_ASK`, with where to ask now.

### Newer data under a question

When Data publishes a version after the one a Question reads, the Question gets one `data.newer`
record: `summary` says what changed and that a new link takes it. Its assistant tells the
researcher. The Question keeps the version it has until a person makes that link.

### One review of a plan, then only what changed

`POST .../designs/{id}/critique` reads the whole plan the first time. After that it answers 200:
with the plan as it is when nothing that makes the main number changed (data version, outcome,
groups, population, columns held equal, method and code, validation, rule, size, level,
assignment, seal) and no answer waits for the reviewer (`fixed` or `disagree`), else the reviewer
reads that difference, the points still standing and their answers (`design.critique_verified`,
with the new points in `items` and its word on the others in `checks`). `REVIEW_STALE` now means
only that, and its message names the parts. `critique.changed_after` lists the other changes since the
review; the plan's `limits` say the same ("Changed after the review: ..."). An important
point the reviewer did not close goes with the plan as a limit, with its answer; a minor one is in
the review's table only. Gone: 409 `CRITIQUE_BUDGET`,
`NOTHING_CHANGED`, `NOTHING_TO_CHECK`, `DRY_RUN_BUDGET` and `DRY_RUN_RUNNING`: a plan that is ready
is rehearsed by itself, and `POST .../dry-run` gives the job already under way for the same plan. `ask_researcher` cards of Design may come with no `stop`, and with kind
`fact`; `design_decide` may carry several `fields`. A review of a plan that fails answers 503 `CRITIC_UNAVAILABLE` and
is kept (`final_review.ended`, `state: failed`); the second in a row answers 200 with `critique.independent:
false`, and the plan can be locked with that limit. A later review takes its place. A question read
by no other model, or from literature alone, can be handed on: its state says so.

Gone: `POST .../designs/{id}/critique/verify` and the design's `fix_checks`: ask
`POST .../critique` again after the answers. Items of `critique.items[]` gain `where`, `harm`,
`rule`, `by`, `closed` and `why`; `resolution` may be `disagree` (the word for the older
`answered`, which the route still takes). Ids of the critic's items differ at each reading. An
answer to a point the reviewer closed answers 422 `ANSWER_REFUSED` (reason `POINT_NOT_OPEN`). An
item with `blocking: true` clears when the plan changes and code finds the rule kept: an answer
does not clear it. In the results, rows of `critique` have `level` and `stands`, not `draft_answer`
or `fixed`.

The independent critic is the only reviewer of a plan. The two agents that read each step are
gone: `POST .../designs/{id}/steps/{step}/review` answers 404, nothing reads a plan by itself when
it is made or changed, the design has no `reviews`, and the results of the Workspace have no
analysis `step_reviews` and no part `reviews`. Take the "ask the agents" button and their panel
away and show `POST .../designs/{id}/critique` in their place. `suggestions` stays: it holds what
the input document proposed. A study made before keeps its `design.review_started`,
`design.step_review`, `design.review_failed` and `design.suggested` records on the stream.

### What a plan says about its data, its size and its lock

- A change of a locked plan, by the assistant or by the person, opens a new version: `status`
  becomes `draft`, `versions[]` gains it (label `design_deviation`), and an `object.draft` record says
  so in `summary`. The locked version stays the one Execution runs, and may still be handed on, until
  the new one is approved. While nothing changed after the lock, the plan shown everywhere (the
  design, the list, the comparison, the family and "why") is word for word the locked one.
- `problems[]` with `blocking: false`, to show as notes: `SIZE_BEFORE_CORRECTION` (the size that
  matters was set before the data were corrected and may be in another unit),
  `POPULATION_NOT_APPLIED` (a condition on the rows the plan does not apply),
  `SUBGROUP_INVALID` (a subgroup of more than 30 values gives no number) and
  `NO_STANDARD_ERROR` (rehearsal draws that gave no standard error; they are not misses).
- Reading corrected data (`refresh`) answers 409 `INPUT_INCOMPLETE` when the values of the outcome
  changed and nothing says which one is the event now.
- `estimand.claim` may be `causal`: an effect question compares a column whose data source is
  quoted as assigned at random. That is the assistant's reading of the passage: `brief` and the
  first page show the quote, and the `claim` item of `received[]` carries it. No `e_value` there.
- `roles` may hold `late`: a column set after the groups were formed, left out of the main number
  and named in `brief`. Finding `WAYS_TRIED` replaces `PLANTED_DIFFERENCE`: every way the rehearsal
  tried, in no order. `sample_size.enough` and `diagnosis.adequate` are on older plans only, and
  the limitation `too_weak_for_its_margin` is now `chance_at_the_margin`.
- A critique item blocks only where code's own check failed. `FORK_IS_THE_MAIN` and `FORK_IS_CODES`
  are gone: such an analysis is kept as an exploration. `balance` has no reference lines.
- `no_effect` (optional) lists the decisions that change nothing in the plan, in words, and
  `only_beside` the columns that reach a comparison beside the main number alone, for every kind
  of question. `brief` says both.
- `balance.rows` holds the columns that may be read before the lock, the most unlike first: every
  usable one on the open rows of a sealed study, elsewhere only those the plan names. `timing` says
  when the answers place it: `before` or `after` the groups, or `open` (not settled); only `before`
  is a difference at the start. `held` says what
  holds it equal: `main`, `beside` (only a comparison beside the main one), `none`, or `out` (it came
  later, or the groups or the outcome change it). Older plans have no `held`: all their rows were
  held. `a` and `b` are empty for a column whose values reach no model. Show the first few, the rest
  on demand: `brief` does, in its sections `balance` and `balance_more`.
- `forks[].name` of a rival's check says what it changes ("Also holding sps equal"), not "Other
  explanation 4"; the ids stay `rival:4`. `dry_run.leakage` of a comparison of groups or of a
  description has no `L2`: it is about predictions.
- `forks[]` of a prediction may hold `with_open_timing` or `without_open_timing`: the models with, or
  without, the columns nobody confirmed are known in time. One of a comparison may hold
  `without_columns_in_doubt`: the main number holds these columns equal though the group may change
  them, and this is the comparison without them (before: `with_unclear_variables`, the reverse).

### What a newcomer reads on a repair, a size, a level and a final check

- The preview of `data_decide` may hold `examples`: `[{column, before, after}]`, at most two
  (in `steps.<id>.examples` when the card holds several changes). Show them as "before → after"
  under the question. Absent for a step that removes rows, and for a column of the outcome.
- `options[]` of `ask_researcher` in Design may carry `reads_as`
  (`amount`, `unknown`, `delegated`, `wait`) and `amount`: for the server, not for the screen. The label is in
  the person's language; submit it as it is. Words of their own are always taken: "I don't know" in
  any language makes the assistant propose a size, listed under "What the assistant chose for you".
  No card asks at `stop: "lock"` or `stop: "level"` any more: the plan's page asks for the lock.
- Approving a plan approves its final check. The section `lock` of `brief` opens with that sentence:
  show it whole beside the button, and send back what you showed: `POST .../approve`
  `{final_check, version}`; `final_check` is the field of the same name of the design (null when there is none). Without it, or
  with another text, the plan is locked and its final check asks the person again. How sure the answer can be, and which rows are read, moved from
  `does` to the folded section `rows`.
- `POST .../return` `{reason, version}` also lets who works on the plan (its designer, or the member
  the question is assigned to) take a submission back before the vote. Send with `approve` and
  `return` the `version` the person read (now required, a breaking change: 422 without it; it is
  the `version` of the last entry of `versions`): another one submitted since is 409 `STALE`, and a vote on
  one taken back is 409 `NOT_SUBMITTED`. A version taken back has `taken_back: true` in `versions[]`;
  its status is `rejected`, as for one a manager returned: show the two apart.
- `preview.card` of a change of level may have `recommended: "decline"`, when the data have no rows
  that could confirm: highlight the button it names, and show `changes[].to` whole.
- A plan with no primary metric chosen fills one in: its choice has `set_by: "platform"` and its
  `why` names what else fits. The dry run no longer stops on it.
- The assistant starts the final check after the first look (`execution_final_check`); the rows open
  when that turn ends, unless a card waits or the person wrote since: remove the
  button that opens the rows from the usual path. Show it only while `waiting.answer` names the part `seal`; `waiting.line` then
  says why the person is asked (an approval that does not show they saw the check, a change since it, a Stop, or an
  assistant that did not start it) and how little that check may show; `next`
  no longer holds the name of a phase and is null more often.
- `limitations[]` with `source: "data"` in `contents.json` also have `kind` and `columns`. Two kinds
  come from the other cleanings (`cleanings`, below) and name a `member`: `cleaning_changes_answer`
  and `cleanings_not_all_compared`. `outcome_value_in_doubt` has the number without that value.

### Fewer stops in the Question Workspace

The stops `gap`, `theory` and `rivals` make no card: the assistant takes
the option it recommends, the decision has `known: false` and `by` the assistant, and the handoff
lists it among its `limitations`. A phase move does not wait for an approval, and it may pass over
phases: `over` maps each phase passed over to why, and `carried_over` lists their open conditions,
carried as limitations. Only an open condition of integrity holds a move.
The preview of `question_request_choose` may hold `size` `{value, metric, source, said}`, the
smallest difference that matters, or null: show it on the same card as the question. `said` names
the record of the researcher's words it was read from. When it is empty, label the size the
assistant's suggestion and say that a person may let it stand: it stays recorded as the assistant's.

The previews of `question_request_choose` and `question_request_handoff` hold `brief`, the card in
plain words. Show that, and keep the rest of the preview (the package, the review, the run code)
behind "see everything". `brief` of the choice: `question`, `answer_is_for` (what the person wants
the answer for, in their words, or null: show it beside the question), `why_it_matters`, `reason`,
`what_is_known` (absent until the literature survey ends; show it above the studies, in this order:
`for_the_question` (the question it was made for), `beside_what_matters` (one or two sentences:
whether to expect more or less than the difference that matters to them), `expect` (that
difference as earlier studies make one expect it, in the outcome's own unit, with the middle
study of four or more), `above_zero_means` (which group is higher when that difference is above
zero: show it right under `expect`), `how_far_to_trust`,
`settled`, `not_settled`, `you_could_add` (up to three papers nobody could open: offer to upload
the PDF and add it with `POST …/question/documents` beside it); then `could_also_ask` `[{question, if_yes, if_no, not_checked?}]`
(`not_checked`: nobody could look for an answer elsewhere, say so beside it) and
`answered_already`; any of them may be absent), `closest_studies` (up to eight earlier studies, the
closest first, each with up to two results and `read_at`, its address; or one sentence that says
how far the search came), `weighed`
`[{id, question, why_it_matters, why_not}]` (let the person take one of these instead with one tap: refuse the card,
then `POST …/question/questions/{id}/choose`), `size`; `ideas_so_far` (drafts nobody took up yet: a person may follow one
or write their own in the chat), `doubts_of_the_reviewer` and `limitations` below are
`{count, first}`: how many, and the first three in words (ideas: the first ten). `brief` of the
handoff: `question`, `expects` `[{statement, wrong_if, size}]`, `left_out` (columns of the chosen
question no hypothesis covers: show it beside `expects` when it is not empty), `what_is_known` (as
on the card of the choice, also on the card of `question_request_change`: a person who chose from
the list reads there for the first time what earlier studies found), `limitations`, and
`as_read`: lines that give when each column was measured and the size that matters, each beside the
researcher's words the assistant read it from, so they can correct a misreading. The `settled` lines
of a link's source end with the same.
`brief` of `question_request_change`: `what_was_wrong`, and of what changes `question` (as it will
read), `columns` `{role: names}`, `given_at_random` (`yes` or `no`), `purpose_now` and `purpose_after`. Each `brief` opens with
`if_you_agree` and `if_you_do_not`: show the two sentences first. So does the preview of
`execution_propose_deviation`: its `brief` adds `plan` (the title), `change` and `reason`, and
replaces the old `execution` text. The preview of the card that adds a source has `looked_for`,
what the papers were searched for, and `reason`, why.

The preview of `data_decide` holds counts by key, and `agreeing`: one or two sentences on what
agreeing does, shown above the buttons. Where the data may not be shown it is only `agreeing` and
`asks`, lines of what is asked (also on the cards of `data_request_handoff`, with
`not_settled`, the points of the critic nobody answered, `data_take_in` and `data_propose_params`).
Its `arguments` are `approve`, `reject` (ids of steps or new columns) and `reason`. Never show the keys: `rows_changed` "rows
changed", `rows_dropped` "rows removed", `cells_changed` "values changed". Each change has its
`reason`, why the assistant proposes it.

Accepting the Data package starts the assistant here, as it does in Design: do not ask the
researcher to say "begin". With no Run open yet, it starts when the Run does (`defer_checks: true`
opens one without). `start_assistant: false` in the link's response leaves it idle until then. In Design
the assistant also goes on by itself once the researcher saves their statement.

### The work goes on by itself

- A turn that was cut off (`turn.finished` with `status` `interrupted` or `incomplete`) starts again
  by itself, up to three times in a row, after 15, 60 and 180 seconds. Nobody types "continue".
- After a restart of the server a turn that was running ends with `status: "interrupted"`,
  `reason: "server_restarted"`, and then starts again. So does a turn that waited for its next try.
- After a restart every job the server lost is ended on the record, with `reason:
  "server_restarted"` and a `summary` to show: `execution.run_lost` (its run shows `interrupted`
  and starts again by itself), `design.dry_run_lost` (the rehearsal starts again by itself, and no
  try is spent), `job.failed` (`stopped_by: "restart"`; the checks a Run started are queued again as
  a new job) and `final_review.ended` (`state: "interrupted"`; it starts again and spends no round).
- `waiting` says `me` after a cut turn only while a next try is really held. When it did not start
  (the budget, a closed Run), or the last turn ended `failed`, it says `you`, why, and offers
  `message`.
- `ask.resolved` and `ask.deferred` may hold `settles`: the words of an earlier question put off
  that this one takes the place of. Show that one as settled too.
- `POST …/question/questions/{id}/choose` starts the assistant when a Run is open. So does
  `POST …/runs/{id}/finish` with `handoff: true` when it is refused because something is missing:
  the 409 stays, and its message says the assistant is doing what is missing. Show the running turn.
- A request between Workspaces reaches the other Workspace's assistant when it is idle. It answers
  with the tool `answer_request`; the answer returns as `request.answered` (`text`, `done`) in the
  record of the Workspace that asked. The platform writes it, with `done: false` and the reason in
  `text`, when that assistant ends without answering or cannot start. `request.told` is gone.
- `POST …/approvals` with the budget spent is a 202 like any other: the decision is recorded and the
  turn goes on by itself once the budget allows. `waiting` says so.
- With runs that gave no result, `waiting` in Execution names each and why, and offers `message`
  (run again) or the `conclusions` part. Work of the platform never opens a Run of a finished study.
  A request from another Workspace does on a completed one, never on one a person stopped.
- Design: an expected interval wider than the smallest difference no longer blocks the lock. It
  comes as a limitation the package carries.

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
asks the assistant to analyse and draft; once the researcher concluded, one independent review
reads the conclusions, and the assistant takes up the points that ask for a correction. The review runs again only when the main part of the work changed. The phases move on as the
record holds: there is no card to approve a move. What is left to the researcher, and needs a
button: open the seal, with the reason, where the approval of the plan does not cover it, approve a deviation, write a conclusion per hypothesis,
assemble the package. The `runs` and `read` routes stay, for a run that failed.

Everything code starts, it starts at once: `GET /workspaces/{w}/ready`, `POST .../continue` and
`POST .../sessions/{s}/mode` are gone, as are the records `workspace.ready`, `workspace.continued`
and `session.mode_changed` (old records may still hold them).

In every Workspace with an open Run the agent may propose a lasting change of the Workspace's
configuration with `propose_setting`: a question card (`setting`, `reason`, `evidence`, `options`
each with `label`, `value`, `consequence`, `recommended`) answered as any question. Only `choose`
publishes the next version of the Workspace's configuration, under the researcher's name; the
outcome is recorded as `configuration.proposed`. The card's `question` names the setting in words
and its `preview.brief` holds `now`, `reason`, `if_you_agree` and `if_you_do_not`.

| Route | Returns |
|---|---|
| `GET /workspaces/{w}/execution` | `data_readable` is whether the data may be used now, also after a run read them. `{family, data_readable, runs[], seal, seal_warnings[], deviations[], reading, conclusions, drafts, analyses[], requests[], reviews[], asked[], package}`. A run with `fork` is an analysis locked beside the main one. `seal_warnings[]`: `{design, text}`, what the sealed rows cannot show, known once the development runs end: show it beside the button that opens the seal. `drafts`: the assistant's draft per hypothesis, never the researcher's conclusion. `analyses[]`: the assistant's own, always `exploration`, with `result` or `failure` and `reproduced`. `requests[]`: what it asked of the design or data Workspace. `reviews[]`: each independent review `{state, model, points[]}`, with points as in "One review in every Workspace"; `state` may be `unavailable`. The package contents add `review_counts`, one line for whoever approves. `answers[]` (also in the package contents): one answer per hypothesis, by code, empty before the reading: `{member, design, answer, level, part, results[], otherwise[], size_that_matters, size_unconfirmed, conditions[], causes[], round_two, round_two_approved, why_no_result}`. `answer` is `yes`, `more_unclear_size`, `no`, `inconclusive` or `not_answerable`; always show `level` beside it, and `size_unconfirmed` when it is set: the sentence that says the size is the assistant's own choice. `otherwise[]`: the locked checks that answer otherwise, `{result, label, name, analysis, main_found, found, estimate, share, leaves_out[], holds_too[], rows}`; show `answer_text`, which already says them in words. `causes[].code`: `changes_across_folds`, `one_fold_carries_it`, `too_imprecise`, `adjusted_for_many_tests`, `close_to_the_limit`, `comparisons_disagree`. `round_two`: `{because, changes[], keeps[], rows, sealed_rows, may_confirm}`, a draft that waits for the researcher. `rounds`: the approved ones. `asked[]`: the turns the platform asked of the assistant (`moment`: `developed`, `held`, `failed`, `read`, `reviewed`; `turn_id`, `session_id`): the text of such a turn starts with `[platform]`, so do not show it as the researcher's words. An analysis may hold `result.tables[]`: `{title, columns, rows[], x?, y?}`, a curve to draw when it names `x` and `y` (each row carries `n`). `family`: `object_id`, `version`, `key`, `combine`, `data`, `members[]`, `confirms[]` (design ids that confirm on the sealed rows), `parts` (per design: `development`, and `sealed` for a confirmation). Before a link: `{family: null, note}`. |
| `POST /workspaces/{w}/execution/runs` `{part, designs?}` | 202 `{started[]}`. `part` is `development` (default) or `sealed`; empty `designs` means every design that runs this part. The designs run in parallel; a frozen result is never run again (an empty `started`). A `running` run carries its `deadline`: past it with no end, it shows `interrupted` and may be started again. |
| `POST /workspaces/{w}/execution/seal` `{reason}` | The opening `{seal_id, designs, reason, approved[], opened_before}` (`approved[]`: `{design, version, said, by, name, at}`, the approval of the plan it rests on); needed only while `waiting` asks for it, as the assistant starts it otherwise. Then every confirmation runs on the sealed rows. Once per family. |
| `POST /workspaces/{w}/execution/deviations` `{design, what, why, changes_test}` | 201 the deviation, with `after_results` read from the record (not asked). |
| `POST /workspaces/{w}/execution/read` | The reading, frozen: `{readings[], forks[], not_computed[], results}`, once every run and fork run is in. `forks[]` says whether the main conclusion `holds`. Show `main_text`, never the code in `main` (`main_text` is absent in a reading made before it existed). In the state, `answers[]` has `answer_text` beside the code `answer`. A reading carries `units` (independent units scored on the sealed rows), `notes[]` (what limits this result). The fork `unadjusted` may carry `unrecorded`: how far a reason nobody recorded would have to move the difference; show it with that check. |
| `POST /workspaces/{w}/execution/conclusions` `{member, text}` | 201 the researcher's conclusion for one hypothesis. |
| `POST /workspaces/{w}/execution/round-two` `{member, note?}` | 201 the researcher approves the draft of a second round; 404 when the hypothesis has none. It starts nothing: the next plan is a new design. |
| `POST /workspaces/{w}/execution/package` `{title}` | 201 `{object_id, version, stale[], sha256, files[]}`. When the conclusions were not reviewed yet, the reviewer reads them first, so it can take minutes. |
| `GET /workspaces/{w}/execution/package/contents` | The contents of the research package as data (below): the assembled package's (`assembled: true`), or before it what the four Workspaces hold so far (`assembled: false`). 404 before a link. |
| `GET /workspaces/{w}/execution/package.zip` | The research package: `contents.json` (the same contents), `figures/{design}/{id}.csv` and `tables/{design}/{id}.csv` (the rows of each one delivered), `analyses/{n}-{i}.csv` (the tables of an analysis beside the plan), `promises.csv`, `report.md` (one page for the person who asked, its figure in `figures/first-page.svg`, then the full record as an appendix), `readings.json`, `deviations.json`, `results/`, `plans/`, `forks/`, `analyses/`, `protocols/`, `code/`, `products.json`, `ro-crate-metadata.json`, `SHA256SUMS`, `verify.py` (rechecks the package without LOGOS), and `data/clean.parquet`: the whole cleaned table the plan was locked on, personal columns too. Say so beside the download. `contents.data.table` holds what to say: `{file, sha256, rows, columns, personal[], unread[], blank}`; `personal` names the columns of personal data, `unread` those nobody has spoken of, `blank` is `{columns[], rows, timing_open[]}` while rows kept aside are not known to be opened, else null: `columns`, known to say the outcome, are blank there; `timing_open`, whose timing nobody settled, are not. A finding on a blank column has `statistics: null`. The table has no size limit of its own: a dataset file is at most 100 MB by default (`dataset_max_upload_bytes`, at most 1 GB), a dataset of several files 256 MB; the download is streamed. `{file: null, why}` when the table could not be read. Absent in the draft contents and in a package made before; those packages download as they were. |

- A run in `runs[]`: `{design, part, status, job_id}`; `status` is `running`, `done` or
  `interrupted` (started before a restart: start it again). A done run holds `failure` (a sentence
  to show, or null), `result` (`items[]` each `{key, kind, metric, evidence, compared, reference,
  label}`, `not_computed[]`), `result_sha256`, `check` (`status`: `passed`, `failed`, `mismatch`,
  `leak`; `problems[]`), `environment`, `seconds`, `at`.
- A reading: `{design, member, part, key, item, level, reasons[], decision, why_no_conclusion}`.
  `level` is `confirmation`, `exploration` (the answer of these
  rows, not checked on others: say so) or `not_usable`; `reasons` say why.
  A final check is an `exploration` when a second computation of it gave another answer; its
  numbers and conclusion stay. Planned checks that contradict it never move its level: the first
  page warns before the number.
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
    `params`, a step written as code with its `code` text and `code_sha256`, its `reason` and
    whether a person reviewed it), `decisions`, `limitations`, `findings`.
  - `designs[]`: each locked plan: `estimand`, `rule` (`smallest_difference` and its basis),
    `validation`, `configs[]`, `choices[]` with what was ruled out, `variables`, `readings`
    (the sentence prepared for each conclusion), `rivals`, `received`, `if_then`, `forks`, `diagnosis`,
    `sample_size`, `leakage`, `plan_review`, `guidelines`.
  - `results[]`: each tested result with `estimate`, `low`, `high`, `conclusion`, `plan_says`
    (the plan's prepared sentence for it), `level` and `level_reasons`, `p`, `p_adjusted`,
    `alpha` (only when the plan's level is not 0.05: `low` to `high` is the 1 - `alpha` interval),
    `units`, `sensitivity`. `loss_only` of a reading (`reading.readings[]`): no gain of
    the margin could exist on these rows, so show no power for a gain.
  - `cleanings`: by design id, the locked code run on the other reasonable ways to clean the data,
    after the main number was in; also `cleanings` of `GET /execution`, there with `status`
    (`running`, `done`, `interrupted`) and `failure`. `{possible, run, same_table, failed[],
    not_run, choices[], across, results[]}`: the first counts add up to `possible`, the way used among
    them (`same_table`: another way gave the plan the very same table). `results[]`: `result`,
    `label`, `estimate` (the way used), `lowest`, `highest`, `with_a_number`, `no_number` (ways that
    did not fail and gave this result no number the plan's rule can read), `same_answer`,
    `other_answer[]` (`changed[]`, `estimate`, `low`, `high`, `says`), `moved_most_by` (`choice`,
    `by`, or null). `why_not` in their place says why there is no comparison. Show it as a check of
    how far the answer holds: `lowest` to `highest` is no confidence interval, no way is the best
    one, and the answer stays that of `results[]`. `across`: the main answer is also adjusted for
    the study's other hypotheses, which this check leaves out: say so beside it. `doubted[]`, when
    the outcome holds values nobody could say are real: `values` (in words) and `results[]`
    (`result`, `label`, `estimate` with them, `without`, `low`, `high`, `same_answer`), or `why`
    there is none. Show `same_answer: false` beside the main number.
  - `results[].subgroups[]`, only where the plan declared one: `column`, `levels[]` (`level`, `n`,
    `estimate`, `low`, `high`, or `why`), `p`, `p_adjusted`, `blank` (rows in no level), `why` (not
    tested). Whether levels differ is read from `p_adjusted` alone. `column: "blank cells"` is the
    platform's own split by whether a value the models read was blank, not a declared subgroup.
  - `coverage.runs[]` lists each locked run slot with `member`, `part`, `status` (`not_run`,
    `running`, `interrupted`, `failed`, `finished`), and `record_seq` for its Study Record
    entry. `scope_rows` is the size of the run's development or sealed partition before
    exclusions. `version_rows` covers both partitions. `sandbox_rows` is the size of the
    prepared input, which can include development rows for model fitting in a sealed run.
    Missing counts are null. `result_items`, `not_computed` and `code_check` describe the
    actual outputs and code check. Previously assembled packages may omit `coverage`.
  - `figures[]` and `tables[]`: each one the plan promised, `{design, id, key, title, state,
    rows[], references[]}` or `{state: not_delivered, why, detail}`. `key` says how to draw it
    (`flow`, `effect`, `folds`, `configs`, `robustness`, `pr_curve`, `roc_curve`, `calibration`,
    `decision_curve`, `residuals`, `forecast`, `groups`, `describe`, `balance`, `clusters`,
    `subgroups`, whose rows also carry `result` and `label`, the comparison they are of);
    every row carries `part` (`development`, `sealed`). `references[]` are lines to draw (zero,
    the smallest difference, the share of cases, the diagonal). Counts are aggregates over at
    least the disclosure minimum; a smaller count is null.
  - `promises[]`: everything the plan promised (figures, tables, forks, secondary metrics,
    testable rivals, subgroups) with `state` `delivered`, `not_delivered` or `not_applicable`,
    `where` and `why` (`not_applicable`: `same_as_the_main_analysis` or `nothing_to_read`).
    Show what was not delivered: it is part of the result.
  - `explorations`: every analysis beside the plan with `part`, `after_the_reading`, `planned`,
    `items[]`, `tables[]` and `counts` by each of these; always `level: exploration`. Also what
    the sandbox saw as the code ran: `locked_model_fitted` (the configurations whose locked model
    the code fitted itself, not through `folds()`), `prelude` (`{finished, intact}`: whether the
    code let the prelude reach its end with its marks as they were; null when it did not run)
    and `findings` (sentences for the person to judge). A finding never refuses the analysis:
    show it beside it, as a warning that it may have seen more of the results than the record
    marks. `independent_check` is the platform's own check, made outside the code's process:
    the numbers the analysis reported (items, table cells, printed numbers) set beside the
    frozen run of the same rows. `status` is `found` (the analysis reported the runs' numbers,
    more than chance gives), `not_found`, `pending` (no frozen run yet: checked when the run
    lands, and again before the reading and the package) or `not_run` (`why` says why).
    `marked`: the prelude marked a read of the runs' results; `unmarked: true` (found, not
    marked) makes this analysis the point where the results were seen (it and every later
    analysis are `after_the_reading`; a later deviation of its design counts as decided after
    results; a review read before it no longer covers the work) and adds a finding.
    `matches[]` lists up to 20 matches `{reported, value, platform, platform_value}`;
    `matched`, `compared`, `platform_numbers`, `by_chance` (the matches chance gives, read from
    how dense the reported numbers are near each of the runs') and `p_value` (the chance of
    matches as many and as close, doubled for the two groups compared; no correction across
    the analyses of a study). `of_record` (`record_seq`,
    `result_sha256`, `plan_sha256`, `scored_by`) names the frozen run whose numbers are the
    ones of record; an analysis's numbers never are. The check reuses the frozen run and fits
    nothing again: a few milliseconds, 0.03 s for the largest report.
    Its limits, shown as such: one number rounded to few digits is found only about half the
    time (chance meets it as often); numbers reported transformed (a difference of its own, a
    ratio, a rank, noise added) or not reported at all are not seen; a metric on the grid of its
    counts (an accuracy k/n), and the scores of a model that learns nothing (a constant
    baseline, the naive forecast), are never compared, since an honest analysis says them as
    often.
  - `literature[]`: a result set beside a paper the question kept: `{member, paper, title, doi,
    quote, relation, why}`, `relation` being `agrees`, `differs`, `extends` or `not_comparable`.
  - `reporting[]`: what the study's reporting guidelines ask, read by code: `{topic, asked_by
    (guideline to item), state, where}`, `state` being `held` or `missing`. `held` says the
    package has it, not that it is well said.
  - `deviations`, `seal`, `reviews[]` (as above), `drafts`, `conclusions`, `limitations[]` (`source`: plan,
    data, dry_run, diagnosis, sample_size, level, request, review, question), `trace` (ids and
    hashes of every product and run).
    `reviews[].covers_current_work` tells readers whether an independent review completed on
    this version of the scientific work.
- A package's `stale[]` names the products that changed after the package (a newer design
  version): show it as a warning, never hide it.
- Refusals: 409 `NO_FAMILY`, `SEAL_CLOSED` (a sealed run before the opening), `NOT_A_CONFIRMATION`,
  `NOTHING_TO_CONFIRM`, `NOT_READY` (a confirmation has not run on its development rows with its
  code check passed), `RUNS_OPEN` (read before every result is in), `NOT_READ` (a conclusion or a
  package before the reading), 404 `NOT_FOUND` (an unknown design or hypothesis), 409
  `WRONG_WORKSPACE_KIND`.
- A seal opened here is spent for the project: a later design on the same data sees SEALED_ROWS_SPENT
  and may only explore.
- The assistant (`POST /workspaces/{w}/sessions`, as in every Workspace) reads the family and its
  reading, analyses beside the plan, drafts and explains; a deviation it proposes is an
  approval card (`approval.requested`, tool `execution_propose_deviation`). It never opens the
  seal, writes a conclusion or assembles the package: those stay buttons of
  the researcher.

## What the agent saw: the exposure ledger (new route)

The agent of a data Workspace sees the data within the permission of its dataset: a dataset
classified `public` or `internal` is `open`, any other
`strict` (results pass the disclosure checks, as before). Open data is `unread`, and held as
`strict` holds it, until somebody has read its column names and said which hold personal data; from
then on the agent sees every value but those of these columns (they are out of its tables, its code,
the critics, the tutor, Question, Design, Execution and the explorer, and so is one a step made from
them). A column named late is left out by its name from then on, in every version; what was made
from it, recorded or said before stays, and what an old version already handed on is not rewritten.
What people write or attach is not searched for personal values. A Workspace whose kind reads no dataset
(the question Workspace) holds no row and is always `open`: it reads its record, the literature,
the documents and what an upstream Workspace handed on. Whatever the scope, every tool result
that reached the model is one line of the ledger.

| Route | Returns |
|---|---|
| `GET /workspaces/{w}/exposures` | `{scope, n, reads_outcome, by, exposures[]}`: `scope` now (`open`, `unread` or `strict`); each line `{seq, at, turn_id, call_id, tool, status, scope, part, reads_outcome, refs, rows_shown, sent_sha256, sent_bytes, result_sha256, discarded}`, oldest first. `part`: `features` (every row, outcome out), `exploration`, `unsealed` (every row with the outcome, before any seal) or null (code in the sandbox: not known). `rows_shown` is null when the tool cannot know it. Never a value of the data. |

- Personal columns: the assistant's model reads them once from the column names, before any
  Workspace or explorer first needs the data (the record `personal.named`, `{summary, columns}`), the person confirms them on the
  card of `data_request_handoff`: `preview.personal` is the list, `preview.derived` those of it a
  step made from another one, `preview.unread` the columns nobody has spoken of (hidden too). A
  yes on the card answers for these: those added to the list are personal, the others are not. A
  version published by its route with columns still unread carries the limitation
  `personal_columns_unread`. Send `personal: [column, ...]` in
  that decision with the list as they leave it (one added, one taken off); left out, they agree to
  it as it stands. 422 `UNKNOWN_COLUMN`, 422 `NOT_ON_THE_CARD` on any other call, 403
  `DATASET_STEWARD_ONLY` when they may not classify the dataset and change the list. At any other
  time: `PUT /projects/{p}/datasets/{d}/personal-columns`, on any column of any version. The yes of
  a member who may not classify hands the data on and leaves these columns hidden; the answer
  decides only on what its card listed and what it adds. The GET lists the columns of every version
  and gives `source`: `unread` (new: nobody read the name, `personal` false), `detected` (the
  assistant read it) or `confirmed`.
- A question to the explorer leaves out the personal columns and those nobody has spoken of. In a
  data Workspace the answer's `message` names the latter (also with `status: "ok"`); an Explore cell
  has `unread_columns` and says so in `part_text`. With no column left nothing is sent: the answer
  has `status: "error"` with that reason (an Explore cell: `error_key: "error.nothing_to_read"`).
- Project Explore, outside the Workspaces, follows the same rule: the step's `message` names the
  columns nobody has spoken of (also with `status: "ok"`) and where to settle them; with no column
  left the step has `status: "error"` with that message alone. A CSV's first row is always its
  header, as in a data Workspace.
- An earlier answer over a table with a column that is now left out is not sent to a model again. A
  follow-up in a data Workspace's thread is asked without it and its `message` says so; so is one
  in Explore (`parent_left_out: true`, said in `part_text`). In project Explore a follow-up stays
  409 `SOURCE_CHANGED`, whose message names the columns nobody has read and where to settle them,
  and `insight` and `explain` return their 422 (`INSIGHT_UNAVAILABLE`, `EXPLANATION_UNAVAILABLE`)
  with the reason. The same holds for an answer made from every row of data with rows now kept
  aside. An Explore cell has `table_columns`, the columns of the table it was asked over.
- In the critique, `replays` may say `table_changed`: the run's table has changed since, so it was
  not compared.
- A `tool.finished` with `status: "refused"` carries `refusal`: the words the agent read (what
  was wrong and the way on). A screen may show it under the refused step.
- The record also holds `exposure` lines (kind `exposure`, right after each `tool.finished`);
  they come on the Workspace's stream like every record: a screen that does not show them skips
  that kind.
- `rule.seal_blocked` is gone: an agent's look at the outcome before the seal runs, is recorded
  (`rule.look_recorded`) and makes a later seal late, so the claim stays exploratory. The critic
  still waits for the seal.
- An exposure line of a call that read the outcome, or may have (code in the sandbox), adds
  `columns` (the study's data columns its arguments or its result name) and `columns_basis`
  (`"named in the call or its result"`): a column read without being named is not listed.

### The trace of a Run: contents, exit codes, causes

`GET /workspaces/{w}/runs/{run_id}` (same access as before) now carries contents, not only
hashes:

- `tool.finished` adds `sent_text`: the result exactly as the model read it (it passed the
  disclosure; for the blind critic, a result holding the assistant's work is recorded as the
  refusal it was sent instead). For the sandbox's shell it also adds `exit_code` and `reason_code` (the rule that
  held output back; `exit_code` when the code itself failed), and `tool.started` adds
  `arguments` (the command).
- Each item of `usage.calls` adds `input_sha256`, `input_items`, `input_kept` and `input_new`:
  call n was sent the first `input_kept` items of call n-1's input, then `input_new`. The first
  item is the instructions (`role: system`). A thought of the model (`type: reasoning`) is kept as
  its hash only. No size cap: contents are bounded by storage.
- A turn's `usage.spans` now hold its own spans only: a critic run inside another turn's tool
  has its own trace, so `generation` spans match `calls`.
- `job.failed` adds `stopped_by`: `refusal` (a rule refused the work; `code` when it was a
  platform error code) or `error` (it broke). An Execution analysis record adds `exit_code` and
  `stopped_by` (`error`, `refusal`, `unavailable` or null).
- Causes: a critic's turn names the call or request that asked for it (`causation_id`); what it
  found (`critic.answer_*`, `execution.critique`) names its `turn.finished`.

## The words of the record are English

The data Workspace, the agent runtime and the dataset stage now write every sentence in English:
a record's `summary`, a tool's `title`, a quality label, a limitation, a coverage error's `name`, a
column's `label` (`sourced`, `no source`). They are what the agent reads back, so the core keeps
one language. Records written before keep their words (the Study Record is append-only).

- Show a record's `summary`, a tool's `title` and an Explore `text` as written.
- **New**: a link between Workspaces carries `settled`: for each Workspace before the target, in
  order, `{workspace, kind, lines}`, one sentence per point (what the person wrote and answered,
  what they turned down, what the assistant chose for them, each step done to the data with who
  approved it and whether a source supports it). Show it to the manager beside the handoff: the
  next assistant reads the same lines, whole, each opening with the number of its record. A
  Workspace with nothing to say is left out.
- **Changed**: there is no language setting any more. `general.language` left the project settings,
  `language` and `shown_language` left Explore cells. Another language will be designed on its own.
- **Changed**: the kinds of a request to another Workspace are `data_request` (was `xin_du_lieu`),
  `scope_change` (was `doi_pham_vi`) and `design_deviation` (was `sai_lech_thiet_ke`). Requests
  recorded before keep the old kind: show both alike. The label of a read outcome is
  `exploratory` (was `khám phá`).

## Workspace results and the Research Package (new routes)

What a finished Workspace gives a person, and what the four give together. All of it is typed
data: the backend sends no HTML, SVG or image. Every sentence the backend writes is in English;
words a person or the study wrote stay in their own language.

| Route | Gives |
| --- | --- |
| `GET /projects/{p}/workspaces/{w}/results` | the Workspace package, live |
| `... /results?rows=false` | the same without the rows of each analysis; `rows_held` says how many. Use it for the first load: a package is often over 1 MB |
| `... /results?version=n` | the package as kept when a Run ended, checked against its hash |
| `GET ... /results/analyses/{key}` | one analysis with its rows, live only |
| `GET ... /results/files/{name}` (`?version=n`) | one file of `overview.take_away` |
| `POST ... /results/keep` | keep it now as a new version |
| `GET /projects/{p}/research` | the Research Package |
| `GET /projects/{p}/research/files/{name}` | one file of its `take_away` |

**Waiting.** The first read can take up to 45 s. `working: true` means the results are still being
made: show what is there and read again. A Run's results are kept in the background after it ends,
so `kept` can lack the newest version for a moment.

### The Workspace package

| Field | What to show |
| --- | --- |
| `first_screen` | the first screen, whole: `what_it_is`, `about`, `what_was_done`, `most_important`, `more_takeaways` (how many are not shown), `usable_for`, `what_next` |
| `phases[]` | `key`, `name`, `value`, `state`, `summaries`, `outputs`, `ran` (what was done, when, by whom), `parts` (what was gathered: `key`, `section`, `data`, `empty`) |
| `overview.headline` | the typed facts behind the first screen |
| `overview.takeaways` | every point, most important first |
| `overview.analyses` | every figure and table |
| `overview.journey`, `comparisons`, `use`, `next` | how it got here, what is set side by side, what it can be used for, what to ask next |
| `overview.report` | the assistant's words, or null; a Question package says why in `report_missing` |
| `overview.take_away` | the files: `name`, `media_type`, `holds_rows`, `what` |
| `overview.failed` | the parts that could not be made: `{what, error}`. Show it when it is not empty |
| `limitations`, `kept`, `version` | the limits, the versions kept, the version read (null when live) |

`gathered: false` means the kind gives no contents yet; `first_screen` and `overview` are null.

The first screen also has, by kind:

- **Question**: `why_it_matters`, `decides` (`use`, `actions[]`: `{action, when[]}`,
  `same_action`): `when` holds the answers the person tied the action to, empty when they did not,
  `what_stops_the_next_level`, `failed`.
- **Design**: `what_stops_the_next_level`, `designs`.
- **Execution**: `answer` (one item per hypothesis: `answer`, `in_words`, `level`), `level`,
  `beside_the_answer`. Show `in_words` next to `level`, always together. The Workspace's `level`
  (and `usable_for`) is that of its one answer; with several it is null: show each answer's own.
- **Dataset**: `outcome` (the outcome in words, or what is held until it is opened),
  `usable_for_means` (the level in words), `limits_to_state` (what to say beside any use),
  `repairs` (what was repaired), `how_sound` (one line per side of quality: filled, valid,
  consistent, unique, timely), `terms` (plain meanings of the words used). A line that could not
  be made is null and named in `overview.failed`: show the rest.

### A takeaway

```json
{"importance": 4, "because": "answers what the study set out to settle", "kind": "finding",
 "section": "results", "phase": "read", "text": "Fold by fold: 3 of 4 parts higher, 1 lower: ...", "why": null,
 "figure": {"analysis": "folds", "where": {"result": "..."}},
 "basis": [{"analysis": "folds", "where": {"fold": 1}, "field": "difference"}], "ids": ["..."]}
```

- `importance` runs from 5 to 1 and `because` is its meaning in words: show the words. The first
  screen holds every point of importance 5, so do not cut that list without a "show all".
- `figure` is the analysis to draw beside the point; `where` picks the rows to highlight.
- `basis` names the cells its numbers come from. Make each one a link to that analysis.
- `why`, `decided`, `challenge`, `stands`, `figure`, `basis` and `ids` are optional.
- In `report.sections`, a sentence with `not_found` holds numbers that were not in the cells it
  names. Mark them on the sentence; do not hide it.

### An analysis

`key`, `question` (use it as the title), `rows`, `draw`, `n`, `part` (which rows of the data),
`table`, `notes`, `skipped`, `hidden`, `empty`. Some add fields of their own.

- `empty` is a sentence when there are no rows: show it in place of the figure. An empty analysis
  is an answer, for example a power curve that was not estimated.
- `notes` belong under the figure: some change how it is read.
- A null in a cell means not known. Never show it as 0, "no" or "passed".
- On a Design analysis, `basis` lists the plan fields it was read from, not cells.

`draw` is a suggestion: `kind`, then the names of the fields to use.

| `draw.kind` | Reads |
| --- | --- |
| `bar`, `stacked_bar`, `line`, `scatter`, `dot` | `x`, `y` (a name or a list), `color`, `facet`, `size`; `low` and `high` for a band |
| `interval` | one point with `low` and `high`; `y` or `x` names the row; `line` is a reference field |
| `range` | `y` between `low` and `high` |
| `heatmap`, `matrix` | `x`, `y`, `color`; `label`, `scale` |
| `compare` | `pairs`: two fields of one row, side by side |
| `flow` | steps in the order given: `x`, `y` |
| `timeline` | `x`, with `y` and `color` when given |
| `graph` | `from` and `to` of each row; the nodes are in the analysis field named by `nodes` |
| `checklist` | `label`, `value` (true, false, or null for not known) |
| `histogram` | bins from `x` to `x2`, height `y`; `facet` when given |
| `box` | one box per `y`: `low`, `q1`, `mid`, `q3`, `high` name the fields |
| `dumbbell` | two values of one row joined by a line: `x` and `x2` on `y` |
| `upset` | which sets occur together: `sets` names the field listing them, `y` the count |
| `network` | the analysis field `nodes` holds the nodes, `edges` the links, `weight` their width |
| `table` | the rows; `group`, `color` or `order` when given |

- `references` and `rules` are lines to draw (`axis` and `value`, `field`, or `kind: diagonal`).
- `filter` gives the rows to show first: in Execution, `{"analysis": "main"}` hides the
  alternative analyses until asked for.
- Treat an unknown `kind` as `table`: new kinds can come.

### Reading the kinds

- **Design** `expected_and_measured`: each row says in `read_from` which version of Execution's
  results the measured numbers come from. Show it, they can be older than the last run.
- **Execution** `headline.data_version` is the hash of the data the runs read, equal to the hash
  of Dataset's cleaned table. It is null when the runs read more than one version:
  `headline.data_versions_read` lists them.
- **Execution** `forks` and `exploration_results` are not the planned answer. Keep them apart from
  `answers` and show their `status` or `after_the_reading`.
- **Execution** `explorations` rows carry `locked_model_fitted`, `prelude`, `findings` and
  `independent_check` (see the package contents above); a takeaway of importance 4 names the
  analyses with a finding.
- **Question** `hypotheses` rows carry what the stage chose for the design of each hypothesis:
  `claim_kind`, `level` (`exploratory` when stated after looking, else `confirmatory`),
  `outcome`, `population`, `contrast`, `answered_when`, `rivals[]`, `confounders[]`, and
  `for_design_basis` (each field: where in the stage it is read from). An empty list means none
  was named, not unknown.

### The Dataset package

The data Workspace is the one a student may use alone, so its package also stands alone.

| Field | What to show |
| --- | --- |
| `overview.headline` | `rows`, `columns`, `rows_now`, `columns_now` (after cleaning), `row_is`, `domain`, `source`, `time_and_place`, `collected_by`, `made_for`, `not_known`, `outcomes`, `work` (counts of checks, findings, repairs, analyses, charts, runs) |
| `overview.quality` | one row per side of quality: `question`, `value`, `unit`, `figure`; never folded into one score |
| `overview.columns[]` | one card per column: `meaning`, `unit`, `role`, `meaning_source` and `quote`, `known_before_outcome`, `now`, `before_after`, `found` (findings that touch it), `done` (steps), `strength` beside `strength_inside_a_part`, `holds` |
| `overview.comparisons` | `cleaning` (before and after), `other_recipes`, `clean_versions`, `expected_and_seen` (what the person expected against what the data show), `assistant_and_critic` |
| `overview.use` | `level`, `levels[]` (`reached`, `holds`, `missing`, and `limitations` on the level that asks for a clean table), `clean_check` (`said`: the check of the cleaned table in plain words; `limitations`: every limitation it leaves, one sentence each), `rules`, `limits`, `verified` |
| `overview.next` | `questions` the data raise, `open_questions` for the person, `could_be_an_outcome` (columns that could be explained, when none is chosen). A question's `claim` is the code's label ("corrected; weaker once another explanation is taken into account"); `challenge`, when there is one, is the other explanation in the assistant's own words, in its own language. Show them apart, never joined in one sentence |
| `overview.objects` | the record items that takeaways name in `ids`, by id |
| `overview.quality` "on time" | `value` (columns known only after the outcome), `answered` of `of` (the columns of the file, the outcome and the marker columns cleaning added left out) |

**The first screen in words.** `usable_for` is the level the data allow, not a result:
`usable_for_means` says so ("the data can carry a confirmation: ... Nothing is confirmed yet:
every finding here is a lead, to be tested on the sealed rows"). Show `usable_for_means` beside
`usable_for`, always. `outcome` names the outcome column with its meaning. `what_it_is` says why
the cleaned table has more columns (the marker columns the repairs added). `what_was_done` counts
"pieces of analysis code the assistant ran". `limits_to_state` holds what keeps the data from the
next level, then every limitation of the cleaned table and of the study: show all of it.
`terms` explains each word the first screen and the first takeaways use (open rows, part,
strength, sealed, exploration, confirmation, outcome, unit of observation, raised after looking,
importance, Cramér's V, correlation ratio, VIF, ROC AUC, multiverse): show it as a glossary.

**Printable overview.** `overview.take_away` lists `overview.md`: one Markdown document with the
first screen, every takeaway with its numbers and where they are read, and every analysis as a
whole Markdown table (no row cut). It is made from the same results, so it holds what the gate
lets the package hold and nothing more. No HTML: render it as Markdown or offer it to download.

**Where a takeaway's numbers are read.** Besides `{analysis, where, field}`, `{object}` and
`{takeaway}`, a `basis` cell can name a number worked out of cells: `"count": true` (how many
rows or values; `"distinct"`: how many different), `"sum": true` (their sum), `"of": name` (a
field of the analysis itself, such as its `columns`), `{"overview": "comparisons.cleaning.what"}`
(a place of the overview, with `field`: one field or a list of them), `{"object": id, "field":
"columns"}` (a field of an object), `{"ratio": [a, b]}`. A `where` value may be `{"in": [...]}`,
`{"not_in": [...]}` or a bound on another field of the same row (`{">": {"field": "guess"}}`).
An `overview` place or an `of` field that holds a whole part of the overview (a mapping, a list of
them) is counted or added, never read as it is: read as it is, the cell is named "points too wide".
A list cut short ("a, b, c and 4 more") is right when the names of its own clause plus the number
make a count of its cells. For a link, point at the analysis or object named.

**Before the outcome is opened.** When the person has named an outcome but not yet written what
they expect of it, everything that relates a column to the outcome is held back. The outcome's
own rate and class shares may show. What is held:

- analyses that read the outcome beside a column are absent; each outcome keeps one
  `outcome_relations` with no rows and `empty` saying why;
- a run of code that read the outcome says only `held until the outcome is opened`;
- a finding the gate holds is absent, and an id of it inside a text reads
  `(withheld until the outcome is opened)`;
- `first_screen.what_next` asks the person to say which columns are known before the outcome, then
  to write down what they expect.

Show this as waiting, not as missing. Once opened, the same routes give the whole.

**Small groups.** The threshold is the project's smallest cell (5 unless set otherwise).

- A group with fewer rows than that is not named: `hidden` counts the groups and rows left out.
  Show "N small groups (M rows) not shown".
- In `outcome_by_group`, every row sits on one line of its column: a named group, a group shown by
  its size only (`few_cases`), or `(small groups)`, the fold of the groups too small to name.
  `hidden.by_column[c]` gives `rows` and `groups` (not named, or shown by size only),
  `folded_rows` (the rows of `(small groups)`) and `unlisted_rows` (a fold itself too small to
  list). The `n` of a column's lines, one class, plus `unlisted_rows` make the rows read.
- A group large enough but with fewer cases (or other rows) than that shows its size and
  `few_cases: "fewer than 5"`, with `value`, `low` and `high` null. Show the label, never 0.
- Every other group shows in full.

**More than one outcome.** Each analysis that reads an outcome names it in `outcome`, so the same
`key` can appear once per outcome. Group them by `outcome`. `outcomes_together` relates the
outcomes to one another (`a`, `b`, `n`, `how`: `spearman`, `correlation ratio` or `cramers_v`,
`value`, and `low`, `high` for `spearman`). Opening the outcome opens every outcome. To load one analysis of a given outcome:
`GET .../results/analyses/{key}?outcome={column}`.

**Analyses on demand.** `GET .../results/analyses/pair:{a}:{b}` reads any two columns in detail;
`outcome_pair:{a}:{b}` reads the outcome across the two (once opened).

**Analyses to know.**

- `outcome_subgroups` is exploratory: groups of rows (one condition, or two on different columns)
  where the outcome differs from the rest. `comparisons` is how many groups were tested and
  `adjusted` how they were paid for; show both beside the list. A row: `where` (`{column: level}`),
  `class`, `rows`, `value`, `low`, `high`, `rest`, `difference` with its interval, `p_adjusted`,
  `known_before`, `stability`. `differ` is how many groups are under 0.05, tens of thousands on a
  wide table; the 50 strongest are listed (of each class, for an outcome of classes): say both.
- `clusters` and `components` run on every complete row; `skipped` names the columns left out
  (mostly empty) and why. The silhouette is read on a sample
  (`result.silhouette_sample`), and past 5,000 rows so are the comparison with tables that hold
  no groups and the stability (`result.check_sample`: `rows` of `of_rows`).
  The groups of a table are kept by its hash: the second read of the same table, before and after
  the outcome is opened, is quick.
- `plain_model` is a reference for what the columns hold, not a model to use: say so beside it.
- `outcome_by_group_and_part` sets the strength over the whole table beside the strength inside
  each part: show both, a pattern that fades inside parts matters.

### The Research Package

One page for the study, from data to question to design to execution.

| Field | What it is |
| --- | --- |
| `stages_made`, `stages_missing` | which Workspaces it was made from; the page works with any of them missing. `flow[].working` names a stage still making its results |
| `first_screen` | `question`, `why_it_matters`, `decides`, `answer`, `in_words`, `answered` (else `why_not_answered`), `level`, `why`, `usable_for`, `not_usable_for`, `most_important` (5), `also_important` (the other points of importance 5), `stages` |
| `flow[]` | one per stage: `received`, `did`, `headline`, `concluded`, `usable_for`, `handed`, `journey`, `take_away` |
| `handovers[]` | `from`, `to`, `rows`, `counted`: what one stage gave (`given`) beside what the next took (`received`), with `state` and `why` |
| `columns`, `hypotheses`, `limitations` | each one from where it was born to where it ended |
| `lineage.numbers[]` | each number of the result back to its source, in `chain` |
| `breaks` | what does not carry from one stage to the next |
| `effort` | what was done, by whom, and how often the outcome was read |
| `failed` | as above |

- Show `most_important` first and `also_important` right after it, open or one click away. They
  matter as much; five only keeps the first screen readable.
- A merged point keeps every stage's own sentence in `said_by`. Points merge when they come from
  different places (a stage's takeaways, one handover) and share the same words, the same cell of
  a stage, or cells on the same subject; `about` names that subject, or is null. Two points of
  one place stay two.
- The Question → Design rows are what the plan itself holds of the question (`received`, the
  same that the approval page shows): one row per thing asked, `given` as Design received it,
  `evidence_from` naming the cell of the hypothesis it is of. Design's `question_and_design`
  rows have `state` `kept`, `changed`, `undecided`, `limit` or `stated`; in the handover a
  `limit` is `dropped`, and `undecided` and `stated` are `unclear`.
- `state: unclear` in a handover means the record does not say, not that something went wrong.
  `evidence_from` and `evidence_to` name the cell on each side. Where a side has none, show
  "not recorded" and its reason.
- `lineage.numbers[].made_by` is `run`, `plan`, `review`, `seal` or `exploration`, with `how_made`
  in words. Only `run` numbers are results of the planned analysis. `missing` and `why_missing`
  name a link that is not recorded.
- A basis here also has `stage`, since the same analysis key can exist in two Workspaces.

**Files.** A file download answers 202 with `working: true` only when no stage has results yet.
When some are missing it is made from the others, and the header `X-Stages-Working` names the
stages it lacks: say so beside the download. A Workspace file with `holds_rows: true` needs the
right to read the project's raw data, and its delivery is audited. The one with
name `research-package.zip` holds rows and goes to whoever may read the Workspace; `research.zip` carries it, so it has `holds_rows: true` too. `plan.pdf` answers 404 where no
TeX engine is installed; offer `plan.tex`.

## Numbers that say how they were counted (new fields)

Every field is additive and left out when it has nothing to say.

| Where | Field | What it holds |
| --- | --- | --- |
| a result item, and `contents.results[]` | `counted` | sentences on how the rows were counted: units that cross, blank unit ids, rows with no weight, rows both groups name. Show them beside the count of rows. |
| `bend` of a result on an amount | `curve_p` | the p-value of "this is no straight line", of any shape; null when it was not tested. Below the plan's level (`alpha`, 0.05 when left out) with `clear` false, the relation is curved and two straight parts do not describe it: do not say "no relation". |
| `contents.results[]`, `contents.answers[].results[]` | `together` | `{low, high, alpha}`: the range widened for every result read with this one, which the answer is read on; print it beside `low` and `high`. |
| `contents.designs[].rehearsed` | `meant` | how often the range may miss, when the plan set another level than 0.05. |
| `contents.question.purpose`, `POST .../question/purpose` | `a_when`, `b_when` | the answers (`yes`, `more_unclear_size`, `no`, `inconclusive`, `not_answerable`) to what the person asks (`yes`: the difference is there and matters) that they tied to action A and to action B. Compare them with `asked` of Execution's answers, not with `answer`, which is of the hypothesis: "less than the size" that holds is a `no` here. Left out while nobody tied them, or `asked` null: show both actions and choose neither. |
| a plan's `readings[].hypothesis` | `fits_side` | on the predicted side, while whether it reaches the size that matters stays open. Plans made before keep `fits`. |
| the Execution analysis `effect` | `in_words` | the estimate, its range and the size that matters, in the unit of the report. |
| `contents.designs[]` | `drawing` | one sentence: the data name weights, strata or clusters and this method does not follow them. Show it above the number. |
| `decision.p`, `decision.p_adjusted` | `beyond_margin_worse` | the test that the difference lies beyond the size that matters on the worse side. Older readings lack it. |
| a run's `flow[]` | step `weight_missing` | rows left out because they have no weight above zero |

- A finding `GROUPS_OVERLAP` (never blocking) comes with the dry run when rows are in both groups;
  its message says who counts them. `GROUPS_NOT_RUNNABLE` is no longer raised: groups on two
  columns or on ranges run and confirm.
- A result of a plan that weighs its rows, computed before weights were read, comes with level
  `exploration` and the reason; running the analysis again clears it.
- The leakage item `L3.2` can be `warn`: units that cross cannot all be kept whole by one split.
- `verify.py` prints one sha256 as its last line. It is the package's own `sha256`: show that value
  near the download, so a reader can compare the two.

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

Every dataset version item includes `layout` (`file` or `package`) and `resource_count` (the number of package resources; `1` for a file version). Counts come from package metadata without reading table rows. The ordinary version preview returns the primary resource for a package and includes its name in `resource`; masking and audit rules also apply. Single-file download returns `409 USE_PACKAGE_EXPORT` for packages; use the package export endpoint. Bulk download excludes packages. Workspace checks and schema inspection of a package take `resource_name`, the table to read (`409 PACKAGE_RESOURCE_REQUIRED` without it); opening a raw package as a workspace version remains `409 VERSION_NOT_OPENABLE`.

### Published versions: download, publishing again, refusals

All paths start with `/api/v1/projects/{project_id}`.

- `GET /datasets/{d}/versions/{v}/download` now also serves a `published` version: its clean table
  as parquet, for whoever may read the raw file, audited as `data.delivered` (`details.kind`:
  `original` or `published`). An intake still answers `409 DATASET_VERSION_NOT_ORIGINAL`;
  preview stays for original files only. A download holds every row, those kept aside too: it is
  audited, and no opening.
- `POST /workspaces/{w}/data/revisions/{n}/publish` takes `{restatement?, republish?}`. A
  revision already published is published again when what the next stage reads of it changed
  (a decision, a verification); else the answer is the version it has (`201`, the same `id`, and
  `message` says nothing changed). With `republish: true` it is
  published again in any case, under today's checks and label (for a version published under an older rule,
  e.g. one whose level was lowered where a missing fact is now a condition). `source.republished_from`
  says what came out: `{version_id, version_number, same_table, rows: {before, after},
  columns_added, columns_removed, output_sha256: {before, after}}`, and `message` says it in words.
  The same table: the new version supersedes the old one and keeps its seal part (its rows keep
  the part they had). A different table: it is published beside the old one, which stays active;
  no Workspace is told its input is stale; show the difference and let the researcher choose.
  Offer it as a button on a published version of the latest revision.
- `409 PUBLISH_BLOCKED` has the shape of every error, from this route and from
  `POST /workspaces/{w}/runs/{run_id}/finish` alike: `message` at the top, `error.code`,
  `error.reason: "integrity_errors"`, and `error.details[]` with one `{field, message}` per
  integrity error (`field` is its code). The finish route used to send no details.
- The Data handoff's `limitations[]` may hold `{id, kind: "multiverse_capped", text, columns: []}`:
  how many cleaning combinations were possible, computed and kept, and how many were not explored.
- Intake reads a `;` CSV's decimal-comma columns (`"12,5"`) as numbers; each such cell's text is
  in the intake ledger (`source.rewritten_cells`), so the file still comes back whole.
  `source.decimal_comma` says how an Intake read them (absent: recorded before, kept as text); it
  is built again, and its notebook rebuilt, the same way.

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
confirmed. `reason` is a sentence to show. A sampled result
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

### Reasons a person may leave out

Ending a Run as `stopped`, `failed` or `abandoned`, asking for changes to a link, rejecting it or
closing it takes no reason any more (no 422 `REASON_REQUIRED`), and a link takes no `message` (no
422 `MESSAGE_REQUIRED`). `reason` is then null and the platform's line says "no reason given".
Opening the sealed part still asks for one.

### Explore session titles

Session items include `title_source` (`default`, `data`, `auto`, or `user`), `first_question` (up to 160 characters, or null), and `dataset_names` (in loaded order). New empty sessions use `New analysis`; loading data names the session until an answer generates a title in the background. A non-empty `PATCH /projects/{project_id}/explore/sessions/{session_id}` title is user-owned and never replaced; send `{"title":""}` to reset to the current data/default title and allow the next answer to generate one. `POST /projects/{project_id}/explore/sessions/{session_id}/title/regenerate` returns 202 and regenerates from the first successful question; it returns 409 `TITLE_IS_USER` for user titles or `TITLE_NO_ANSWER` when no answer exists. Refresh session data to see the asynchronous result.
