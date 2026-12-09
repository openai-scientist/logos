# Frontend handoff

What the frontend can read from the backend and what it still does wrong. No HTTP route, status
code or existing enum value changed. Every field below is additive.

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
research package. `stage` is `dataset`, `hypothesis`, `experiment_design` or `execution`. A stage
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

Errors: 503 `FORMULATOR_OFF` when the explorer is not configured, or no model is (the data agent's `LOGOS_AGENT_*`, else the stage model saved by an admin); 409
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
