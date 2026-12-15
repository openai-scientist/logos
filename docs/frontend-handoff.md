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

`POST /workspaces` `{kind: "execution", name}`; the accepted link pins the family. Phases (on
`GET /workspaces/{w}/phases`): `receive`, `run`, `confirm` (not applicable when no member
confirms), `read`, `package`.

The Workspace goes on by itself. Accepting the link starts the development runs; once they end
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
