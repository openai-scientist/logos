# Concurrent workspace runs: frontend handoff

## Read-only Studio

Open a finished run with its original workspace ID. Pass `?run_id=<id>` to every run-scoped
Studio GET and include both IDs in client cache keys. This applies to completed, stopped,
failed and abandoned runs. A stopped run may have no results for steps it never reached.
Omitting the selector retains live-run selection and never defaults to a finished run.

Under `/api/v1/projects/{project_id}/workspaces/{workspace_id}`, read `/phases`,
`/data/progress`, `/data/dictionary`, `/data/findings`, `/data/handoff` and
`/question/progress` as usual. `GET /data/eda?run_id=<id>` returns the most recent successful
EDA job in `data`, or `null` when none was saved. Use `data.result` for the saved charts.
Do not submit EDA jobs, create sessions or issue other mutations while viewing history.
Run-scoped mutations against a finished run return HTTP 409 `RUN_MISMATCH`.
Workspace-wide views and lifecycle endpoints keep their own selection rules.

## Live runs

A workspace can contain several active runs. The Dataset, Hypothesis, Experimental Design and Execution stages retain one workspace while users explicitly start and select runs. Keep the selected run ID with the active view and send it on run-specific requests as `?run_id=<id>`; requests without it retain legacy behavior when zero or one run is active. When more than one run is active, run-specific operations return HTTP 409 `RUN_ID_REQUIRED`. An explicit stale or foreign ID returns HTTP 409 `RUN_MISMATCH` on active-run operations. Display the error and ask the user to select an active run; do not silently select the latest run.

`POST /projects/{project_id}/workspaces/{workspace_id}/runs` explicitly starts a run and returns its `id`, `number`, `status`, configuration, inputs, and `work` in the usual response `data`. Run numbers increase within the workspace. Multiple runs can be running at once. `GET` on the same path lists all runs; `GET .../runs/{run_id}` returns that run, its records, metrics and outputs, with `after`, `limit`, and `next_after` for pagination. Historical detail remains addressable by path ID after finishing.

`POST .../runs/{run_id}/finish` finishes only that run; the body provides `status` and, for `stopped`, `failed` or `abandoned`, a `reason`. The response contains the finished run with frozen outputs and metrics. A running or approval-waiting assistant session of that run returns `RUN_BUSY`; an already finished run returns `RUN_FINISHED`. Stopping one run does not stop another. Existing completion and handoff review requirements still apply.

`GET /projects/{project_id}/history` and workspace run lists are workspace-wide history. Project modules expose `open_runs` for every running run; the legacy singular `open_run` is populated only when exactly one is active. Configuration views list all affected `open_runs`.

The query selector applies only to endpoints integrated with the run-scope contract; consult the endpoint's OpenAPI description and the backend integration status before exposing a stage as concurrent. A selected run does not make shared workspace configuration or pinned inputs private. Legacy data written before run ownership was tracked is backfilled by the migration; records without an attributable owner remain workspace-wide. Do not infer ownership from record sequence ranges.

For a Question Run based on an accepted Data handoff, pass `question_link_id` in the start body. The selected link must be accepted for this Question workspace, its approved input must remain pinned and current, and its documents and publication must still be available. The Run snapshots that link's `question_intake`, `question_data`, source lineage and approval conditions; select a specific link even when several have been accepted. Do not combine `question_link_id` with `question_intake`; for a new literature-only Run supply `question_intake` directly. A DSW intake requires an accepted link. Accepting a link only pins its approved inputs and never starts a Run. Invalid selection returns `HANDOFF_UNAVAILABLE` or `ITEM_SUPERSEDED` (409), or `NOT_FOUND` (404); no Run is created.

Starting work in Dataset, Hypothesis, Experimental Design or Execution requires an existing selected active Run. Without one the operation returns 409 `RUN_ID_REQUIRED`; explicitly start a Run first. The separate Explore workflow is unaffected.

## Starting a Data run

Every new Data run requires exactly one version from this project, supplied as
`"inputs": [{"dataset_version_id": "<uuid>", "role": "primary"}]`. The role defaults to
`primary`; do not send keys, other roles, or additional versions. The version can be a normal
intake or published version, or a Dataset Collection version with `layout: "package"`. A
collection uses its saved resource roles, keys and order; the start request cannot override them.
Choose the aim as well. After previewing a collection, include its returned `package_sha256`
on the input to reject a stale preview if its saved configuration changed. The same request body can be sent to `POST .../runs/preview` to validate
and measure the input without creating a run. Its `datasets` contains the single version, and
`combination` includes the measured row count, layout and package hash (null for a file), along
with the collection combination report. Invalid, unavailable or changed input is rejected.

For `aim: "predict_or_test"`, omit `split` to leave the decision to Intake. To choose a split
up front, send the same fields to preview and start. For example, this configuration keeps all
rows for each customer together and requests a 20% holdout.

```json
{
  "aim": "predict_or_test",
  "outcome": "churn_next_30d",
  "split": { "method": "by_group", "column": "customer_id", "fraction": 0.2 }
}
```

Include the usual title and single input. Both `by_group` and `by_time` require a column other
than the target. Omit the column for `random` or `tail_by_order`. The fraction defaults to
0.2 and accepts 0.05 through 0.5. Whole groups and tied timestamps can change the actual count.
Preview validates against the selected table and returns `split`. Start records `plan.split`.
The initial checks job applies the seal before checking the outcome. Read the actual counts
from `result.seal` when that job finishes. Manual splits require an outcome and initial checks.

Set `defer_checks: true` to explicitly open the run and its recipe without queueing checks or
starting an agent turn, even if `until` is provided. Select the returned run ID when sealing or
later submitting checks. Without this option, checks are queued at start and an `until` value
starts the agent. Preview reports these decisions in `queues_checks` and `starts_agent`.
The selected version and measured input are retained in the run history.
