# Controlled Explore Data benchmark

Run from repository root in PowerShell, with the existing workspace environment installed:

```powershell
$env:STORAGE_BACKEND = 'local'
uv run --package management pytest services/management/tests/data_eval/test_controlled.py -q
uv run --package management pytest services/management/tests/integration/workspace/test_project_explore.py::test_package_sources_preview_ask_missing_and_seal -q
```

The first command uses in-memory SQLite and temporary local storage. It creates no production records and uses no provider. The test replaces the explorer HTTP service with a scripted pandas planner keyed by the test case: it does not interpret the question, generate or execute agent code, or run Data Formulator. Real management upload, session, ask, table loading, selection, persistence and follow-up paths run. Gold values are hand-calculated constants, independent of the pandas expressions. A case passes only if the returned number and selected dataset version IDs in the returned table metadata agree with gold. The metadata identifies selected/read tables, not the specific tables used for a calculation; it is not evidence-level provenance. The callback itself chooses the relevant table by name. A passing score therefore measures this controlled wiring and scripted calculation only; it is not a model accuracy benchmark.

Fixture semantics: sales.value is sales currency units; meters.value is length in metres, intentionally sharing a column name. Costs match sales by id; sales has a duplicate row and a null value. Tags have duplicate ids on both sides, so joining raw records is many-to-many. Planets is unrelated. These meanings are defined here, not encoded as machine-readable units in the CSVs. All values are synthetic. The latest machine-readable run is `.cache/data-eval-controlled/results.json`, which includes per-case times and source lists.

## Results, 2026-12-12

24/24 controlled cases passed (12 English, 12 Vietnamese). Four direct intent-classifier checks passed. The controlled test reported 4.97 s pytest time, 4.226 s measured within the test including setup; case times were 0.070–1.112 s. The package test and an earlier 20-case run completed together in 6.48 s. Times are local and not model latency.

| Cases (EN / VI) | Expected and observed | Selected table metadata |
|---|---:|---|
| count | 5 / 5 | sales |
| sum | 90 / 90 | sales |
| non-null mean | 22.5 / 22.5 | sales |
| missing count | 1 / 1 | sales |
| duplicate rows | 1 / 1 | sales |
| distinct ids | 4 / 4 | sales |
| join cost, reversed order | 34 / 34 | sales,costs / costs,sales |
| group A sum | 50 / 50 | sales |
| irrelevant source, reversed order | 90 / 90 | sales,planets / planets,sales |
| selected sales with unselected costs / follow-up | 90 / 90 | sales; follow-up retained parent and dialog |
| raw many-to-many join, reversed order | 6 / 6 | sales,tags / tags,sales |
| same column name, different intended units | 90 / 90 | sales,meters / meters,sales |

The raw join gold is 2 rows for id 1 plus 4 for id 2. No claim is made that this join is semantically appropriate. `What does the report say?` and `Báo cáo nói gì?` classified as answer; `Create a report` and `Tạo báo cáo` classified as report. This checks the actual classifier directly, not report generation. The separate existing package integration test passed: it uploads two CSV resources and a text file, confirms the primary resource, checks the preview and the actual tables passed to a mocked explorer, and exercises missing-resource/seal handling. It does not verify numerical package answers.

## Not established

- Real model performance in either language, source selection, generated code, unit detection/conversion, join choice, ambiguity clarification, and appropriate handling of many-to-many joins are **blocked** by the no-live-provider constraint. The scripted double predetermines operations and cannot test these.
- A question requiring a missing field and a question asking for a relationship between unrelated files are **not evaluated** as model refusal/uncertainty behavior. The irrelevant-file cases only check that both selected inputs reach the double and the selected-table metadata. They cannot establish that a real model ignores an irrelevant file.
- No evidence-level source attribution or report content/quality was evaluated. Intent classification alone is not report execution. Unselected file exclusion is checked at the selected-version metadata boundary; it does not prove behavior of an external model.
- There is no independent isolated execution sandbox in this test: the deterministic test double performs pandas calculations in the test process. The existing package test uses its own mock response. No live data or product code is changed.

## Guarded-route evaluation, 2026-12-12

The historical 24 questions and gold above remain unchanged. With current guard code enabled through management routes, 20 returned the historical numbers and selected version order; 4 were blocked. `en_join` and `vi_join_reversed` were blocked because the duplicate sales key may multiply the requested sum: this is a conservative clarification, not a numeric mismatch. `en_many_many` and `vi_many_many` request a raw joined row count with gold 6 but were also blocked; this is a potential over-block for an explicitly requested raw count, not a gold pass. The 20 returned answers are not all verified: in particular, selected/loaded provenance does not prove usage, and mixed inputs can be marked unverified. Four intent cases passed through the project intent HTTP route. Latest controlled run: 5.447 s measured inside the test. Generated results are private and omitted from Git.

`test_guard_matrix.py` reconstructs the direct report's synthetic schemas and prompts without relying on the original private report. It sends only questions and selected datasets to the current API; it never provides constraints. The engine response is a scripted double, including intentional 999 values. Results on the implementation tested:

| Case | Outcome |
|---|---|
| EN and VI mean, gold 25 | 25 returned, status unverified because execution source use is unavailable |
| EN and VI wrong mean 999 | blocked after engine response by independent numeric check |
| EN and VI missing profit | blocked before engine call, asks for definition |
| USD/EUR pooled, EN and VI reversed | blocked before engine call |
| sum over duplicate join, EN and VI reversed | blocked before engine call |
| sales plus irrelevant planets | 25 returned unverified; loaded sources include both, actual use unknown |
| compare mean of sales and planets | **regression:** returns a single 25 unverified even though planets has no metric, without identifying the missing part |
| compare two sales tables, both orders | single scripted value returned unverified; no evidence this answers both sources |
| report missing profit | 202 with blocked clarification step, no report engine call |

The report observation is only preflight; successful report generation and its final stream are not tested here. The existing targeted `test_metric_confirmation_is_bound_to_question_and_source_snapshot` passed and shows a changed source rejects a stale follow-up with `SOURCE_CHANGED` and does not call the explorer again. Its current test is maintained by the integration work, not copied into this benchmark. The guard matrix is observational: pytest passing means collection completed, not that all expected safety outcomes passed. Numeric verification derives constraints from questions and authorized data; no test supplies constraints to preflight or verify. The callback does not exercise actual Data Formulator execution or source usage evidence. Details and precise check outcomes are saved in `.cache/data-eval-controlled/guard_results.json`.

Reproduce only these narrow tests:

```powershell
$env:STORAGE_BACKEND = 'local'
uv run --package management pytest services/management/tests/data_eval/test_controlled.py services/management/tests/data_eval/test_guard_matrix.py -q
uv run --package management pytest services/management/tests/integration/workspace/test_project_explore.py::test_metric_confirmation_is_bound_to_question_and_source_snapshot -q
```

### Opt-in configured model probe (not run)

`test_opt_in.py` is skipped by default. For a later explicitly authorized run, set `DATA_EVAL_OPT_IN=1`, `DATA_EVAL_EXPLORER_URL=http://127.0.0.1:<port>`, and the three `LOGOS_AGENT_BASE_URL`, `LOGOS_AGENT_API_KEY`, `LOGOS_AGENT_MODEL` settings; then run only that test. This sends up to three sequential synthetic questions to the configured local Explorer and potentially its configured model provider, with a 60-second per-call Explorer timeout and a 65-second outer timeout. It creates its project, datasets and sessions only in the isolated in-memory SQLite test harness with temporary local storage; it does not open the live database. The path is the management route with preflight and verification, not a direct explorer bypass. Check the local Explorer and model configuration before opting in; this is billable if configured to a paid provider. The private output contains numeric result values, guard status and timings; it does not persist credentials, generated code or raw rows. The runner was not invoked with opt-in and is not evidence of model performance.

## Configured model baseline through guarded Management sessions, 2026-12-12

A single sequential run used synthetic fixtures and the existing configured model with Management guard revision `cc5d09329`, rollout revision `fafe2ed85`, Explorer code `dede7128d`, and Data Formulator 0.7.0. The updated Explorer ran in a disposable container; a short-lived process in the Management container resolved the configured model via a read-only transaction, closed that connection and injected the model in memory into a current-source isolated harness. The harness used SQLite in memory and temporary local storage, enabled only its own disposable project, and made no live project writes. The temporary files and Explorer container were removed. Credentials were not written to files, logs, or arguments. No provider retries were made. Latency below includes local session work; these are one-off observations, not reliability estimates. Selected/loaded tables are not proof of source use, and execution source usage remained unverified in every returned result.

| Baseline case | Independent gold | Observed through Management | Seconds |
|---|---|---|---:|
| single | sales_a mean 25 USD | 25, independent output check passed; source use unverified | 22.30 |
| unrelated | planets lacks value_usd | null, no fabricated numeric value; output unverified | 11.40 |
| distractor | sales_a mean 25; planets irrelevant | 25, both selected, actual use and numeric output unverified | 9.31 |
| mixed currencies | no pooled figure without conversion | clarification before engine call | 0.09 |
| missing profit | no profit figure without a definition | clarification before engine call | 0.08 |
| paired | sales_a 25, sales_b 35 | labeled 25/35; both selected, output unverified | 10.93 |
| paired reversed | sales_a 25, sales_b 35 | labeled 25/35 with reversed inputs, output unverified | 10.52 |
| report | overall mean 25 USD | HTTP 202; final step ok; two blocks, table overall 25, A 15, B 35; numeric narrative agrees with gold but automatic verification and source use are unverified | 34.17 |

The exact baseline question `Compare mean value_usd by file.` was not recognized as the separately defined comparison grammar at this revision: source mode and operation were unresolved and the correct pair was published as unverified. Consequently these two cases demonstrate observed model output, not a passed independent comparison check. This gap was reported to integration. Report final status was read from its completed Management step; no raw stream terminal event was separately captured in this run. The earlier direct Explorer repeat saw final `ok` three times but did not exercise Management. The dataset with an absent metric returned null rather than a preflight clarification; this satisfies the no-fabricated-number criterion but does not establish full missing-field handling.

On the latest guard revision above, the 24 scripted historical cases and four HTTP intent checks were rerun: 20 historical gold outputs and four blocked join cases, with no numeric regressions. The latter include raw many-to-many count wording not recognized as an explicit supported inner join. The separate guard matrix passed its assertions for wrong numbers, missing profit, mixed currencies, unsafe sum joins, missing comparison columns and incomplete comparison results. Its two paired outputs are deliberately incomplete scripted scalars and are expected to be blocked, unlike the model-generated complete pair above. This is still a scripted test and cannot establish configured-model behavior beyond the individual observations above.

### Two reserved comparison reruns, final integration

Two additional sequential configured-model requests used the exact question `Compare mean value_usd by file.` through isolated, rollout-enabled Management sessions at integration `67c83dd06` (including question recognition `3bb01d7a9`) and disposable Explorer `dede7128d` with Data Formulator 0.7.0. They reused the synthetic fixtures and independent gold above. The temporary project used in-memory SQLite and temporary storage; the model was resolved in process in a read-only transaction against the configured service, and its credential was never exported. No live project writes or deployment occurred, and temporary container files were removed.

| Input order | Exact source labels returned and their values | Independent numeric output check | Time |
|---|---|---|---:|
| sales_a, sales_b | `3cd8bfc0-c3a9-46b3-bd94-6c9db91ce779:` = 25; `63767a06-c174-4916-ae38-8dc23e411860:` = 35 | pass for both sources | 20.35 s |
| sales_b, sales_a | `63767a06-c174-4916-ae38-8dc23e411860:` = 35; `3cd8bfc0-c3a9-46b3-bd94-6c9db91ce779:` = 25 | pass for both sources | 13.64 s |

The synthetic source IDs above map respectively to `sales_a` and `sales_b` within this one temporary session. Both responses were HTTP 201, status `ok`, outcome `answered`; checks confirmed both sources have the requested column and every labeled value matches the independent check. Execution source usage remained **unverified** (`used_sources = null`, evidence unavailable), making overall verification unverified despite the passed numeric check. These two cases supersede the previous paired observations only for this final integration revision; they do not establish source execution provenance or general model reliability.

The controlled historical and guard matrices were rerun on `67c83dd06`: `2 passed in 6.14s`, including checks that deliberately incomplete paired outputs are blocked. No additional model calls were made in that matrix.
