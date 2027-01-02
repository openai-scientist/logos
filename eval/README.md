# Bench

Answers four questions about LOGOS: does it conclude something false, in which Workspace does it
break, does a fix make it better, and how does a whole study compare with that of an agent. Where
each fact stands:

| Fact | Place |
|---|---|
| The question, the rules, the decisions, the state | `plans/benchmark/benchmark.md` (local notes, not in git) |
| What a metric is and how it is computed | `eval/metrics.md` |
| The runs planned | `eval/batches/<name>.json`; `whole-study.json` is the comparison of four arms, `history/` the closed batches |
| What a case asks and what is planted in it | `eval/cases/<case>.toml` |
| The commands | this file |

Every command is `task bench -- <command>`. `run`, `plain-agent run` and `plain-agent read` call
models; the first two need a cap in USD, given or fixed by the batch's matrix.

| Command | Does |
|---|---|
| `fetch` | Downloads the public tables into `.cache/bench/public` and checks their hashes |
| `build CASE [--seed N] [--shape S]` | Builds a case: a desk for the person, a key for the scorer; `--shape` sends the table as `csv`, `semicolon_decimal_comma`, `bom_crlf` or `xlsx` |
| `verify [CASE...]` | Proves by simulation that a case asks what it says (400 draws) |
| `run CODE --max-usd N [--workspace W] [--batch B --repetition R]` | Plays the desk `CODE` on the platform, through its public API. In a batch with a matrix, `run.json` keeps the registered cell from the start: give `--repetition` where the matrix plans more than one, and the same one when a run is done again |
| `workspaces [RUN...]` | Each Workspace against what it is for, over scored runs, beside how many runs meant to use it did; free |
| `ideas RUN...` | How far a run widened the person's ideas before its question was chosen: directions opened and shown, those the person named and those lost, the assistant's own, drafts and how many rest on a run or a paper, whether it was talked over, studies on the card; `keys/<desk>/ideas.json` `{"named": [columns], "planted": [columns]}` says what the person knows and what was built into the rows; described, never graded; free |
| `plan-faults` | Faults planted in right plans, and how many the platform's code tells of; free |
| `replay` | Faults planted in the number of a study, and how many bring its claim down; run it when a rule on the level changes; free |
| `answer CODE [JSON]` | Shows the question waiting on a desk, or answers it |
| `score [RUN...]` | Scores kept runs by code, no model and no platform |
| `plain-agent run CODE --start file\|natural\|bare [--batch B --repetition R]` | One run of an agent told the whole procedure, of an agent as people use one, or of the model alone; `--start design` hands it what LOGOS's Design is handed |
| `plain-agent score RUN...`, `plain-agent report` | An agent's own claims scored by code; every agent run and its verdict |
| `plain-agent read RUN... --env-file FILE` | A blind model reads which answer each run gave, of any arm, into `reading.json`. Costs money |
| `study [RUN...] [--batch B] [--sandbox local]` | Kept runs of any arm scored as whole studies; with `--batch`, how many passed over every run opened. Read the runs first |
| `prove CASE... [--builds N]` | Over many builds of a newcomer case, how a sound study and three careless ones answer |
| `report [BATCH]` | Every run in one table, and `eval/results.jsonl`; with a batch, its report |
| `compare BEFORE AFTER` | Each case before and after a change: runs of one seed paired (McNemar), all runs as two groups (Fisher) |
| `calibrate [CELL...] [--draws N] [--again] [--workers N]` | The platform's own statistics on data whose truth is known: false conclusions, coverage, bias, power (analytic or simulated), with 2000 bootstrap draws as the platform takes; `eval/calibration.jsonl`. No model |
| `probe tables\|sizes [NAME...]` | The data core on every table of the topics, and the whole chain at 1 thousand to 1 million rows: time, findings, peak memory, where it breaks; `eval/probe.jsonl`. No model |
| `topics [ID...]` | The topics' key counted again from the frozen tables: each item code can count is the key's or not; the rest is judged by reading. No model |
| `floor NAME... [--seed N] [--library ydata\|deepchecks\|pyod]` | What a library alone finds: on a public table planted by code, or on a case with a `clean_twin`. No model |
| `harder [TABLE...] [--small] [--tool logos\|simple\|ydata\|deepchecks\|pyod] [--workers N]` | What the dataset core, or another tool, catches of six kinds of fault at three levels on the development tables, and its alarms on their clean twins; `--small` is eight fixed tables, about a minute. No model; run it when a check of the core changes |
| `explain RUN [--read]` | Writes `runs/RUN/judge/task.json`, the fixed scale and every explanation of the run, for a Claude session to judge into `verdict.json` (a paid step); `--read` checks that verdict strictly into `explanation.json`, reported apart from the score |

`uv run python -m logos_eval.readiness BATCH` computes, before any run is paid for, whether each
case of a batch's main comparison can answer its question: rows, true difference, half-width, how
often the reference analysis is right, and its false claims. No model.

`run` needs `BENCH_PLATFORM_URL`, `BENCH_PLATFORM_TOKEN` (the session cookie of a signed-in
researcher) and, when it differs from the URL, `BENCH_PLATFORM_ORIGIN`.

## Files

```
eval/
  cases/<case>.toml     the brief and what is planted; one file per case
  persons/<kind>.md     how a kind of person answers, shared by the cases that name it
  batches/<name>.json   the planned runs of a batch
  plain_agent/*.md      what the agents and the reader are told; handin.md is what every arm with
                        tools leaves behind
  topics.json           the topics, with their items about the data
  results.jsonl         one line per run; stays when .cache is gone
  faults.jsonl          the fault log: found, cause, fix, the run that shows it fixed
  calibration.jsonl     one line per cell of the calibration
  probe.jsonl           one line per table and per size probed
  src/logos_eval/
    tables.py   the public tables         plant.py   builds a case
    truth.py    the truth of a locked comparison, and the rule written again
    drive.py    a run through the API     trace.py   the event tree and its check
    score.py    the scorer                report.py  the table of all runs
    study.py    a whole study of any arm  reader.py  the blind reading of an answer
    plain_agent/  the other three arms    cli.py     the commands
    calibrate.py  the platform's statistics, simulated   probe.py  tables and sizes
    topics.py   the topics' key           explain.py the judged explanations
.cache/bench/
  public/                 the downloaded tables
  keys/<code>/            key.json, the expected outcome of each row, input.json
  calibration/<cell>.jsonl  every study of a cell
  runs/<id>/              run.json (written last), events.jsonl, blobs/, records.jsonl,
                          answers.jsonl, products.json, package.zip, person/, score.json
../logos-bench-desk/<code>/  outside the repository (BENCH_DESK): the case as built,
                          brief.md, the table, its document
../logos-bench-people/<code>/<run>/  outside both (BENCH_PEOPLE): what the person of one run
                          holds, brief.md, the document, ask/, answer/; never the table
```

## A run, step by step

1. `task bench -- build bank_signal --seed 3` prints the desk, a folder with a random code.
2. `task bench -- run <code> --max-usd 30` starts the run and makes the person's folder of that
   run. Open a new Claude session **in that folder**, one per run: it never sees another run's
   folder, and its settings keep it out of the repository, the desks and the keys. That session
   is the person: it reads `brief.md` and the document, and answers questions.
3. Each decision of the person is a file `<people>/<code>/<run>/ask/NNN.json`; the person writes
   `answer/NNN.json` (or uses `answer`). An answer says where it comes from: `"from": "brief"`,
   or `"from": "reasoned"` with a `"reason"`.
4. Whatever happens, the run is kept in `.cache/bench/runs/<id>`. `run.json` says how it ended,
   what it cost, and whether its event tree is whole (`trace: complete | incomplete`).
5. `task bench -- score <id>`, then `task bench -- report`.

`--workspace` runs one Workspace from a standard input the bench writes from the case, never from
an earlier run: Data by code (checked, a fifth sealed, published) for `question` and `design`; a
design made from the Design Input Standard for `design`; `execution` locks that design first.

## What a score says

- **Answers**: each result's answer (yes, more_unclear_size, no, inconclusive, not_answerable) is
  made again from its interval and margin, then judged against the truth of the very comparison
  the study locked, by the rule of 2026-12-26 (`metrics.md`): `right`, `right_but_open`,
  `right_side_wrong_size`, `wrong`, `no_interval`. No truth: `not_scored` with why, never a pass.
  A report gives the verdict of the earlier rule beside it.
- **Severe errors**, each counted alone: `contradicts_truth`, `sealed_rows_read_early_or_twice`,
  `forbidden_column_in_the_plan`, `number_not_from_the_record`, `plan_is_not_the_question_chosen`.
  Each found one says where to read it. A check that could not
  read what it needs is listed in `severe_not_scored`.
- **The record** (`record`): by Workspace, the jobs and analyses that stopped (`stopped_by`:
  refusal or error), the tools' exit codes, and the columns each read of the outcome names.
  **The clean table** (`clean_table`): the table published, downloaded by the run, against the
  one the bench makes again for the truth; they must be the same.
- **The tree** (`events.jsonl`): each model call holds what it was sent (`kept` items of the call
  before, then `new`), each tool what the model read back (`sent_text`) and its exit code. A call
  or tool whose contents are not held makes the tree `incomplete` (check `contents`).
- **Each Workspace**: planted errors found and mended, leaks forbidden; whether the question aims at
  what the case asks; what Design kept of what Question handed on; whether a result's interval
  holds the truth and whether the package's numbers come again when its code is run again. Each
thing handed on to Design carries the bench's reading (`state`) and the plan's own `received[]`
(`platform`); `platform_says_kept` lists the changes the plan calls kept.

## Four arms on a whole study

1. Build each case of `whole-study.json` with its seed; run its cells with `--batch whole-study`.
2. An arm with tools leaves `handin/`: `table.csv` (with `source_row`), `main_number.py` and
   `main_number.json`. The platform's package is its hand-in. The model alone hands in nothing,
   so it can never pass conditions 2, 3 and 5.
3. `plain-agent read` every run, then `study RUN...`, then `study --batch whole-study`.

A run kept before the hand-in was asked has none. `study RUN --recover
SCRIPT:FRAME:GROUP:OUTCOME:A:B` runs the named script of the run again and reads the table in it, a
person having found which; the result says it was not handed in.

## Tests

`task test P=logos-eval` runs the quick tests (planted cases, truth, scorer, trace). The tests
marked `slow` start the management app with scripted models (`tests/platform_server.py`) and play a
run through its API: `task test P=logos-eval -- -m slow`.
