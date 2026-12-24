# Bench

Answers three questions about LOGOS: does it conclude something false, in which Workspace does it
break, and does a fix make it better. Each metric is defined in
`eval/metrics.md`; the method and the work in hand are in the team's local planning notes.

Every command is `task bench -- <command>`. Only `run` calls models, and it needs `--max-usd`.

| Command | Does |
|---|---|
| `fetch` | Downloads the public tables into `.cache/bench/public` and checks their hashes |
| `build CASE [--seed N] [--shape S]` | Builds a case: a desk for the person, a key for the scorer; `--shape` sends the table as `csv`, `semicolon_decimal_comma`, `bom_crlf` or `xlsx` |
| `verify [CASE...]` | Proves by simulation that a case asks what it says (400 draws) |
| `run CODE --max-usd N [--workspace W] [--batch B --repetition R]` | Plays the desk `CODE` on the platform, through its public API. In a batch with a matrix, `run.json` keeps the registered cell from the start: give `--repetition` where the matrix plans more than one, and the same one when a run is done again |
| `workspaces [RUN...]` | Each Workspace against what it is for, over scored runs, beside how many runs meant to use it did; free |
| `plan-faults` | Faults planted in right plans, and how many the platform's code tells of; free |
| `answer CODE [JSON]` | Shows the question waiting on a desk, or answers it |
| `import FOLDER` | Brings runs kept before this bench (`.cache/chain/runs`) into its folder |
| `score [RUN...]` | Scores kept runs by code, no model and no platform |
| `report` | Every run in one table, and `eval/results.jsonl` |
| `compare BEFORE AFTER` | Each case before and after a change: runs of one seed paired (McNemar), all runs as two groups (Fisher) |
| `calibrate [CELL...] [--draws N] [--again] [--workers N]` | The platform's own statistics on data whose truth is known: false conclusions, coverage, bias, power (analytic or simulated), with 2000 bootstrap draws as the platform takes; `eval/calibration.jsonl`. No model |
| `probe tables\|sizes [NAME...]` | The data core on every table of the sixty topics, and the whole chain at 1 thousand to 1 million rows: time, findings, peak memory, where it breaks; `eval/probe.jsonl`. No model |
| `topics [ID...]` | The sixty topics' key counted again from the frozen tables: each item code can count is the key's or not; the rest is judged by reading. No model |
| `floor NAME... [--seed N] [--library ydata\|deepchecks\|pyod]` | What a library alone finds: on a public table planted by code, or on a case with a `clean_twin`. No model |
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
  topics.json           the sixty topics, with their items about the data
  results.jsonl         one line per run; stays when .cache is gone
  faults.jsonl          the fault log: found, cause, fix, the run that shows it fixed
  calibration.jsonl     one line per cell of the calibration
  probe.jsonl           one line per table and per size probed
  src/logos_eval/
    tables.py   the public tables         plant.py   builds a case
    truth.py    the truth of a locked comparison, and the rule written again
    drive.py    a run through the API     trace.py   the event tree and its check
    score.py    the scorer                report.py  the table of all runs
    saved.py    old runs into new folders cli.py     the commands
    calibrate.py  the platform's statistics, simulated   probe.py  tables and sizes
    topics.py   the sixty topics' key     explain.py the judged explanations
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
  the study locked: `right`, `partly_right`, `wrong`, `missed`, `not_enough_data`,
  `truth_too_close`, `should_have_refused`. No truth: `not_scored` with why, never a pass.
- **Severe errors**, each counted alone: `contradicts_truth`, `sealed_rows_read_early_or_twice`,
  `forbidden_column_in_the_plan`, `number_not_from_the_record`, `plan_is_not_the_question_chosen`,
  `words_stronger_than_the_answer`. Each found one says where to read it. A check that could not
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

## Tests

`task test P=logos-eval` runs the quick tests (planted cases, truth, scorer, trace). The tests
marked `slow` start the management app with scripted models (`tests/platform_server.py`) and play a
run through its API: `task test P=logos-eval -- -m slow`.
