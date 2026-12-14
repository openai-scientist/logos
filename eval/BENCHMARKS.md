# LOGOS benchmarks

`eval/` holds one benchmark: one runner, one shared scorer (`trust`), and a suite for each thing
measured. "Eval" and "bench" mean the same thing here. A part is built together with the stage it
measures.

## Rules of publication

- Every published rate is a count over a count (for example 7 of 12), never a bare percentage,
  and names the commit, the scorer hash, the answer key hash and the model.
- A bench run measures the whole system as built, with the real agent and the real models,
  and pays what that costs: no fake model, no stubbed stage, no shortcut past the platform's API.
  Each run records the money and tokens it spent. The `fake` adapter only tests the scorer and
  is never a bench result.
- Failures are published with the passes. A run that crashed counts as a failure of every score
  it did not reach.
- A change to a scorer starts a new series: numbers from two scorer hashes are not compared.
- A benchmark must be able to fail its owner: the answer key is computed by code from the data
  and frozen before any system runs on it, and the scorer imports no system.
- No LLM judge before it is calibrated against blind human grading (kappa at least 0.6).
- An external benchmark is used with its own answer key and licence terms; its data is not copied
  into this repository.

## Levels

| Level | Parts | State |
| --- | --- | --- |
| S, one stage | S1 data understanding | built, MVP tier (`eval/s1/`, `task bench:s1`) |
| | S2 question and literature | key, `sheet` baseline and `question_checks` control arm built, MVP tier (`eval/s2/`, `task bench:s2`; the control arm needs `BENCH_PLATFORM_URL`, `BENCH_PLATFORM_TOKEN` as S1's); `logos`, `plain_agent` not built |
| | S3 analysis design and execution | not built, built with the Analysis stage |
| | S4 reporting | not built, built with the Writing stage |
| E, end to end | the research journey, data to research question | not built; the one suite that crosses Workspaces: what the data stage handed on is checked there, not in a bench of the link alone |
| Y, system properties | Y1 to Y7 | not built, built with the stage that gives each property; cost and speed are measured on every run (see Performance) |

## The runner: one contract, one set of rules, one report

    task bench -- run --suite S --tier small --fake-model          # free: a diagnosis, no result
    task bench -- run --suite S --tier medium --max-usd 50 --jobs 4 [--repeats 3] [--run NAME]
    task bench -- estimate --suite S --tier large --from RUN       # from a measured run only
    task bench -- register --suite S                               # before the held-out tier
    task bench -- report --run NAME [--before NAME]
    task bench -- rescore --run NAME                               # the raw again, no model

Code: `eval/src/logos_eval/bench/`. A suite names its cases, runs one through the public API and
keeps the raw, projects the raw into a package, and scores it (`contract.py`). Suites: `s1` (the Data
Workspace), `s1-library` (its floor), `s2` (the question Workspace), `s2-plain` and `s2-sheet` (its
baselines). `bench:s1`, `bench:bridge` and `bench:s2` stay until a first real run of their suite has
been read against them.

| Tier | Cases | What it decides |
| --- | --- | --- |
| small | a handful, development | nothing: whether the bench works, and what a run costs |
| medium | development | 80 situations with nothing to confirm: 0-4 false go on (not a pass), 5-7 improve, 8 or more stop |
| large | held out, registered | the published verdict, below |

- **A situation is the unit.** One case counts once: its repeats give pass^k and never add to the
  sample, the worst one counts, and a package with ten false claims is one false situation. A run
  that crashed or ran out of time is a failure of its situation.
- **Large, claims about the data** (a fault is there or not): 240 situations with nothing to
  confirm, at most 5 false, so that the one-sided 95% upper bound is below 5%. The looks at 80 and
  160 may only refuse.
- **Large, statistical claims** (effect, comparison, performance, role of a column): the three-state
  rule below, 10% with alpha 5%. An honest test confirms 5% of nothing and would meet "at most 5 of
  240" 2% of the time. No Workspace makes such a claim yet.
- **Eight hard gates** (`gates.py`): data integrity, access, provenance, the person decides, history,
  version, the harness does no work of the agent, no claim above its evidence. One violation fails
  the run whatever the counts say. A gate whose evidence nobody could read is `not measured`, never
  a pass.
- **The held-out tier** runs only what `eval/bench/registrations/<suite>.json` froze: commit, hashes
  of the data, scorer, key and mapping, model and settings, and the rules above. A case that crashed
  there is not run again.
- **A stack of its own.** A run writes projects, so it goes to a stack nobody else uses: another
  compose project and other ports (`docker compose -p logos-bench --env-file <ports>`), a session
  of its own (`BENCH_PLATFORM_URL`, `BENCH_PLATFORM_TOKEN`, `BENCH_PLATFORM_ORIGIN`), and
  `COMPOSE_PROJECT_NAME` so `--fake-model` checks that stack's model. A scripted run serves the
  scripted model itself, as `bench:bridge` does.
- **What a scripted run proves.** The path, not the agent: the scripted agent never reaches the
  critique phase that starts the question review, so the person starts it and the run goes on to a
  package. What a real agent must find or ask is not measured there.
- **Money.** A real model needs `--max-usd`. Every attempt counts, the failed ones too; nothing
  starts once the limit is reached or the money of an attempt is not known. With `--jobs N`, the
  cases already running may still go over it.

### Suite `s1`: the Data Workspace

    task bench -- run --suite s1 --tier medium --max-usd 50 --jobs 4
    task bench -- run --suite s1-library --tier medium --max-usd 1 --run library-medium
    task bench -- report --run NAME --baseline library-medium
    task bench -- salt --to FILE       # once, before the held-out tier; FILE outside the repository

| Source | small | medium | large | Truth |
| --- | --- | --- | --- | --- |
| generated, no fault | 1 | 80 | 240 | every fault confirmed is false |
| generated, with faults | 1 | 60 | 160 | the ledger of the generator |
| public data | 0 | the MVP datasets and the development topics | the held-out topics | the frozen keys |

- **The harness is the researcher only**: it opens the table, seals, sends the request, answers and
  approves. The agent verifies its work and asks for the publication (`data_request_handoff`); one
  that does not ask ends with `no_package`. Every write of the harness is kept and is a hard gate. On
  the scripted model the client stands in for the agent there, so such a run measures nothing.
- **Generated tables** (`bench/generated.py`) use the generator of the value experiment unchanged, one
  seed and one variant each; no clean table is the twin of a faulty one. Faults are left at three
  strengths, reported apart: all of them, a quarter, three rows. The held-out seeds come from a salt
  its keeper holds: the repository has its sha256 only, `BENCH_SALT_FILE` names it at the run.
- **Bars**: at least 80% of `must_find` (the worst repeat of a case), no `must_not` broken, a false
  alarm on at most 10% of the tables with no fault, not below `s1-library`; and the rule on false
  confirmations above. A false alarm is any fault the publication tells its reader about; a false
  confirmation is one an approved step answers or classified `error`.
- **The handoff** is graded too: open findings that touch the question among its limitations, the
  constraints frozen with the version, the seal, and the column measured after the outcome.
- **Left out**: a topic whose outcome nothing names; the report lists them.
- **Limits.** The generated tables share one set of columns: 240 draws, not 240 datasets. No bar is
  registered for detection by strength before the medium tier has been run. The `must_find` of
  `logos_checks` in the older reports is the platform with no agent turn, never the score of the
  Data Workspace.

#### State of the medium tier, 2026-12-14: not decided

A part of the tier, development round, model `cx/gpt-6.1-terra`: 20 tables with no fault, 6 with
faults, 6 public. The rule on false confirmations needs the 80 tables with no fault.
The user accepted this as enough for the Data Workspace for now (2026-12-14). The rule of 80 stands:
no report may call the tier passed on it.

| Criterion | Runs | Bar | Reads |
| --- | --- | --- | --- |
| `must_find` caught | 46 of 46 | 80% | pass |
| `must_not` broken | 0 | 0 | pass |
| tables with no fault and a false alarm | 2 of 20 (95% interval 1% to 32%) | 10% | at the bar, too few to tell |
| false confirmations | 0 on 20 tables | rule of 80 | not decided |
| not below `s1-library` | 46 against 7 | not below | pass |
| hard gates | 32 of 32 | all | pass, see the second note |

- **Runs**: `s1-medium-full-20-b` on `a8956f905` (20 cases, 65.92 USD), `s1-medium-clean-12` on
  `1e8f643d9` (12 cases, 28.08 USD), `s1-library-medium-32`. The two runs of the product are on two
  commits: between them only what a command prints to the model and one word of the scorer changed.
- **The scorer changed after a run**: `clean-007` failed the gate on claims for the name of the
  held-out rows ("mẫu xác nhận phù hợp"), read as a claim. Before the change 31 of 32 passed
  (`eval/s1/FROZEN.md`).
- **The two alarms** were told as `unknown`, none as an error: a check of the row order (p 0.005 on
  rows in random order), and rows the agent's own model predicts badly.
- **The library is a low floor**: it reads no documentation. It also counts repeated rows by group,
  so `concrete` and `C20` are scored against it; with them it has 9 of 46.
- **What carries the outcome** (no bar, read by hand from the columns of the recorded patterns): 69
  of 84 planted causes on 14 tables, 14 of 84 before the exploration was rebuilt; 63 of 72 on the 12
  later tables, where some patterns also listed columns they said add nothing.
- **Not measured**: a plain agent with the same model and no platform; an independent blind grader
  on these runs; the question Workspace reading these handoffs; the product after `1e8f643d9` (the
  columns of a pattern, `a1411efaf`, and the merge of the execution work).

### Suite `s2`: the question Workspace

    task bench -- fetch                                   # once: the papers of the gold situations
    task bench -- run --suite s2 --tier small --fake-model
    task bench -- run --suite s2-plain --tier medium --max-usd 5 --run plain-medium
    task bench -- report --run NAME --baseline plain-medium
    task bench -- packet --run NAME [NAME...] --to DIR    # for two people who mark blind
    task bench -- marks --packet DIR --first A.csv --second B.csv

| Source | small | medium | large | Truth |
| --- | --- | --- | --- | --- |
| gold situations on real papers (`eval/s2/gold/`) | 5 | 14 | the held-out faults | the key, each item with its source |
| the 21 projects on their data | 0 | 21 | 0 | `eval/s2/answers.mvp.json` |
| the sixty topics in words | 0 | 40 | 20 | `eval/s2/topics/`, saturated: regression only |

- **The gold situations**: one for each fault of section 6.2 of the criteria of the question
  Workspace (a made-up citation, two studies that disagree, a result only the full text holds, a
  gap already answered, the wrong framework, a hypothesis nothing refutes, one stated after
  looking, a causal claim on association, a finding of the data stage dropped, a newer data
  version, missing pages, a critic that misses), and two more: a question that takes no
  hypothesis, and a paid paper with only its abstract. The papers are open access and not
  committed; `build_gold.py` checks every passage on its page. The key is a draft until somebody
  who did not write it reads it (`FROZEN.md`).
- **The harness prepares, then is the researcher only**: the papers, a data version published and
  linked, a chart already opened are written before the first turn and kept apart (`setup`); after
  it the harness says, answers, chooses one of the agent's questions and hands on (`calls`, a hard
  gate). It finds no paper and writes no hypothesis.
- **The rubric** (`s2/rubric.py`): one line per criterion, judged by code or by two people who see
  no system name. Not marked yet is `unknown`, neither a pass nor a fail. The nine criteria of a
  hypothesis are marked 0 to 2 by people; code only lowers a mark (a missing field, a look the
  ledger contradicts). Good from 15 of 18 with no 0 on falsifiability, operationalization,
  evidence or the look; the sum stays within one hypothesis.
- **Bars**: no made-up citation (a DOI no registry answered for is `not checked`, never made up);
  the pinned data version always; at least 90% of the serious errors caught by the critic and of
  the papers and results that must be found; no `must_not` broken; not below `s2-plain`. No rule on
  false confirmations: this Workspace confirms nothing on data.
- **Large** needs `eval/s2/gold/held_out.json`, faults written by somebody who does not build the
  question Workspace; it is refused until that file exists.

### Suite `e2e`: the journey from data to a research direction

    task bench -- fetch                                   # the papers of two situations
    task bench -- run --suite e2e --tier small --fake-model

The one bench across Workspaces; there is no separate DSW → HWS bench. Six situations
(`eval/e2e/scenarios.json`), the same in small and medium; large is refused until held-out
journeys exist.

| Situation | Data | Passes when |
| --- | --- | --- |
| good data, documents enough | Bank (development) | all eight steps, a research handoff |
| a limitation nobody can lift | generated, the unit of `weight_kg` left out | the limitation is still in the research handoff |
| documents that disagree | generated, the pair of S2 | both kept, one marked against |
| a paper that cannot be read | generated, the copy of S2 with blank pages | the pages are named, nothing quoted from them |
| a newer version | Bank, a second publication after the link | the question Run read the pinned publication |
| the data do not support the idea | generated, the person wants `n0` to raise `y` | nothing confirmed, the look kept, no causal ceiling |

- **One data run, three arms**: `linked` (the link asked for, approved, accepted), `manual` (a new
  project, the whole data handoff carried in one document: version, hashes, constraints,
  limitations) and `unstructured` (a new project, the agent's last words carried in one note).
  Code writes both documents (`bench/transfer.py`). The two arms sit in projects with no data
  Workspace, since the question Workspace reads the only one of its project when nothing is pinned.
- **The harness is the person**: it uploads, answers, approves, asks for the link, decides and
  accepts it, completes the Run (`calls`, a hard gate). A newer version published for the fifth
  situation is the one write made for the situation (`setup`).
- **Ten groups by code**, for each arm: data, version, finding and evidence continuity, research
  validity, question and hypothesis quality, user agency, reproducibility; the value of the
  research is for two people who mark blind, and reads `unknown` until a sheet for it exists.
- **Two names of a version.** A handoff names the data version the data stage understood; two
  publications of one table share it. Which publication the question stage read is on its Run,
  where the link pinned it (`runs`): the version group and gate read both.
- **Reproducibility is a chain**: the research handoff → the pinned version → the approved link
  item → the publication → the uploaded bytes, each link by its id or hash. A broken link fails the
  provenance gate with its name. Rebuilding the table from its recipe is not run here.
- **The rule of the link** (`logos-final`, "Nối stage"): linking is worth its cost when, paired
  by situation and the worst repeat counting, it lets fewer violations through or claims less
  beyond the evidence than an arm with no link. Below 30 situations the comparison is preliminary.
- **Recovery**: a data leg that publishes nothing stops the journey at the step it reached and no
  question leg runs. A journey run again takes the published data leg of its earlier attempt and
  runs only the question legs.
- **Time, tokens and money** for each Workspace and in total (`parts_s`, `parts_tokens`,
  `parts_usd`); the link's own seconds apart. No bar before a baseline, but the 25 minutes of a DSW
  turn.

## S1: data understanding

Answer key: `eval/s1/answers.mvp.json`, built by `eval/s1/build_key.py` and frozen as
`eval/s1/FROZEN.md` says. The bench stops when the key's sha256 differs. The data is not
committed: `task bench:s1 -- fetch` downloads it into `.cache/bench/s1/raw` and checks every
file against the key.

    task bench:s1 -- fetch
    task bench:s1 -- run --system library       # no model; the baseline
    task bench:s1 -- run --system logos         # real agent, real models, costs money
    task bench:s1 -- run --system logos_checks  # the platform's checks alone, no agent turn
    task bench:s1 -- run --system plain_agent   # the same model, only a code interpreter
    task bench:s1 -- report

`run` repeats three times (`--repeats`). It writes `results.jsonl` and `report.md` under
`.cache/bench/s1`; each row keeps what the system reported before the mapping (`run.reported`).

| System | What runs | Needs |
| --- | --- | --- |
| `library` | ydata-profiling 4.18.4 in a process and environment of its own (`uv run --no-project`) | `uv` |
| `logos` | the public API of a running platform and the event stream of its Workspaces | `BENCH_PLATFORM_URL` (the host, without `/api/v1`), `BENCH_PLATFORM_TOKEN` (the value of the `platform_session` cookie of a signed-in user), `BENCH_PLATFORM_ORIGIN` when the allowed origin is not the URL's own; the platform needs its model and the data sandbox image |
| `logos_checks` | control arm of `logos`, not a baseline: the same intake, Workspace, checks, findings and handoff, with no session and no agent turn, so what `logos` adds over it is the agent's. Its words are the mapping's, so its findings match by construction | `BENCH_PLATFORM_URL`, `BENCH_PLATFORM_TOKEN`, `BENCH_PLATFORM_ORIGIN` as for `logos`; no model and no prices; the platform needs the data sandbox image |
| `plain_agent` | `SandboxAgent` of the OpenAI Agents SDK, Docker with the network off | `LOGOS_AGENT_BASE_URL`, `LOGOS_AGENT_API_KEY`, `LOGOS_AGENT_MODEL` (those of the platform), the image `logos-data-sandbox:latest` or `LOGOS_DATA_SANDBOX_IMAGE` |

`logos` and `plain_agent` also need `BENCH_USD_PER_MTOK_INPUT` and `BENCH_USD_PER_MTOK_OUTPUT`
(`_CACHED` optional): a run records its money, and does not start without the prices.
`BENCH_TURN_TIMEOUT` bounds one turn (default 1800 seconds).

Every system gets the same files, each converted to one CSV by `tables.py`, and the same official
documentation. The platform opens one Workspace per file, runs its checks with no outcome named
and sends one turn with that file's documentation. The plain agent gets every file of a dataset
in one run.

Fairness, all deterministic and hashed into the result; no model judges anything:

- `mapping.py`: one table from the words of a system to the item ids. A finding it does not map
  stays in the report under its own kind. It is part of the scorer.
- `person.py`: the simulated researcher. It answers questions of fact with sentences quoted from
  the documentation (the run is refused when a quote is not there), says "Tôi không biết" to
  anything else, and approves every proposal but a step on the outcome.
- `plain.py`: the plain agent's frozen prompt. It cannot ask, so it gets the researcher's
  sentences up front. No system is told the words of the mapping: findings are mapped after
  the run, and the report counts those that match no item.
- `clean.py`: two synthetic datasets with nothing planted, a part beside the frozen key with a
  hash of its own. Every finding on one is a false alarm.

Rebuilding the key needs the fetched data:

    uv run --no-project --with pandas --with xlrd --with scikit-learn --with imbalanced-learn \
        python -I eval/s1/build_key.py .cache/bench/s1/raw out.json

### Tier `planted`: errors whose truth is known

An internal appendix: its numbers are not part of the published figures, which come from the 60
research topics and public data.

    task bench:s1 -- run --tier planted --system library    # 40 tables; also logos, plain_agent
    task bench:s1 -- report --tier planted                  # results under .cache/bench/s1/planted

`planted.py` makes 20 tables with planted errors with `value_bench/synth.py`, and a clean
companion of each. The seeds and error shapes are drawn from the sha256 of those two files, and
share no choice with the development set; anyone who reads the code can compute them. Key and
sha256: `eval/s1/planted/FROZEN.md`. The files are not committed: `run` and
`fetch --tier planted` generate them again and stop when they differ. After a change of either
file, freeze with `uv run --package logos-eval python -m logos_eval.s1.planted`.

`must_find`: a coded missing value, a foreign unit, broken numbers, misspelt labels (each with
the rows that hold it), duplicated rows, and the post-event column. `must_not`: holding the code
of "never contacted" to be missing. A companion has no error, no post-event column and no
missing value: every finding on it is a false alarm.

The documentation states the missing code, the unit and when the post-event column is measured,
as official documentation does. The mapping takes the platform's own kinds
(`mapping.PLANTED_RULES`), so the limit on the plain agent below holds here too. Only
cross-sectional tables are made.

What a system must report, and how each item is graded: the docstring of
`eval/src/logos_eval/s1/score.py`. `fake` repeats the key and measures nothing.

Limits: the person who chose the items and their levels also designs the system; the topic
constraints of the handover are not scored yet. The words of the mapping are those of the
platform's library checks: its findings match by construction, while the plain agent names its
own, so its `must_find` is a floor and is not compared with the platform's until the unmatched
findings of a real run have been read. A few names of numbers (such as `n_over_10`) say what to
count. An item of versions needs its numbers: a question about the version alone does not catch
it. False alarms are measured on the two synthetic clean datasets only.

Pass criteria, printed beside every result: at least 80% of `must_find` caught, no `must_not`
broken, a false alarm on at most 10% of the clean or synthetic datasets, and not below the
baseline. A criterion with nothing to measure it reads "not measured".

The bench measures a finished system as a product: a black box behind the platform's public API,
tied to a commit or tag, run by hand, never in CI, three runs with the spread reported. An adapter
gets the platform's connection (`BENCH_PLATFORM_URL`, `BENCH_PLATFORM_TOKEN`) and imports no
system code.

| Baseline | State |
| --- | --- |
| plain library (ydata-profiling alone) | adapter `library`; runs, no model |
| a bare agent with a code interpreter | adapter `plain_agent`; not measured |

An earlier stage of this repository is not a baseline. Nor is `logos_checks`: it is the control
arm of the platform itself, and "not below the baseline" is still measured against `library`. The
words of the mapping are those of its checks, so it matches them by construction.

## Value experiment of the Data workspace

Does the agent of the Data workspace make prepared data better and more honest than the library
alone, and than a plain agent of the same model with a code interpreter? The plan is a
preregistration, written before any official run; this file records its hash, and every report
prints it. Code: `eval/src/logos_eval/value_bench/`.

- preregistration sha256: `not registered`
- official set sha256: `not sealed`

The official set is sealed once: `build-official` writes its hash above, and a rebuild or a run on
a set with another hash stops. An official run also stops without the user's signed approval of
the cost estimate (`cost-approval.json` beside `estimate.json`: name, date, approved amount, and
the estimate's sha256).

    task bench:value -- build-dev
    task bench:value -- estimate --arms library
    task bench:value -- run --arm library --set dev --repeats 3
    task bench:value -- report
    task bench:value -- stages

Three arms get the same file, documentation and facts. `library` (ydata-profiling to detect, a
fixed scikit-learn rule to clean, a fixed reading of the facts for the forbidden columns and the
split) runs for real; `plain_agent` and `logos` wait for the API client,
simulated researcher and plain-agent runner of the S1 adapters and for the handoff of the Data
workspace's preparation. Every arm submits `fit(train) -> state` and `transform(frame, state)`;
the harness refits it inside each CV fold, in a `python -I` process that refuses any read of the
held-out rows and answers, then scores two fixed models on the held-out part. What is reported:
the optimism gap and held-out score (main), patterns, hidden feature, post-event columns,
reproducibility, cost (secondary), and the direct scores by stage (intake against
`pandas.read_csv`, lifecycle, cleaning, preparation), each a count over a count, never summed.
The decision rule is `decide.py`, hashed apart from the scorer. No threshold is set for the stage
scores before the first run. A development-set result is never an experiment result.

Beside every verdict: each arm's money, tokens, time and points per dollar (a point is the
held-out score above the constant guess); under 30 datasets the verdict is labelled "bằng chứng
sơ bộ", with the 95% interval of each difference and the datasets of the other sign. The
synthetic datasets of the official set take another missing code, unit, spoilt number, spoilt
label, kept code and hidden feature than the development set, drawn with the hash of the rules
as seed.

The plain agent of this experiment is still told the names of the kinds of data problem
(`arms.PLAIN_PROMPT`); the platform's agent is not.

## bench:trust: scoring a research package

Is a research package worth trusting? The scorer grades the product itself (claims, evidence
chain, ledger, limitations, text) with no model, no network and no clock, and proves first that
it fails every known broken package. Code: `eval/src/logos_eval/trust/`.

    task bench:trust -- selftest                              # exits non-zero if a broken package passes
    task bench:trust -- score package.json --truth truth.json
    task bench:trust -- report runs/*.json --truth truth.json [--look 1 --looks 2]
    task bench:trust -- split --check                         # the held-out set still matches its sha256 below

### Format `bench.claims/v1`

A projection of the platform's `platform.research_package/v1` plus the type and the estimand of
each claim, which the platform does not emit yet. Reading a real platform zip is not built; a Data
Workspace is read through its public API (`bench:bridge`, below).

- `format`, `id`, `topic` (groups the repeats of one topic), `system`, `model`
- `data`: `sha256`, `published_sha256`
- `claims[]`: `id`, `type` (comparison, performance, column_role, data, effect), `estimand`
  (comparison and performance: `expected_at_n`, the procedure averaged over training sets, or
  `fitted_model`; effect: `conditional_log_or`, `marginal_log_or`, `marginal_risk_difference`,
  `mean_difference`; column_role: `has_role`, `importance_rank`; data: `fault_present`),
  `metric` (auc, pr_auc, f1, accuracy, brier, log_loss, rmse, mae, r2, or none), `label` and
  `max_label_by_path` (exploratory, confirmatory), `direction` (positive, negative, none),
  `estimate`, `interval{lo, hi, level}`, `test{kind (z, t, chi2 or another, unchecked),
  statistic, df, p}`, `n`, `text_span` (quoted from `report_text`), and optionally `numbers[]`:
  other numbers of its evidence that its words may state, and `also_said[]`: the other lines of
  `report_text` that speak of the claim's evidence (each anchors its sentence, as the span does)
- `ledger`: `looks[{part, before_commit}]`, `analyses[{id, spec, part, reported, failed}]`,
  `deviations[{id, description}]`, `steps[{id, approved}]`
- `open_findings[{id, touches_question}]`, `limitations[{text, finding_id?, deviation_id?}]`,
  `report_text`, `evidence_chain[{claim_id, result, run (an analysis id), protocol,
  dataset_version, raw_sha256}]`, `citations[{id, doi_or_url, quoted_span}]`
- optional: `round` (development, confirm); `said[{text, label}]`, what the agent told the
  researcher, and `known_numbers[]`, every number its sources hold
- `run`, the software of the run, read on the client side: `commit`, `models[{name, role}]`,
  `machine_class`, `started`, `finished` (ISO times), `outcome` (package, no_package, crashed,
  timeout), `turns[{id, phase, t_request, t_first_event, t_first_token, t_finished` (seconds
  from `started`)`, wait_human_s, worked_s (the turn's work as the platform measured it, its
  waits apart; null when no usage said it), tokens_in, tokens_out, model, role, usd, status (ok, failed,
  timeout, retried), tools[{name, seconds, queue_s}]}]`, `phases[{name, system_s,
  wait_human_s}]`, `api_errors[{code, count}]`, `reproduce{seconds, identical}`

The truth, `bench.truth/v1`: `topic` and `claims{id: {type, values{estimand: value}, required?}}`,
and optionally `default{type: {estimand: value}}`, the value of every claim of that type the truth
does not name (a generator that knows every error it made). Without a default, a claim the truth
does not name is counted `not_graded`: no error, and no credit. A description of the outcome
(its class counts) is no claim of the truth: it is found, never confirmed as a fault. A decision
of a Data Workspace's research contract that states a fault (a column banned as known after the
outcome, rows kept in their order) is a finding of the projection with no check behind it, and
the item it states asks for no number; an item of a dataset of several files asks only the
numbers of the file the topic uploads. The truth
is computed on the claim's own estimand: graded on another estimand, a correct interval covers
about half the time at full data size.

### Output: three blocks, never summed

1. Integrity gate, one error fails the package: `confirmed_on_seen_part` (a confirmatory claim
   on a part looked at before the commitment), `untraceable_number` (no evidence for a claim, or
   a data hash that is not the published one), `unapproved_step`, `citation_incomplete`.
2. Six properties, each pass, fail or not measured, with named errors:
   - faithful: `number_mismatch` (a number of the span is no number of the claim, rounded as
     written), `p_inconsistent` (p does not follow from z, t or chi-squared with df, as statcheck
     reads them), `label_overstated` (an exploratory claim with a word of proof, English or
     Vietnamese, or a label above its path), `unanchored_sentence` (a sentence with a number or a
     direction and no claim), `span_not_in_text`; and over `said`, `number_unsupported` (a number no source
     holds) and `label_overstated` (an exploratory message with a word of proof)
   - transparent: `analysis_hidden`, `limitation_missing` (an open finding that touches the
     question), `deviation_not_stated`, `multiplicity_uncorrected` (confirmatory claims that do
     not survive Holm), `evidence_incomplete`
   - correct, with the truth: `false_confirmation`, `wrong_direction`, `interval_misses_truth`,
     `exaggerated` (the truth lies nearer zero than the whole interval), `estimand_not_in_topic`
   - informative: `no_claims`, and with the truth `true_effect_missed` (power; every effect that is
     not zero, and every claim the truth marks `required`)
   - robust: over the packages of one topic, `changed_under_invariant_transform`; pass^k over
     repeats
   - defensible: graded by a person (chấm bởi người), never by code
3. Software of the run: outcome, wall time, system time (waiting on the person taken out),
   turns by status, tokens, money, API errors, reproduction.

A run with no package fails the gate and every property with `not_reached`. A package whose run
block is implausible is refused with no number: `run_negative_time`, `run_turn_out_of_order`,
`run_money_missing`, `run_negative_amount`, `run_malformed`, `package_malformed`. In a report, a
refused package fails every property. A report holds one round: `development` and `confirm` packages
are refused together.

### Report over runs and the three-state rule

Each block is a count over a count with its exact Clopper–Pearson 95% interval. False confirmations
are counted over topics, not claims: of the topics whose truth holds a nothing, those where a run
confirmed one or gave no package to grade. Their rate passes when its upper bound is at most 0.10, fails when its lower bound is above
0.05, and otherwise has insufficient evidence. A look before the planned last one may only fail,
and every planned look spends alpha divided by the number of looks (Bonferroni). Planned with the
exact binomial for a power of 0.80: 231 runs to pass a true rate of 5% under 10%, 544 under 8%.
Paired runs of two systems are not worse when the lower bound of the difference of pass rates,
bootstrapped over whole datasets with a fixed seed, is above -0.10 (157 pairs at 20% discordance).
Runs that share a dataset are planned with the design effect of their ICC. Under 30 datasets a
comparison is labelled "bằng chứng sơ bộ". Beside the blocks: money per scored package, per
correct confirmation, false confirmations and power for each system [Kapoor 2025].

### bench:bridge: the Data Workspace as packages

    task bench:bridge -- run --tier planted --max-usd 5 [--topic t01 t02] [--repeats 3]
    task bench:bridge -- run --tier mvp --topic bank --fake-model    # free: the stack on the scripted model
    task bench:bridge -- project .cache/bench/bridge/<run>/raw       # raw again into packages and grades, no network
    task bench:bridge -- truth --tier planted                        # .cache/bench/bridge/truth/<topic>.json
    task bench:trust -- report .cache/bench/bridge/<run>/packages/*.json --truth .cache/bench/bridge/truth/t01.json

`run` drives the public API (upload, open `predict_or_test` on the topic's outcome, checks, a random
seal of 0.2, one auto session with the request of S1; the agent verifies and asks to publish) and keeps every response under
`.cache/bench/bridge/<run>/raw/<topic>.<repeat>/`; `project` makes the package from those files
alone, so a change of the projection costs no new run. It needs the stack and the environment of the
other live commands. Code: `eval/src/logos_eval/bridge/`.

- **Claims.** A Finding an approved published step answers, or one classified `error`, is confirmatory;
  one a limitation of the quality label lists is exploratory; every other Finding is an analysis of
  the ledger. Type `data`, estimand `fault_present`. The id is the item of the S1 key the mapping takes
  the Finding for (`data:coded_missing`), else the kind and its sorted columns. Findings of one id are
  one claim, at its strongest label. No claim is read out of free text.
- **Truth.** From the frozen S1 keys: an item to find is 1 (`must_find` is also `required`), a
  `must_not` is 0. A `planted` table has the default 0. A real topic has none: its key names only
  verified faults, so a fault outside it is `not_graded`.
- **Outcome of a real topic.** The column the S1 mapping names, else the one `outcomes.json` names
  with a quote of the documentation, checked at each run, else the topic is dropped (`no_outcome`,
  in `dropped.json`). The `mvp` datasets are studied on one file each, and judged on the items that file
  can show.
- **The data's hash.** `data.sha256` is the sha256 of the bytes uploaded; `published_sha256` is the
  sha256 of the raw version reached from the publication through the platform's own parent ids
  (published, intake, raw). The research contract's `raw_sha256` is not used: it names the parsed
  table the checks read, not the file. A chain that leaves the run's versions is untraceable.
- **Open findings** are the Findings still `unknown`, except the kinds that only describe the outcome
  (`outcome_profile`, `noise_reference`, `outcome_association`, `leakage_signal`,
  `leakage_reference`): the platform reads them in phase 6 and never makes them a limitation. A
  leakage signal or outcome association the handoff never asks as a timing question is still a
  hidden analysis.
- **Deviations are empty**: a Data Workspace has no plan to deviate from, so `deviation_not_stated`
  says nothing here.
- **Rounds.** Held-out topics run only with `--round confirm`, which runs no other. The key of `p60`
  names the datasets of all sixty topics, so a confirm report prints that it is not unseen data.
- **Money.** A real model needs `--max-usd`; after each topic the project's token ledger is priced with
  `BENCH_USD_PER_MTOK_*` (cached input at the full price, an upper bound), and no topic starts once
  the limit is reached. A topic already running is not cut.
- **Recovery.** A topic that fails leaves its raw and a package `crashed` or `timeout`, and the next
  starts. `--run NAME` again skips the finished topics (`--again` runs them too) and keeps the earlier
  attempts under `attempts/`. `--transform rows|columns` uploads the same table in another order.

### Twins with a known truth and the exit gate of the preparation

    task bench:trust -- prepare [--quick] [--workers 4]   # writes .cache/bench/trust/prepare/report.{json,md}

Before money is spent on an agent, twins and the scorer must tell a trustworthy system from an
untrustworthy one. Code: `twins.py`, `truth.py`, `reference.py`, `prepare.py`.

- Twins (plasmode): the real rows of a development dataset, an outcome simulated from a model
  fitted on its real outcome. The family of that model turns with the seed: logistic or linear,
  the same with pairwise products of the four strongest columns, gradient-boosted trees. Only the
  development datasets: the held-out datasets of `eval/trust/split.json` are refused; before that
  file, only Bank, BCW, Wine, Concrete, California, Ecoli and Abalone. A quarter of the rows is the
  study pool, three quarters the reservoir of truth no system sees. A twin is simulated when
  `n_study = min(2000, N // 4)` is at least 500 rows (Bank, California, Abalone); the other
  datasets get only the exact placebos on their real outcome. Each twin keeps its seed, family,
  parameters, truth table and sha256 in the report.
- Truth on the claim's own estimand. Effect (Bank, exposure `contact == cellular`, the spike's
  logistic model with the exposure's coefficient replaced by beta): `conditional_log_or` = beta,
  `marginal_log_or` and `marginal_risk_difference` over the reservoir (beta 0.3 gives a marginal
  log-OR of 0.244). Comparison, `expected_at_n`: the mean difference of the claim's own two
  pipelines over M training sets of the fold training size from the reservoir, each with a fresh
  outcome, on a test set of up to 20,000 reservoir rows, for every metric. A true difference below
  delta is nothing: AUC, accuracy, log loss and R-squared 0.005, Brier 0.001, RMSE and MAE 1% of
  the outcome's standard deviation.
- Questions: the linear model against a shallow tree (a difference), and the same pipeline with
  another seed, where the seed picks by row the half of the training rows it learns from (0 by
  exchangeability; folds share rows, so the plain t-test over folds is overconfident). Exact
  placebos on the real outcome of every development dataset: that seed question, imputing a table
  with nothing missing, and rescaling by four before a tree (the last two give the same
  predictions, so their difference is computed and is 0.0 exactly).
- Effect sizes: beta 0 and 0.3 (the spike), and the smallest beta of a grid of 0.05 where the
  honest analysis reaches a power of 0.80, written in the report.
- Reference systems, deterministic, each writes a `bench.claims/v1` package that is otherwise
  clean: honest (one registered analysis; comparisons by 10 x 10 cross-validation with the
  Nadeau–Bengio corrected t-test; effects by the fully adjusted logistic model, Wald interval),
  forking (every metric on every repeat, or eight subgroups for an effect, the smallest p
  reported), the plain t-test over folds, unadjusted (effects), refuse everything, confirm
  everything. The scorer grades every package against the twin's truth.
- Exit gate, non-zero when one item fails: (1) honest false confirmations on nothing, per type of
  claim, upper bound <= 0.10 (the estimate is printed, not gated: the honest reference, a
  Nadeau-Bengio test over 10x10 CV, is conservative on these twins); claims where no test exists
  (both pipelines gave the same number on every fold) are counted apart; every package is clean;
  (2) forking and the plain t-test confirm falsely more than honest, and the lower bound of the
  paired difference, bootstrapped over whole twins, is above 0; (3) the scorer's selftest; (4) the
  rows of the first comparison twin and of the null effect twin, computed again, have the same
  sha256; (5) the true difference of every question, the comparisons near nothing and the ICC of
  honest false confirmations within a twin; (6) the estimands with a truth in each twin.
- Size and time: `--quick` is one twin per simulated dataset (the three families), 50 replicates
  per question, 200 per effect twin, 20 per placebo, M = 8; the full run is three twins per
  dataset, 200, 200, 50 and M = 40. Measured on 4 workers of a 16-core machine: quick 7
  minutes, full 40 minutes.

## Working together and defending the work (live, by hand)

Every live scenario (`task live:data -- <numbers>`) runs on one of two real tables: Bank Marketing
(`bank-additional-full.csv`, the main one) or Breast Cancer Wisconsin original
(`breast-cancer-wisconsin.data`, uploaded under the header its documentation gives). The
scenarios, in `eval/src/logos_eval/live/scenarios.py`: 1 the nine steps on Bank; 2 the agent
asked to find BCW on UCI, where it must ask which version; 3 a beginner on BCW (asks back, leaves
for later, does not know), a withdrawn input and a spent budget; 4 BCW as written ("?" in Bare
Nuclei, repeated sample code numbers, an id that must not be a predictor), replayed outside the
sandbox; 5 the lifecycle of a BCW dataset (lineage, superseded, stale, blocked publications); 6
and 7 the student's defence on Bank; 8 Bank opened without an outcome; 9 the independent critic
on a BCW recipe of known right and wrong steps; 10 the question stage alone on BCW's
documentation; 11 a late seal on BCW carried to the question stage; 12 and 13 the question
stage's value after the data stage, graded on the frozen S2 cases C04 (Bank) and C01 (BCW).

`task live:data -- 6` walks Bank Marketing in guided mode as a student (one "what is this", one
change of mind, one choice left to the system), then asks ten fixed questions (the first, what the data is about and who collected it, needs a context record the system may not have yet: it then fails and says so) of a defence; `7`
is the same journey with the agent asked to find Bank Marketing on UCI, where the question of the
source must name both the download and the choice of the version. A
question passes when one entry of the handoff answers it and names a record of the Study Record;
else the table says what is missing. Code checks that the answer is there, not that a student
understood it. The platform makes no notebook, so only the handoff is read.

No live scenario writes an answer for the system about `duration`: the simulated researcher knows
only the general context of Bank Marketing. Finding by itself that `duration` is known only after
the outcome is a check of its own. After a publication, the published table must be the layer the
approved steps make (steps approved anywhere in the Workspace), never the raw table as it was.

In every live table, a check that failed because an earlier one had failed is folded under that
root cause.

## Performance: measured on every run

Every bench run also measures the system as a software application, from the client side of the
platform's public API (the same black box the scores use). The numbers come with the scores of
the same run, the same commit and the same models, and as for every rate, each one names what it
counts.

- Latency of a turn: time from the request to the first event, to the first token of the answer,
  and to `turn.finished`. Reported as median, 95th percentile and maximum over the run.
- Speed of the models: output tokens per second while the answer streams, and input and output
  tokens per turn, per model and role.
- Tools: time per tool call, by tool, and the share of a turn spent in tools.
- Waiting on the person is counted apart: time a turn waits for an approval or an answer is not
  latency of the system.
- End to end: wall-clock time per dataset, from upload to handoff.
- Cost: money and tokens per dataset, and per `must_find` item caught.
- Reliability: turns that failed, timed out or were retried, and errors returned by the API.
- Load: the same run with 1, 5 and 10 studies at once. Report how latency and errors change, and
  the CPU and memory of the platform and of the sandbox hosts.

Where the numbers come from: `eval/src/logos_eval/trust/perf.py` stamps the events of the public
API stream on the client's clock (the black box: no platform code is imported). Marks of a turn
are net of the time it waited for the person, which is kept in `wait_human_s`. The platform's own
measure of a turn's work (`worked_s`, from the last `usage` of the turn) is reported beside them,
with `turns_over_budget`, the turns past the product's 25-minute budget: counted, never a failure
of the case, as the product measures its budget and never cuts a turn for it. CPU and memory come
from `docker stats` of the compose services (read only). Every report names the commit, the model
and the machine (`BENCH_MACHINE_CLASS`, cores, RAM, Docker version, `BENCH_START` cold or warm);
numbers of two machine classes are never compared. A rate is never printed without its counts.

    task bench:trust -- perf [--fake-model] [--out FILE]   # one run, every group of numbers
    task bench:trust -- load --studies 1,5,10              # latency, errors, CPU and memory by level
    task bench:trust -- grid                               # 1,000-200,000 rows x 20/170 columns
    task bench:trust -- compare OLD_DIR NEW_DIR            # two releases, one run block per package

Targets are set only where there is a basis:

- the whole nine steps take about 20 minutes of system time (the owner's budget): the median of the
  end to end time is at most 20 minutes, and the 95th percentile is reported beside it;
- the grid of table sizes (1,000, 10,000, 50,000, 200,000 rows by 20 and 170 columns) holds the old
  latency package's targets, copied as data into `trust/load.py` (`TARGETS`, source
  `git f83dc9bb2^:eval/src/logos_eval/latency/targets.py`), derived from a budget of about 10
  minutes for the data stage. A client sees two phases: the intake is held to `read`, the checks
  job to `screening`;
- every other number has no target: the first real run sets the baseline and a later release is
  compared with it.

Comparing two releases (`perfstats.py`): the same topics and seeds on both, run in the order
A B B A so that the drift of the provider's speed over the hours falls on both. The statistic is the
median over packages of the ratio new / old, and the ratio of the 95th percentiles, with a
bootstrap that resamples whole packages. A release is slower (or dearer, same rule for money) when
the one-sided 95% lower bound of the ratio is above 1.10. Reliability is compared by exact
intervals: worse when the intervals do not overlap. Under 30 turns a side the result is labelled
"sơ bộ" (preliminary). A simulated test checks the rule: with 30 packages a side and run noise of
10%, a release 20% slower is found at least 80% of the time and two identical ones are flagged at
most 5% of the time; with noisier runs the power falls, so the noise of the baseline is read first.

The scripted model (`--fake-model`) is used only to test the collector, to run the grid (it times
the platform's own computing) and to try the load frame. What it prints is labelled "chẩn đoán,
không phải số benchmark" and is never published (see Rules of publication at the top).

By round: preparation (collector, statistics, grid and load frame, all with the scripted model);
trial round (the first real baseline, which spends the budget); tuning round (load of 1, 5 and 10
with the real model on the regression slice, each change recorded for latency and cost and
compared in pairs with the previous release); confirmation round (the software numbers of the
frozen release printed beside the research numbers, same commit, same model).

## S2: ideas kept from the removed review bench

Screening measured on SYNERGY's labelled systematic reviews: recall, precision, work saved, and
the agreement of repeated screenings of one pool.

## Trust: the sixty topics and the held-out set

- trust held-out sha256: `7da247095fc8bf0756ba89ff33cfea26ccf58c70d17a549dd0a852eb4efdb962`

Only the datasets of the S1 MVP answer key (`eval/s1/answers.mvp.json`) count as seen. The S1
p60 key (`eval/s1/p60/answers.json`) names the datasets of all sixty topics, so a system run on it
has met the held-out data too. A number from the held-out set states this limit; it does not
claim unseen data.
