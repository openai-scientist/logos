# LOGOS benchmarks

`eval/` holds one benchmark: four levels and the properties that cross them. "Eval" and "bench"
mean the same thing here. A part is built together with the stage it measures.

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
| | S2 question and literature | not built, built with the Question stage |
| | S3 analysis design and execution | not built, built with the Analysis stage |
| | S4 reporting | not built, built with the Writing stage |
| X, across stages | X1 to X5 | not built, built with the stages they join |
| E, end to end | E1 to E3 | not built, built with the last stage |
| Y, system properties | Y1 to Y7 | not built, built with the stage that gives each property; cost and speed are measured on every run (see Performance) |

## S1: data understanding

Answer key: `eval/s1/answers.mvp.json`, built by `eval/s1/build_key.py` and frozen as
`eval/s1/FROZEN.md` says. The bench stops when the key's sha256 differs. The data is not
committed: `task bench:s1 -- fetch` downloads it into `.cache/bench/s1/raw` and checks every
file against the key.

    task bench:s1 -- fetch
    task bench:s1 -- run --system library       # no model; the baseline
    task bench:s1 -- run --system logos         # real agent, real models, costs money
    task bench:s1 -- run --system plain_agent   # the same model, only a code interpreter
    task bench:s1 -- report

`run` repeats three times (`--repeats`). It writes `results.jsonl` and `report.md` under
`.cache/bench/s1`; each row keeps what the system reported before the mapping (`run.reported`).

| System | What runs | Needs |
| --- | --- | --- |
| `library` | ydata-profiling 4.18.4 in a process and environment of its own (`uv run --no-project`) | `uv` |
| `logos` | the public API of a running platform and the event stream of its Workspaces | `BENCH_PLATFORM_URL` (the host, without `/api/v1`), `BENCH_PLATFORM_TOKEN` (the value of the `platform_session` cookie of a signed-in user), `BENCH_PLATFORM_ORIGIN` when the allowed origin is not the URL's own; the platform needs its model and the data sandbox image |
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
  sentences up front, and the names of the kinds of the mapping (no value, no item id).

Rebuilding the key needs the fetched data:

    uv run --no-project --with pandas --with xlrd --with scikit-learn --with imbalanced-learn \
        python -I eval/s1/build_key.py .cache/bench/s1/raw out.json

What a system must report, and how each item is graded: the docstring of
`eval/src/logos_eval/s1/score.py`. `fake` repeats the key and measures nothing.

Limits: the person who chose the items and their levels also designs the system; the topic
constraints of the handover are not scored yet. The plain agent is told the kinds of the mapping;
the platform's agent is not, so a finding it adds under a name of its own is not matched. A few
names of numbers (such as `n_over_10`) say what to count. An item of versions needs its numbers:
a question about the version alone does not catch it. The key marks no dataset clean, so false
alarms are not measured yet.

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

An earlier stage of this repository is not a baseline.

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
fixed scikit-learn rule to clean) runs for real; `plain_agent` and `logos` wait for the API client,
simulated researcher and plain-agent runner of the S1 adapters and for the handoff of the Data
workspace's preparation. Every arm submits `fit(train) -> state` and `transform(frame, state)`;
the harness refits it inside each CV fold, in a `python -I` process that refuses any read of the
held-out rows and answers, then scores two fixed models on the held-out part. What is reported:
the optimism gap and held-out score (main), patterns, hidden feature, post-event columns,
reproducibility, cost (secondary), and the direct scores by stage (intake against
`pandas.read_csv`, lifecycle, cleaning, preparation), each a count over a count, never summed.
The decision rule is `decide.py`, hashed apart from the scorer. No threshold is set for the stage
scores before the first run. A development-set result is never an experiment result.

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

No target is set yet. The first real run sets the baseline, and a later release is compared with
it on the same machine class and models. A slower release is a finding to publish, like a missed
item.

## S2: ideas kept from the removed review bench

Screening measured on SYNERGY's labelled systematic reviews: recall, precision, work saved, and
the agreement of repeated screenings of one pool.
