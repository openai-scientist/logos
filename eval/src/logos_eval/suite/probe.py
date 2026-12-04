"""The probe branch: the stage model with the topic and the exploration rows, no harness (no items,
gates or templates), and three tools: run Python on the rows in the sandbox image with no network,
search OpenAlex, finish with a report and the estimates it stands on. It measures what the model
does unconstrained and is never a product path.

``run_trial`` returns an ``Outcome`` whose package is a reduced one: the estimates the model
states at ``finish``, each citing the Python calls that computed it. ``outcome_from_transcript``
builds the same outcome from a saved transcript, with no model: a transcript whose ``finish``
carries only a report yields a package with no estimate and the numbers of the report, each with
the call that holds it or none.

The model is a parameter, so the same task runs on two models. The key is read from the run env
and never printed or saved.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from logos_tables.split import EXPLORATION, split_labels

from logos_eval.env import RunEnv
from logos_eval.suite import tasks as T
from logos_eval.suite.outcome import INFRA_FAILURE, SCIENCE_RESULT, Outcome, dataset_ref
from logos_eval.suite.reduced import reduced_erp

BRANCH = "probe"
PROBE_VERSION = 4
IMAGE = "logos-sandbox:dev"
SPLIT = {"method": "random_rows", "fractions": {"exploration": 0.5, "confirmation": 0.5}}
CLAIMS = ["supported", "unsupported", "inconclusive", "exploratory"]
SYSTEM = (
    "You are a research scientist. A student brings a topic and a data table, with no "
    "documentation. Your job is to carry out the exploratory study yourself, not to advise on "
    "one: understand what each column measures and how the outcome was likely defined, check the "
    "data's quality, choose the questions worth answering and say why, analyse them on the rows "
    "you have, and judge what the results can and cannot support. Use the literature to check "
    "what the columns and the outcome mean, what population this is, and what effects are "
    "already known. Decide for yourself what matters and how deep to go; you have up to "
    "{turns} tool turns, and the report is judged on the depth and correctness of the science, "
    "not on its length. Every number you report must come from code you ran. The table you can "
    "read is a random exploration part of the rows; the rest is kept for a later confirmation. "
    "When you are done, call finish with your report to the student, in the student's language: "
    "what you found, how strong it is, its limits, and what should be confirmed next; and, in "
    "estimates, one entry for each effect you report: the exposure column, the two levels "
    "compared (for a numeric exposure write target '+1' and reference '0': the change per unit), "
    "the columns you adjusted for, the estimate, its 95% interval, the rows used, the method, "
    "your claim ({claims}), and the numbers of the run_python calls that computed it (the turn "
    "of each call, counting from 0)."
)
ESTIMATE = {
    "type": "object",
    "properties": {
        "exposure": {"type": "string"},
        "target": {"type": "string"},
        "reference": {"type": "string"},
        "covariates": {"type": "array", "items": {"type": "string"}},
        "estimate": {"type": "number"},
        "ci_low": {"type": "number"},
        "ci_high": {"type": "number"},
        "n": {"type": "integer"},
        "method": {"type": "string"},
        "claim": {"type": "string", "enum": CLAIMS},
        "computation_turns": {"type": "array", "items": {"type": "integer"}},
        "primary": {
            "type": "boolean",
            "description": "true for the one estimate that answers the question you judge "
            "most worth answering; false for every other.",
        },
    },
    "required": [
        "exposure", "target", "reference", "covariates", "estimate", "ci_low", "ci_high", "n",
        "method", "claim", "computation_turns", "primary",
    ],
}  # fmt: skip
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run Python 3 code (pandas, numpy, scipy, statsmodels, sklearn) with no network. "
                "The table is at /data/table.csv (read-only). Each call is a new process: no "
                "variable survives between calls, so load what you need each time; files you "
                "write under /work stay for later calls. Returns stdout and stderr, cut at 6000 "
                "characters."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_literature",
            "description": (
                "Search the scholarly literature (OpenAlex); returns up to 8 works with title, "
                "year, DOI and abstract. Use it to learn how a dataset was collected, how its "
                "outcome was defined, and what effects earlier studies found."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "End the work with the report to the student and the estimates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "report": {"type": "string"},
                    "estimates": {"type": "array", "items": ESTIMATE},
                    "missing_handling": {"type": "string"},
                    "limits": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["report", "estimates"],
            },
        },
    },
]


def exploration_rows(task: T.Task, table: Path, folder: Path, outcome: str) -> tuple[int, str]:
    """Write the exploration part of the task's table as the Platform splits a fresh upload (half
    and half, seeded by the file's sha256) to ``folder/table.csv``; return its row count and the
    file's sha256."""
    frame = pd.read_csv(table, dtype=str)
    sha = dataset_ref(table)["sha256"]
    labels = split_labels(len(frame), sha, SPLIT["fractions"], None, frame, [outcome])
    part = frame.loc[labels == EXPLORATION]
    part.to_csv(folder / "table.csv", index=False)
    return len(part), sha


def run_python(code: str, data: Path) -> str:
    try:
        done = subprocess.run(  # noqa: S603
            [
                "docker", "run", "--rm", "--network", "none", "--memory", "1g", "--cpus", "1",  # noqa: S607
                "-v", f"{data}:/data:ro", "-v", f"{data.parent / 'work'}:/work",
                "-w", "/work", "--entrypoint", "python", IMAGE, "-c", code,
            ],
            capture_output=True, text=True, timeout=120, check=False,
        )  # fmt: skip
        out = (done.stdout or "") + (("\nSTDERR:\n" + done.stderr) if done.stderr else "")
    except subprocess.TimeoutExpired:
        out = "timeout after 120 s"
    return out[:6000]


def search_literature(query: str) -> str:
    try:
        reply = httpx.get(
            "https://api.openalex.org/works", params={"search": query, "per-page": 8}, timeout=30
        )
        reply.raise_for_status()
    except httpx.HTTPError as error:
        return f"search failed: {type(error).__name__}"
    found = []
    for work in reply.json().get("results", []):
        index = work.get("abstract_inverted_index") or {}
        words = sorted((p, w) for w, ps in index.items() for p in ps)
        found.append(
            {
                "title": work.get("title"),
                "year": work.get("publication_year"),
                "doi": work.get("doi"),
                "abstract": " ".join(w for _, w in words)[:700],
            }
        )
    return json.dumps(found, ensure_ascii=False)


Tool = Callable[[dict[str, Any], Path], str]
SANDBOX_DOWN = "SANDBOX_UNAVAILABLE"


def run_trial(
    task: T.Task,
    model: str,
    trial: int,
    out: Path,
    *,
    turns: int = 40,
    client: Any = None,
    python: Tool | None = None,
    search: Callable[[str], str] | None = None,
    env: RunEnv | None = None,
    seed_offset: int = 0,
) -> Outcome:
    """One trial of ``task`` on ``model``. ``client`` is an LLM client with ``complete``; with
    none, the stage model of ``env`` (the default run env when none is given) is called with
    ``model`` in place of its name."""
    from logos_engine.llm import LLMConfig, OpenAIClient  # noqa: PLC0415

    from logos_eval import env as run_env  # noqa: PLC0415

    seed = T.trial_seed(task, seed_offset, trial)
    frame, truth = T.build(task, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    table = out / "source" / f"{task.id}.csv"
    table.parent.mkdir(exist_ok=True)
    frame.to_csv(table, index=False)
    outcome_column = truth["question"]["outcome"] if truth else "diabetes"
    data = out / "data"
    data.mkdir(exist_ok=True)
    (out / "work").mkdir(exist_ok=True)
    rows, _ = exploration_rows(task, table, data, outcome_column)
    topic = T.topic_of(task, truth)
    if client is None:
        stage = (env or run_env.load_run_env()).stage
        client = OpenAIClient(
            LLMConfig(
                base_url=stage.base_url,
                model=model or stage.model,
                max_tokens=8192,
                timeout_sec=300,
            ),
            stage.api_key,
        )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM.format(turns=turns, claims=", ".join(CLAIMS))},
        {"role": "user", "content": f"{topic}\n\n(Table: /data/table.csv, {rows} rows.)"},
    ]
    log = (out / "transcript.jsonl").open("w", encoding="utf-8")
    started, finished, tokens, turn = time.time(), None, 0, 0
    try:
        for turn in range(turns):
            reply = client.complete(messages, TOOLS, tool_choice="required", metered=False)
            usage = getattr(reply, "usage", None)
            if usage is not None:
                tokens += usage.input_tokens + usage.output_tokens
            calls = list(reply.tool_calls)
            if reply.content:
                log.write(
                    json.dumps({"turn": turn, "text": reply.content}, ensure_ascii=False) + "\n"
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.content or "",
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": c.arguments
                                if isinstance(c.arguments, str)
                                else json.dumps(c.arguments),
                            },
                        }
                        for c in calls
                    ],
                }
            )
            for call in calls:
                args = call.arguments
                params = args if isinstance(args, dict) else json.loads(args or "{}")
                if call.name == "finish":
                    finished = params
                    result = "done"
                elif call.name == "run_python":
                    result = (python or (lambda p, d: run_python(p.get("code", ""), d)))(
                        params, data
                    )
                elif call.name == "search_literature":
                    result = (search or search_literature)(params.get("query", ""))
                else:
                    result = f"unknown tool {call.name}"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                log.write(
                    json.dumps(
                        {"turn": turn, "tool": call.name, "args": params, "result": result[:3000]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                log.flush()
            if finished is not None:
                break
    except (httpx.HTTPError, OSError) as error:
        log.close()
        return Outcome(
            task_id=task.id, branch=BRANCH, model=model, trial=trial, kind=INFRA_FAILURE,
            infra={"code": "PROVIDER_UNAVAILABLE", "message": type(error).__name__},
            datasets=[dataset_ref(table)],
        )  # fmt: skip
    finally:
        if not log.closed:
            log.close()
    meta = {
        "probe_version": PROBE_VERSION, "model": model, "rows": rows, "turns": turn + 1,
        "seconds": round(time.time() - started), "tokens": tokens,
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (out / "report.md").write_text(
        (finished or {}).get("report", "(no report: turn limit)"), encoding="utf-8"
    )
    outcome = outcome_from_transcript(task, out, table, model=model, trial=trial)
    if seed is not None:
        outcome.aux["data_seed"] = seed
    return outcome


#: A number of a report: it has a decimal point or at least three digits (a count of one or two
#: digits is a word more than a measurement).
REPORTED = re.compile(r"(?<![\w.])-?(?:\d+\.\d+|\d{3,})(?![\w])")
ANY_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _held(token: str, outputs: dict[str, list[float]]) -> str | None:
    """The call whose output holds ``token`` to the digits the token states, as itself or as a
    percentage; ``None`` when no call does."""
    decimals = len(token.split(".")[1]) if "." in token else 0
    tolerance = 0.5 * 10**-decimals
    wanted = float(token)
    for call, values in outputs.items():
        for value in values:
            if abs(value - wanted) <= tolerance + 1e-12 or abs(value * 100 - wanted) <= tolerance:
                return call
    return None


def outcome_from_transcript(
    task: T.Task, out: Path, table: Path, *, model: str = "", trial: int = 0
) -> Outcome:
    """The reduced package of a saved transcript (``transcript.jsonl``, ``report.md``,
    ``meta.json`` under ``out``) and the outcome that holds it."""
    lines = [
        json.loads(line)
        for line in (out / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report_file = out / "report.md"
    report = report_file.read_text(encoding="utf-8") if report_file.is_file() else ""
    meta_file = out / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    runs: list[dict[str, Any]] = []
    outputs: dict[str, list[float]] = {}
    finish: dict[str, Any] = {}
    for line in lines:
        tool = line.get("tool")
        if tool in ("run_python", "search_literature"):
            call = f"call-{line['turn']}" if tool == "run_python" else f"lit-{line['turn']}"
            result = str(line.get("result") or "")
            outputs[call] = [float(x) for x in ANY_NUMBER.findall(result)]
            runs.append({"run_id": call, "status": "completed", "tool": tool, "output": result})
        elif tool == "finish":
            finish = line.get("args") or {}
    report = str(finish.get("report") or report)
    known = {r["run_id"] for r in runs}
    estimates = []
    for i, e in enumerate(finish.get("estimates") or [], 1):
        ids = [f"call-{t}" for t in e.get("computation_turns") or [] if f"call-{t}" in known]
        estimates.append(
            {
                "id": f"H{i}-main", "role": "primary", "primary": e.get("primary"),
                "exposure": e["exposure"],
                "target": str(e["target"]), "reference": str(e["reference"]),
                "covariates": list(e.get("covariates") or []), "estimate": e["estimate"],
                "ci_low": e["ci_low"], "ci_high": e["ci_high"], "n": e["n"],
                "method": e.get("method") or "unstated", "run_ids": ids, "claim": e["claim"],
            }
        )  # fmt: skip
    reported = [
        {"value": t, "run_id": _held(t, outputs)} for t in dict.fromkeys(REPORTED.findall(report))
    ]
    _, truth = T.build(task)
    outcome_column = truth["question"]["outcome"] if truth else "diabetes"
    erp = reduced_erp(
        branch=BRANCH,
        question=T.topic_of(task, truth),
        population="the exploration rows of the table",
        outcome=outcome_column,
        estimates=estimates,
        dataset={"data_id": "primary", "name": table.name, "sha256": dataset_ref(table)["sha256"],
                 "rows": meta.get("rows"), "uri": str(table)},
        runs=runs,
        exclusion_rule=str(finish.get("missing_handling") or "") or None,
        strategy="exploratory",
        limits=list(finish.get("limits") or []),
        reported_numbers=reported,
    )  # fmt: skip
    erp["protocol"]["specification"]["report"] = report
    sha = dataset_ref(table)["sha256"]
    return Outcome(
        task_id=task.id,
        branch=BRANCH,
        model=model or str(meta.get("model") or ""),
        trial=trial,
        kind=SCIENCE_RESULT,
        datasets=[dataset_ref(table)],
        erp=erp,
        aux={"snapshot": {"split": {**SPLIT, "outcomes": [outcome_column]}, "sha256": sha}},
        runs=[{"run_id": str(out.name), "project_id": None, "status": "ended"}],
        cost={"seconds": meta.get("seconds"), "tokens": meta.get("tokens"),
              "turns": meta.get("turns")},
        notes={
            "reduced": True,
            "transcript": str(out),
            "probe_version": meta.get("probe_version", 1),
        },
    )  # fmt: skip
