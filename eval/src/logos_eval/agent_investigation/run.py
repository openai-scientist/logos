"""Run the arms over the bank, estimate what a run with a model costs, and write the report."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from logos_eval.agent_investigation import arms as arms_mod
from logos_eval.agent_investigation.arms import CHARS_PER_TOKEN, MAX_TURNS, SYSTEM, Arm
from logos_eval.agent_investigation.schema import Row
from logos_eval.agent_investigation.score import Record, decide
from logos_eval.agent_investigation.tasks import Task

#: Tokens of a tool call the model writes and of the message that carries it, per call.
CALL_OVERHEAD = 40
ANSWER_TOKENS = 30
NOT_RUN = "not run: this build has no model client"


def run_arms(
    tasks: Sequence[Task], to_run: dict[str, Arm], repeats: int
) -> dict[str, list[Record]]:
    """Every arm over every task, ``repeats`` times; the order of the loops keeps the repeats of a
    task together."""
    records: dict[str, list[Record]] = {name: [] for name in to_run}
    for name, arm in to_run.items():
        for task in tasks:
            for repeat in range(repeats):
                out = arm(task)
                records[name].append(
                    Record(task.id, name, repeat, out.choice, out.tokens, out.calls, out.invalid)
                )
    return records


def _tokens(text: str) -> int:
    return -(-len(text) // CHARS_PER_TOKEN)


def estimate_tokens(
    tasks: Sequence[Task], views: dict[str, Any], rows: dict[str, Row], repeats: int
) -> dict[str, Any]:
    """Tokens a run with a model costs, per arm, from the real prompts and the real tool results.

    Assumptions, stated so the owner can change them: one call for ``single``; the agent reads each
    column once with ``column_view`` and answers (the agent with documents also calls
    ``read_document`` once per column), and every call sends the whole conversation again. The
    high figure lets the agent use all ``MAX_TURNS`` turns on results as long as its longest so
    far. Output tokens are small and counted as ``ANSWER_TOKENS`` plus ``CALL_OVERHEAD`` per call.
    """
    # per arm: input tokens, output tokens, and the total when every turn is used
    rows_total = {arm: [0, 0, 0] for arm in ("single", "agent", "agent_docs")}
    per_call_out = ANSWER_TOKENS + CALL_OVERHEAD
    tool_size = {
        n: _tokens(json.dumps(arms_mod._TOOLS[n]))  # noqa: SLF001 - the schemas sent to a model
        for n in ("column_view", "read_document", "answer")
    }
    for task in tasks:
        base = _tokens(SYSTEM) + _tokens(arms_mod._user(task, views))  # noqa: SLF001
        single_in = base + _tokens(' Reply with JSON: {"answer": option or null}.')
        rows_total["single"][0] += single_in
        rows_total["single"][1] += ANSWER_TOKENS
        rows_total["single"][2] += single_in + ANSWER_TOKENS
        for arm, with_docs in (("agent", False), ("agent_docs", True)):
            offered = tool_size["column_view"] + tool_size["answer"]
            results = [_tokens(json.dumps(views.get(c, {"column": c}))) for c in task.columns]
            if with_docs:
                offered += tool_size["read_document"]
                results += [
                    _tokens(json.dumps({"q": rows[c].question, "i": rows[c].sub}))
                    if c in rows
                    else 20
                    for c in task.columns
                ]
            calls = len(results) + 1
            sent = 0
            carried = 0
            for k in range(calls):
                sent += base + offered + carried
                if k < len(results):
                    carried += results[k] + CALL_OVERHEAD
            rows_total[arm][0] += sent
            rows_total[arm][1] += calls * per_call_out
            longest = max(results)
            high_in = sum(base + offered + k * (longest + CALL_OVERHEAD) for k in range(MAX_TURNS))
            rows_total[arm][2] += max(
                high_in + MAX_TURNS * per_call_out, sent + calls * per_call_out
            )
    out: dict[str, Any] = {"tasks": len(tasks), "repeats": repeats, "arms": {}}
    for arm, (low_in, low_out, high) in rows_total.items():
        out["arms"][arm] = {
            "input_tokens": low_in * repeats,
            "output_tokens": low_out * repeats,
            "total_tokens": (low_in + low_out) * repeats,
            "total_tokens_high": high * repeats,
        }
    out["total_tokens"] = sum(a["total_tokens"] for a in out["arms"].values())
    out["total_tokens_high"] = sum(a["total_tokens_high"] for a in out["arms"].values())
    return out


def report(
    bank: Sequence[Task], records: dict[str, list[Record]], bar: dict[str, Any], **extra: Any
) -> dict[str, Any]:
    return {**extra, "bar_version": bar["version"], **decide(bank, records, bar)}


def _fmt(value: Any) -> str:
    return "-" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))


def summary(rep: dict[str, Any], bar: dict[str, Any]) -> str:
    cols = (
        "mean_score",
        "answered_rate",
        "precision",
        "wrong_rate",
        "stability",
        "tokens_per_task",
    )
    lines = [
        "# Agentic investigation bench",
        "",
        f"Tasks {rep['tasks']} (bank {rep['bank_sha256'][:12]}), "
        f"schema {rep['schema_sha256'][:12]}, "
        f"bar {rep['bar_sha256'][:12]}, repeats {rep['repeats']}.",
        "",
        "| arm | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, stats in rep["arms"].items():
        lines.append(f"| {name} | " + " | ".join(_fmt(stats[c]) for c in cols) + " |")
    ran = set(rep["arms"])
    for name in rep["decisions"]:
        if name not in ran:
            lines.append(f"| {name} | {NOT_RUN} |")
    lines += ["", "Decisions (an arm is kept only where it beats every cheaper arm):"]
    for name, d in rep["decisions"].items():
        detail = f" ({'; '.join(d['failed'])})" if d.get("failed") else ""
        lines.append(f"- {name}: {d['status']}{detail}")
    lines += ["", "Mean score by kind (n):"]
    for name, stats in rep["arms"].items():
        cells = ", ".join(
            f"{k} {v['mean_score']:.2f} ({v['n']})" for k, v in stats["by_kind"].items()
        )
        lines.append(f"- {name}: {cells}")
    if "estimate" in rep:
        est = rep["estimate"]
        lines += ["", f"Estimated tokens of a run with a model ({est['repeats']} repeats):"]
        for name, a in est["arms"].items():
            lines.append(
                f"- {name}: {a['total_tokens']:,} (up to {a['total_tokens_high']:,} if it uses "
                "every turn)"
            )
        lines.append(
            f"- all three model arms: {est['total_tokens']:,} to {est['total_tokens_high']:,}"
        )
    return "\n".join(lines) + "\n"
