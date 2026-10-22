"""Quality table of agent runs, read from their logs (no model call).

    python -m logos_eval.trajectory <dir> [--json]

Reads every ``agent-*.log.jsonl`` under <dir>. One file holds one or more runs ("segments"),
each starting at an ``invoke_agent`` record. Standard library only."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from logos_engine.host import read_lines


def read_segments(root: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    """(agent name, records) per run; a plain call (``run_call``) is named ``call:<name>``.
    A torn or non-object line is skipped."""
    segments: list[tuple[str, list[dict[str, Any]]]] = []
    for path in sorted(root.rglob("agent-*.log.jsonl")):
        current: list[dict[str, Any]] | None = None
        for record in read_lines(path.read_text(encoding="utf-8", errors="replace")):
            if record.get("op") == "invoke_agent":
                current = [record]
                name = str(record.get("agent", path.stem))
                if record.get("kind") == "call":
                    name = f"call:{name}"
                segments.append((name, current))
            elif current is not None:
                current.append(record)
    return segments


def _num(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def summarise(segments: Sequence[tuple[str, list[dict[str, Any]]]]) -> dict[str, dict[str, Any]]:
    """One row per agent name."""
    by_agent: dict[str, list[list[dict[str, Any]]]] = {}
    for name, records in segments:
        by_agent.setdefault(name, []).append(records)
    return {name: _row(runs) for name, runs in sorted(by_agent.items())}


def _row(runs: list[list[dict[str, Any]]]) -> dict[str, Any]:
    stopped: Counter[str] = Counter()
    turns: list[float] = []
    tokens: list[float] = []
    finish_calls = rejected = tool_calls = tool_errors = memo = 0
    truncated = cleared = recalls = resumes = failed = 0
    cached = prompt = 0.0
    projection: list[float] = []
    for records in runs:
        done = next((r for r in reversed(records) if r.get("op") == "done"), None)
        aborted = any(r.get("op") == "abort" for r in records)
        stopped[str(done.get("stopped")) if done else "aborted" if aborted else "open"] += 1
        if done and isinstance(done.get("turns"), (int, float)):
            turns.append(float(done["turns"]))
        if done and isinstance(done.get("tokens"), (int, float)):
            tokens.append(float(done["tokens"]))
        else:
            charged = (r.get("charged") for r in records if r.get("op") in ("chat", "call_failed"))
            tokens.append(sum(_num(c) for c in charged))
        for r in records:
            op = r.get("op")
            if op == "chat":
                reply = r.get("reply") if isinstance(r.get("reply"), dict) else {}
                usage = r.get("usage") if isinstance(r.get("usage"), dict) else {}
                truncated += reply.get("finish_reason") == "length"
                cached += _num(usage.get("cached"))
                prompt += _num(usage.get("prompt"))
                if _num(usage.get("prompt")) and _num(r.get("projected_prompt")):
                    projection.append(_num(r["projected_prompt"]) / _num(usage["prompt"]))
            elif op == "call_failed":
                failed += 1
            elif op == "clear":
                cleared += len(r.get("ids") or [])
            elif op == "resume":
                resumes += 1
            elif op == "tool":
                recalls += r.get("tool") == "recall"
                memo += "memo_of" in r
                if "accepted" in r:
                    finish_calls += 1
                    rejected += not r["accepted"]
                else:
                    tool_calls += 1
                    tool_errors += r.get("ok") is False
    return {
        "runs": len(runs),
        "stopped": dict(stopped),
        "mean_turns": statistics.fmean(turns) if turns else None,
        "tokens_p50": _percentile(tokens, 0.5),
        "tokens_p90": _percentile(tokens, 0.9),
        "rejection_rate": _ratio(rejected, finish_calls),
        "tool_error_rate": _ratio(tool_errors, tool_calls),
        "memo_hit_rate": _ratio(memo, tool_calls),  # of non-finish calls, as the engine counts
        "truncated": truncated,
        "cleared": cleared,
        "recalls": recalls,
        "resumes": resumes,
        "cache_share": _ratio(cached, prompt),
        "projection_error": statistics.median(projection) if projection else None,
        "failed_calls": failed,
    }


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, dict):
        return " ".join(f"{k}:{v}" for k, v in sorted(value.items()))
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render(rows: dict[str, dict[str, Any]]) -> str:
    """Plain text table, one line per agent."""
    if not rows:
        return "no agent logs found"
    columns = list(next(iter(rows.values())))
    table = [["agent", *columns]]
    table += [[name, *(_cell(row[c]) for c in columns)] for name, row in rows.items()]
    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)).rstrip() for line in table
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.trajectory", description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)
    rows = summarise(read_segments(args.directory))
    print(json.dumps(rows, indent=2, sort_keys=True) if args.json else render(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
