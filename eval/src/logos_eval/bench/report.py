"""The report of a run: ten items, as JSON and as one HTML page that needs nothing else.

Every rate is a count over a count with its exact interval. What nobody measured says so. A run of
the scripted model is labelled a diagnosis on every page: it is never a result."""

from __future__ import annotations

import html
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from logos_eval.bench import verdict
from logos_eval.bench.contract import FINISHED, BenchRefused, Suite
from logos_eval.bench.gates import GATES
from logos_eval.bench.runner import read, rows_of, spent, write
from logos_eval.trust import stats
from logos_eval.trust.decide import CONFIRM_LIMIT
from logos_eval.trust.perf import DIAGNOSTIC

NOT_MEASURED = "not measured"
#: the ten items, in order, and their headings
ITEMS = {
    "summary": "Summary",
    "cases": "Cases",
    "expected_vs_actual": "Expected and actual",
    "study_record": "Study Record",
    "tool_trace": "Tool trace",
    "versions": "Versions and hashes",
    "citation_audit": "Evidence and citations",
    "software": "Tokens, time and cost",
    "regression": "Against an earlier run",
    "failures": "Kinds of failure",
}
COUNTED = (
    "time_to_first_event_s",
    "time_to_first_token_s",
    "system_s",
    "wall_s",
    "worked_s",
    "turns_over_budget",
    "tokens_in",
    "tokens_out",
    "usd",
    "turns",
    "tool_calls",
    "retries",
    "api_errors",
    "phase_transitions",
    "backtracking",
    "user_interventions",
    "recoveries",
    "evidence_coverage",
)


def _rate(k: int, n: int) -> str:
    if not n:
        return NOT_MEASURED
    lo, hi = stats.clopper_pearson(k, n)
    return f"{k} of {n} ({lo:.1%} to {hi:.1%})"


def failure_classes(row: dict[str, Any]) -> list[str]:
    """Why a repeat is not clean; a repeat may have several reasons."""
    found = [f"gate: {g}" for g, held in row["gates"].items() if held["status"] == "fail"]
    if row["outcome"] != "package":
        found.append(f"run: {row['outcome']}")
    found += [f"error: {name}" for name in sorted({e["name"] for e in row["errors"]})]
    found += [
        f"criterion: {c['id']}"
        for c in row["criteria"]
        if c["status"] == "fail" and not c.get("advisory")
    ]
    return found


def _clean(row: dict[str, Any]) -> bool:
    return not failure_classes(row)


def _tallies(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """case -> (clean repeats, repeats)"""
    out: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        out[row["case"]].append(_clean(row))
    return {case: (sum(held), len(held)) for case, held in out.items()}


def _software(rows: list[dict[str, Any]], run: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in COUNTED:
        held = [r["software"][name] for r in rows if r["software"].get(name) is not None]
        out[name] = (
            {"median": statistics.median(held), "max": max(held), "runs": len(held)}
            if held
            else NOT_MEASURED
        )
    done, (paid, unknown) = sum(map(_clean, rows)), spent(run)
    out["usd_total"] = paid
    if unknown:
        out["usd_not_known"] = unknown
    out["usd_per_clean_run"] = paid / done if done else NOT_MEASURED
    for name in ("parts_s", "parts_tokens"):  # each Workspace of a journey apart
        parts: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            for part, value in (row["software"].get(name) or {}).items():
                parts[part].append(value)
        out[name] = {p: statistics.median(v) for p, v in parts.items()} or NOT_MEASURED
    return out


def _regression(before: Path | None, head: dict[str, Any], rows: list) -> dict[str, Any]:
    """Case by case against an earlier run; refused when the two were not scored alike."""
    if before is None:
        return {"status": NOT_MEASURED, "why": "no earlier run was named"}
    old = read(before / "run.json")
    for name in ("suite", "tier", "fake", "hashes"):
        if old[name] != head[name]:
            return {"status": "not compared", "why": f"{before.name} has another {name}"}
    was = {c: k == n for c, (k, n) in _tallies(rows_of(before)).items()}
    now = {c: k == n for c, (k, n) in _tallies(rows).items()}
    both = sorted(was.keys() & now.keys())
    return {
        "status": "compared",
        "with": before.name,
        "commit": old["commit"],
        "cases": len(both),
        "worse": [c for c in both if was[c] and not now[c]],
        "better": [c for c in both if now[c] and not was[c]],
    }


def _limits(head: dict[str, Any], started: int) -> list[str]:
    limits = [DIAGNOSTIC] if head["fake"] else []
    if head["uncommitted"]:
        limits.append("run on a working tree with uncommitted changes")
    limits.append(
        CONFIRM_LIMIT
        if head["tier"] == "large"
        else "a development run: it does not show that the result generalises"
    )
    asked = len(head["cases"]) * head["repeats"]
    if started < asked:
        limits.append(f"{asked - started} of {asked} runs were not started")
    return limits


def _baseline(run: Path | None, head: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The rows of a run of another system on the same cases, graded by the same key."""
    if run is None:
        return None
    other = read(run / "run.json")
    for name in ("tier", "fake"):
        if other[name] != head[name]:
            raise BenchRefused(f"{run.name} has another {name}: it is no baseline of this run")
    if other["hashes"].get("answer_key") != head["hashes"].get("answer_key"):
        raise BenchRefused(f"{run.name} was graded by another key: it is no baseline of this run")
    return rows_of(run)


def build(
    run: Path, suite: Suite, before: Path | None = None, baseline: Path | None = None
) -> dict[str, Any]:
    head, rows, traces = read(run / "run.json"), rows_of(run), suite.traces
    tallies = _tallies(rows)
    k = min((n for _, n in tallies.values()), default=0)
    named = {f"{r['case']}.{r['repeat']}": r for r in rows}

    def links(item: str) -> dict[str, str]:
        out = {}
        for name in named:
            path = f"raw/{name}/{traces[item]}" if item in traces else ""
            out[name] = path if path and (run / path).is_file() else NOT_MEASURED
        return out

    failures = Counter(x for r in rows for x in failure_classes(r))
    return {
        "run": run.name,
        "head": head,
        "limits": [*_limits(head, len(rows)), *suite.notes(head["tier"])],
        "summary": {
            "decision": verdict.decide(head["tier"], rows),
            "thresholds": suite.thresholds(rows, _baseline(baseline, head)),
            "detection_missed": verdict.detection(rows),
            "finished": _rate(sum(r["outcome"] in FINISHED for r in rows), len(rows)),
            "clean_cases": _rate(sum(a == b for a, b in tallies.values()), len(tallies)),
            "pass_hat_k": {"k": k, "value": stats.pass_hat_k(list(tallies.values()), k)}
            if k
            else NOT_MEASURED,
            "gates": {g: dict(Counter(r["gates"][g]["status"] for r in rows)) for g in GATES},
        },
        "cases": [
            {name: r[name] for name in ("case", "repeat", "dataset", "group", "stratum")}
            | {"outcome": r["outcome"], "error": r["error"], "failures": failure_classes(r)}
            for r in rows
        ],
        "expected_vs_actual": [
            {"case": r["case"], "repeat": r["repeat"], **c} for r in rows for c in r["criteria"]
        ],
        "study_record": links("study_record"),
        "tool_trace": links("tool_trace"),
        "versions": {n: r["detail"].get("versions", NOT_MEASURED) for n, r in named.items()},
        "citation_audit": {n: r["gates"]["provenance"] for n, r in named.items()},
        "software": _software(rows, run),
        "regression": _regression(before, head, rows),
        "failures": dict(failures.most_common()),
    }


CSS = """
body{font:15px/1.55 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:28px 18px;
 color:#1d2430;background:#fbfbf9}
h2{margin-top:2rem;font-size:1.15rem}
table{border-collapse:collapse;display:block;overflow-x:auto;font-size:.9rem}
td,th{border:1px solid #d5d8dd;padding:5px 9px;text-align:left;vertical-align:top}
th{background:#eef1f4}
.limit{border-left:3px solid #b7791f;padding-left:10px}
@media(prefers-color-scheme:dark){body{background:#15181d;color:#dfe3e8}
 td,th{border-color:#363d47}th{background:#262c35}a{color:#8ab4f8}}
"""


def _cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, Mapping):
        return "<br>".join(f"{html.escape(str(k))}: {_cell(v)}" for k, v in value.items()) or "–"
    if isinstance(value, list | tuple):
        return "<br>".join(map(_cell, value)) or "–"
    if isinstance(value, str) and value.startswith("raw/"):
        return f'<a href="{html.escape(value)}">{html.escape(value)}</a>'
    return "–" if value is None else html.escape(str(value))


def _table(value: Any) -> str:
    if isinstance(value, list) and value:
        names = list(dict.fromkeys(n for row in value for n in row))
        rows = ["".join(f"<th>{html.escape(n)}</th>" for n in names)]
        rows += ["".join(f"<td>{_cell(row.get(n))}</td>" for n in names) for row in value]
    elif isinstance(value, Mapping) and value:
        rows = [f"<th>{html.escape(str(k))}</th><td>{_cell(v)}</td>" for k, v in value.items()]
    else:
        return "<p>none</p>"
    return "<table>" + "".join(f"<tr>{row}</tr>" for row in rows) + "</table>"


def page(report: dict[str, Any]) -> str:
    head = report["head"]
    title = html.escape(f"{head['suite']}, {head['tier']}: {report['run']}")
    shown = {n: head[n] for n in ("commit", "config", "hashes", "jobs", "started")}
    if head.get("rescored"):  # the raw of that commit, read by the scorer of another
        shown["scored_at"] = head["rescored"]
    parts = [
        f"<h1>{title}</h1>",
        f"<p><strong>{html.escape(report['summary']['decision']['verdict'])}</strong></p>",
        *(f'<p class="limit">{html.escape(x)}</p>' for x in report["limits"]),
        _table(shown),
    ]
    for number, (name, heading) in enumerate(ITEMS.items(), 1):
        parts.append(f"<h2>{number}. {heading}</h2>{_table(report[name])}")
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>{CSS}</style></head><body>{''.join(parts)}</body></html>"
    )


def publish(
    run: Path, suite: Suite, before: Path | None = None, baseline: Path | None = None
) -> dict[str, Any]:
    """Write ``report.json`` and ``report.html`` beside the run."""
    made = build(run, suite, before, baseline)
    write(run / "report.json", made)
    (run / "report.html").write_text(page(made), encoding="utf-8", newline="\n")
    return made
