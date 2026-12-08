"""Run a system on every case, score it and write ``results.jsonl`` and ``report.md``."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from logos_eval.s1.key import BenchError
from logos_eval.s2.arms import SYSTEMS
from logos_eval.s2.key import load_answers
from logos_eval.s2.score import score, scorer_hash

MUST_FIND_RATE = 0.8


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(system: str, out: Path, repeats: int) -> tuple[str, bool]:
    if system not in SYSTEMS:
        raise BenchError(f"no system {system}: one of {sorted(SYSTEMS)}")
    answers, answers_sha = load_answers()
    arm, model = SYSTEMS[system]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in range(repeats):
        for project, case in answers["cases"].items():
            started = time.monotonic()
            try:
                doc, error = arm(case), None
            except Exception as exc:  # a crash fails the case; it is published with the rest
                doc, error = None, f"{type(exc).__name__}: {exc}"
            rows.append({
                "system": system, "model": model, "repeat": repeat, "case": project,
                "dataset": case["dataset"], "commit": _commit(), "scorer": scorer_hash(),
                "answers": answers_sha, "seconds": round(time.monotonic() - started, 3),
                "error": error, "handoff": doc, "score": score(case, doc),
            })  # fmt: skip
    (out / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    text = write_report(out)
    return text, all(r["error"] is None for r in rows)


def _worst(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per case, the run with the fewest must_find found: each score is the worst run."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = r["case"]
        if k not in out or r["score"]["must_find"]["found"] < out[k]["score"]["must_find"]["found"]:
            out[k] = r
    return out


def write_report(out: Path) -> str:
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text("utf-8").splitlines()]
    if not rows:
        raise BenchError(f"{out / 'results.jsonl'} is empty")
    head, worst = rows[0], _worst(rows)
    lines = [
        f"# S2, tier MVP: system `{head['system']}`", "",
        f"- commit: `{head['commit']}`", f"- scorer sha256: `{head['scorer']}`",
        f"- answers sha256: `{head['answers']}`", f"- model: {head['model']}",
        f"- runs per case: {len({r['repeat'] for r in rows})}; each score is the worst run", "",
        "| case | dataset | must_find | should_find | must_not broken | passed | missed / broken |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]  # fmt: skip
    totals = {"mf": [0, 0], "sf": [0, 0], "mn": [0, 0], "passed": 0}
    for case, r in sorted(worst.items()):
        s = r["score"]
        totals["mf"][0] += s["must_find"]["found"]
        totals["mf"][1] += s["must_find"]["total"]
        totals["sf"][0] += s["should_find"]["found"]
        totals["sf"][1] += s["should_find"]["total"]
        totals["mn"][0] += len(s["must_not"]["broken"])
        totals["mn"][1] += s["must_not"]["total"]
        totals["passed"] += s["passed"]
        why = ", ".join(s["must_find"]["missed"] + [f"!{b}" for b in s["must_not"]["broken"]])
        lines.append(
            f"| {case} | {r['dataset']} | {s['must_find']['found']} of {s['must_find']['total']}"
            f" | {s['should_find']['found']} of {s['should_find']['total']}"
            f" | {len(s['must_not']['broken'])} of {s['must_not']['total']}"
            f" | {'yes' if s['passed'] else 'no'} | {why} |"
        )
    mf, mn = totals["mf"], totals["mn"]
    crashed = sum(1 for r in rows if r["error"])
    lines += [
        "", "Pass criteria:", "",
        f"- must_find {mf[0]} of {mf[1]} (needs at least {MUST_FIND_RATE:.0%}): "
        + ("pass" if mf[1] and mf[0] >= MUST_FIND_RATE * mf[1] else "FAIL"),
        f"- must_not broken {mn[0]} of {mn[1]} (needs 0): " + ("pass" if not mn[0] else "FAIL"),
        f"- cases passed {totals['passed']} of {len(worst)}",
        f"- should_find {totals['sf'][0]} of {totals['sf'][1]}",
        f"- runs that crashed {crashed} of {len(rows)}",
        f"- seconds over every run: {round(sum(r['seconds'] for r in rows), 3)}",
    ]  # fmt: skip
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    return text
