"""Run a system on every case, score it and write ``results.jsonl`` and ``report.md``."""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from logos_eval.s1.key import BenchError
from logos_eval.s2 import literature
from logos_eval.s2.arms import SYSTEMS
from logos_eval.s2.key import CACHE, TIERS, load_answers
from logos_eval.s2.score import score, scorer_hash

MUST_FIND_RATE = 0.8


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _one(system: str, model: str, sha: str, tier: str, repeat: int, project: str, case: dict):
    """One case run and scored; a crash fails the case and is published with the rest."""
    arm = SYSTEMS[system][0]
    case = {**case, "words_only": tier == "topics"}
    started = time.monotonic()
    try:
        doc, error = arm(case), None
        info = doc.pop("run", None) if doc and "handoff" in doc else None
        doc = doc["handoff"] if doc and "handoff" in doc else doc
    except Exception as exc:
        doc, error, info = None, f"{type(exc).__name__}: {exc}", None
    return {
        "system": system, "model": model, "repeat": repeat, "case": project,
        "dataset": case["dataset"], "commit": _commit(), "scorer": scorer_hash(),
        "answers": sha, "tier": tier, "seconds": round(time.monotonic() - started, 3),
        "error": error, "run": info, "handoff": doc, "score": score(case, doc),
    }  # fmt: skip


def run(
    system: str,
    out: Path,
    repeats: int,
    tier: str = "mvp",
    jobs: int = 1,
    cases: list[str] | None = None,
) -> tuple[str, bool]:
    """Every case ``repeats`` times; ``jobs`` cases at once, each in its own project. ``cases``
    reruns only those: their new rows replace their old ones in ``results.jsonl``, every other
    row is kept, and each row still names the commit it ran on."""
    if system not in SYSTEMS:
        raise BenchError(f"no system {system}: one of {sorted(SYSTEMS)}")
    answers, answers_sha = load_answers(TIERS[tier])
    model = SYSTEMS[system][1]
    out.mkdir(parents=True, exist_ok=True)
    chosen = {p: c for p, c in answers["cases"].items() if not cases or p in cases}
    if cases and (unknown := sorted(set(cases) - set(chosen))):
        raise BenchError(f"no case {', '.join(unknown)} in the {tier} key")
    work = [(r, p, c) for r in range(repeats) for p, c in chosen.items()]
    kept: list[dict[str, Any]] = []
    if cases and (out / "results.jsonl").exists():
        old_rows = (out / "results.jsonl").read_text("utf-8").splitlines()
        kept = [row for row in map(json.loads, old_rows) if row["case"] not in chosen]
    rows = []
    # each case is written as it ends, so a run stopped halfway keeps what it did
    with (
        ThreadPoolExecutor(max_workers=max(1, jobs)) as pool,
        (out / "partial.jsonl").open("a" if cases else "w", encoding="utf-8") as partial,
    ):
        for row in pool.map(lambda w: _one(system, model, answers_sha, tier, *w), work):
            rows.append(row)
            partial.write(json.dumps(row, ensure_ascii=False) + "\n")
            partial.flush()
    order = list(answers["cases"])
    every = sorted([*kept, *rows], key=lambda r: (order.index(r["case"]), r["repeat"]))
    (out / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in every), encoding="utf-8"
    )
    text = write_report(out, tier)
    return text, all(r["error"] is None for r in rows)


def _worst(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per case, the run with the fewest must_find found: each score is the worst run."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = r["case"]
        if k not in out or r["score"]["must_find"]["found"] < out[k]["score"]["must_find"]["found"]:
            out[k] = r
    return out


def write_report(out: Path, tier: str = "mvp") -> str:
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text("utf-8").splitlines()]
    if not rows:
        raise BenchError(f"{out / 'results.jsonl'} is empty")
    head, worst = rows[0], _worst(rows)
    lines = [
        f"# S2, tier {tier}: system `{head['system']}`", "",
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
    lines += _gate_lines(rows)
    lines += _literature_lines(out, list(worst.values()), tier)
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def _gate_lines(rows: list[dict[str, Any]]) -> list[str]:
    """The stage's own gates, as each run recorded them: blocked handoffs, critique and purpose
    fit, and the project library's order and share when the run uploaded one."""
    lines = ["", "Gates and library (per run):", ""]
    for r in rows:
        info = r.get("run") or {}
        parts = []
        if "blocked" in info:
            parts.append(f"blocked ({info.get('status')}): {info['blocked']}")
        if "critique" in info or "purpose_fit" in info:
            parts.append(f"critique {info.get('critique')}, purpose_fit {info.get('purpose_fit')}")
        if lib := info.get("library"):
            c = lib["connected"]
            share = "N/A" if c["share"] is None else f"{c['share']:.0%}"
            parts.append(
                f"library screened before outside search {lib['screened_before_external']}; "
                f"kept from or linked to the library {c['numerator']} of {c['denominator']} "
                f"({share})"
            )
        if parts:
            lines.append(f"- {r['case']} run {r['repeat']}: " + "; ".join(parts))
    return lines if len(lines) > 3 else []


def _literature_lines(out: Path, rows: list[dict[str, Any]], tier: str) -> list[str]:
    """The spec's literature measures: fabricated citations by DOI, then kappa and precision@10
    once an expert has filled the packet this writes next to the report."""
    cache = CACHE / "crossref.json"
    try:
        counts = [literature.citations(r["handoff"], lambda d: literature.crossref_title(d, cache))
                  for r in rows]  # fmt: skip
    except httpx.HTTPError as exc:
        counts, failed = [], f"{type(exc).__name__}"
    else:
        failed = ""
    lines = ["", "Literature (beside the frozen key):", ""]
    if failed:
        lines.append(f"- fabricated citations: not checked, Crossref failed ({failed})")
    else:
        fake = [f for c in counts for f in c["fabricated"]]
        lines += [
            f"- fabricated citations {len(fake)} (needs 0): " + ("pass" if not fake else "FAIL")
            + (f" ({', '.join(fake)})" if fake else ""),
            f"- citations checked real {sum(c['real'] for c in counts)}; "
            f"without a DOI, not checkable {sum(c['no_doi'] for c in counts)}",
        ]  # fmt: skip
    cases = load_answers(TIERS[tier])[0]["cases"]
    labels = out / literature.LABELS
    got = literature.from_labels(labels)
    if got is None or not (got["family_labelled"] or got["precision_cases"]):
        if not labels.exists():
            literature.write_packet(rows, cases, out)
        lines.append(f"- question family kappa, precision@10: waiting for labels in {labels}")
    else:
        k, p = got["kappa"], got["precision_at_10"]
        lines += [
            f"- question family kappa {k:.2f} over {got['family_labelled']} cases (needs 0.8): "
            + ("pass" if k is not None and k >= 0.8 else "FAIL"),
            f"- precision@10 {p:.2f} over {got['precision_cases']} cases"
            if p is not None else "- precision@10: no card labelled",
        ]  # fmt: skip
    return lines
