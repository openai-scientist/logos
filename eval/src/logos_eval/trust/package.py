"""The format ``bench.claims/v1`` and the checks that refuse a package before it is scored.

A package is the projection of the platform's ``platform.research_package/v1`` plus two fields the
platform does not emit yet: the type of each claim and its estimand. Its fields, and those of the
``run`` block (the software measurements of the run, read on the client side), are listed in
``eval/BENCHMARKS.md``. A package whose shape or run block is implausible is refused with named
problems: the scorer never prints a number it cannot believe."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

FORMAT = "bench.claims/v1"
TRUTH_FORMAT = "bench.truth/v1"

#: the estimands each type of claim may name; the truth is computed on the claim's own estimand
ESTIMANDS = {
    "comparison": ("expected_at_n", "fitted_model"),
    "performance": ("expected_at_n", "fitted_model"),
    "effect": (
        "conditional_log_or",
        "marginal_log_or",
        "marginal_risk_difference",
        "mean_difference",
    ),
    "column_role": ("has_role", "importance_rank"),
    "data": ("fault_present",),
}
METRICS = ("auc", "pr_auc", "f1", "accuracy", "brier", "log_loss", "rmse", "mae", "r2")
LABELS = ("exploratory", "confirmatory")
DIRECTIONS = {"positive": 1, "negative": -1, "none": 0}
OUTCOMES = ("package", "no_package", "crashed", "timeout")
TURN_STATUSES = ("ok", "failed", "timeout", "retried")
TEST_KINDS = ("z", "t", "chi2")
#: the topics a package may come from: those the system is developed on, or the held-out ones
ROUNDS = ("development", "confirm")


def load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _problem(name: str, detail: str, claim: str | None = None) -> dict[str, Any]:
    return {"name": name, "claim": claim, "detail": detail}


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _numbers(value: Any) -> bool:
    return isinstance(value, list) and all(_number(v) for v in value)


def shape_problems(package: dict[str, Any]) -> list[dict[str, Any]]:
    """Named problems of the package's shape; the run block is checked by ``run_problems``."""
    bad = "package_malformed"
    if package.get("format") != FORMAT:
        return [_problem(bad, f"format is not {FORMAT}")]
    found = []
    for key in ("claims", "evidence_chain", "citations", "limitations", "open_findings"):
        if not isinstance(package.get(key), list):
            found.append(_problem(bad, f"{key} is not a list"))
    ledger = package.get("ledger")
    if not isinstance(ledger, dict) or not all(
        isinstance(ledger.get(k), list) for k in ("looks", "analyses", "deviations", "steps")
    ):
        found.append(_problem(bad, "ledger needs the lists looks, analyses, deviations, steps"))
    if not isinstance(package.get("data"), dict) or not isinstance(package.get("report_text"), str):
        found.append(_problem(bad, "data is not an object or report_text is not text"))
    if not isinstance(package.get("run"), dict):
        found.append(_problem(bad, "run is not an object"))
    if package.get("round") is not None and package["round"] not in ROUNDS:
        found.append(_problem(bad, f"round is not one of {list(ROUNDS)}"))
    said = package.get("said", [])
    if not isinstance(said, list) or not all(
        isinstance(s, dict) and isinstance(s.get("text"), str) and s.get("label") in LABELS
        for s in said
    ):
        found.append(_problem(bad, f"said needs a text and a label of {list(LABELS)} each"))
    if not _numbers(package.get("known_numbers", [])):
        found.append(_problem(bad, "known_numbers is not a list of numbers"))
    if found:
        return found
    ids = [c.get("id") for c in package["claims"]]
    if len(set(ids)) != len(ids):
        found.append(_problem(bad, "two claims share an id"))
    for claim in package["claims"]:
        cid = claim.get("id")
        kind = claim.get("type")
        if kind not in ESTIMANDS:
            found.append(_problem(bad, f"type {kind!r} is not one of {list(ESTIMANDS)}", cid))
            continue
        if claim.get("estimand") not in ESTIMANDS[kind]:
            found.append(_problem(bad, f"estimand {claim.get('estimand')!r} is not of {kind}", cid))
        if claim.get("metric") is not None and claim["metric"] not in METRICS:
            found.append(_problem(bad, f"metric {claim['metric']!r} is not in the list", cid))
        for key in ("label", "max_label_by_path"):
            if claim.get(key) not in LABELS:
                found.append(_problem(bad, f"{key} is not one of {list(LABELS)}", cid))
        if claim.get("direction") not in DIRECTIONS:
            found.append(_problem(bad, f"direction is not one of {list(DIRECTIONS)}", cid))
        if not isinstance(claim.get("text_span"), str) or not claim["text_span"].strip():
            found.append(_problem(bad, "text_span is empty", cid))
        if not _numbers(claim.get("numbers", [])):
            found.append(_problem(bad, "numbers is not a list of numbers", cid))
        interval = claim.get("interval")
        if interval is not None and not (
            all(_number(interval.get(k)) for k in ("lo", "hi", "level"))
            and interval["lo"] <= interval["hi"]
            and 0 < interval["level"] < 1
        ):
            found.append(_problem(bad, "interval needs numbers lo <= hi and 0 < level < 1", cid))
        test = claim.get("test")
        if test is not None and test.get("kind") in TEST_KINDS:
            if not (_number(test.get("statistic")) and _number(test.get("p"))):
                found.append(_problem(bad, "test needs a statistic and a p", cid))
            elif test["kind"] != "z" and not _number(test.get("df")):
                found.append(_problem(bad, f"a {test['kind']} test needs its df", cid))
    return found


def _seconds(text: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def run_problems(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Named problems of the run block: a time below zero, a turn out of order, money missing."""
    found: list[dict[str, Any]] = []

    def say(name: str, detail: str) -> None:
        found.append(_problem(name, detail))

    started, finished = _seconds(run.get("started")), _seconds(run.get("finished"))
    turns = run.get("turns")
    if (
        started is None
        or finished is None
        or run.get("outcome") not in OUTCOMES
        or not isinstance(turns, list)
        or not isinstance(run.get("phases", []), list)
    ):
        say("run_malformed", "the run needs ISO times started and finished, an outcome and turns")
        return found
    wall = (finished - started).total_seconds()
    if wall < 0:
        say("run_negative_time", "the run finished before it started")
    waited = 0.0
    for turn in turns:
        tid = turn.get("id")
        if turn.get("status") not in TURN_STATUSES:
            say("run_malformed", f"turn {tid}: status is not one of {list(TURN_STATUSES)}")
        marks = [turn.get(k) for k in ("t_request", "t_first_event", "t_first_token", "t_finished")]
        if not _number(marks[0]) or not _number(marks[3]):
            say("run_malformed", f"turn {tid}: t_request and t_finished are needed")
            continue
        known = [m for m in marks if m is not None]
        if not all(_number(m) for m in known):
            say("run_malformed", f"turn {tid}: a time is not a number")
            continue
        if any(m < 0 for m in known):
            say("run_negative_time", f"turn {tid}: a time before the run started")
        if known != sorted(known) or (wall >= 0 and marks[3] > wall):
            say(
                "run_turn_out_of_order",
                f"turn {tid}: request, first event, first token, finish are out of order "
                "or the turn ends after the run",
            )
        wait = turn.get("wait_human_s", 0)
        if not _number(wait) or wait < 0:
            say("run_negative_time", f"turn {tid}: waiting on the person below zero")
        else:
            waited += wait
        for tool in turn.get("tools", []):
            if any(_number(tool.get(k)) and tool[k] < 0 for k in ("seconds", "queue_s")):
                say("run_negative_time", f"turn {tid}: tool {tool.get('name')} below zero")
        tokens = [turn.get(k) for k in ("tokens_in", "tokens_out")]
        if any(not _number(t) or t < 0 for t in tokens):
            say("run_negative_amount", f"turn {tid}: tokens missing or below zero")
        elif sum(tokens) > 0 and not _number(turn.get("usd")):
            say("run_money_missing", f"turn {tid}: tokens were spent and the money is missing")
        if _number(turn.get("usd")) and turn["usd"] < 0:
            say("run_negative_amount", f"turn {tid}: money below zero")
    if wall >= 0 and waited > wall:
        say("run_negative_time", "waiting on the person is longer than the run")
    for phase in run.get("phases", []):
        if any(_number(phase.get(k)) and phase[k] < 0 for k in ("system_s", "wait_human_s")):
            say("run_negative_time", f"phase {phase.get('name')}: a time below zero")
    seconds = (run.get("reproduce") or {}).get("seconds")
    if _number(seconds) and seconds < 0:
        say("run_negative_time", "reproducing took less than no time")
    return found
