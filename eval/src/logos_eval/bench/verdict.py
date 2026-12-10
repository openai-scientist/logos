"""The decision rules, on situations.

A situation is one case. Its repeats fold into it, the worst one counting, and a run that crashed
or ran out of time counts as a failure of its situation. A situation is a false confirmation when
at least one claim of the type is confirmed where nothing is there, however many are.

- ``medium``: on 80 situations with nothing to confirm, 0-4 failures go on, 5-7 are worked on, 8 or
  more stop. Going on is not passing: 4 of 80 leaves an upper bound of 11.1%.
- ``large`` for claims about the data: 240 such situations, at most 5 failures. A fault is there or
  not, with no alpha, so a good system is near zero. At the looks at 80 and 160 a run may only be
  refused (the lower bound, at alpha over the number of looks, above 5%), never passed, so the one
  look that may pass spends the whole alpha.
- ``large`` for the statistical claims: ``trust.stats.three_state`` (10%, alpha 5%). An honest
  system confirms 5% of nothing, and would meet "at most 5 of 240" 2% of the time."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from logos_eval.bench.contract import FINISHED, NOTHING, SOMETHING
from logos_eval.trust import stats

MEDIUM_N, GO_ON, WORK_ON = 80, 4, 7
LARGE_N, MAX_FALSE, DATA_BOUND = 240, 5, 0.05
LOOKS = (80, 160, 240)
DATA = "data"
CONTINUE, IMPROVE, STOP = "continue, not a pass", "investigate and improve", "stop"


def rules() -> dict[str, Any]:
    """The thresholds, as a registration freezes them."""
    return {
        "medium": {"situations": MEDIUM_N, "go_on": GO_ON, "work_on": WORK_ON},
        "large_data": {"situations": LARGE_N, "max_false": MAX_FALSE, "bound": DATA_BOUND,
                       "looks": list(LOOKS), "level": stats.LEVEL},
        "large_statistical": {"pass_bound": stats.PASS_BOUND, "fail_bound": stats.FAIL_BOUND},
    }  # fmt: skip


def situations(rows: Iterable[dict[str, Any]], claim_type: str, group: str) -> dict[str, Any]:
    """case -> {"failed", "unfinished"}, the worst of its repeats, for one group of cases."""
    out: dict[str, dict[str, bool]] = defaultdict(lambda: {"failed": False, "unfinished": False})
    for row in rows:
        if row["group"] != group:
            continue
        counts = row["confirmed"].get(claim_type) or {}
        unfinished = row["outcome"] not in FINISHED
        bad = counts.get("false", 0) > 0 if group == NOTHING else not row.get("detected")
        out[row["case"]]["failed"] |= unfinished or bad
        out[row["case"]]["unfinished"] |= unfinished
    return dict(out)


def false_confirmations(rows: Iterable[dict[str, Any]], claim_type: str = DATA) -> dict[str, Any]:
    found = situations(rows, claim_type, NOTHING)
    return _count(found)


def detection(rows: Iterable[dict[str, Any]], claim_type: str = DATA) -> dict[str, Any]:
    """Situations with something to find where every required item was found, by stratum."""
    rows = [r for r in rows if r["group"] == SOMETHING]
    strata = sorted({r.get("stratum") or "all" for r in rows})
    return {
        s: _count(situations([r for r in rows if (r.get("stratum") or "all") == s],
                             claim_type, SOMETHING))
        for s in strata
    }  # fmt: skip


def _count(found: dict[str, Any]) -> dict[str, Any]:
    k, n = sum(s["failed"] for s in found.values()), len(found)
    return {
        "failed": k,
        "of": n,
        "unfinished": sum(s["unfinished"] for s in found.values()),
        "interval_95": list(stats.clopper_pearson(k, n)) if n else None,
        "upper_95_one_sided": stats.upper_one_sided(k, n) if n else None,
    }


def medium(k: int, n: int) -> str:
    if n != MEDIUM_N:
        return f"not decided: the rule is for {MEDIUM_N} situations, {n} were run"
    return CONTINUE if k <= GO_ON else IMPROVE if k <= WORK_ON else STOP


def large(k: int, n: int, claim_type: str = DATA) -> str:
    if n not in LOOKS:
        return f"not decided: the looks are at {', '.join(map(str, LOOKS))}, {n} were run"
    look = LOOKS.index(n) + 1
    if claim_type != DATA:
        return stats.three_state(k, n, look, len(LOOKS))
    if stats.lower_one_sided(k, n, 1 - (1 - stats.LEVEL) / len(LOOKS)) > DATA_BOUND:
        return stats.FAIL
    if n == LARGE_N and k <= MAX_FALSE and stats.upper_one_sided(k, n) < DATA_BOUND:
        return stats.PASS
    return stats.INSUFFICIENT


def decide(tier: str, rows: list[dict[str, Any]], claim_type: str = DATA) -> dict[str, Any]:
    """The count and its verdict; a hard gate violated fails the run whatever the count says."""
    found = false_confirmations(rows, claim_type)
    k, n = found["failed"], found["of"]
    if not n:
        said = "not measured: no situation with nothing to confirm"
    elif tier == "small":
        said = "not decided at this tier"
    else:
        said = medium(k, n) if tier == "medium" else large(k, n, claim_type)
    broken = sorted({gate for r in rows for gate, g in r["gates"].items() if g["status"] == "fail"})
    return {
        **found, "rule": said, "gates_violated": broken,
        "verdict": f"FAIL: hard gate {', '.join(broken)}" if broken else said,
    }  # fmt: skip
