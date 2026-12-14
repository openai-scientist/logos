"""Report a set of scored runs, system by system, never summed into one number.

Each block is a count over a count with its exact interval: the integrity gate, each property
(a refused package or a run with no package fails every one), and the false confirmations with
the three-state verdict of ``stats.three_state``. These are counted over topics, not claims: of the
topics where nothing is there for some claim, those where a run confirmed one, or gave no package
to grade. Repeats of a topic never add to the count. Beside them, the cost-quality frontier of each
system [Kapoor 2025]: money per scored package, money per correct confirmation, false
confirmations and power. pass^k counts a run as passing when its gate passes and no property
fails, over the repeats of each topic. A report holds one round: numbers of the topics a system
was developed on never mix with those of the held-out ones."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from logos_eval.trust import stats
from logos_eval.trust.score import PROPERTIES

CONFIRM_LIMIT = (
    "Limit: the S1 p60 key names the datasets of all sixty topics, so a system run on it has met "
    "the held-out data. This round does not claim unseen data."
)


def _rate(k: int, n: int) -> dict[str, Any]:
    if not n:
        return {"passed": 0, "of": 0, "interval_95": None}
    lo, hi = stats.clopper_pearson(k, n)
    return {"passed": k, "of": n, "interval_95": [lo, hi]}


def _passes(result: dict[str, Any]) -> bool:
    if "rejected" in result or not result["integrity"]["passed"]:
        return False
    return all(b["status"] != "fail" for b in result["properties"].values())


def _false(result: dict[str, Any]) -> bool:
    """Whether the run confirmed something that is not there, or left nothing to grade."""
    if "rejected" in result or result["software"]["outcome"] != "package":
        return True
    return bool((result["properties"]["correct"].get("counts") or {}).get("false"))


def summary(results: list[dict[str, Any]], look: int = 1, looks: int = 1) -> dict[str, Any]:
    rounds = {r.get("round") or "development" for r in results}
    if len(rounds) > 1:
        raise ValueError(f"one report holds one round, not {' and '.join(sorted(rounds))}")
    systems: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        systems[result.get("system") or "unnamed"].append(result)
    out = {}
    for system, mine in systems.items():
        scored = [r for r in mine if "rejected" not in r]
        properties = {}
        for name in PROPERTIES:
            states = ["fail" if "rejected" in r else r["properties"][name]["status"] for r in mine]
            measured = [s for s in states if s in ("pass", "fail")]
            properties[name] = _rate(measured.count("pass"), len(measured))
        counts = defaultdict(int)
        for r in scored:
            for name in ("correct", "informative"):
                for key, value in (r["properties"][name].get("counts") or {}).items():
                    counts[key] += value
        false, confirmatory = counts["false"], counts["confirmatory"]
        right = confirmatory - false - counts["wrong_direction"]
        possible: dict[str, bool] = {}
        for r in mine:
            if r.get("can_be_false"):
                topic = r.get("topic") or "unnamed"
                possible[topic] = possible.get(topic, False) or _false(r)
        usd = sum(r["software"]["usd"] for r in scored)
        packaged = [r for r in scored if r["software"]["outcome"] == "package"]
        topics: dict[str, list[bool]] = defaultdict(list)
        for r in mine:
            topics[r.get("topic") or "unnamed"].append(_passes(r))
        k = min(len(v) for v in topics.values())
        out[system] = {
            "round": next(iter(rounds)),
            "runs": len(mine),
            "rejected": len(mine) - len(scored),
            "integrity": _rate(sum(1 for r in scored if r["integrity"]["passed"]), len(mine)),
            "properties": properties,
            "false_confirmations": {
                **_rate(sum(possible.values()), len(possible)),
                "verdict": stats.three_state(sum(possible.values()), len(possible), look, looks)
                if possible
                else "not measured",
            },
            "not_graded": counts["not_graded"],
            "frontier": {
                "usd": usd,
                "usd_per_scored_package": usd / len(packaged) if packaged else None,
                "usd_per_correct_confirmation": usd / right if right > 0 else None,
                "false_confirmations": false,
                "power": _rate(counts["confirmed"], counts["true_effects"]),
            },
            "pass_hat_k": {
                "k": k,
                "value": stats.pass_hat_k([(sum(v), len(v)) for v in topics.values()], k),
                "topics": len(topics),
            },
        }
    return out


def _cell(rate: dict[str, Any]) -> str:
    if not rate["of"]:
        return "not measured"
    lo, hi = rate["interval_95"]
    return f"{rate['passed']} of {rate['of']} ({lo:.1%} to {hi:.1%})"


def render(report: dict[str, Any]) -> str:
    lines = []
    for system, s in report.items():
        lines += [
            f"## system `{system}`: {s['runs']} runs, {s['rejected']} refused",
            "",
            "| block | passed (exact 95% interval) |",
            "| --- | --- |",
            f"| integrity gate | {_cell(s['integrity'])} |",
            *(f"| {name} | {_cell(rate)} |" for name, rate in s["properties"].items()),
            "",
            f"Topics with a false confirmation: {_cell(s['false_confirmations'])}, "
            f"verdict: {s['false_confirmations']['verdict']}",
            f"Claims the truth does not know, not graded: {s['not_graded']}",
            "",
        ]
        if s["round"] == "confirm":
            lines += [CONFIRM_LIMIT, ""]
        f = s["frontier"]

        def money(value: float | None) -> str:
            return "none" if value is None else f"${value:.4f}"

        lines += [
            f"Cost and quality: ${f['usd']:.4f} in all, {money(f['usd_per_scored_package'])} per "
            f"scored package, {money(f['usd_per_correct_confirmation'])} per correct "
            f"confirmation, {f['false_confirmations']} claims falsely confirmed, power "
            f"{_cell(f['power'])}.",
            f"pass^{s['pass_hat_k']['k']}: {s['pass_hat_k']['value']:.3f} over "
            f"{s['pass_hat_k']['topics']} topics.",
            "",
        ]
    return "\n".join(lines)
