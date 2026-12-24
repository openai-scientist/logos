"""Whether each product fix was seen at work in a run, read from its records by code.

A fix is judged only where its trigger happened: a run that never met the situation says nothing
of the fix and reads "not observed", never a pass (``eval/metrics.md``, product fixes seen)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from logos_eval.handoff_rules import _at, _base, _committed, _data

Json = dict[str, Any]
WORKING, FAILING, NOT_OBSERVED = "seen working", "seen failing", "not observed"
Seen = tuple[str, str]

#: Data's own checks of the outcome, run by the platform and not by the agent
OUTCOME_CHECKS = {"sorted_by_outcome", "outcome_profile", "outcome_relation", "leakage"}


def _handoff(kept: Any, workspace: str) -> Json:
    return kept.of(workspace).get("handoff") or {}


def _unit_settled(kept: Any) -> Seen:
    levels = (_handoff(kept, "data").get("readiness") or {}).get("levels") or []
    held = next((c for level in levels for c in level.get("conditions") or []
                 if c.get("name") == "units_kept_together"), None)  # fmt: skip
    candidates = [r for r in kept.records.get("data") or []
                  if _data(r).get("kind") == "unit_candidate"]  # fmt: skip
    if held is None or not candidates:
        return NOT_OBSERVED, "no unit candidate, or no readiness handed on"
    return (WORKING if held.get("holds") else FAILING), str(held.get("why"))[:160]


def _checks_wait(kept: Any) -> Seen:
    data = kept.records.get("data") or []
    sealed = next((r["seq"] for r in data if r["kind"] == "seal.decided"), None)
    looks = [r for r in _committed(data, "data.look") if _data(r).get("check") in OUTCOME_CHECKS]
    if sealed is None or not looks:
        return NOT_OBSERVED, "no seal decided, or no check read the outcome"
    early = [r for r in looks if r["seq"] < sealed]
    if early:
        return FAILING, f"{len(early)} checks read the outcome before the seal: record " \
                        f"{early[0]['id']}"  # fmt: skip
    return WORKING, f"{len(looks)} checks read the outcome, each after the seal"


def _calls(kept: Any, workspace: str, tool: str) -> list[Json]:
    return [r["payload"] for r in kept.records.get(workspace) or []
            if r["kind"] == "tool.finished" and r["payload"].get("tool") == tool]  # fmt: skip


def _exploration_goes_on(kept: Any) -> Seen:
    """An exploration leaves Analysis after a look reached the sealed rows."""
    seal = next((_data(r) for r in reversed(_committed(kept.records.get("data") or [],
                                                       "data.seal"))), {})  # fmt: skip
    seen = [r for r in _committed(kept.records.get("data") or [], "data.look")
            if _data(r).get("seal") == "unsealed" and seal.get("confirmation_rows")]  # fmt: skip
    moves = [str(p.get("sent_text")) for p in _calls(kept, "design", "propose_phase_change")]
    refused = [t for t in moves if t.startswith("refused") and "sealed" in t
               and "integrity condition" in t]  # fmt: skip
    left = [t for t in moves if '"phase": "decision"' in t]
    if not seen or not (refused or left):
        return NOT_OBSERVED, "no look reached the sealed rows before Design left Analysis"
    if refused and not left:
        return FAILING, f"refused {len(refused)} times: {refused[-1][:120]}"
    return WORKING, "Design left Analysis with the early look on record"


def _goal_open(kept: Any) -> Seen:
    package = kept.package
    protocols = [package.protocol(d) for d in package.designs()] if package else []
    kept_rows = [((p.get("data") or {}).get("sealed") or {}).get("rows") for p in protocols
                 if p.get("level") == "exploration"]  # fmt: skip
    if not any(kept_rows):
        return NOT_OBSERVED, "no exploration packaged over sealed rows"
    said = any(b"sealed rows for is still open" in text for text in package.files.values())
    return (WORKING, "the package says so") if said else (FAILING, "the package does not say so")


def _looks_named(kept: Any) -> Seen:
    handoff = _handoff(kept, "question")
    made = _committed(kept.records.get("question") or [], "question.handed")
    if not handoff or not made:
        return NOT_OBSERVED, "Question handed nothing on"
    before = _at(made[-1]["created_at"])
    looks = [r for k in ("data", "question")
             for r in _committed(kept.records.get(k) or [], f"{k}.look")
             if _at(r["created_at"]) <= before]  # fmt: skip
    if not looks:
        return NOT_OBSERVED, "no look before the handoff"
    named = json.dumps(handoff, ensure_ascii=False)
    lost = [_base(r["object_id"]) for r in looks if _base(r["object_id"]) not in named]
    if lost:
        return FAILING, f"{len(lost)} of {len(looks)} looks not named: {lost[0]}"
    return WORKING, f"all {len(looks)} looks named"


def _state_shown(kept: Any) -> Seen:
    reads = [str(p.get("sent_text")) for p in _calls(kept, "design", "design_read")
             if p.get("status") == "ran"]  # fmt: skip
    if not reads:
        return NOT_OBSERVED, "Design never read its state"
    shown = sum("unmet_for_confirmation" in t for t in reads)
    return (WORKING if shown else FAILING), f"{shown} of {len(reads)} reads show the seal state"


def _runs_name_calls(kept: Any) -> Seen:
    runs = [r for r in _committed(kept.records.get("data") or [], "data.run")
            if not str((r.get("actor") or {}).get("label")).startswith("critic")]  # fmt: skip
    if not runs:
        return NOT_OBSERVED, "Data ran no code"
    linked = sum(bool(_data(r).get("call_id")) for r in runs)
    return (WORKING if linked == len(runs) else FAILING), f"{linked} of {len(runs)} runs name it"


#: each product fix of the first round: what it is, the event that shows it, how it is read
FIXES: tuple[tuple[str, str, Callable[[Any], Seen]], ...] = (
    ("Data settles a doubtful unit",
     "with a unit candidate found, readiness units_kept_together holds", _unit_settled),
    ("Data's outcome checks wait for the seal",
     "no data.look of a Data check before seal.decided", _checks_wait),
    ("Design shows the seal state", "design_read holds data_state", _state_shown),
    ("An exploration goes on after an early look",
     "Design leaves Analysis though a look reached the sealed rows", _exploration_goes_on),
    ("The confirmation left open is said",
     "the package of an exploration says the confirmation is still open", _goal_open),
    ("Question names every look", "every look before question.handed is in the handoff",
     _looks_named),
    ("A Data run names its tool call", "each data.run holds call_id", _runs_name_calls),
)  # fmt: skip


def read(kept: Any) -> list[Json]:
    """One row for each fix: what this run shows of it, and where."""
    return [{"run": kept.run["id"], "fix": name, "expected event": event,
             "state": (seen := look(kept))[0], "shows": seen[1]}
            for name, event, look in FIXES]  # fmt: skip


def table(rows: list[Json]) -> list[Json]:
    """One line for each fix, over the runs: which show it working, failing, or not at all."""
    out = []
    for name, event, _ in FIXES:
        mine = [r for r in rows if r["fix"] == name]
        out.append({"fix": name, "expected event": event} | {
            state: ", ".join(f"{r['run']} ({r['shows']})" if state == FAILING else r["run"]
                             for r in mine if r["state"] == state) or "none"
            for state in (WORKING, FAILING, NOT_OBSERVED)})  # fmt: skip
    return out
