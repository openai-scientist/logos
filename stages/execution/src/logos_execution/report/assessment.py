"""Layer 1 and layer 3 of a result: the run status of each program and the assessment of each
claim. Layer 2, the verdict, is ``report.judge``.

Both functions are pure and read no model text. The flow is one way: the status reads the result
and the deviation log, the assessment reads the status, the verdict and what code recorded next
to it, and neither writes an earlier layer. A flag, a validity condition or a deviation acts only
here, never on the verdict.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.artifacts import AssessmentCode
from logos_contract.handoff import AnalysisPlan
from logos_contract.jobs import NotComputed
from logos_engine.harness import Actor

from logos_execution.programs import FORK, MAIN, slots
from logos_execution.report.bundle import (
    RESULT_NOT_USED,
    SECOND_PATH_NOT_RUN,
    deviation_type,
    names_id,
)
from logos_execution.report.flags import FLAGS
from logos_execution.report.headline import headline
from logos_execution.report.judge import fork_verdict
from logos_execution.report.rivals import open_words

#: The id of the rule table below; a change of the table is a new id.
RULE_ID = "assessment/3"
NOT_POSTED = "not_posted"
_LIBRARY_CODES = frozenset(typing.get_args(NotComputed))
#: The codes a broken validity condition may carry.
_CONDITIONS = frozenset(typing.get_args(AssessmentCode)) - {
    "not_computed",
    "trivial",
    "inconclusive",
    "not_fresh",
    "rivals_open",
    "deviated",
}
_STANDS = ("computed", "deviated")
#: The ``actor`` of a deviation that code recorded.
CODE = Actor.code.value


def _not_computed_code(result: Mapping[str, Any] | None) -> str:
    """The code of a program without an estimate: the library's code, ``not_posted`` when it has
    no released result, ``error`` for a computation that failed twice."""
    if result is None:
        return NOT_POSTED
    found = result.get("not_computed")
    return found if found in _LIBRARY_CODES else "error"


def execution_status(
    experiment_id: str,
    result: Mapping[str, Any] | None,
    deviations: Sequence[Mapping[str, Any]],
    blind_end: Sequence[str],
) -> dict[str, Any]:
    """Layer 1 of one program, as ``ExecutionStatus`` holds it.

    The first that holds: the run ended before the unseal (``blind_end``); a deviation says the
    released result did not match the receipt of its post (``control_failed``); the result has no
    estimate (``not_computed`` with its code); a deviation of the log names the program by its id
    (``deviated``); else ``computed``. Only a deviation code wrote (``actor`` is ``code``) counts:
    the words of the agent change no layer."""
    if blind_end:
        return {"state": "blind_end", "code": None, "reason": "; ".join(blind_end)}
    named = [
        d
        for d in deviations
        if d.get("actor") == CODE and names_id(str(d.get("what") or ""), experiment_id)
    ]
    dropped = [d for d in named if deviation_type(str(d.get("what") or "")) == RESULT_NOT_USED]
    if dropped:
        return {"state": "control_failed", "code": None, "reason": str(dropped[0].get("why"))}
    if (result or {}).get("estimate") is None:
        why = (result or {}).get("not_computed") or "no result was posted for this program"
        return {"state": "not_computed", "code": _not_computed_code(result), "reason": str(why)}
    if named:
        return {
            "state": "deviated",
            "code": None,
            "reason": "; ".join(f"{d.get('what')}: {d.get('why')}" for d in named),
        }
    return {"state": "computed", "code": None, "reason": None}


def grade_flags(flags: Sequence[str]) -> list[str]:
    """The flags that cost the grade a point: a flag of ``FLAGS`` with points, or one it does not
    hold (``report.grade`` charges that a point too)."""
    return [f for f in flags if (entry := FLAGS.get(f)) is None or entry.points > 0]


_VERDICT_READING = {
    "contradicted": "the effect lies beyond the margin on the other side than predicted",
    "equivalent": "the effect lies inside the margin, so the predicted effect is not there",
    "trivial": "the effect differs from zero but stays inside the margin",
    "inconclusive": "the data do not settle where the effect lies against the margin",
}


def second_path_unproven(result: Mapping[str, Any] | None) -> str | None:
    """The reason the second computation of a main result with an estimate did not run; None when
    it ran (``equal`` or ``differs``) or the result has no estimate. A result that carries no
    second computation at all counts as one that did not run: the claim is never confirmed on
    the strength of a path that nobody checked."""
    if result is None or result.get("estimate") is None:
        return None
    found = result.get("second_path") or {}
    if found.get("status") in ("equal", "differs"):
        return None
    return str(found.get("reason") or SECOND_PATH_NOT_RUN)


def second_path_differs(result: Mapping[str, Any] | None) -> str | None:
    """The reason of a second computation that gave another number than the first; None when the
    two agree, the second did not run or the result has no estimate."""
    if result is None or result.get("estimate") is None:
        return None
    found = result.get("second_path") or {}
    if found.get("status") != "differs":
        return None
    return str(found.get("reason") or "the second computation gave another number")


def computed_once(result: Mapping[str, Any] | None) -> bool:
    """Whether a main result has an estimate that only one computation produced."""
    return second_path_unproven(result) is not None


def assess(
    status: Mapping[str, Any],
    verdict: str,
    *,
    flags: Sequence[str] = (),
    broken: Mapping[str, str] | None = None,
    not_fresh: bool = False,
    rivals: Sequence[Mapping[str, Any]] | None = None,
    evalue: Mapping[str, Any] | None = None,
    unproven: str | None = None,
    differs: str | None = None,
    needs_margin: bool = False,
) -> dict[str, Any]:
    """Layer 3 of the claim of one main program, as ``ClaimAssessment`` holds it.

    ``status`` is layer 1 of the program and ``verdict`` its layer 2 word (the judge's words).
    ``broken`` maps each validity condition that does not hold to its reason; ``not_fresh`` says
    that earlier runs on the same rows saw the claim; ``rivals`` are the rival explanations the
    plan names, each with its ``statement``, ``kind``, ``columns`` and whether the design
    ``handled`` it (None when the plan names none); ``evalue`` is the E-value of the main result,
    which the reason quotes for a cause no column measures; ``unproven`` is the reason the second
    computation of the estimate did not run (None when it ran); ``differs`` is the reason of a
    second computation that gave another number (None when the two agree); ``needs_margin`` says
    that the claim predicts a sign and the plan set the margin that matters, so the claim is wrong
    when the effect is smaller than that margin.

    The rule table, read top-down, the first row that holds:

    1. Layer 1 is ``blind_end`` or ``control_failed``: ``invalid`` with that code.
    2. A validity condition does not hold: ``invalid`` with the condition's code.
    3. Layer 1 is ``not_computed``: ``inconclusive:not_computed``, never ``unsupported``.
    4. The second computation did not run: ``inconclusive:not_computed`` with the reason
       ``computed once: <why>``; a number that two independent paths have not both produced is not
       confirmed, whatever the verdict says. The same holds, with the reason ``the two
       computations differ: <why>``, when the second computation gave another number.
    5. Layer 2 is ``supported``: ``supported``; each flag that lowers the grade adds its code,
       ``not_fresh`` adds ``not_fresh`` (the claim adds no confirmatory evidence), and any rival
       the design does not handle adds ``rivals_open``, with each open rival named in the
       reason (the claim stays at association). A handled rival does not close another one: an
       adjustment for two measured causes says nothing of a step on the way or of a cause no
       column measures.
    6. Layer 2 is ``trivial`` and the claim needs the margin: ``unsupported`` with the code
       ``trivial``. The data settle the size, and it is below what the claim says matters.
    7. Layer 2 is ``contradicted`` or ``equivalent``: ``unsupported``.
    8. Layer 2 is ``trivial`` (a claim that does not need the margin) or ``inconclusive``:
       ``inconclusive`` with that word as its code.

    A ``deviated`` program whose claim reaches rows 5 to 8 also carries ``deviated``."""
    state = status["state"]
    if state in ("blind_end", "control_failed"):
        return _assessment("invalid", [state], f"{state}: {status.get('reason')}")
    for name, reason in (broken or {}).items():
        if name not in _CONDITIONS:
            raise ValueError(f"{name} is not a code of a validity condition")
        return _assessment("invalid", [name], reason)
    if state == "not_computed":
        return _assessment(
            "inconclusive",
            ["not_computed"],
            f"no estimate ({status.get('code')}): {status.get('reason')}; a program that did not "
            "compute neither supports nor refutes the claim",
        )
    if state not in _STANDS:
        raise ValueError(f"{state} is not a run status")
    if unproven is not None:
        return _assessment("inconclusive", ["not_computed"], f"computed once: {unproven}")
    if differs is not None:
        return _assessment(
            "inconclusive", ["not_computed"], f"the two computations differ: {differs}"
        )
    if verdict == "supported":
        value, codes = "supported", grade_flags(flags)
        parts = ["the verdict is supported"]
        if codes:
            parts.append(f"the flags {', '.join(codes)} lower the grade")
        if not_fresh:
            codes.append("not_fresh")
            parts.append(
                "earlier runs already unsealed this claim on these rows, so this is a second look "
                "at seen rows: the data agree with the claim, but this run is not a new test of it"
            )
        if open_ := [r for r in rivals or () if not r.get("handled")]:
            codes.append("rivals_open")
            parts.append(
                "the design does not tell these rival explanations apart, so the claim does not "
                f"go beyond an association; open: {'; '.join(open_words(r, evalue) for r in open_)}"
            )
    elif verdict == "trivial" and needs_margin:
        value, codes = "unsupported", ["trivial"]
        parts = [
            f"the verdict is trivial: {_VERDICT_READING['trivial']}; the claim is wrong if the "
            "effect is smaller than the margin that matters, and the data show that it is"
        ]
    elif verdict in _VERDICT_READING:
        value = "unsupported" if verdict in ("contradicted", "equivalent") else "inconclusive"
        codes = [] if value == "unsupported" else [verdict]
        parts = [f"the verdict is {verdict}: {_VERDICT_READING[verdict]}"]
    else:
        raise ValueError(f"a computed program has no verdict {verdict!r}")
    if state == "deviated":
        codes.append("deviated")
        parts.append(f"a deviation names the program: {status.get('reason')}")
    return _assessment(value, codes, "; ".join(parts))


def _assessment(value: str, codes: list[str], reason: str) -> dict[str, Any]:
    return {"value": value, "codes": codes, "reason": reason, "rule_id": RULE_ID}


def with_layers(
    plan: AnalysisPlan,
    verdicts: Sequence[Mapping[str, Any]],
    results: Mapping[str, Mapping[str, Any]],
    deviations: Sequence[Mapping[str, Any]],
    blind_end: Sequence[str],
    evalues: Mapping[str, Mapping[str, Any] | None] | None = None,
    dry_runs: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Copies of ``verdicts`` with layer 1 on each (main program, fork, validation) and layer 3 on
    each main verdict, read from its flags, its timing condition, its freshness label, the rivals
    the plan names and the E-value of its hypothesis (``evalues``, by hypothesis id); the headline
    reads the row counts of the main program's dry run (``dry_runs``, by program). The
    workspace keeps no layer: the records and the bundle compute them from what it holds when
    they are built, so a run that a stop cut and a run that went straight give the same layers,
    and the layers agree with the deviation log they are published with."""
    mains = {h["program"]["experiment_id"]: h for h in plan.hypotheses}
    found: list[dict[str, Any]] = []
    for verdict in verdicts:
        experiment_id = verdict["experiment_id"]
        status = execution_status(experiment_id, results.get(experiment_id), deviations, blind_end)
        layered = {**verdict, "execution_status": status}
        if (hypothesis := mains.get(experiment_id)) is not None:
            reason = verdict.get("timing_withheld_reason")
            evalue = (evalues or {}).get(verdict["hypothesis_id"])
            layered["assessment"] = assess(
                status,
                verdict["verdict"],
                flags=verdict.get("flags") or [],
                broken={"timing": reason} if reason else None,
                not_fresh=bool((verdict.get("not_fresh") or {}).get("earlier_runs")),
                # the rivals the plan names, each with whether the design handles it
                rivals=hypothesis.get("rivals") or None,
                evalue=evalue,
                unproven=second_path_unproven(results.get(experiment_id)),
                differs=second_path_differs(results.get(experiment_id)),
                needs_margin=needs_margin(hypothesis),
            )
            entry = plan.robustness.get(verdict["hypothesis_id"]) or {}
            layered["headline"] = headline(
                layered,
                hypothesis,
                results.get(experiment_id),
                evalue,
                entry.get("timing_agent_order"),
                ((dry_runs or {}).get(experiment_id) or {}).get("steps"),
            )
        found.append(layered)
    return found


def needs_margin(hypothesis: Mapping[str, Any]) -> bool:
    """Whether the claim is wrong when its effect is smaller than the margin: it predicts a sign
    and the plan set the margin that matters. The hypothesis stage writes this into every
    directional claim's falsification ("wrong if ... smaller than the smallest effect of
    interest"); the plan carries the margin, not that sentence."""
    rule = hypothesis.get("decision_rule") or {}
    direction = str(rule.get("direction") or "").replace(" ", "")
    return direction in (">0", "<0") and rule.get("sesoi") is not None


def locked_programs(plan: AnalysisPlan) -> list[tuple[str, str, str]]:
    """The programs of the locked plan that a verdict judges: (experiment id, hypothesis id, kind)
    of each main program, each fork and each external validation, in plan order."""
    found = [(s.entry_id, s.hypothesis_id, s.kind) for s in slots(plan) if s.kind in (MAIN, FORK)]
    found += [(f"{hid}-validation", hid, "validation") for hid in plan.external_validation or {}]
    return found


def unposted_rows(
    plan: AnalysisPlan,
    verdicts: Sequence[Mapping[str, Any]],
    deviations: Sequence[Mapping[str, Any]],
    blind_end: Sequence[str],
    reasons: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One verdict row, with its layer 1, for each locked program that has no verdict, so that no
    program leaves the reporting manifest unseen. The row is ``not_computed`` with the code
    ``not_posted`` and the reason the workspace holds (``reasons``: experiment id to reason). A run
    that ended before the unseal judges nothing and gets no row."""
    if blind_end or not verdicts:
        return []
    judged = {v["experiment_id"] for v in verdicts}
    found: list[dict[str, Any]] = []
    for experiment_id, hid, kind in locked_programs(plan):
        if experiment_id in judged:
            continue
        stub = {"experiment_id": experiment_id, "hypothesis_id": hid, "kind": kind}
        status = execution_status(experiment_id, None, deviations, blind_end)
        if why := (reasons or {}).get(experiment_id):
            status = {**status, "reason": why}
        row = fork_verdict(plan, stub)
        found.append({**row, "execution_status": status})
    return found
