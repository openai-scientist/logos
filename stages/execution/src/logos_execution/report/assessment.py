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
from logos_contract.jobs import NotComputed

from logos_execution.report.bundle import RESULT_NOT_USED, deviation_type, names_id
from logos_execution.report.flags import FLAGS

#: The id of the rule table below; a change of the table is a new id.
RULE_ID = "assessment/1"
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
    (``deviated``); else ``computed``."""
    if blind_end:
        return {"state": "blind_end", "code": None, "reason": "; ".join(blind_end)}
    named = [d for d in deviations if names_id(str(d.get("what") or ""), experiment_id)]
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


def assess(
    status: Mapping[str, Any],
    verdict: str,
    *,
    flags: Sequence[str] = (),
    broken: Mapping[str, str] | None = None,
    not_fresh: bool = False,
    rivals: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Layer 3 of the claim of one main program, as ``ClaimAssessment`` holds it.

    ``status`` is layer 1 of the program and ``verdict`` its layer 2 word (the judge's words).
    ``broken`` maps each validity condition that does not hold to its reason; ``not_fresh`` says
    that earlier runs on the same rows saw the claim; ``rivals`` maps each rival explanation the
    plan names to whether a test tells it apart (None when the plan names none).

    The rule table, read top-down, the first row that holds:

    1. Layer 1 is ``blind_end`` or ``control_failed``: ``invalid`` with that code.
    2. A validity condition does not hold: ``invalid`` with the condition's code.
    3. Layer 1 is ``not_computed``: ``inconclusive:not_computed``, never ``unsupported``.
    4. Layer 2 is ``supported``: ``supported``; each flag that lowers the grade adds its code,
       ``not_fresh`` adds ``not_fresh`` (the claim adds no confirmatory evidence), and rivals of
       which none has a telling test add ``rivals_open`` (the claim stays at association).
    5. Layer 2 is ``contradicted`` or ``equivalent``: ``unsupported``.
    6. Layer 2 is ``trivial`` or ``inconclusive``: ``inconclusive`` with that word as its code.

    A ``deviated`` program whose claim reaches rows 4 to 6 also carries ``deviated``."""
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
    if verdict == "supported":
        value, codes = "supported", grade_flags(flags)
        parts = ["the verdict is supported"]
        if codes:
            parts.append(f"the flags {', '.join(codes)} lower the grade")
        if not_fresh:
            codes.append("not_fresh")
            parts.append(
                "earlier runs on these rows saw this claim, so it adds no confirmatory evidence"
            )
        if rivals and not any(rivals.values()):
            codes.append("rivals_open")
            parts.append(
                "no rival explanation has a test that tells it apart, so the claim does not go "
                "beyond an association"
            )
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
