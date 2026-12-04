"""The evidence state of one hypothesis: what the evidence of the run lets a reader say of it, in
one of nine states, each with its cause.

It is a fourth field beside the three S6 keeps apart (execution status, statistical verdict, claim
assessment) and replaces none of them. It reads facts already computed and adds no number. A run
that failed, a method that misfit, a computation nobody confirmed or a test too weak to see the
effect never reads as a rejected hypothesis: only ``contradicted`` and ``not_supported`` say the
data point against it, and only when a valid, twice-computed estimate gave that verdict.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

EvidenceStateName = Literal[
    "not_tested",
    "execution_error",
    "diagnostics_failed",
    "computed_once",
    "computations_differ",
    "not_enough_evidence",
    "not_supported",
    "contradicted",
    "supported",
]

#: ``computation_state`` words (``logos_analysis.finding``).
_AGREED, _DIFFERS, _ONCE, _NONE = "agreed", "differs", "computed once", "not computed"
#: Verdicts that place the effect inside the margin or short of it: the data speak against the
#: claim, not against the hypothesis' direction.
_NOT_SUPPORTED = ("equivalent", "trivial", "size_ruled_out")


def _state(state: str, code: str, **facts: Any) -> dict[str, Any]:
    return {
        "state": state,
        "cause": {
            "code": code,
            "facts": {k: v for k, v in facts.items() if v is not None and v != "" and v != []},
        },
    }


def evidence_state(
    *,
    status: Mapping[str, Any] | None,
    verdict: str | None,
    computation: str,
    bad_diagnostics: Sequence[str] = (),
    power: Mapping[str, Any] | None = None,
    planned: Mapping[str, Any] | None = None,
    unsealed: bool = False,
    experiment_id: str = "",
    assessment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``{"state", "cause": {"code", "facts"}}`` of one hypothesis, from facts of its main program.

    ``status`` is the program's layer 1 (``state``: computed, deviated, not_computed, blind_end or
    control_failed, with its ``code`` and ``reason``); None when no result was posted. ``verdict``
    is the statistical verdict word of the judge. ``computation`` is ``computation_state`` of its
    result. ``bad_diagnostics`` are the checks of the result that are bad and that its estimate
    does not already allow for. ``power`` is the realised power at the margin
    (``{"realised": ...}``), when the plan states a margin. ``planned`` is ``planned_power`` of the
    hypothesis: the power the plan computed at the smallest effect of interest, with its type M
    error. ``unsealed`` says that an earlier run
    already unsealed the confirmation rows (``unsealed_before``). ``assessment`` is the claim
    assessment (``value`` and ``codes``): a supported verdict whose claim is assessed as anything
    but supported (no margin, a weak confirmation, an order nobody confirmed) is not supported
    evidence of the claim, and the verdict stays in the facts.

    The first that holds:

    1. no result was posted, or the run ended before the unseal: ``not_tested``.
    2. the runner refused or failed, or the released result was dropped: ``execution_error``.
    3. a bad diagnostic: ``diagnostics_failed``. The estimate may not be what it says, so no verdict
       below is read from it.
    4. the two computations differ: ``computations_differ``; one computation: ``computed_once``
       (S5).
    5. the confirmation rows were unsealed by an earlier run and the verdict is not inconclusive:
       ``not_enough_evidence`` with the cause ``confirmation_rows_unsealed``, the verdict kept in
       its facts: the rows are no longer a fresh test of the claim.
    6. a supported verdict whose claim assessment is not supported: ``not_enough_evidence`` with
       the first code of the assessment as its cause.
    7. by the verdict: ``supported``; ``contradicted``; ``not_supported`` for equivalent, trivial
       and size_ruled_out; ``not_enough_evidence`` for inconclusive, with the cause
       ``inconclusive`` and, as facts, the planned power at the smallest effect of interest with
       its type M error, and the realised power. No power cuts the state."""
    state = (status or {}).get("state") or (
        "not_computed" if verdict in (None, "not_computed") else "computed"
    )
    code = (status or {}).get("code")
    reason = (status or {}).get("reason")
    where = {"experiment_id": experiment_id}
    if state == "blind_end":
        return _state("not_tested", "blind_end", reason=reason, **where)
    if state == "not_computed" and (status is None or code in (None, "not_posted")):
        return _state("not_tested", "not_posted", reason=reason, **where)
    if state == "control_failed":
        return _state("execution_error", "control_failed", reason=reason, **where)
    if state == "not_computed":
        return _state("execution_error", str(code), reason=reason, **where)
    if computation == _NONE or verdict == "not_computed":
        return _state("execution_error", "no_estimate", reason=reason, **where)
    if bad_diagnostics:
        return _state(
            "diagnostics_failed",
            "bad_diagnostic",
            diagnostics=list(bad_diagnostics),
            verdict=verdict,
            **where,
        )
    if computation == _DIFFERS:
        return _state("computations_differ", "second_path_differs", verdict=verdict, **where)
    if computation != _AGREED:
        return _state("computed_once", "second_path_not_run", verdict=verdict, **where)
    if unsealed and (verdict in ("supported", "contradicted") or verdict in _NOT_SUPPORTED):
        return _state("not_enough_evidence", "confirmation_rows_unsealed", verdict=verdict, **where)
    held = (assessment or {}).get("value")
    if verdict == "supported" and held not in (None, "supported"):
        cause = ((assessment or {}).get("codes") or [held])[0]
        return _state("not_enough_evidence", str(cause), verdict=verdict, claim=held, **where)
    if verdict == "supported":
        return _state("supported", "supported", **where)
    if verdict == "contradicted":
        return _state("contradicted", "contradicted", **where)
    if verdict in _NOT_SUPPORTED:
        return _state("not_supported", str(verdict), **where)
    if verdict == "inconclusive":
        realised = (power or {}).get("realised")
        return _state(
            "not_enough_evidence",
            "inconclusive",
            realised_power=round(realised, 4) if isinstance(realised, int | float) else None,
            planned_power=dict(planned) if planned else None,
            **where,
        )
    raise ValueError(f"a computed program has no verdict {verdict!r}")
