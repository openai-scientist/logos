"""The words of an execution result, in three layers that code computes and no model writes.

1. ``ExecutionStatus``: whether one program (main, fork, validation) ran as it was locked.
2. ``Verdict``: where the estimate of one test falls in the locked interpretation table. A program
   that did not compute has no statistical verdict; its wire verdict ``not_tested`` copies layer 1.
3. ``ClaimAssessment``: how far the claim of a hypothesis stands once layers 1 and 2, the validity
   conditions, the flags, the deviations and the freshness of the rows are read together.

No layer writes an earlier one: a flag or a validity condition acts only on the assessment.
"""

from typing import Literal

from logos_contract.base import EXECUTION_RESULTS, ContractModel
from logos_contract.jobs import NotComputed

__all__ = [
    "EXECUTION_RESULTS",
    "AssessmentCode",
    "AssessmentValue",
    "ClaimAssessment",
    "ExecutionState",
    "ExecutionStatus",
    "Flag",
    "Verdict",
]

Verdict = Literal["supported", "trivial", "not_supported", "insufficient", "not_tested"]
Flag = Literal[
    "not_robust",
    "bad_diagnostic",
    "no_sesoi",
    "fallback_used",
    "negative_control_associated",
    "permutation_disagrees",
    "adjustment_dependent",
    "adjustment_flips",
    "scales_disagree",
    "line_poor",
]

#: ``computed``: the program gave an estimate as it was locked. ``not_computed``: it gave none, and
#: ``ExecutionStatus.code`` says why. ``blind_end``: the run ended before the unseal.
#: ``deviated``: it gave an estimate and a deviation of the log names it. ``control_failed``: the
#: released result did not match the receipt of its post, so it was not used.
ExecutionState = Literal["computed", "not_computed", "blind_end", "deviated", "control_failed"]


class ExecutionStatus(ContractModel):
    """Layer 1 of one program: did the computation run as it was locked."""

    state: ExecutionState
    #: Only for ``not_computed``: the code of the analysis library that gave no estimate, or
    #: ``not_posted`` when the program has no released result.
    code: NotComputed | Literal["not_posted"] | None = None
    reason: str | None = None


AssessmentValue = Literal["supported", "unsupported", "inconclusive", "invalid"]
#: The sub-codes of an assessment. The first code of ``ClaimAssessment.codes`` says why the value
#: is what it is (``blind_end``, ``control_failed`` or a broken validity condition such as
#: ``timing`` for ``invalid``; ``not_computed``, ``trivial`` or ``inconclusive`` for
#: ``inconclusive``; under ``assessment/3`` also ``trivial`` for ``unsupported``, when the claim
#: predicts a sign and the plan set the margin that matters); the others qualify it: a flag that
#: lowers the grade, ``not_fresh`` (earlier runs on the same rows saw the claim, so it adds no
#: confirmatory evidence), ``rivals_open`` (a rival explanation the design does not tell apart is
#: open, so the claim stays at association; under ``assessment/1`` only when no rival was handled,
#: under ``assessment/2`` and later when any rival is open) and ``deviated``.
AssessmentCode = Literal[
    "blind_end",
    "control_failed",
    "timing",
    "not_computed",
    "trivial",
    "inconclusive",
    "not_fresh",
    "rivals_open",
    "deviated",
]


class ClaimAssessment(ContractModel):
    """Layer 3 of one claim (``claim_key``, ``claim_scope``): a pure function of the earlier
    layers and the locked rule table that ``rule_id`` names."""

    value: AssessmentValue
    codes: list[AssessmentCode | Flag] = []
    reason: str
    rule_id: Literal["assessment/1", "assessment/2", "assessment/3"] = "assessment/1"
