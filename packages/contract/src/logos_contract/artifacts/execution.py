"""The words of an execution result, in three layers that code computes and no model writes.

1. ``ExecutionStatus``: whether one program (main, fork, validation) ran as it was locked.
2. ``Verdict``: where the estimate of one test falls in the locked interpretation table. A program
   that did not compute has no statistical verdict; its wire verdict ``not_tested`` copies layer 1.
3. ``ClaimAssessment``: how far the claim of a hypothesis stands once layers 1 and 2, the validity
   conditions, the flags, the deviations and the freshness of the rows are read together.

No layer writes an earlier one: a flag or a validity condition acts only on the assessment.
"""

from typing import Literal

from pydantic import Field

from logos_contract.base import EXECUTION_RESULTS, ContractModel
from logos_contract.jobs import NotComputed

__all__ = [
    "EXECUTION_RESULTS",
    "AssessmentCode",
    "AssessmentValue",
    "ClaimAssessment",
    "ConditionalAnswer",
    "PremiseAnswer",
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


#: ``conditional`` (``assessment/4``): the answer turns on a premise nobody gave a reason for,
#: and ``ClaimAssessment.conditional`` holds the answer under each reading of it.
#: ``exploratory`` (``assessment/9``): a supported verdict read on every row, with no confirmation
#: part, so the claim is consistent with the hypothesis and not confirmed. Under ``assessment/10``
#: also a supported verdict whose confirmation is weak (a prior look, or low confirmation power),
#: with the first code ``weak_confirmation``. Under ``assessment/11`` the codes ``exploratory_all``,
#: ``weak_confirmation``, ``not_fresh`` and ``no_margin`` also qualify an ``unsupported`` value,
#: which stays ``unsupported``: a negative result under those ceilings is not a confirmed
#: refutation. Under ``assessment/12`` a missing margin no longer makes a supported verdict
#: ``inconclusive``: the value follows the verdict and ``no_margin`` says that the practical size
#: is not assessed.
AssessmentValue = Literal[
    "supported", "unsupported", "inconclusive", "invalid", "conditional", "exploratory"
]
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
    "no_margin",
    "no_diagram",
    "exploratory_all",
    "weak_confirmation",
]


class PremiseAnswer(ContractModel):
    """One locked answer of a conditional claim: the premise it holds under, the design that
    holds it, its verdict and the claim that verdict allows."""

    premise: str
    experiment_id: str | None = None
    verdict: str
    claim: str


class ConditionalAnswer(ContractModel):
    """The answers of a claim that turns on premises nobody gave a reason for, and the question
    that selects between them: ``columns`` are the columns whose order with the exposure is open,
    ``owner`` answers it."""

    answers: list[PremiseAnswer]
    question: str
    columns: list[str]
    owner: Literal["researcher"] = "researcher"


class ClaimAssessment(ContractModel):
    """Layer 3 of one claim (``claim_key``, ``claim_scope``): a pure function of the earlier
    layers and the locked rule table that ``rule_id`` names."""

    value: AssessmentValue
    codes: list[AssessmentCode | Flag] = []
    reason: str
    rule_id: Literal[
        "assessment/1",
        "assessment/2",
        "assessment/3",
        "assessment/4",
        "assessment/5",
        "assessment/6",
        "assessment/7",
        "assessment/8",
        "assessment/9",
        "assessment/10",
        "assessment/11",
        "assessment/12",
    ] = "assessment/1"
    #: For a ``conditional`` value: the answers locked before the unseal, each under the premise it
    #: holds, and the question that selects between them with its owner.
    conditional: ConditionalAnswer | None = None
    #: The program whose locked answer the claim follows when it is not the main program: the
    #: main program's set contradicts an order a record in force states, and this answer follows
    #: it. Left out when the main program leads.
    led_by: str | None = Field(default=None, exclude_if=lambda value: value is None)
