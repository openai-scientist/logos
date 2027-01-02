"""One finding per hypothesis: the answer to the researcher's question, written once by code from
the claim the locked rule allows, the comparisons the lock fixed and the decision records, and
read by every renderer.

A finding holds no number of its own: each estimate, interval and row count is copied from a
computed result of the bundle. ``answers`` holds one answer, or one per premise when the claim
is conditional; ``decisive`` is then the question that selects between them, its owner and what
each reply selects. ``questions`` asks the same one column at a time, with the reply the agent's
proposal implies, and ``combinations`` says which locked answer each set of replies selects, or
that none was computed for it. ``premises`` are the records the answer rests on, with who stated
each and how far it stands. ``reading`` is the only part a model writes, and it decides
nothing."""

from typing import Any, Literal

from pydantic import ConfigDict, Field

from logos_contract.base import ContractModel
from logos_contract.handoff_decisions import Decision, DecisionBy

__all__ = [
    "AnswerCombination",
    "ColumnQuestion",
    "DecisiveQuestion",
    "FindingAcross",
    "FindingAnswer",
    "FindingBound",
    "FindingComparability",
    "FindingExposure",
    "FindingLimit",
    "FindingPremise",
    "FindingProvenance",
    "FindingReply",
    "FindingReview",
    "FindingStep",
    "FindingEstimate",
    "PracticalSize",
    "ResearchFinding",
    "ShapeLevel",
    "answer_words",
    "bound_words",
    "comparability_words",
    "computation_words",
    "dimension_words",
    "estimate_words",
    "exposure_words",
    "first_screen",
    "next_step_words",
    "order_words",
    "premise_words",
    "question_words",
    "review_words",
    "with_selection",
]

_FROZEN = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)


class FindingAnswer(ContractModel):
    """One answer: the premise it holds under, the program that computed it, its verdict, the
    claim that verdict allows and its estimate on the confirmation rows. ``selected`` is set only
    when the researcher's reply chose this answer of a conditional finding."""

    model_config = _FROZEN
    premise: str
    #: The columns whose order with the exposure this answer assumes differs from the plan's.
    columns: list[str] = Field(default_factory=list)
    experiment_id: str | None = None
    verdict: str
    claim: str
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    #: The equivalence interval, level 90%, which says what the answer rules out.
    ci90_low: float | None = Field(default=None, exclude_if=lambda value: value is None)
    ci90_high: float | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The unit of the estimate in words (the outcome per unit of the exposure, an odds ratio).
    unit: str = ""
    rows: int | None = None
    selected: bool = False


class FindingReply(ContractModel):
    """One reply to the decisive question and the answer it selects."""

    model_config = _FROZEN
    #: ``before`` or ``after``: the order of the question's columns with the exposure.
    reply: Literal["before", "after"]
    words: str
    #: The program of the answer the reply selects; None when no locked answer holds it.
    selects: str | None = None


class DecisiveQuestion(ContractModel):
    """The open question the answer turns on, who owns it and what each reply selects."""

    model_config = _FROZEN
    question: str
    columns: list[str]
    owner: Literal["researcher"] = "researcher"
    #: ``order``: a fact of data collection (when a column was recorded), which the researcher
    #: can state without reading the result.
    about: Literal["order"] = "order"
    replies: list[FindingReply] = Field(default_factory=list)


#: A reply to the order question of one column: recorded before the exposure, after it (the
#: exposure could have changed it), or the researcher does not know.
ColumnReply = Literal["before", "after", "unknown"]


class ColumnQuestion(ContractModel):
    """The order question of one column the answer turns on. ``expected`` is the reply the
    agent's proposal implies (its role of the column, else its tier): a recommendation that
    rests on an unconfirmed premise, never a fact; None when no agent proposed one."""

    model_config = _FROZEN
    column: str
    question: str
    replies: list[ColumnReply] = Field(default_factory=lambda: ["before", "after", "unknown"])
    expected: Literal["before", "after"] | None = None
    #: The proposal the expectation comes from: a ``covariate_role`` value (``common_cause``,
    #: ``mediator``, ``collider``) or a ``column_time`` tier, with its reason and record.
    proposal: str | None = None
    reason: str = ""
    record_id: str | None = None
    #: For a column whose role is ``contested``: the two readings of its role, one sentence each,
    #: the proposal first. No reply is expected then.
    readings: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The question whose answer matters most: two readings of the column's role disagree.
    matters_most: bool = Field(default=False, exclude_if=lambda value: not value)


class AnswerCombination(ContractModel):
    """One reply per column of ``ResearchFinding.questions`` and the locked answer it selects:
    the program whose adjustment set is the planned set with each column placed before added and
    each column placed after taken out. ``selects`` is None when no such program was locked, and
    ``missing`` then says what would compute it. ``expected`` marks the agent's expectation."""

    model_config = _FROZEN
    order: dict[str, Literal["before", "after"]]
    selects: str | None = None
    expected: bool = False
    missing: str = ""


class FindingPremise(ContractModel):
    """One premise the answer rests on, from the record in force (``record_id``), or, for an
    object saved before the records, from the plan's own fields."""

    model_config = _FROZEN
    kind: str
    subject: str
    value: Any = None
    state: Literal["confirmed", "standing", "proposed", "open"]
    by: DecisionBy | None = None
    reason: str = ""
    record_id: str | None = None


class ShapeLevel(ContractModel):
    """The adjusted mean outcome at one named level of the exposure, from the shape check."""

    model_config = _FROZEN
    label: str
    exposure: float | None = None
    mean: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    rows: int | None = None


class PracticalSize(ContractModel):
    """The size of the answer on a scale a reader can use. ``line``: the estimate times the
    distance between two exposure levels, when the straight line holds. ``shape``: the adjusted
    mean outcome at named exposure levels, when code rejected a straight line; no slope is
    rescaled then."""

    model_config = _FROZEN
    basis: Literal["line", "shape"]
    experiment_id: str | None = None
    label: str
    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    levels: list[ShapeLevel] = Field(default_factory=list)
    derived_from: str = ""


class FindingLimit(ContractModel):
    """One limit, stated once. ``source`` says which object holds it. ``changes_claim``: code
    counts it among the limits that bear on the claim (the computation, the claim's own codes,
    a reason the stage's evidence grade lists); a limit of the table, the rows or the shape bounds
    what the answer speaks for and leaves the claim as it is."""

    model_config = _FROZEN
    text: str
    source: Literal["claim", "plan", "table", "shape", "rows", "computation"]
    changes_claim: bool = Field(default=False, exclude_if=lambda value: not value)
    #: What a data limit is about and the record that settles it; left out when not a data limit.
    subject: str | None = Field(default=None, exclude_if=lambda value: value is None)
    settled_by: str | None = Field(default=None, exclude_if=lambda value: value is None)


class FindingReview(ContractModel):
    """One thing a reviewer raised and what was done about it."""

    model_config = _FROZEN
    stage: str
    finding_id: str
    severity: str
    issue: str
    #: ``repaired``, ``rejected`` (a second reader did not confirm it), ``open`` (carried as a
    #: known risk or left open at the lock), ``kept`` (the deciding agent kept the record it
    #: challenges, with a reason in ``action``) or ``not_recorded``.
    outcome: Literal["repaired", "rejected", "open", "kept", "not_recorded"]
    action: str = ""
    #: The decision record the finding challenges, when it names one.
    record_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Where in the stage's object the finding points, when it names no record.
    target: str = Field(default="", exclude_if=lambda value: not value)


class FindingExposure(ContractModel):
    """What the claim's rows and its hypothesis had already been through, as recorded facts; a
    fact, never a penalty: no claim, verdict or grade reads it.

    ``rows``: ``second_look`` when earlier runs on this dataset file already unsealed the same
    claim (``earlier_runs``, ``run_ids``), else ``fresh``. ``formation``: whether the agent had
    been served exploration estimates of the hypothesis's pair (``reads``: the objects that held
    them) before it formed the hypothesis, whatever basis it filed; the exploration rows are not
    the confirmation rows, so this says where the idea came from, not that the test reused rows.
    ``state`` is the furthest of the two: ``second_look``, then ``formed_after_exploration``,
    then ``fresh``."""

    model_config = _FROZEN
    state: Literal["fresh", "second_look", "formed_after_exploration"]
    rows: Literal["fresh", "second_look"] = "fresh"
    earlier_runs: int = 0
    run_ids: list[str] = Field(default_factory=list)
    formation: Literal[
        "before_exploration_reads",
        "after_exploration_reads",
        "stated_by_researcher",
        "not_recorded",
    ] = "not_recorded"
    reads: list[str] = Field(default_factory=list)
    # With ``rows`` ``second_look``: whether the earlier unseal was of this same claim (True) or of
    # another question on the same rows (False); None when ``rows`` is ``fresh``.
    same_question: bool | None = Field(default=None, exclude_if=lambda value: value is None)


class FindingComparability(ContractModel):
    """Whether the locked answers estimate the same quantity. ``same_estimand`` holds when every
    answer's program has the plan's exposure, outcome, family, form of the exposure and rows, so
    the answers differ only in the columns they adjust for (``adjustment_sets``, by program),
    which is what the premise selects; ``differs`` names every other part that differs. One
    answer has nothing to compare: ``same_estimand`` is None."""

    model_config = _FROZEN
    answers: int
    same_estimand: bool | None = None
    differs: list[str] = Field(default_factory=list)
    adjustment_sets: dict[str, list[str]] = Field(default_factory=dict)


class FindingStep(ContractModel):
    """What would settle the finding, derived by code from its dimensions: ``what`` it is (a
    ``fact`` of data collection, a ``computation``, new ``data`` or a new ``plan``), who owns it,
    its subject and the ``NextStepKind`` value an action follows (``kind``; None when no action
    follows it, as for a computation code owes). A finding that nothing it holds would change has
    no step."""

    model_config = _FROZEN
    what: Literal["fact", "computation", "data", "plan"]
    owner: Literal["researcher", "code"]
    kind: str | None = None
    subject: str = ""
    why: str = ""


class FindingAcross(ContractModel):
    """What holds across the locked answers of the orders nobody ruled out, derived by code from
    those answers alone: no number is computed after the lock. ``voting`` are the answers whose
    premises are open and whose columns' roles nobody contests; ``shown_only`` move a column whose
    role two readings or the exploration rows contest, and are shown, never counted as agreement.
    ``same_sign`` and ``same_claim`` say whether every voting answer, and no shown one against
    them, has one sign and one place against the margin; ``claim`` is that shared claim. The
    range is of the voting answers' estimates and intervals: agreement in sign never bounds the
    size. ``separates`` names the columns whose order alone splits the answers that disagree.
    ``lead`` is the answer the finding states first and ``lead_why`` why; None when the answers
    disagree and no expectation free of a contested premise selects one."""

    model_config = _FROZEN
    columns: list[str] = Field(default_factory=list)
    voting: list[str] = Field(default_factory=list)
    shown_only: list[str] = Field(default_factory=list)
    same_sign: bool | None = None
    same_claim: bool | None = None
    claim: str | None = None
    estimate_low: float | None = None
    estimate_high: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    separates: list[str] = Field(default_factory=list)
    lead: str | None = None
    lead_why: str = ""


class FindingBound(ContractModel):
    """What the equivalence interval (level 90%) of the answer a finding leads with rules out, from
    its locked numbers: every effect below ``below`` and above ``above``, so a reader tells a tight
    null from an interval that says little. ``margin`` is the smallest effect that matters, when
    the plan set one. ``ruled_out`` are the sides (``above``, ``below``) on which an effect of the
    margin or more is ruled out, and ``predicted`` the side the claim predicts."""

    model_config = _FROZEN
    below: float
    above: float
    margin: float | None = None
    ruled_out: list[Literal["above", "below"]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    predicted: Literal["above", "below"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # how many independent computations stand behind the interval, when it is not two that agree
    # (S5): ``computed once`` or ``differs``; absent when the two agree
    computations: Literal["computed once", "differs"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class FindingProvenance(ContractModel):
    """Where the answer comes from: the lock, the programs and the two computations."""

    model_config = _FROZEN
    spec_hash: str | None = None
    program_hash: str | None = None
    split_digest: str | None = None
    #: Each program the answers cite, ``{experiment_id, program_sha256}``.
    programs: list[dict[str, Any]] = Field(default_factory=list)
    #: ``agreed``, ``differs``, ``computed once`` or ``not computed``.
    computations: str = "not computed"
    fields_matched: int | None = None
    fields_compared: int | None = None


class FindingEstimate(ContractModel):
    """One quantity a describing question asks for, computed from the confirmation rows: the
    mean of the outcome in one group with its 95% interval. ``computations`` says how many
    independent computations stand behind it (``computed once`` until a second path exists)."""

    model_config = _FROZEN
    label: str
    statistic: Literal["mean"]
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int
    computations: str = "computed once"


class ResearchFinding(ContractModel):
    """The answer to one hypothesis, as code reads it from the bundle, the plan and the records."""

    model_config = _FROZEN
    hypothesis_id: str
    #: The question in the researcher's words, or the hypothesis statement when no words of the
    #: researcher are held (``question_by`` says which).
    question: str
    question_by: Literal["researcher", "model"]
    #: The claim value of ``ClaimAssessment`` and its codes.
    claim: str
    codes: list[str] = Field(default_factory=list)
    #: For a claim withheld as ``invalid`` or ``inconclusive``: why, in one sentence, the first of
    #: the assessment's own ``reason``; nothing is judged again.
    reason: str = Field(default="", exclude_if=lambda value: not value)
    #: The ``kind`` of ``settles``: a step an action follows, or None when nothing is to settle.
    next_step: str | None = None
    #: What would settle the finding and who owns it (``FindingStep``); None when nothing would.
    settles: FindingStep | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What the rows and the hypothesis had been through before the answer.
    exposure: FindingExposure | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Whether the locked answers estimate the same quantity.
    comparability: FindingComparability | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    answers: list[FindingAnswer]
    decisive: DecisiveQuestion | None = None
    #: One order question per column the answer turns on, in the order of ``decisive.columns``.
    questions: list[ColumnQuestion] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: Every set of before or after replies to ``questions`` and the answer it selects.
    combinations: list[AnswerCombination] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    premises: list[FindingPremise] = Field(default_factory=list)
    #: What holds across the locked answers of the open orders; None when nothing is open.
    across: FindingAcross | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What the interval of an inconclusive lead answer rules out; None for any other claim.
    rules_out: FindingBound | None = Field(default=None, exclude_if=lambda value: value is None)
    sizes: list[PracticalSize] = Field(default_factory=list)
    limits: list[FindingLimit] = Field(default_factory=list)
    reviews: list[FindingReview] = Field(default_factory=list)
    provenance: FindingProvenance = Field(default_factory=FindingProvenance)
    #: What a model wrote of the result, in the shape of ``results.interpretation.readings``;
    #: None when no reading was usable, with the reason in ``reading_missing``.
    reading: dict[str, Any] | None = None
    reading_missing: str = ""
    #: The researcher's selection of a locked answer, made after the results were open.
    selection: Decision | None = None
    #: What kind of claim the finding makes, from the question's kind and how an effect is
    #: identified: ``describes``, ``compares``, ``associates`` or ``effect``. Left out when unset.
    claim_kind: Literal["describes", "compares", "associates", "effect"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: Why the claim may, or may not, be stated as an effect, in words. Left out when empty.
    identification: str = Field(default="", exclude_if=lambda value: not value)
    #: What decided the claim kind, one line each, read by code from the records: the assignment
    #: it stands on, each rival that lowers it (closed, with the ground, or open), the order or
    #: the question kind that limits it. Left out when empty.
    decided_by: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The quantities a describing question asks for; empty for any other question.
    estimates: list[FindingEstimate] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )


# The one wording of a finding's answer. Every reader that states the answer in words (the
# Platform's report, the experiment result's reason) calls these and words nothing itself.

CLAIM_WORDS = {
    "supported": "Supported",
    "unsupported": "Not supported",
    "inconclusive": "Inconclusive",
    "invalid": "Withheld as invalid",
    "conditional": "Conditional",
    "exploratory": "Exploratory, not confirmed",
}
_CLAIM_WORDS = CLAIM_WORDS  # the earlier private name
_BY_WORDS = {"researcher": "the researcher", "agent": "an agent", "code": "a rule of code"}
_STATE_WORDS = {
    "confirmed": "confirmed by the researcher",
    "standing": "stated with a reason, not confirmed",
    "proposed": "proposed, nobody stands behind it",
    "open": "open: nobody gave a reason",
}
_WHEN = {"before": "before", "concurrent": "at the same time as", "after": "after"}
_STEP_WORDS = {
    "write_paper": "The result can be used as it stands; a manuscript is optional.",
    "collect_more_data": "Collect more data.",
    "explore_signal": "Explore the signal.",
    "replicate": "Replicate the result on new data.",
    "revise_plan": "Revise the plan.",
}


def _n(value: float | int | None) -> str:
    if value is None:
        return "not computed"
    if isinstance(value, int):
        return str(value)
    return f"{value:.4g}"


def estimate_words(answer: FindingAnswer) -> str:
    """The estimate of one answer: number, unit, interval and rows."""
    if answer.estimate is None:
        return "no estimate was computed"
    unit = f" {answer.unit}" if answer.unit else ""
    rows = f", {answer.rows} confirmation rows" if answer.rows else ""
    return (
        f"{_n(answer.estimate)}{unit} (95% interval {_n(answer.ci_low)} to "
        f"{_n(answer.ci_high)}{rows})"
    )


def premise_words(premise: FindingPremise) -> str:
    """One premise: what it says, who stated it and how far it stands."""
    if premise.kind == "column_time":
        said = _WHEN.get(str(premise.value))
        what = (
            f"{premise.subject} was recorded {said} the exposure"
            if said
            else f"when {premise.subject} was recorded"
        )
    else:
        value = premise.value
        shown = (", ".join(map(str, value)) or "none") if isinstance(value, list) else value
        what = f"{premise.kind.replace('_', ' ')}: {shown}"
    who = f"{_BY_WORDS.get(str(premise.by), 'nobody')}, " if premise.by else ""
    reason = f' ("{premise.reason}")' if premise.reason else ""
    return f"{what} ({who}{_STATE_WORDS[premise.state]}){reason}"


#: Where a locked answer places the effect, in words that never name a claim: an answer that
#: turns on an open premise is not ``supported`` whatever its verdict.
PLACE_WORDS = {
    "supported": "clear of the margin in the predicted direction",
    "contradicted": "clear of the margin against the prediction",
    "equivalent": "inside the margin",
    "trivial": "clear of zero but inside the margin",
    "size_ruled_out": "short of the margin on the predicted side",
    "inconclusive": "not settled against the margin",
    "not_computed": "not computed",
}
_PLACE_WORDS = PLACE_WORDS  # the earlier private name


def order_words(order: dict[str, str]) -> str:
    """One reply per column, in words."""
    return " and ".join(
        f"{column} recorded {reply} the exposure" for column, reply in order.items()
    )


def _combination_words(combination: AnswerCombination, by_id: dict[Any, FindingAnswer]) -> str:
    said = f"if {order_words(combination.order)}"
    answer = by_id.get(combination.selects)
    if answer is None:
        return f"{said}: not computed ({combination.missing})"
    place = _PLACE_WORDS.get(answer.verdict, answer.verdict)
    return f"{said}: {estimate_words(answer)}, {place}"


def _expected(finding: ResearchFinding) -> AnswerCombination | None:
    return next((c for c in finding.combinations if c.expected), None)


def _per_column_words(finding: ResearchFinding) -> str:
    """The answer of a conditional finding asked one column at a time: the answer under the
    agent's expectation first, named as resting on an unconfirmed premise, then every other set
    of replies."""
    by_id = {a.experiment_id: a for a in finding.answers}
    across = finding.across
    named = (across.separates if across and across.separates else None) or [
        q.column for q in finding.questions
    ]
    columns = ", ".join(named)
    expected = _expected(finding)
    lead = (
        f"Conditional: the locked answers disagree, and what separates them is when {columns} "
        f"{'was' if len(named) == 1 else 'were'} recorded, which no record rules either way; no "
        "single verdict stands above them."
    )
    if across is not None and across.estimate_low is not None and not across.same_sign:
        lead += (
            f" Their estimates run from {_n(across.estimate_low)} to {_n(across.estimate_high)}, "
            "on both sides of zero."
        )
    if expected is not None and (across is None or across.lead == expected.selects):
        lead += (
            " Under the agent's expectation, a premise nobody confirmed, "
            f"{_combination_words(expected, by_id)}."
        )
    else:
        contested = [q.column for q in finding.questions if q.readings]
        unproposed = [q.column for q in finding.questions if q.expected is None and not q.readings]
        if contested:
            lead += (
                f" Two readings of what {', '.join(contested)} "
                f"{'is' if len(contested) == 1 else 'are'} to the pair disagree, so no order is "
                "expected."
            )
        if unproposed:
            lead += f" No agent proposed an order for {', '.join(unproposed)}."
    others = [_combination_words(c, by_id) for c in finding.combinations if not c.expected]
    return f"{lead} Under each other order, locked before the results were opened: " + (
        "; ".join(others) + "."
    )


def question_words(finding: ResearchFinding) -> str:
    """The order questions of a conditional finding, each with the agent's expectation; the
    question whose answer matters most first, with the two readings of its column's role."""
    parts = []
    for q in sorted(finding.questions, key=lambda q: not q.matters_most):
        said = q.question
        if q.matters_most:
            said = f"First, the answer that matters most: {said}"
        if q.readings:
            said += " " + " ".join(q.readings) + " No order is expected."
        elif q.expected is not None:
            why = f": {q.reason}" if q.reason else ""
            said += f" The agent expects {q.expected} ({q.proposal}{why}); nobody confirmed it."
        parts.append(said)
    return " ".join(parts) + " Each reply may also be: I do not know."


def _across_words(finding: ResearchFinding) -> str:
    """The agreement of the locked answers under the open orders, with their range; empty when
    nothing is open or one answer stands alone."""
    across = finding.across
    if across is None or len(across.voting) < 2 or not across.same_claim:
        return ""
    verb = "was" if len(across.columns) == 1 else "were"
    said = (
        f" Whenever {', '.join(across.columns)} {verb} recorded, the {len(across.voting)} answers "
        "locked before the results were opened agree in this claim"
    )
    if across.estimate_low is not None:
        said += (
            f": the estimate runs from {_n(across.estimate_low)} to {_n(across.estimate_high)} "
            f"(intervals from {_n(across.ci_low)} to {_n(across.ci_high)})"
        )
    said += "; the open order bounds the size, not the claim."
    if across.shown_only:
        said += (
            f" {len(across.shown_only)} answer(s) move a column whose role is contested: shown, "
            "not counted toward the agreement."
        )
    return said


_SIDE_WORDS = {"above": "an increase", "below": "a decrease"}
_PREDICTED_WORDS = {"above": "the predicted increase", "below": "the predicted decrease"}
_ASSURANCE_WORDS = {
    "computed once": " (computed once, not confirmed by a second path)",
    "differs": " (the two independent computations differ)",
}


def bound_words(bound: FindingBound) -> str:
    """What the equivalence interval rules out, in one sentence: the sizes of the margin or more it
    rules out on each side, and how far it leaves each other side open. The one wording of
    ``logos_analysis.verdict.rules_out`` for every reader."""
    if bound.margin is None:
        return (
            f"The 90% interval runs from {_n(bound.below)} to {_n(bound.above)}; the plan set no "
            "margin that matters, so the data are not read against one."
        )
    margin = _n(bound.margin)
    reach = {"above": bound.above, "below": -bound.below}
    sides = sorted(reach, key=lambda side: side != bound.predicted)
    if not bound.ruled_out:
        return (
            f"No effect of {margin} or more is ruled out on either side: the 90% interval allows "
            f"{_SIDE_WORDS[sides[0]]} of up to {_n(reach[sides[0]])} and "
            f"{_SIDE_WORDS[sides[1]]} of up to {_n(reach[sides[1]])}."
        )
    assurance = _ASSURANCE_WORDS.get(bound.computations or "", "")

    def clause(side: str) -> str:
        if side not in bound.ruled_out:
            return f"{_SIDE_WORDS[side]} of up to {_n(reach[side])} is not"
        said = _PREDICTED_WORDS[side] if side == bound.predicted else _SIDE_WORDS[side]
        return f"{said} of {margin} or more is ruled out"

    return f"At the 90% level, {'; '.join(clause(side) for side in sides)}{assurance}."


def _bound_words(finding: ResearchFinding) -> str:
    return f" {bound_words(finding.rules_out)}" if finding.rules_out else ""


def answer_words(finding: ResearchFinding) -> str:
    """The answer to the question in one paragraph: the claim and the estimate, or, for a
    conditional finding, each locked answer under the reply that selects it and the question."""
    decisive = finding.decisive
    chosen = next((a for a in finding.answers if a.selected), None)
    if chosen is not None:
        stated = (finding.selection.value or {}).get("order") if finding.selection else None
        picked = next(
            (
                c
                for c in finding.combinations
                if c.selects == chosen.experiment_id and c.order == stated
            ),
            None,
        )
        said = (
            order_words(picked.order)
            if picked is not None
            else next(
                (r.words for r in decisive.replies if r.selects == chosen.experiment_id),
                chosen.premise,
            )
            if decisive
            else chosen.premise
        )
        return (
            f"Under the order the researcher stated after the result ({said}): "
            f"{estimate_words(chosen)}; the locked verdict there is {chosen.verdict}. The other "
            "locked answers stand beside it."
        )
    if decisive is None or finding.claim != "conditional":
        main = finding.answers[0]
        said = f"{_CLAIM_WORDS.get(finding.claim, finding.claim)}: {estimate_words(main)}."
        return said + _across_words(finding) + _bound_words(finding)
    if finding.questions:
        return _per_column_words(finding)
    by_id = {a.experiment_id: a for a in finding.answers}
    parts = []
    for reply in decisive.replies:
        answer = by_id.get(reply.selects)
        if answer is not None:
            place = _PLACE_WORDS.get(answer.verdict, answer.verdict)
            parts.append(f"if {reply.words}: {estimate_words(answer)}, {place}")
    shown = {r.selects for r in decisive.replies}
    parts += [
        f"if {a.premise}: {estimate_words(a)}, {_PLACE_WORDS.get(a.verdict, a.verdict)}"
        for a in finding.answers
        if a.experiment_id not in shown
    ]
    return (
        "The answer turns on one fact the researcher owns; both answers were locked before the "
        f"results were opened: {'; '.join(parts)}."
    )


_OWNER_WORDS = {"researcher": "The researcher", "code": "Code"}
_COMPUTATION_WORDS = {
    "agreed": "Two independent computations agree",
    "differs": "The two independent computations differ, so no number stands",
    "computed once": "Computed once: the second, independent computation did not run, so the "
    "claim is not confirmed",
    "not computed": "Not computed: no estimate exists",
}
_FORMATION_WORDS = {
    "before_exploration_reads": "the hypothesis was formed before the agent was shown any "
    "exploration estimate of its pair",
    "after_exploration_reads": "the hypothesis was formed after the agent was shown exploration "
    "estimates of its pair ({reads}); the confirmation rows were not among them",
    "stated_by_researcher": "the researcher stated the hypothesis",
    "not_recorded": "when the hypothesis was formed against the exploration reads is not recorded",
}


def computation_words(finding: ResearchFinding) -> str:
    """The computation dimension: how many independent computations stand behind the answer."""
    p = finding.provenance
    said = _COMPUTATION_WORDS.get(p.computations, p.computations)
    if p.computations == "agreed" and p.fields_compared:
        said += f" ({p.fields_matched} of {p.fields_compared} fields match)"
    return f"{said}."


def exposure_words(exposure: FindingExposure) -> str:
    """The exposure dimension: what the confirmation rows and the hypothesis had been through."""
    if exposure.rows == "second_look":
        asked = "another question" if exposure.same_question is False else "this claim"
        rows = (
            f"a second look: {exposure.earlier_runs} earlier run(s) on this dataset file already "
            f"unsealed {asked} on these rows"
        )
    else:
        rows = "fresh: no earlier run unsealed this claim on these rows"
    formed = _FORMATION_WORDS[exposure.formation].format(reads=", ".join(exposure.reads))
    return f"Confirmation rows {rows}; {formed}."


def comparability_words(found: FindingComparability) -> str:
    """The comparability dimension of the locked answers."""
    if found.same_estimand is None:
        return "One answer: nothing to compare."
    if found.same_estimand:
        return (
            f"The {found.answers} locked answers estimate the same pair on the same rows with the "
            "same model; they differ only in the columns adjusted for, which the premise selects."
        )
    return (
        f"The {found.answers} locked answers do not estimate the same quantity: they differ in "
        f"{', '.join(found.differs)} as well as in the columns adjusted for, so their numbers are "
        "not on one scale."
    )


def review_words(finding: ResearchFinding) -> str:
    """The reviews dimension: what was challenged and how each was settled; open ones named."""
    settled = [r for r in finding.reviews if r.outcome in ("repaired", "rejected", "kept")]
    open_ = [r for r in finding.reviews if r.outcome == "open"]
    unknown = [r for r in finding.reviews if r.outcome == "not_recorded"]
    stages = ", ".join(dict.fromkeys(r.stage for r in finding.reviews))
    said = (
        f"{len(finding.reviews)} review finding(s) from {stages}: {len(settled)} settled, "
        f"{len(open_)} open"
    )
    if unknown:
        said += f", {len(unknown)} with no recorded outcome"
    if open_:
        said += "; open: " + "; ".join(
            f"{r.stage}{f' on {r.record_id}' if r.record_id else ''}: {r.issue}" for r in open_
        )
    return f"{said}."


def dimension_words(finding: ResearchFinding) -> list[tuple[str, str]]:
    """Why the finding is as strong or as weak as it is, one dimension per line, as (label,
    words): the computation, the rows, the comparability of the answers, the limits that change
    the claim and the reviews. Premises are ``first_screen``'s own line."""
    lines = [("Computation", computation_words(finding))]
    if finding.exposure is not None:
        lines.append(("Rows", exposure_words(finding.exposure)))
    if finding.comparability is not None and finding.comparability.same_estimand is not None:
        lines.append(("The answers", comparability_words(finding.comparability)))
    changing = [x.text for x in finding.limits if x.changes_claim]
    other = [x for x in finding.limits if not x.changes_claim]
    if changing:
        lines.append(("Limits that change the claim", " ".join(changing)))
    if other:
        sources = ", ".join(dict.fromkeys(x.source for x in other))
        lines.append(
            (
                "Other limits",
                f"{len(other)} limit(s) of the {sources} bound what the answer speaks for and "
                "leave the claim as it is.",
            )
        )
    if finding.reviews:
        lines.append(("Challenged", review_words(finding)))
    return lines


def next_step_words(finding: ResearchFinding) -> str:
    """What settles or uses the finding next."""
    if finding.settles is not None and not any(a.selected for a in finding.answers):
        step = finding.settles
        owner = _OWNER_WORDS[step.owner]
        if step.what == "fact" and finding.questions:
            return (
                f"{owner} answers, for each column, whether it was recorded before or after the "
                "exposure, or that they do not know. No new data is needed."
            )
        if step.what == "fact" and finding.decisive is not None:
            return f"{owner} answers: {finding.decisive.question} No new data is needed."
        return f"{owner} owes {step.subject}: {step.why}."
    if finding.settles is None and finding.next_step is None:
        return "Nothing the finding holds would change its claim."
    if finding.decisive is not None and not any(a.selected for a in finding.answers):
        if finding.questions:
            return (
                "The researcher answers, for each column, whether it was recorded before or "
                "after the exposure, or that they do not know. No new data is needed."
            )
        return f"The researcher answers: {finding.decisive.question} No new data is needed."
    return _STEP_WORDS.get(str(finding.next_step), str(finding.next_step or "Not recorded."))


def with_selection(finding: ResearchFinding, selection: Decision) -> ResearchFinding:
    """The finding with the answer a researcher's ``ANSWER_SELECTED`` record names marked
    selected and the record beside it. Nothing is computed: the answer was locked and computed
    before the unseal."""
    chosen = (selection.value or {}).get("experiment_id")
    answers = [
        a.model_copy(update={"selected": a.experiment_id == chosen}) for a in finding.answers
    ]
    return finding.model_copy(update={"answers": answers, "selection": selection})


def first_screen(finding: ResearchFinding) -> list[tuple[str, str]]:
    """The first screen of a finding, as (label, words): the question, the answer, why a withheld
    claim is withheld, what it rests on, each dimension of why it is as strong or as weak as it
    is (``dimension_words``) and what comes next."""
    rests = [premise_words(p) for p in finding.premises if p.state != "open"]
    screen = [
        (
            "Question" if finding.question_by == "researcher" else "Question (model-written)",
            finding.question,
        ),
        ("Answer", answer_words(finding)),
    ]
    if finding.reason:
        screen.append(("Why it is withheld", finding.reason))
    if finding.questions and not any(a.selected for a in finding.answers):
        screen.append(("The question", question_words(finding)))
    if rests:
        screen.append(("It rests on", "; ".join(rests) + "."))
    screen += dimension_words(finding)
    screen.append(("Next", next_step_words(finding)))
    return screen
