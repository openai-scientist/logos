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
    "FindingAnswer",
    "FindingLimit",
    "FindingPremise",
    "FindingProvenance",
    "FindingReply",
    "FindingReview",
    "PracticalSize",
    "ResearchFinding",
    "ShapeLevel",
    "answer_words",
    "estimate_words",
    "first_screen",
    "next_step_words",
    "order_words",
    "premise_words",
    "question_words",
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
    """One limit, stated once. ``source`` says which object holds it."""

    model_config = _FROZEN
    text: str
    source: Literal["claim", "plan", "table", "shape", "rows", "computation"]


class FindingReview(ContractModel):
    """One thing a reviewer raised and what was done about it."""

    model_config = _FROZEN
    stage: str
    finding_id: str
    severity: str
    issue: str
    #: ``repaired``, ``rejected`` (a second reader did not confirm it), ``open`` (carried as a
    #: known risk or left open at the lock) or ``not_recorded``.
    outcome: Literal["repaired", "rejected", "open", "not_recorded"]
    action: str = ""
    #: The decision record the finding challenges, when the deciding agent left it unanswered.
    record_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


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
    next_step: str | None = None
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


# The one wording of a finding's answer. Every reader that states the answer in words (the
# Platform's report, the experiment result's reason) calls these and words nothing itself.

_CLAIM_WORDS = {
    "supported": "Supported",
    "unsupported": "Not supported",
    "inconclusive": "Inconclusive",
    "invalid": "Withheld as invalid",
    "conditional": "Conditional",
}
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
_PLACE_WORDS = {
    "supported": "clear of the margin in the predicted direction",
    "contradicted": "clear of the margin against the prediction",
    "equivalent": "inside the margin",
    "trivial": "clear of zero but inside the margin",
    "inconclusive": "not settled against the margin",
    "not_computed": "not computed",
}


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
    columns = ", ".join(q.column for q in finding.questions)
    expected = _expected(finding)
    lead = (
        f"Conditional: the answer turns on when {columns} "
        f"{'was' if len(finding.questions) == 1 else 'were'} recorded, and nobody confirmed it."
    )
    if expected is not None:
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
        return f"{_CLAIM_WORDS.get(finding.claim, finding.claim)}: {estimate_words(main)}."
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


def next_step_words(finding: ResearchFinding) -> str:
    """What settles or uses the finding next."""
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
    claim is withheld, what it rests on and what comes next. Made from the answers, the reason,
    the premises and the decisive question only."""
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
    screen.append(("Next", next_step_words(finding)))
    return screen
