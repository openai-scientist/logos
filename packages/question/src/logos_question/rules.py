"""The integrity rules of the stage, in code. An agent proposes; these decide what stands.

- **Ceiling**: the strongest claim a question may carry, from its family, lowered by what the
  data lacks (no data, an unknown domain, a readiness of exploration). Each lowering says why. A
  causal claim needs an ``effect`` question and either a quoted random assignment or a causal
  diagram a person with the expertise reviewed.
- **Look**: a hypothesis is ``after`` when the ledger holds a look at any of its columns; it is
  computed, so it cannot be declared ``before``.
- **Hypotheses**: at least one when the family tests something.
- **Meaning**: a chosen question changed in what it asks needs a person's decision.
"""

from __future__ import annotations

from logos_data.reads import quoted
from logos_question.data_view import DataView
from logos_question.families import (
    CEILING,
    HYPOTHESES,
    weaker,
)
from logos_question.objects import Decision, Hypothesis, Question

#: The stop at which a person approves a change of meaning of a chosen question.
MEANING_CHANGE = "meaning_change"
#: The stop where an open question is taken back (a duplicate, a direction no longer held).
QUESTION_WITHDRAWN = "question_withdrawn"
#: The stop that keeps why another open question was not the one chosen.
NOT_CHOSEN = "not_chosen"
#: The fields whose change changes what a question asks.
MEANING = ("text", "family", "targets", "population", "unit")


def ceiling(
    family: str,
    data: DataView | None,
    *,
    readiness: str | None = None,
    randomised: bool = False,
    dag_reviewed: bool = False,
) -> tuple[str, list[str]]:
    """The ceiling of a question of ``family`` and why it is not higher."""
    claim, why = CEILING[family], []
    if readiness is None and data is not None:
        readiness = data.readiness
    if family == "effect":
        if randomised or dag_reviewed:
            claim = "causal"
        else:
            why.append(
                "causal needs a random assignment quoted from the data's documents"
            )
    if data is None or data.version is None:
        claim = _lower(claim, "explore", why, "no data version: nothing has been checked yet")
    elif not data.domain_known:
        # a limit of how far the answer carries, not of what these rows show: it lowers nothing
        why.append("the domain is not known: say how far beyond these rows the answer goes")
    if readiness == "exploration":
        claim = _lower(claim, "explore", why, "the data is ready for exploration only")
    return claim, why


def randomised(question: Question, data: DataView | None) -> bool:
    """Whether the question quotes, word for word, what the source says of its exposure being
    assigned at random (``assigned``)."""
    return data is not None and any(
        quoted(question.assigned, passage)
        for column in question.targets.get("exposure", [])
        for passage in data.quotes.get(column, ())
    )


def _lower(claim: str, to: str, why: list[str], reason: str) -> str:
    lowered = weaker(claim, to)
    if lowered != claim:
        why.append(reason)
    return lowered


def question_problems(question: Question, data: DataView | None) -> list[str]:
    """What keeps ``question`` from standing on ``data``; empty when it stands: its type
    (``type_problems``) and its claim (``ceiling_problems``)."""
    return type_problems(question, data) + ceiling_problems(question, data)


def type_problems(question: Question, data: DataView | None) -> list[str]:
    """What the data does not give: every column the question names is in the data version."""
    problems = []
    if data is not None and data.version is not None:
        named = {c for cols in question.targets.values() for c in cols}
        if unknown := sorted(named - data.columns):
            problems.append(
                f"these columns are not in the data version: {unknown}. Name columns it holds, or "
                "ask Data for them with question_record_data_need"
            )
    return problems


def ceiling_problems(question: Question, data: DataView | None) -> list[str]:
    """Where the question claims more than code allows it: above the ceiling of its family and
    data, or causal on an attribute nobody can change."""
    problems = []
    exposure = set(question.targets.get("exposure", []))
    if (
        data is not None
        and question.ceiling == "causal"
        and (marked := sorted(data.attributes & exposure))
    ):
        problems.append(f"{marked} is an attribute nobody can change: no causal claim on it")
    expected, _ = ceiling(question.family, data, randomised=randomised(question, data))
    if question.ceiling != weaker(question.ceiling, expected):
        problems.append(f"the ceiling {question.ceiling} is above {expected}")
    return problems


def look_of(columns: dict[str, list[str]], data: DataView | None) -> tuple[str, list[str]]:
    """``before`` or ``after`` for a hypothesis reading ``columns``, with the looks that make it
    ``after``."""
    if data is None:
        return "before", []
    looked = data.looks_of({c for cols in columns.values() for c in cols})
    return ("after" if looked else "before"), looked


def labelled(hypothesis: Hypothesis, data: DataView | None) -> bool:
    """Whether the look the hypothesis was stated with agrees with the ledger. The label says what
    was looked at before the statement: a later look at its columns does not change it."""
    _, known = look_of(hypothesis.columns, data)
    return set(hypothesis.looked) <= set(known) and hypothesis.look == (
        "after" if hypothesis.looked else "before"
    )


def direction_of(hypothesis: Hypothesis) -> str | None:
    """Which way the hypothesis predicts: its ``prediction`` on a pair of columns, else the
    ``direction`` of its test plan's quantity."""
    test = hypothesis.test
    return hypothesis.prediction or (test.direction if test is not None else None)


def against_pilot(hypothesis: Hypothesis) -> list[str]:
    """What the hypothesis's own numbers say of it, computed from the interval its analysis gave
    and the size that matters to the researcher: facts for who states it and who reads it."""
    test, said = hypothesis.test, []
    if test is None:
        return said
    if test.needs_new_data:
        said.append(
            "no row of this study can test it: it is a request for data, and tells nothing apart "
            "here"
        )
    direction = direction_of(hypothesis)
    if direction in ("< size", "> -size") and hypothesis.sesoi is not None:
        size = abs(hypothesis.sesoi.value)
        way = f"below {size:g}" if direction == "< size" else f"above -{size:g}"
        said.append(
            f"it is read on one side only: a result anywhere {way} supports it; for a claim of "
            f"both sides, between -{size:g} and {size:g}, the direction is ≈ 0"
        )
    found = test.expected
    if found is None:
        return said
    span = f"{found.run} puts the quantity at {found.estimate:g} ({found.low:g} to {found.high:g})"
    against = (direction == "> 0" and found.high < 0) or (direction == "< 0" and found.low > 0)
    if against:
        said.append(f"{span}: the other direction than it predicts")
    if hypothesis.sesoi is None:
        return said
    size = abs(hypothesis.sesoi.value)
    low, high = found.low, found.high
    beyond = (low >= size if direction == "> 0" else high <= -size if direction == "< 0"
              else low >= size or high <= -size)  # fmt: skip
    short = (high < size if direction == "> 0" else low > -size if direction == "< 0"
             else False)  # fmt: skip
    if direction in ("< size", "> -size"):
        near, far = (high, low) if direction == "< size" else (-low, -high)
        so = ("so the rows so far go with it" if near < size
              else "so the rows so far go against it" if far >= size
              else "which that interval holds, so the rows so far settle neither")  # fmt: skip
        said.append(f"{span}: it predicts short of the {size:g} that matters, {so}")
        return said
    if -size < low and high < size:
        if hypothesis.form != "equivalence":
            said.append(
                f"{span}, all of it smaller than the {size:g} that matters: the answer these rows "
                "support is that the difference is too small to matter (form equivalence)"
            )
    elif hypothesis.form == "equivalence":
        if beyond or not (low < size and high > -size):
            said.append(f"{span}: a difference as large as the {size:g} that matters")
        else:
            said.append(
                f"{span}: that interval holds both differences that matter ({size:g}) and ones "
                "that do not, so the rows so far settle neither"
            )
    elif short and not against:
        said.append(
            f"{span}: none of it reaches the {size:g} that matters in the direction it predicts, "
            "so the rows so far go against it"
        )
    elif beyond:
        way = " in the direction it predicts" if direction in ("> 0", "< 0") else ""
        said.append(
            f"{span}: all of it beyond the {size:g} that matters{way}, so the rows so far go "
            "with it"
        )
    elif low < size and high > -size and not against:
        said.append(
            f"{span}: that interval holds both differences that matter ({size:g}) and ones that "
            "do not, so the rows so far settle neither"
        )
    if hypothesis.form == "equivalence" and high - low >= 2 * size:
        said.append(
            f"an interval {found.high - found.low:g} wide cannot lie inside ±{size:g}: at this "
            "precision no result confirms the equivalence"
        )
    return said


def chain_problems(hypothesis: Hypothesis) -> list[str]:
    """What the hypothesis's chain of reasoning lacks, handed on as a limitation."""
    chain, problems = hypothesis.chain, []
    if chain is None:
        problems.append("no chain of reasoning (theory -> mechanism -> prediction)")
    elif not chain.theory_grounds:
        problems.append("the theory cites no kept card with a checked quote")
    return problems


def set_problems(question: Question, hypotheses: list[Hypothesis]) -> list[str]:
    """Whether ``question`` holds at least one hypothesis, the one thing its family tests."""
    mine = [h for h in hypotheses if h.question == question.id]
    if len(mine) < HYPOTHESES[question.family][0]:
        return [f"a {question.family} question holds no hypothesis: propose one on {question.id}"]
    return []


def corrected(decisions: list[Decision]) -> set[str]:
    """The question versions a person let correct: what was built on one goes on with the next."""
    return {d.subject for d in decisions if d.stop == MEANING_CHANGE and d.known}


def withdrawn(decisions: list[Decision]) -> set[str]:
    """The questions taken back: kept on the record, out of the open set."""
    return {d.subject for d in decisions if d.stop == QUESTION_WITHDRAWN}
