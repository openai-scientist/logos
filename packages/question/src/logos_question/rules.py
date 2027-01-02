"""The integrity rules of the stage, in code. An agent proposes; these decide what stands.

- **Ceiling**: the strongest claim a question may carry, from its family, and none with no data.
  An effect, a comparison or an association is causal when the source says of every column it
  compares how it was assigned, in the passage quoted, and the assistant reads that as units drawn
  at random. The level the data reaches is applied once, by the design stage.
- **Look**: a hypothesis is ``after`` when the ledger holds a look at the relation it states; it
  is computed, so it cannot be declared ``before``. Every look at one of its columns is named.
- **Hypotheses**: at least one when the family tests something.
- **Meaning**: a chosen question changed in what it asks needs a person's decision.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping

from logos_data.reads import quoted
from logos_question.data_view import DataView
from logos_question.families import (
    CEILING,
    EXPOSURE_ROLES,
    NEEDS_HYPOTHESIS,
    RANDOMISABLE,
    compared,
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
    family: str, data: DataView | None, *, randomised: bool = False
) -> tuple[str, list[str]]:
    """The ceiling of a question of ``family`` and why it is not higher."""
    claim, why = CEILING[family], []
    if randomised and family in RANDOMISABLE:
        claim = "causal"
    elif family == "effect":
        why.append("causal needs a passage of the data's documents on how the units were given "
                   "(assigned), read as drawn at random (drawn)")  # fmt: skip
    if data is None or data.version is None:
        if (claim := weaker(lowered := claim, "explore")) != lowered:
            why.append("no data version: nothing has been checked yet")
    elif not data.domain_known:
        # a limit of how far the answer carries, not of what these rows show: it lowers nothing
        why.append("the domain is not known: say how far beyond these rows the answer goes")
    return claim, why


def randomised(question: Question, data: DataView | None) -> bool:
    """Whether the question quotes, word for word, what the source says of how each column it
    compares was assigned (``assigned``), and the assistant reads that as units drawn at random
    (``drawn``): a passage on one column says nothing of another. Code checks the quote; what it
    means is a reading, and is said as one (``reading_of``)."""
    columns = compared(question.targets)
    return bool(question.drawn and data is not None and columns) and all(
        any(quoted(question.assigned, passage) for passage in data.quotes.get(column, ()))
        for column in columns
    )


def reading_of(question: Question) -> str:
    """The reading a causal claim stands on, for the reviewer and the person to dispute."""
    return (
        f"the assistant reads {question.assigned!r} as saying the units were drawn at random: "
        "the causal claim stands on that reading of the source"
    )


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
                "ask Data for them (question_settle, stop data_need)"
            )
    return problems


def ceiling_problems(question: Question, data: DataView | None) -> list[str]:
    """Where the question claims more than code allows it: above the ceiling of its family and
    data, or causal on an attribute nobody can change."""
    problems = []
    exposure = set(compared(question.targets))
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
    """``before`` or ``after`` for a hypothesis reading ``columns``, with every look at any of
    them; one at the relation itself makes it ``after`` (``_relation``)."""
    if data is None:
        return "before", []
    looked = data.looks_of({c for cols in columns.values() for c in cols})
    return ("after" if _relation(columns, data) & set(looked) else "before"), looked


def _relation(columns: dict[str, list[str]], data: DataView) -> set[str]:
    """The looks at the relation a hypothesis states, as the design stage reads them
    (``logos_design.ceiling``): every look reads the outcome, so one that names an exposure or a
    predictor read them together, as did one that names no column (the whole table) or any when
    nothing is compared. A run of code is given the whole table, whatever it names."""
    exposed = data.sources({c for r in EXPOSURE_ROLES for c in columns.get(r, [])})
    return {
        k.id for k in data.looks
        if not k.columns or not exposed or exposed & data.sources(k.columns)
        or any(ref.startswith("run-") for ref in k.based_on)
    }  # fmt: skip


def labelled(hypothesis: Hypothesis, data: DataView | None) -> bool:
    """Whether the look the hypothesis was stated with agrees with the ledger. The label says what
    was looked at before the statement: a later look at its columns does not change it."""
    looked = set(hypothesis.looked)
    if data is None:
        return not looked
    _, known = look_of(hypothesis.columns, data)
    return looked <= set(known) and (
        hypothesis.look == "after" or not looked & _relation(hypothesis.columns, data)
    )


def rests_on(hypothesis: Hypothesis) -> list[str]:
    """The ids it cites: its grounds, the cards of its theory, the run of its expected number."""
    chain, expected = hypothesis.chain, hypothesis.test and hypothesis.test.expected
    cited = [*hypothesis.grounds, *(chain.theory_grounds if chain else [])]
    return list(dict.fromkeys([*cited, *([expected.run] if expected else [])]))


def direction_of(hypothesis: Hypothesis) -> str | None:
    """Which way the hypothesis predicts: its ``prediction`` on a pair of columns, else the
    ``direction`` of its test plan's quantity."""
    test = hypothesis.test
    return hypothesis.prediction or (test.direction if test is not None else None)


def against_pilot(hypothesis: Hypothesis, amounts: Collection[str] = ()) -> list[str]:
    """What the hypothesis's own numbers say of it, computed from the interval its analysis gave
    and the size that matters to the researcher: facts for who states it and who reads it.
    ``amounts``: the numeric columns. What goes with more of an amount grows with the step taken:
    it is held against the size for that step alone, and for none when nobody said the step."""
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
    amount = ", ".join(c for c in compared(hypothesis.columns) if c in amounts)
    if amount and found.step:
        span += f" for {found.step:g} more of {amount}"
    against = (direction == "> 0" and found.high < 0) or (direction == "< 0" and found.low > 0)
    if against:
        said.append(f"{span}: the other direction than it predicts")
    if hypothesis.sesoi is None:
        return said
    size = abs(hypothesis.sesoi.value)
    if amount and not found.step:
        said.append(
            f"{span}, and nobody said for how much more of {amount} (expected.step): it is not "
            f"held against the {size:g} that matters"
        )
        return said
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
        if hypothesis.form != "equivalence" and amount:
            said.append(
                f"{span}, all of it smaller than the {size:g} that matters: too small to matter "
                f"for a change of {found.step:g}, which says nothing of a larger one"
            )
        elif hypothesis.form != "equivalence":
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
    """What is missing when ``question`` needs a hypothesis and holds none."""
    held = any(h.question == question.id for h in hypotheses)
    if held or question.family not in NEEDS_HYPOTHESIS:
        return []
    return [f"a {question.family} question needs a hypothesis and {question.id} holds none: state "
            "one with question_propose_hypothesis"]  # fmt: skip


def unexpected(
    targets: Mapping[str, list[str]], hypotheses: Iterable[Mapping[str, list[str]]]
) -> list[str]:
    """The columns a question compares (``targets``) and none of its ``hypotheses`` does, each by
    its columns: a part of what the person chose that no plan would cover. A hypothesis that names
    none is on the question's own. None while there is no hypothesis: that is ``set_problems``."""
    held = [set(compared(columns) or compared(targets)) for columns in hypotheses]
    return [c for c in compared(targets) if c not in set().union(*held)] if held else []


def corrected(decisions: list[Decision]) -> set[str]:
    """The question versions a person let correct: what was built on one goes on with the next."""
    return {d.subject for d in decisions if d.stop == MEANING_CHANGE and d.known}


def withdrawn(decisions: list[Decision]) -> set[str]:
    """The questions taken back: kept on the record, out of the open set."""
    return {d.subject for d in decisions if d.stop == QUESTION_WITHDRAWN}
