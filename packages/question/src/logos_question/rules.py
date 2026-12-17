"""The integrity rules of the stage, in code. An agent proposes; these decide what stands.

- **Ceiling**: the strongest claim a question may carry, from its family, lowered by what the
  data lacks (no data, an unknown domain, a readiness of exploration). Each lowering says why. A
  causal claim needs an ``effect`` question and either a quoted random assignment or a causal
  diagram a person with the expertise reviewed.
- **Roles**: a question fills the roles of its family with columns of the data version.
- **Look**: a hypothesis is ``after`` when the ledger holds a look at any of its columns; it is
  computed, so it cannot be declared ``before``.
- **Hypotheses**: as many as the family allows; when there are any, exactly one is not a rival.
- **Chain**: a hypothesis is the last link of a chain of reasoning: a theory with a checked
  source, a mechanism, and a prediction code can refute on a pair of columns. Without the chain
  it is a question, not a hypothesis. A rival says how its prediction differs.
- **Meaning**: a chosen question changed in what it asks needs a person's decision.
"""

from __future__ import annotations

from logos_question.data_view import DataView
from logos_question.falsification import PAIRS
from logos_question.families import (
    CEILING,
    FORMS,
    HYPOTHESES,
    REQUIRED_ROLES,
    WITHOUT_DOMAIN,
    weaker,
)
from logos_question.objects import Decision, Hypothesis, Question

#: The stop at which a person approves a change of meaning of a chosen question.
MEANING_CHANGE = "meaning_change"
#: The stop where an open question is taken back (a duplicate, a direction no longer held).
QUESTION_WITHDRAWN = "question_withdrawn"
#: The stop that keeps why another open question was not the one chosen.
NOT_CHOSEN = "not_chosen"
#: The role the data stage gives a column that says which rows belong to one unit.
UNIT_ROLE = "unit"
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
                "causal needs a quoted random assignment or a causal diagram a person reviewed"
            )
    if data is None or data.version is None:
        claim = _lower(claim, "explore", why, "no data version: nothing has been checked yet")
    elif not data.domain_known:
        claim = _lower(claim, "explore", why, "the domain is not known: confirm it first")
    if readiness == "exploration":
        claim = _lower(claim, "explore", why, "the data is ready for exploration only")
    return claim, why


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
    """What the question's type asks of the data and the data does not give: the columns of the
    roles its family needs, columns the data version has, a domain known for any family that
    reads meaning into columns, and no column the data stage found to be the unit in a role."""
    problems = []
    if data is not None and data.version is not None:
        for role in REQUIRED_ROLES[question.family]:
            if not question.targets.get(role):
                problems.append(f"a {question.family} question names the {role} column(s)")
        named = {c for cols in question.targets.values() for c in cols}
        if unknown := sorted(named - data.columns):
            problems.append(f"these columns are not in the data version: {unknown}")
        units = {c for c, role in data.roles.items() if role == UNIT_ROLE}
        for role, cols in question.targets.items():
            if wrong := sorted(units & set(cols)):
                problems.append(
                    f"{wrong} is the unit the data stage found (rows of one unit belong "
                    f"together), not a {role}: say it in the question's unit and split by it"
                )
        if not data.domain_known and question.family not in WITHOUT_DOMAIN:
            problems.append(
                "the domain is not known: only describe, explore or structure questions until "
                "a person confirms it"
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
    expected, _ = ceiling(question.family, data)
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
    found = test.expected
    if found is None:
        return said
    span = f"{found.run} puts the quantity at {found.estimate:g} ({found.low:g} to {found.high:g})"
    direction = direction_of(hypothesis)
    if (direction == "> 0" and found.high < 0) or (direction == "< 0" and found.low > 0):
        said.append(f"{span}: the other direction than it predicts")
    if hypothesis.sesoi is None:
        return said
    size = hypothesis.sesoi.value
    if -size < found.low and found.high < size:
        if hypothesis.form != "equivalence":
            said.append(
                f"{span}, all of it smaller than the {size:g} that matters: the answer these rows "
                "support is that the difference is too small to matter (form equivalence)"
            )
    elif found.low < size and found.high > -size:
        said.append(
            f"{span}: that interval holds both differences that matter ({size:g}) and ones that "
            "do not, so the rows so far settle neither"
        )
    elif hypothesis.form == "equivalence":
        said.append(f"{span}: a difference as large as the {size:g} that matters")
    if hypothesis.form == "equivalence" and found.high - found.low >= 2 * size:
        said.append(
            f"an interval {found.high - found.low:g} wide cannot lie inside ±{size:g}: at this "
            "precision no result confirms the equivalence"
        )
    return said


def chain_problems(hypothesis: Hypothesis) -> list[str]:
    """What the hypothesis's chain of reasoning lacks; empty when every link is there."""
    chain, problems = hypothesis.chain, []
    if chain is None:
        problems.append(
            "no chain of reasoning (theory -> mechanism -> prediction): without it this is a "
            "question, not a hypothesis"
        )
    elif not chain.theory_grounds:
        problems.append("the theory cites no kept card with a checked quote")
    if hypothesis.rival and not hypothesis.rival_prediction.strip():
        problems.append("a rival says how its prediction differs from the main hypothesis")
    return problems


def hypothesis_problems(hypothesis: Hypothesis, data: DataView | None) -> list[str]:
    """What keeps ``hypothesis`` from standing: its chain, and its label must be its looks'."""
    problems = chain_problems(hypothesis)
    if hypothesis.form not in FORMS:
        problems.append(f"the form is one of {list(FORMS)}, not {hypothesis.form!r}")
    if not labelled(hypothesis, data):
        problems.append(
            f"the look is {hypothesis.look} (looks {hypothesis.looked}), not as the ledger has it"
        )
    return problems


def set_problems(question: Question, hypotheses: list[Hypothesis]) -> list[str]:
    """Whether the hypotheses of ``question`` are as many as its family allows."""
    mine = [h for h in hypotheses if h.question == question.id]
    least, most = HYPOTHESES[question.family]
    problems = []
    if not least <= len(mine) <= most:
        # both ways out, so a question added late is not left standing alone
        where = (
            f": propose them on {question.id} ({question.text[:120]!r}) in the hypothesis phase, "
            "or withdraw that question if it does not stand on its own"
        ) * (len(mine) < least)
        problems.append(
            f"a {question.family} question holds {least} to {most} hypotheses, not {len(mine)}"
            + where
        )
    if question.family in PAIRS and (scored := [h.id for h in mine if h.form == "performance"]):
        problems.append(
            f"{scored} predict how well a model does: that answers a predict question (target, "
            f"predictors), not a {question.family} question of its columns; propose the "
            "question as predict and choose it"
        )
    if mine and sum(not h.rival for h in mine) != 1:
        problems.append(
            "one hypothesis is the main one; the others are rivals: "
            f"{[(h.id, 'rival' if h.rival else 'main') for h in mine]}; revise one with replaces "
            "(rival true or false), or withdraw a duplicate with question_withdraw_hypothesis"
        )
    return problems


def corrected(decisions: list[Decision]) -> set[str]:
    """The question versions a person let correct: what was built on one goes on with the next."""
    return {d.subject for d in decisions if d.stop == MEANING_CHANGE and d.known}


def withdrawn(decisions: list[Decision]) -> set[str]:
    """The questions taken back: kept on the record, out of the open set."""
    return {d.subject for d in decisions if d.stop == QUESTION_WITHDRAWN}


def change_problems(old: Question, new: Question, decisions: list[Decision]) -> list[str]:
    """A chosen question changed in what it asks needs a person's decision on the old one."""
    if old.chosen_by is None or old.id not in new.based_on:
        return []
    changed = [f for f in MEANING if getattr(old, f) != getattr(new, f)]
    approved = any(d.stop == MEANING_CHANGE and d.subject == old.id and d.known for d in decisions)
    if changed and not approved:
        return [f"the chosen question changed {changed}: a person approves it first"]
    return []
