"""Which inputs a design may pin, and the highest level it may claim.

The ceiling is the lowest of three: the data stage's readiness, the look record (a confirmation
runs only on rows where the main relation was never looked at) and the sealed part (whole and not
yet held by another locked confirmation). When rows were sealed, only they can confirm: a blind
analysis on every row would read them too, so it never replaces a sealed part that was read or is
held. It stays for data with no sealed rows, when the question came first and no look covered the
main relation: the plan is then fixed before anyone knows the answer it tests. A limitation
of the data weakens a claim and does not lower it: it is a condition the conclusion states."""

from __future__ import annotations

from collections.abc import Iterable

from logos_data.product import HANDOFF_VERSIONS

from logos_design.model import Ceiling, DataFacts, QuestionFacts
from logos_design.problems import DesignError

OFFICIAL = ("approved", "committed")
#: How the outcome is scored: a choice of the analysis the handoff lists with the limitations.
CLASS_METRIC = "class_outcome_metric"


def check_pinnable(question: QuestionFacts, data: DataFacts) -> None:
    """Refuse inputs that are not official or a handoff this core cannot read."""
    if not question.external and question.status not in OFFICIAL:
        raise DesignError(
            "INPUT_NOT_OFFICIAL",
            f"The question is {question.status}: only an approved or committed question can be "
            "designed. Ask the Project Manager to approve it first.",
        )
    if not data.published:
        raise DesignError(
            "INPUT_NOT_OFFICIAL",
            "The data stage has not published a version from its cleaning recipe yet: only a "
            "published handoff can be designed on.",
        )
    if data.handoff_schema_version not in HANDOFF_VERSIONS:
        raise DesignError(
            "VERSION_NOT_SUPPORTED",
            f"The data handoff has schema {data.handoff_schema_version}; this design reads "
            f"{', '.join(HANDOFF_VERSIONS)}.",
        )


def conditions(data: DataFacts, columns: Iterable[str]) -> list[str]:
    """What a conclusion on these columns takes as given: each limitation of the data version on
    the whole table or on one of them."""
    used = set(columns)
    return list(
        dict.fromkeys(
            x.text
            for x in data.limitations
            if x.kind != CLASS_METRIC and (not x.columns or used & set(x.columns))
        )
    )


def _looked(
    data: DataFacts, outcome: str | None, exposures: set[str], parts: tuple[str, ...]
) -> bool:
    """Whether the main relation was looked at on these parts: a look at the outcome with one of
    the compared columns, or any look at the outcome when the relation is to every column (a
    prediction). A look that names no columns read the whole table."""
    for look in data.looks:
        if look.part not in parts:
            continue
        columns = set(look.columns)
        if not columns:
            return True
        if outcome is not None and outcome not in columns and not exposures & columns:
            continue
        if not exposures or exposures & columns:
            return True
    return False


def ceiling(
    question: QuestionFacts,
    data: DataFacts,
    used: Iterable[str],
    *,
    outcome: str | None = None,
    exposures: Iterable[str] = (),
    sealed_held_by_other: bool = False,
) -> Ceiling:
    """The highest level of a design using ``used`` columns whose main relation runs from
    ``exposures`` (the compared columns; none for a prediction, whose relation is to every
    column) to ``outcome``, with the conditions its conclusion states."""
    found = _ceiling(
        question,
        data,
        outcome=outcome,
        exposures=exposures,
        sealed_held_by_other=sealed_held_by_other,
    )
    return found.model_copy(update={"conditions": conditions(data, used)})


def seen(data: DataFacts) -> str:
    """Why the sealed rows are no longer unseen, with how many another split opened."""
    said = data.sealed_seen()
    under = [x.check for x in data.looks if x.part == "sealed" and not x.columns and x.check]
    return " ".join([said, *(f"{x[0].upper()}{x[1:]}." for x in under)]) if said else ""


def _ceiling(
    question: QuestionFacts,
    data: DataFacts,
    *,
    outcome: str | None,
    exposures: Iterable[str],
    sealed_held_by_other: bool,
) -> Ceiling:
    reasons: list[str] = []
    exposed = {c for c in exposures if c}
    if data.readiness != "confirmation":
        reasons.append(
            "These data can give a first answer, not a confirmed one: they do not meet yet what "
            "a confirmation needs."
        )
        # what the data stage still needs, so the design neither waits blind nor asks again
        reasons += [f"Not met for a confirmation: {c.name}: {c.why}." for c in data.unmet]
        return Ceiling(level="exploration", basis=None, reasons=reasons)
    if data.rows < 1:
        reasons.append("The data has no rows.")
        return Ceiling(level="exploration", basis=None, reasons=reasons)

    this = (question.hypothesis or {}).get("id")
    members = question.family.members if question.family is not None else []
    if any(m.id == this and not m.primary for m in members):
        reasons.append(
            "This is read beside the main hypotheses, and their correction does not count it: its "
            "plan explores. To confirm it, make it a hypothesis of its own in Question."
        )
        return Ceiling(level="exploration", basis=None, reasons=reasons)

    sealed = data.sealed
    if sealed is not None and sealed.rows > 0:
        relation = _looked(data, outcome, exposed, ("sealed", "all"))
        if sealed.spent:
            reasons.append(
                seen(data)
                + (
                    " The main relation was among what was read."
                    if relation
                    else " No look is recorded on the main relation, but rows whose outcome was "
                    "read are not unseen for another relation."
                )
                + " A confirmation needs new rows, or a split over rows nobody opened."
            )
        elif sealed_held_by_other:
            reasons.append(
                "Another locked design already holds the sealed rows for its confirmation, and a "
                "blind analysis on every row would read them too."
            )
        elif relation:
            reasons.append("The main relation was looked at on the sealed rows.")
        else:
            reasons.append("The sealed rows are whole: the confirmation runs once on them.")
            if data.sealed_seen():
                reasons.append(
                    "Looks that reached the sealed rows are recorded, none on the main relation."
                )
            return Ceiling(level="confirmation", basis="sealed_part", reasons=reasons)
        return Ceiling(level="exploration", basis=None, reasons=reasons)
    if question.looked == "after":
        reasons.append(
            "The question was formed after looking at the data: it can be confirmed only on rows "
            "never looked at, and none are left."
        )
        return Ceiling(level="exploration", basis=None, reasons=reasons)
    if _looked(data, outcome, exposed, ("all", "exploration", "sealed")):
        reasons.append(
            "The main relation was already looked at on these rows: only an exploration is left."
        )
        return Ceiling(level="exploration", basis=None, reasons=reasons)
    if question.looked == "unknown":
        reasons.append(
            "It is not recorded whether the question came before or after looking at the data: "
            "a confirmation needs it to come before."
        )
        return Ceiling(level="exploration", basis=None, reasons=reasons)
    reasons.append(
        "The question came first and the main relation was never looked at: a blind analysis on "
        "all rows can confirm it."
    )
    return Ceiling(level="confirmation", basis="blind_all_rows", reasons=reasons)
