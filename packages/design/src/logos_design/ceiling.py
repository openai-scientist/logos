"""Which inputs a design may pin, and the highest level it may claim (BR-ED-01, BR-ED-02).

The ceiling is the lowest of three: the data stage's readiness for the columns the design uses
(a column a limitation scopes lower counts), the look record (a confirmation runs only on rows
where the main relation was never looked at) and the sealed part (whole and not yet held by
another locked confirmation)."""

from __future__ import annotations

from collections.abc import Iterable

from logos_design.model import Ceiling, DataFacts, QuestionFacts
from logos_design.problems import DesignError

#: The data handoff schema versions this core reads (EX-ED-02).
HANDOFF_VERSIONS = ("1.2", "1.3")  # 1.3 adds the limitations of the data version
OFFICIAL = ("approved", "committed")
_RANK = {"exploration": 0, "analysis": 1, "confirmation": 2}


def check_pinnable(question: QuestionFacts, data: DataFacts) -> None:
    """Refuse inputs that are not official (EX-ED-01) or a handoff this core cannot read
    (EX-ED-02)."""
    if not question.external and question.status not in OFFICIAL:
        raise DesignError(
            "EX-ED-01",
            f"The question is {question.status}: only an approved or committed question can be "
            "designed. Ask the Project Manager to approve it first.",
        )
    if not data.published:
        raise DesignError(
            "EX-ED-01",
            "The data stage has not published a version from its cleaning recipe yet: only a "
            "published handoff can be designed on.",
        )
    if data.handoff_schema_version not in HANDOFF_VERSIONS:
        raise DesignError(
            "EX-ED-02",
            f"The data handoff has schema {data.handoff_schema_version}; this design reads "
            f"{', '.join(HANDOFF_VERSIONS)}.",
        )


def data_level(data: DataFacts, columns: Iterable[str]) -> str:
    """The data stage's level for these columns: the handoff's level, lowered by any column a
    limitation scopes lower."""
    level = data.readiness
    for name in columns:
        column = data.column(name)
        if column is not None and _RANK[column.level] < _RANK[level]:
            level = column.level
    return level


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
    column) to ``outcome``."""
    reasons: list[str] = []
    used = list(used)
    exposed = {c for c in exposures if c}
    level = data_level(data, used)
    if level != "confirmation":
        reasons.append(
            f"The data stage holds the columns used at {level}: a confirmation needs the data "
            "at confirmation."
        )
        return Ceiling(level="exploration", basis=None, reasons=reasons)
    if data.rows < 1:
        reasons.append("The data has no rows.")
        return Ceiling(level="exploration", basis=None, reasons=reasons)

    sealed = data.sealed
    if sealed is not None and sealed.rows > 0:
        if sealed.spent:
            reasons.append("The sealed rows were already opened (EX-ED-07).")
        elif sealed_held_by_other:
            reasons.append(
                "Another locked design already holds the sealed rows for its confirmation "
                "(EX-ED-17)."
            )
        elif _looked(data, outcome, exposed, ("sealed", "all")):
            reasons.append("The main relation was looked at on the sealed rows (EX-ED-06).")
        else:
            reasons.append("The sealed rows are whole: the confirmation runs once on them.")
            return Ceiling(level="confirmation", basis="sealed_part", reasons=reasons)
    if question.looked == "after":
        reasons.append(
            "The question was formed after looking at the data: it can be confirmed only on rows "
            "never looked at, and none are left."
        )
        return Ceiling(level="exploration", basis=None, reasons=reasons)
    if _looked(data, outcome, exposed, ("all", "exploration", "sealed")):
        reasons.append(
            "The main relation was already looked at on these rows (EX-ED-06): only an "
            "exploration is left."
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
