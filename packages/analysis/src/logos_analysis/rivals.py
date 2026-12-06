"""The one rule for which rival explanations lower the claim kind. A rival lowers it only when,
under the recorded design, it can produce the relation of the exposure and the outcome without the
exposure causing the outcome: a common cause (``confounder``), the outcome before the exposure
(``reverse_order``), or rows cut on a common effect (``selection``). Any other kind is a question
about how the effect works or how exactly it is measured; it is stated as a limit and never lowers
the claim. The experiment design stage (the plan's rivals), the execution stage (the assessment's
open rivals) and the finding (its claim kind) all read it here, so ``rivals_open`` and the claim
kind never disagree."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from logos_contract.handoff_decisions import (
    ASSIGNMENT,
    ASSIGNMENT_BY_MEASURED,
    ASSIGNMENTS,
    ROWS_KEPT,
    Decision,
    ground_words,
    in_force,
    settled_order,
    unmeasured_causes,
)

__all__ = [
    "ASSIGNMENT_RULES_OUT",
    "LOWERS_KIND",
    "assigned_at_random",
    "closed_by",
    "closed_by_assignment",
    "closes_unmeasured",
    "is_unmeasured",
    "measured_only",
    "REGRESSION_TO_MEAN",
    "limit_words",
    "rtm_closed",
    "rtm_proposals",
    "unclosed",
]

#: The kinds of rival that lower the claim kind while they stay open.
LOWERS_KIND = ("confounder", "reverse_order", "selection")

#: The kinds of rival an assignment the documents state rules out: nothing chose the exposure,
#: so no cause of it, measured or not, and not the outcome, runs back to it.
ASSIGNMENT_RULES_OUT = ("confounder", "reverse_order")

#: Why a kind of rival that never lowers the claim is a limit, in words a student can read.
_LIMIT_REASON = {
    "mediator": (
        "how the exposure works through {columns} is not tested: the estimate is the whole "
        "effect, and holding {columns} fixed would hide part of it"
    ),
    "direct_effect": (
        "a column that acts on the outcome alone gives no relation with the exposure, so it "
        "does not lower the claim; if it also drives the exposure it is a common cause"
    ),
    "measurement_error": (
        "a column recorded with error blurs the estimate, and this analysis does not correct it"
    ),
    "regression_to_mean": (
        "a group chosen for an extreme earlier value of the outcome moves back toward the average "
        "by chance; this analysis removes that only when the earlier measure ({columns}) is "
        "adjusted for"
    ),
}

#: The kind of the rival code proposes from an earlier measure of the outcome. It never lowers the
#: claim kind (it is not in ``LOWERS_KIND``); a test of it is the refit that adjusts for the
#: earlier column.
REGRESSION_TO_MEAN = "regression_to_mean"


def rtm_proposals(
    dictionary: Sequence[Mapping[str, Any]],
    exposures: Collection[str],
    outcomes: Collection[str],
    *,
    before: Collection[str],
    after: Collection[str],
) -> list[dict[str, Any]]:
    """The regression-to-the-mean rivals code proposes for an exposure and its outcome: a column
    that is an earlier measure of the outcome (the same stated ``series`` in the dictionary with a
    smaller stated ``occasion``; a column with no series, in another one, or with an occasion
    nobody stated, gives no proposal, whatever its measure, unit, group of columns or concept)
    and is dated by a grounded order. ``before`` and ``after`` are the columns
    whose order with the exposure a decision record or the timeline settles. Before: the rival
    names the column and ``rtm_closed`` says when adjusting for it closes the rival. After: the
    column cannot be adjusted for, so the rival names none and keeps it as ``after_exposure``, a
    stated limit. A column whose order nobody grounded gives no proposal. A proposal is a rival to
    test, not a finding: over-firing costs a refit and never a claim."""
    rows = {str(r.get("column")): r for r in dictionary}

    def same(outcome: str, column: str) -> bool:
        a, b = rows[outcome], rows[column]
        series = str(a.get("series") or "").strip().casefold()
        if not series or series != str(b.get("series") or "").strip().casefold():
            return False
        now, then = a.get("occasion"), b.get("occasion")
        return all(isinstance(o, int) and o >= 1 for o in (now, then)) and then < now

    proposals: list[dict[str, Any]] = []
    for outcome in outcomes:
        if outcome not in rows:
            continue
        for column in rows:
            if column == outcome or column in exposures or column in outcomes:
                continue
            if (column not in before and column not in after) or not same(outcome, column):
                continue
            late = column in after and column not in before
            proposals.append(
                {
                    "kind": REGRESSION_TO_MEAN,
                    "statement": (
                        f"{column} is an earlier measure of {outcome}: a group picked for an "
                        f"extreme {column} moves back toward the average of {outcome} by chance, "
                        "which can look like an effect of the exposure."
                        + (
                            f" {column} was measured after the exposure, so it cannot be "
                            "adjusted for and this stays a limit."
                            if late
                            else ""
                        )
                    ),
                    "columns": [] if late else [column],
                    **({"after_exposure": [column]} if late else {}),
                }
            )
    return proposals


def rtm_closed(rival: Mapping[str, Any], adjusted: Collection[str]) -> bool:
    """Whether the design closes a regression-to-the-mean rival: it names its earlier measure and
    the design adjusts for every column it names."""
    columns = [str(c) for c in rival.get("columns") or []]
    if rival.get("kind") != REGRESSION_TO_MEAN or not columns:
        return False
    return set(columns) <= set(adjusted)


def assigned_at_random(records: Sequence[Decision], hid: str) -> Decision | None:
    """The record that settles that the exposure of ``hid`` was assigned at random, or None. A
    record settles it when the researcher confirmed it, or when it stands on a passage code
    found in a document (a proposed record, one the agent wrote without such a passage, settles
    nothing)."""
    found = in_force(records, ASSIGNMENT, hid) if records else None
    if found is None or found.value not in ASSIGNMENTS:
        return None
    if found.status == "confirmed":
        return found
    if found.status == "standing" and any(r.startswith("passage:") for r in found.evidence_refs):
        return found
    return None


def is_unmeasured(rival: Mapping[str, Any]) -> bool:
    """Whether ``rival`` is a common cause that no column measures."""
    return rival.get("kind") == "confounder" and not rival.get("columns")


def measured_only(
    records: Sequence[Decision], hid: str, pairs: Sequence[tuple[str, str]]
) -> Decision | None:
    """The record that settles that the exposure of ``hid`` was decided only by measured causes,
    or None. Only the researcher's own confirmed word counts (an agent's record settles nothing),
    and a cause that no column measures, in force for any pair, takes it back."""
    found = in_force(records, ASSIGNMENT, hid) if records else None
    if (
        found is None
        or found.value != ASSIGNMENT_BY_MEASURED
        or found.status != "confirmed"
        or found.by != "researcher"
    ):
        return None
    if any(unmeasured_causes(records, e, o) for e, o in pairs):
        return None
    return found


def closed_by_assignment(records: Sequence[Decision], hid: str, rival: Mapping[str, Any]) -> bool:
    """Whether the records hold a random assignment of the exposure of ``hid`` and ``rival`` is a
    kind it rules out. Adjusting for a variable never closes a rival this way."""
    return (
        rival.get("kind") in ASSIGNMENT_RULES_OUT and assigned_at_random(records, hid) is not None
    )


def kept_rows(records: Sequence[Decision], hid: str) -> Mapping[str, Any] | None:
    """The rows record in force of ``hid`` (``{"filters": [...], "population": [...]}``), or
    None when the records hold none."""
    found = in_force(records, ROWS_KEPT, hid) if records else None
    return found.value if found is not None and isinstance(found.value, dict) else None


def _cut_on(rows_kept: Mapping[str, Any]) -> set[str]:
    """The columns some row rule of ``rows_kept`` filters on, and the columns the program requires
    a value in (``complete_on``): a row without one is dropped, which selects on it as a filter
    does."""
    rules = [*(rows_kept.get("filters") or []), *(rows_kept.get("population") or [])]
    return {
        *(str(rule.get("variable")) for rule in rules if isinstance(rule, Mapping)),
        *(str(c) for c in rows_kept.get("complete_on") or []),
    }


def closed_by(
    records: Sequence[Decision],
    hid: str,
    rival: Mapping[str, Any],
    rows_kept: Mapping[str, Any] | None = None,
    *,
    adjusted: Collection[str] | None = None,
    pairs: Sequence[tuple[str, str]] = (),
) -> tuple[bool, str]:
    """Whether the design closes ``rival`` of ``hid``, and on what ground (words; empty when the
    ground needs none). Only a kind in ``LOWERS_KIND`` can be closed: any other kind is no rival
    to the claim kind and is read through ``limit_words``.

    - confounder: closed when it names columns and every one is in ``adjusted``, or when the
      exposure was assigned at random. ``adjusted`` None means the caller does not know the
      adjustment; the rival's own ``handled`` flag then says it (``unclosed``).
    - reverse_order: closed when the records settle that each exposure of ``pairs`` came before
      its outcome, or when the exposure was assigned at random.
    - selection: closed when it names columns and no row rule of ``rows_kept`` (read from the
      records when None) filters on one of them or requires a value in one (``complete_on``).
      Rows the records do not hold leave it open.
    """
    kind = str(rival.get("kind") or "")
    if kind not in LOWERS_KIND:
        return False, ""
    closed, why = False, ""
    columns = [str(c) for c in rival.get("columns") or []]
    if kind == "confounder" and columns and adjusted is not None and set(columns) <= set(adjusted):
        closed = True
    if kind == "reverse_order" and pairs:
        settled = [settled_order(records, e, o) for e, o in pairs]
        if all(settled):
            closed = True
            grounds = {r.id: r for r in settled if r is not None}.values()
            why = "; ".join(
                f"{r.subject} came after the exposure: {ground_words(r)}" for r in grounds
            )
    if kind == "selection" and columns:
        kept = rows_kept if rows_kept is not None else kept_rows(records, hid)
        if kept is not None and not _cut_on(kept) & set(columns):
            closed, why = True, f"no rows were dropped on {', '.join(columns)}"
    if closed_by_assignment(records, hid, rival):
        assigned = assigned_at_random(records, hid)
        closed = True
        why = f"the exposure was assigned at random: {assigned and assigned.reason}"
    return closed, why


def limit_words(rival: Mapping[str, Any]) -> str | None:
    """The limit a rival of a kind that never lowers the claim states, or None for a kind that
    can lower it."""
    kind = str(rival.get("kind") or "")
    if kind not in _LIMIT_REASON:
        return None
    columns = ", ".join(str(c) for c in rival.get("columns") or []) or "it"
    statement = str(rival.get("statement") or "").strip().rstrip(".")
    reason = _LIMIT_REASON[kind].format(columns=columns)
    return f"{statement}: {reason}." if statement else f"{reason[0].upper()}{reason[1:]}."


def closes_unmeasured(
    records: Sequence[Decision],
    hid: str,
    still_open: Sequence[Mapping[str, Any]],
    pairs: Sequence[tuple[str, str]],
    evalue_computed: bool,
) -> Decision | None:
    """The researcher's record that closes the last open rival, a common cause no column measures,
    or None. It closes only when that rival is all that stays open (the rivals with columns are
    closed) and the E-value of the estimate was computed: an effect under the assumption of no
    unmeasured common cause never goes out without its sensitivity number. The order of each
    column is the caller's check (an open order keeps the claim conditional whatever closes
    here)."""
    if not evalue_computed or not still_open or not all(is_unmeasured(r) for r in still_open):
        return None
    return measured_only(records, hid, pairs)


def unclosed(
    records: Sequence[Decision],
    hid: str,
    rivals: Sequence[Mapping[str, Any]],
    *,
    pairs: Sequence[tuple[str, str]] = (),
    evalue_computed: bool = False,
) -> list[Mapping[str, Any]]:
    """The rivals that lower the claim kind and stay open: a kind in ``LOWERS_KIND`` that the
    plan did not handle and the records do not close. A caller that passes the exposure and
    outcome ``pairs`` and says the E-value was computed gets the researcher's word that the
    exposure was set only by measured causes read as well (``closes_unmeasured``)."""
    found = [
        r
        for r in rivals
        if r.get("kind") in LOWERS_KIND
        and not r.get("handled")
        and not closed_by(records, hid, r)[0]
    ]
    if closes_unmeasured(records, hid, found, pairs, evalue_computed) is not None:
        return []
    return found
