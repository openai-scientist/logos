"""What the workbench keeps in the workspace: the mark of its build, and the gaps of its design.

A gap is a part of the design that code did not make or could not make before the lock. It is a
named record with its field and a plain sentence; the plan, the lock question and the statistical
analysis plan carry each one, and none blocks the lock."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Actor, Workspace

from logos_experiment_design.workbench.gap_words import at_word, kind_label

#: The workspace object that marks the finished build of the design; the prelude step writes it.
KEY = "workbench"
#: The gaps of the design, each ``{kind, field, text}``.
GAPS = "workbench_gaps"
#: The first answer of each hypothesis, on the exploration rows.
FIRST_ANSWERS = "first_answers"
#: The designs tried on the exploration rows beside the design of the plan, by hypothesis: each
#: ``{covariates, by, ...}`` with the estimate and interval of a first answer.
TRIED = "tried_designs"
PENDING_MARGINS = "pending_margin_questions"
#: The families each hypothesis may use, each with the state of its second path.
MENU = "family_menu"

#: The labels of each outcome with two labels or more, the more frequent first, and the label that
#: counts as the event for each hypothesis: a family of an event (logistic regression) needs one.
#: With more than two labels the event is read against all the others together.
EVENT_OPTIONS = "event_options"
EVENTS = "event_levels"
EVENT_NOT_CHOSEN = "event_level_not_chosen"
#: The labels each event is read against when the hypothesis compares it with some of the other
#: labels only, by hypothesis. Absent: all the others together. A row of a label neither the event
#: nor one of these is left out of the comparison, and the plan says so.
AGAINST = "event_against"
#: Families of an event: on the menu only when the outcome has two labels or more, one the event.
NEEDS_EVENT = frozenset({"logistic_regression"})

#: Gap kinds of a reviewer's open finding and of the first answer that has no rows to read.
REVIEW_FINDING_OPEN = "review_finding_open"
NO_EXPLORATION_ROWS = "no_exploration_rows"
FAMILY_NOT_CHOSEN = "family_not_chosen"
#: A rival that names no column of the table; closed once the agent made a design for it or said
#: why none can tell it from the hypothesis.
RIVAL_WITHOUT_COLUMN = "rival_without_column"
#: A rival the hypothesis stage found distinguishable that the plan holds no test or reason for.
RIVAL_NOT_TESTED = "rival_not_tested"
#: Code built a family that adjusts in place of the pick, which the timing rule would refuse.
FAMILY_REPLACED = "family_replaced"
#: The researcher was not asked which columns came before the exposure.
TIMING_NOT_ASKED = "timing_not_asked"
#: The design of a hypothesis gave no first answer on the exploration rows.
FIRST_ANSWER_NOT_COMPUTED = "first_answer_not_computed"
#: The questions to the researcher the agent was reminded of when it asked for the lock.
LOCK_REMINDED = "lock_reminded"
#: The adjustment the agent chose for a hypothesis in place of the one code built, with its
#: reason and who decided it (``ledger.decider``): ``{hypothesis: {"covariates": [...], "reason":
#: "...", "by": ..., "refs": [...]}}``. The order of a column it rests on is a decision record.
ADJUSTMENT = "adjustment_choices"
#: The group the agent says each hypothesis compares, against which reference, with its reason:
#: ``{hypothesis: {"contrast": [reference, compared], "reason": "...", "by": ..., "refs": [...]}}``.
#: A reply of the researcher to ask_comparison comes first.
COMPARISON = "comparison_choices"
#: The rows each hypothesis is tested on, when the agent chose them: ``{hypothesis: {"filter":
#: {"variable": ..., "levels": [...]} or {"variable": ..., "min": ..., "max": ...}, "reason":
#: "...", "by": ..., "refs": [...]}}``.
POPULATION = "population_choices"  # workspace.population_choice reads it
#: The negative control the agent chose for each hypothesis: ``{hypothesis: {"variable": ...,
#: "reason": ...}}``, or ``{"none_reason": ...}`` when it judged that no column can be one.
CONTROL = "negative_control_choices"
#: The comparison designs of the agent's own, by hypothesis and name: ``{hypothesis: {name:
#: {"change": ..., "reason": ..., "overrides": {...}}}}``; the overrides are the parts of the
#: main program the fork changes (family, covariates, population).
FORKS = "fork_choices"
#: A choice of the agent that does not hold on the design as it now stands: the record stays and
#: applies again once it holds, and the gap says why it does not apply.
CHOICE_NOT_APPLIED = "choice_not_applied"


#: A part the workbench does not make by itself, and the object that holds the researcher's reply
#: once the agent put its question: the gap stands only while nobody was asked.
ASKED_SINCE = {"forecasts_not_done": "student_forecasts"}


def gaps_of(ws: Workspace) -> list[dict[str, Any]]:
    """The gaps of the design as it stands: a part recorded as not done leaves the list once the
    researcher was asked, because the plan then holds their reply, or that they gave none; a part
    the agent can make leaves it while what it made holds (``choices.DONE_WHEN``), and comes back
    when a rebuild makes it stale."""
    from logos_experiment_design import rival_tests  # noqa: PLC0415
    from logos_experiment_design.workbench.choices import DONE_WHEN  # noqa: PLC0415

    return [
        gap
        for gap in ws.get(GAPS) or []
        if (gap["kind"] not in ASKED_SINCE or ws.get(ASKED_SINCE[gap["kind"]]) is None)
        and not (gap["kind"] in DONE_WHEN and DONE_WHEN[gap["kind"]](ws))
        and not (
            gap["kind"] in (RIVAL_WITHOUT_COLUMN, RIVAL_NOT_TESTED)
            and rival_tests.gap_closed(ws, gap)
        )
    ]


def stored_gaps(ws: Workspace) -> list[dict[str, Any]]:
    """Every gap recorded, with those that are met for now: a change of the design may open one
    again, so recording another gap keeps them."""
    return list(ws.get(GAPS) or [])


def gap_text(gap: dict[str, Any]) -> str:
    """The text of the gap, without the id it opens with when the field already names it
    (``H1: ...`` under ``H1``, ``H1.rows``)."""
    head, _, rest = gap["text"].partition(": ")
    return (
        rest
        if rest and (gap["field"] == head or gap["field"].startswith(f"{head}."))
        else gap["text"]
    )


def gap_line(gap: dict[str, Any]) -> str:
    """``kind at field: text``, for the stage report and the work log, where the key is a handle."""
    return f"{kind_label(gap['kind'])} {at_word()} {gap['field']}: {gap_text(gap)}"


def add_gap(ws: Workspace, kind: str, field: str, text: str) -> None:
    """Record a gap once for a kind and field; a second call for the same pair replaces the text."""
    kept = [g for g in stored_gaps(ws) if (g["kind"], g["field"]) != (kind, field)]
    ws.put(GAPS, [*kept, {"kind": kind, "field": field, "text": text}], Actor.code)


def drop_gaps(ws: Workspace, kind: str, field: str | None = None) -> None:
    """Remove the gaps of ``kind`` (of one field when named): the part they name got made."""
    kept = [
        g
        for g in stored_gaps(ws)
        if g["kind"] != kind or (field is not None and g["field"] != field)
    ]
    if len(kept) != len(stored_gaps(ws)):
        ws.put(GAPS, kept, Actor.code)
