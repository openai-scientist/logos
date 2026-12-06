"""What the result of a hypothesis speaks for, stated by code from the program that runs.

The question names who it is about through the question map of the snapshot (a population row: a
column, the levels that name the people, and whether the researcher confirmed it). The program
keeps rows through its population filters. The words a model wrote (the hypothesis statement,
the estimand population) may explain, but they are not the source: the rows the result speaks for
are the program's filters, and code compares them with the question's population.

A difference is stated, never refused: the agent stays free to choose the rows, and the plan, the
lock question and the claim say what the result therefore speaks for, with the agent's reason
when the agent chose them. Each difference has a kind:

- ``unconfirmed``: the researcher did not confirm which rows the population is, so no filter
  keeps them;
- ``no_levels``: the column has no levels to choose (a number, an identifier);
- ``not_filtered``: the population is confirmed and no filter on its column keeps it;
- ``other_levels``: a filter on its column keeps other levels than the question names;
- ``not_asked``: a filter keeps rows by a column the question does not name.

The hypothesis carries who it is about (``population``, the question map's population rows that
the hypothesis stage copied) and how each concept is measured (``construct_fit``). A concept a
column only stands in for (a proxy), or that no column measures, is stated beside the rows: the
result speaks for the column, not for the concept as such."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

#: The workspace object of the question's population rows, written by the prelude.
QUESTION_POPULATION = "question_population"
#: The kinds of difference after which the result speaks for every row the question names and more.
EVERY_ROW = ("unconfirmed", "no_levels", "not_filtered")
#: The workspace object of the labels of each outcome, written by the workbench.
_EVENT_OPTIONS = "event_options"
#: The requirement words the dataset stage writes when the researcher answered who the question is
#: about: the levels then say who they are.
_GENERIC = "who the question is about"


def _number(value: Any) -> str:
    return f"{value:g}" if isinstance(value, int | float) else str(value)


def filter_words(item: dict[str, Any]) -> str:
    """One population filter in words."""
    if item.get("levels"):
        return f"{item.get('variable')} is one of {', '.join(map(str, item['levels']))}"
    low, high = item.get("min"), item.get("max")
    if low is not None and high is not None:
        return f"{item.get('variable')} from {_number(low)} to {_number(high)}"
    if low is not None:
        return f"{item.get('variable')} at least {_number(low)}"
    return f"{item.get('variable')} at most {_number(high)}"


def asked_words(row: dict[str, Any]) -> str:
    """Who a population row of the question names, in words."""
    levels = row.get("levels") or []
    where = f"{row['column']} is one of {', '.join(map(str, levels))}" if levels else row["column"]
    requirement = str(row.get("requirement") or "").strip()
    if not requirement or requirement.lower().startswith(_GENERIC):
        return f"the people the question is about ({where})"
    return f"{requirement} ({where})"


def _why_words(kind: str) -> str:
    return {
        "unconfirmed": "the researcher did not confirm which rows they are, so no filter keeps "
        "them",
        "no_levels": "the column has no levels to choose, so no filter keeps them",
        "not_filtered": "no level of the column was chosen, so no filter keeps them",
    }.get(kind, "")


def _differences(
    asked: list[dict[str, Any]], filters: list[dict[str, Any]], skip: set[str]
) -> list[dict[str, Any]]:
    found = []
    for row in asked:
        if row["column"] in skip:
            continue  # a requirement on the outcome is never a filter; the plan states it apart
        on_column = [f for f in filters if f.get("variable") == row["column"]]
        levels = sorted(map(str, row.get("levels") or []))
        if not on_column:
            kind = (
                "unconfirmed"
                if not row.get("confirmed")
                else "no_levels"
                if row.get("no_levels")
                else "not_filtered"
            )
            words = f"the question asks about {asked_words(row)}, and {_why_words(kind)}"
        elif levels and not any(
            sorted(map(str, f.get("levels") or [])) == levels for f in on_column
        ):
            kind = "other_levels"
            words = (
                f"the question asks about {asked_words(row)}, and the rows kept are "
                + "; ".join(filter_words(f) for f in on_column)
            )
        else:
            continue
        found.append(
            {
                "kind": kind,
                "column": row["column"],
                "requirement": row.get("requirement"),
                "words": words,
            }
        )
    named = {row["column"] for row in asked}
    for f in filters:
        if f.get("variable") not in named and f.get("variable") not in skip:
            found.append(
                {
                    "kind": "not_asked",
                    "column": f.get("variable"),
                    "requirement": None,
                    "words": f"the rows are kept by {filter_words(f)}, which the question does "
                    "not name",
                }
            )
    return found


def _asked(ws: Workspace, hypothesis: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The population rows the question names: those the hypothesis carries, else those the
    prelude read from the snapshot. Whether a column has levels is the prelude's reading."""
    read = list(ws.get(QUESTION_POPULATION) or [])
    carried = (hypothesis or {}).get("population")
    if carried is None:
        return read
    no_levels = {row["column"] for row in read if row.get("no_levels")}
    return [{**row, "no_levels": row["column"] in no_levels} for row in carried]


def measure_words(construct: dict[str, Any]) -> str:
    """One concept a column does not measure directly, in words."""
    if construct.get("fit") == "unmeasured" or not construct.get("variable"):
        return f"No column measures {construct['concept']}."
    return (
        f"The column {construct['variable']} stands in for {construct['concept']} (a proxy): the "
        f"result speaks for {construct['variable']}, not for {construct['concept']} as such."
    )


def outcome_comparison(ws: Workspace, program: dict[str, Any], hid: str | None) -> dict | None:
    """The labels of the outcome the program compares when a binarize transform reads the event
    against some of the other labels only (``against``): the rows of any other label are left out
    of the comparison. None when the program reads the event against all the others."""
    outcome = set(program.get("outcome") or [])
    for t in program.get("transforms") or []:
        if t.get("kind") != "binarize" or not t.get("against"):
            continue
        if (t.get("into") or t["variables"][0]) not in outcome:
            continue
        column, kept = t["variables"][0], [*t.get("levels", []), *t["against"]]
        labels = ((ws.get(_EVENT_OPTIONS) or {}).get(hid) or []) if hid else []
        return {
            "column": column,
            "event": list(t.get("levels") or []),
            "against": list(t["against"]),
            "left_out": [x for x in labels if x not in kept],
            "filter": {"variable": column, "levels": kept},
        }
    return None


def comparison_words(compared: dict[str, Any]) -> str:
    """The outcome comparison in words: what the event is read against and the rows left out."""
    words = (
        f"The outcome {compared['column']} is read as {', '.join(compared['event'])} against "
        f"{', '.join(compared['against'])}"
    )
    left = compared["left_out"]
    if not left:
        return words + "; rows of any other label are left out of the comparison."
    return (
        f"{words}; rows whose {compared['column']} is {', '.join(left)} are left out of the "
        "comparison, so the result says nothing about them."
    )


def rows_words(filters: list[dict[str, Any]]) -> str:
    """The rows a program keeps, in words."""
    if not filters:
        return "every row of the table"
    return "the rows where " + " and ".join(filter_words(f) for f in filters)


def speaks_for(
    ws: Workspace,
    program: dict[str, Any] | None,
    reason: str | None = None,
    hypothesis: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """What the result of ``program`` speaks for: the rows it keeps, the exposure and the outcome
    it reads, each difference from the population the question names, with the agent's
    ``reason`` when the agent chose the rows, and each concept of ``hypothesis`` a column only
    stands in for or none measures. None without a program, and when there is nothing to state:
    the question names no population, the program keeps every row and each concept is measured
    directly."""
    if program is None:
        return None
    exposure = list(program.get("exposure") or [])
    outcome = list(program.get("outcome") or [])
    # the filter that keeps the two levels of a categorical exposure is the contrast, not the rows
    filters = [f for f in program.get("population") or [] if f.get("variable") not in exposure]
    asked = _asked(ws, hypothesis)
    measures = [
        dict(c) for c in (hypothesis or {}).get("construct_fit") or [] if c.get("fit") != "direct"
    ]
    compared = outcome_comparison(ws, program, (hypothesis or {}).get("id"))
    if not asked and not filters and not measures and compared is None:
        return None
    differs = _differences(asked, filters, set(outcome) | set(exposure))
    said = rows_words([*filters, *([compared["filter"]] if compared else [])])
    sentence = f"The result speaks for {said}"
    if differs:
        sentence += ": " + "; ".join(d["words"] for d in differs)
        if reason:
            sentence += f". The agent chose the rows because: {reason}"
    measured = " ".join(
        [*([comparison_words(compared)] if compared else []), *map(measure_words, measures)]
    )
    return {
        "rows": filters,
        "rows_words": said,
        "exposure": exposure,
        "outcome": outcome,
        "asked": [asked_words(row) for row in asked if row["column"] not in outcome],
        "differs": differs,
        "reason": reason,
        "measures": measures,
        "measures_words": measured,
        **({"outcome_comparison": compared} if compared else {}),
        "words": sentence + "." + (f" {measured}" if measured else ""),
    }
