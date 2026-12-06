"""What a paper needs of the result package besides the estimates: the rows each analysis used and
which population each count is, the status of the facts about the data, and a check of what the
package still lacks for a paper.

Every number is one a computation or a stage already recorded; nothing here counts or derives a
result. The words are English: the manuscript is written in English and the platform translates
what the reader downloads. A missing fact is a warning for the researcher and for the writer,
never a gate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_PART_WORDS = {
    "exploration": "rows of the exploration part of the split, the part the search of directions "
    "ran on",
    "confirmation": "rows of the confirmation part of the split, the part the confirmatory "
    "analyses run on, before their filters",
    "reserve": "rows of the reserve part of the split, held back from the search and from the "
    "confirmation",
}
_TABLE_WORDS = "rows of the whole table, before any split or filter"
#: The step a flow starts on: the rows of the part, before any filter of the program.
_PART_STEP = "part"
#: The start of the step name a derived column records (``derive <into> (<kind>)``).
_DERIVE_STEP = "derive "
_SOURCE_FIELDS = (
    ("licence", "license"),
    ("citation", "citation"),
    ("doi", "doi"),
    ("address", "uri"),
    ("data_kind", "data_kind"),
    ("availability", "availability"),
    ("ethics", "ethics"),
)
_SAID_BY = {"confirmed": "researcher", "proposed": "agent"}


def row_counts(table_rows: int | None, parts: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The rows of the table and of each part of the split the dataset recorded, each with the
    population it counts. An empty reserve is not a count."""
    found: list[dict[str, Any]] = []
    if isinstance(table_rows, int) and table_rows > 0:
        found.append({"population": "table", "n": table_rows, "meaning": _TABLE_WORDS})
    for name, meaning in _PART_WORDS.items():
        n = parts.get(name)
        if isinstance(n, int) and not isinstance(n, bool) and (n > 0 or name != "reserve"):
            found.append({"population": name, "n": n, "meaning": meaning})
    return found


def flows_and_groups(
    figures: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[tuple[str, int]]], dict[str, tuple[str, list[tuple[str, int]]]]]:
    """From the figures of the evidence bundle: the row steps of each program, and the groups of
    each program's Table 1 with the exposure they split on."""
    flows: dict[str, list[tuple[str, int]]] = {}
    groups: dict[str, tuple[str, list[tuple[str, int]]]] = {}
    for figure in figures:
        data = figure.get("data") or {}
        if figure.get("chart_key") == "flow_diagram":
            for entry, steps in (data.get("programs") or {}).items():
                flows[entry] = [
                    (str(s["step"]), s["rows"]) for s in steps if isinstance(s.get("rows"), int)
                ]
        elif figure.get("chart_key") == "table_one":
            for table in (data.get("hypotheses") or {}).values():
                groups[table["experiment_id"]] = (
                    str(table["exposure"]),
                    [(str(g["label"]), g["n"]) for g in table["groups"]],
                )
    return flows, groups


def comparison_rows(
    entry: str,
    estimate: Mapping[str, Any],
    primary: bool,
    flows: Mapping[str, Sequence[tuple[str, int]]],
    groups: Mapping[str, tuple[str, Sequence[tuple[str, int]]]],
) -> dict[str, Any]:
    """The rows one estimate used, as its computation counted them, with the population in words.
    Groups are named only for the primary estimate and only when they add up to its count: a
    Table 1 that describes other rows is not the group count of this estimate. Empty when the
    computation recorded no count."""
    n = estimate.get("n_used")
    if not isinstance(n, int) or isinstance(n, bool):
        return {}
    steps = [name for name, _ in flows.get(entry, ()) if name != _PART_STEP]
    words = "rows of the confirmation part that stayed after the filters of the program"
    if steps:
        words += f" (steps: {_PART_STEP}, {', '.join(steps)})"
    found: dict[str, Any] = {"n_used": n, "n_population": words}
    exposure, split = groups.get(entry, ("", ()))
    if primary and split and sum(count for _, count in split) == n:
        found["n_by_group"] = [{"label": f"{exposure} = {label}", "n": c} for label, c in split]
    return found


def undefined_rows(figures: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """From the flow figure: for each program, the rows a derived column could not define (a zero
    divisor, a non-positive log), by the name of its step. A count under the disclosure floor
    stays the bound the computation released."""
    found: dict[str, dict[str, Any]] = {}
    for figure in figures:
        if figure.get("chart_key") != "flow_diagram":
            continue
        for entry, steps in ((figure.get("data") or {}).get("programs") or {}).items():
            for step in steps:
                name = str(step.get("step"))
                counts = step.get("missing")
                if name.startswith(_DERIVE_STEP) and isinstance(counts, Mapping) and counts:
                    found.setdefault(entry, {})[name] = next(iter(counts.values()))
    return found


def filter_steps(
    entries: Sequence[str],
    flows: Mapping[str, Sequence[tuple[str, int]]],
    undefined: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """The filters the programs of ``entries`` ran on the rows, in order, from the steps their
    computations recorded. No value is learned from the rows by a filter. A derived column adds
    ``rows_undefined``: the rows it could not define, which the complete-case step then drops."""
    found: list[dict[str, Any]] = []
    for entry in entries:
        for name, _ in flows.get(entry, ()):
            if name != _PART_STEP:
                step: dict[str, Any] = {
                    "step": f"{name} (program {entry})",
                    "fitted_on": "no value is learned from the rows",
                    "applied_on": "the confirmation part, before the estimate",
                }
                count = (undefined or {}).get(entry, {}).get(name)
                if count is not None:
                    step["rows_undefined"] = count
                found.append(step)
    return found


def _state_of(states: Mapping[str, Any], key: str) -> str:
    state = states.get(key)
    return (
        str(state) if state in ("confirmed", "proposed", "none_by_nature", "unknown") else "unknown"
    )


def _item(
    subject: str, scope: str, value: Any, state: str, said_by: str | None = None
) -> dict[str, Any]:
    return {
        "subject": subject,
        "scope": scope,
        "value": None if value in (None, "") else str(value),
        "state": state,
        "said_by": said_by or _SAID_BY.get(state, "nobody"),
    }


def timing_item(
    group: Mapping[str, Any],
    timeline: Mapping[str, Any] | None,
    known_range: str = "from {first} to {last}",
) -> dict[str, Any]:
    """When the columns of an input group became known, with who said it: confirmed only when
    the researcher or a document confirmed every column; proposed when each column has a reading
    that no one confirmed; unknown when one has none. A column with no time of its own that the
    researcher placed against another column (``measurement_timing``) has that placement, and so
    does a column whose own time only a proposal gives: the researcher's answer outranks it."""
    scope = str(group["group_id"])
    names = list(group.get("column_names") or [])
    claims = [((timeline or {}).get("columns") or {}).get(c) for c in names]
    placed = [
        _placements(timeline, c)
        if claim is None or claim.get("value") is None or claim.get("status") != "confirmed"
        else []
        for c, claim in zip(names, claims, strict=True)
    ]
    if not claims or any(
        (claim is None or claim.get("value") is None) and not found
        for claim, found in zip(claims, placed, strict=True)
    ):
        return _item("timing", scope, None, "unknown", "nobody")
    own = [c for c, found in zip(claims, placed, strict=True) if not found]
    relative = list(dict.fromkeys(p for found in placed for p in found))
    parts = []
    if own:
        tiers = [t for t in (timeline or {}).get("tiers") or [] if t in {c["value"] for c in own}]
        parts.append(
            tiers[0] if len(tiers) == 1 else known_range.format(first=tiers[0], last=tiers[-1])
        )
    value = "; ".join([*parts, *relative])
    state = "confirmed" if all(c["status"] == "confirmed" for c in own) else "proposed"
    sources = {c["source"] for c in own} | ({"researcher"} if relative else set())
    said = "agent" if "model" in sources else "document" if "document" in sources else "researcher"
    return _item("timing", scope, value, state, said)


def _placements(timeline: Mapping[str, Any] | None, column: str) -> list[str]:
    """The times the researcher gave ``column`` against another column, each as the words
    ``before <column>``, ``after <column>`` or ``concurrent <column>``."""
    reverse = {"before": "after", "after": "before", "concurrent": "concurrent"}
    found: list[str] = []
    for inquiry in (timeline or {}).get("measurement_timing") or []:
        reference, columns = inquiry.get("reference"), inquiry.get("columns") or {}
        pairs = (
            [(columns[column], reference)]
            if column in columns
            else [(c, other) for other, c in columns.items()]
            if column == reference
            else []
        )
        for claim, other in pairs:
            value = claim.get("value")
            if claim.get("source") == "researcher" and claim.get("status") == "confirmed" and value:
                value = value if column in columns else reverse.get(value)
                if value:
                    found.append(f"{value} {other}")
    return found


def timing_words(item: Mapping[str, Any]) -> str:
    """Why the timing of an input group is not stated as a record: no one said it, or the
    researcher has not confirmed what someone proposed."""
    if item["state"] == "unknown":
        return "no one stated when these columns became known"
    return f"not confirmed by the researcher; the {item['said_by']} proposed: {item['value']}"


def data_status(
    data: Sequence[Mapping[str, Any]],
    inputs: Sequence[Mapping[str, Any]],
    timeline: Mapping[str, Any] | None,
    not_established: str,
    known_range: str = "from {first} to {last}",
) -> list[dict[str, Any]]:
    """Licence, citation, address, access and ethics basis of each source and the timing of each
    input group, each with its state and who stands behind it, as the dataset and design stages
    recorded them. A value no one stated has state ``unknown`` and no value."""
    found: list[dict[str, Any]] = []
    for source in data:
        states = source.get("states") or {}
        for subject, field in _SOURCE_FIELDS:
            if subject in ("availability", "ethics") and subject not in states:
                continue  # only unpublished data has either
            value = source.get(field)
            state = _state_of(states, subject if subject in states else field)
            found.append(
                _item(
                    subject,
                    str(source["data_id"]),
                    None if value == not_established else value,
                    state,
                )
            )
    found += [timing_item(g, timeline, known_range) for g in inputs]
    return found


def _need(need: str, lacks: Sequence[str]) -> dict[str, Any]:
    return {
        "need": need,
        "status": "missing" if lacks else "met",
        "reason": "; ".join(lacks) if lacks else None,
    }


def readiness(
    package: Mapping[str, Any], dictionary: Sequence[Mapping[str, Any]], no_method: str
) -> list[dict[str, Any]]:
    """What a paper needs of the package and what it lacks, each with a plain reason. ``package``
    is the published package as a mapping; ``no_method`` is the words a method carries when none
    was recorded. A warning for the researcher and the writer, never a gate."""
    results = package["results"]
    comparisons = results["comparisons"]
    primary = [c for c in comparisons if c["role"] == "primary"]
    figures = package["figures"]
    kinds = {f.get("kind") for f in figures}
    status = (package.get("provenance") or {}).get("data_status") or []
    meanings = {d.get("column"): d.get("meaning") for d in dictionary}
    spec = package["protocol"]["specification"]
    columns = sorted(
        {c for g in spec["inputs"] for c in g.get("column_names") or []}
        | {c for c in (spec.get("outcome") or {}).get("source_columns") or []}
    )
    estimate_rows = [r for f in figures if f.get("kind") == "estimates" for r in f["rows"]]
    return [
        _need(
            "main estimate with its n and interval",
            [
                f"{c['comparison_id']} has no {what}"
                for c in primary
                for what, held in (
                    ("interval", c["ci_low"] is not None),
                    ("count of the rows it used", c.get("n_used") is not None),
                )
                if not held
            ]
            or ([] if primary else ["no primary estimate was computed"]),
        ),
        _need(
            "rows of each group of the main comparison",
            [
                f"{c['comparison_id']} has no count by group"
                for c in primary
                if not c.get("n_by_group")
            ],
        ),
        _need(
            "population of each count",
            [
                *([] if results.get("row_counts") else ["no count of the table or of the parts"]),
                *[
                    f"{c['comparison_id']} does not say which rows its count is of"
                    for c in primary
                    if not c.get("n_population")
                ],
            ],
        ),
        _need(
            "round label of each estimate in the figures",
            ["no figure of estimates"]
            if not estimate_rows
            else (
                ["an estimates figure has a row with no round"]
                if any("round" not in r for r in estimate_rows)
                else []
            ),
        ),
        _need(
            "method of each result",
            [
                f"{c['comparison_id']} has no method recorded"
                for c in comparisons
                if no_method in c["method"]
            ],
        ),
        _need(
            "figures for the result, the data and the robustness",
            [
                f"no figure for {what}"
                for what, held in (
                    ("the result", "estimates" in kinds),
                    ("the data", bool(kinds & {"distribution", "proportion", "flow", "balance"})),
                    ("the robustness", "sensitivity" in kinds),
                )
                if not held
            ],
        ),
        _need(
            "readable meaning of each column shown",
            [f"no meaning recorded for column {c}" for c in columns if not meanings.get(c)],
        ),
        _need(
            "the plan as written and the unit of analysis",
            [
                *(
                    []
                    if spec.get("document_artifact_id")
                    else ["no document of the plan is attached"]
                ),
                *([] if spec.get("units") else ["no unit of analysis is recorded"]),
            ],
        ),
        _need(
            "status of the facts about the data",
            [
                f"{i['subject']} of {i['scope']} is {i['state'].replace('_', ' ')}"
                + (f" (stated by the {i['said_by']})" if i["said_by"] != "nobody" else "")
                for i in status
                if i["state"] in ("proposed", "unknown")
            ]
            or ([] if status else ["the package holds no data status"]),
        ),
    ]
