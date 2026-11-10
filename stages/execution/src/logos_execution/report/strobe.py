"""The coverage of the STROBE checklist by the records of a result package.

STROBE is the 22-item checklist for reports of observational studies (von Elm et al., "The
Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) statement", BMJ
2007; 335:806-808). RECORD is its extension for studies on routinely collected health data
(Benchmark et al., "The REporting of studies Conducted using Observational Routinely-collected
health Data (RECORD) statement", PLoS Med 2015; 12(10):e1001885), with 13 items. Logos reads
tables that already exist, so both lists are checked.

An item is covered only when a stored record answers it: each item names the paths of the records
that would, and the first path that holds a value is the record the item points at. An item that
no record answers is missing, with the reason. Nothing is judged from text; a record either holds
a value or it does not.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

_NOT_PROVIDED = "not provided"


class _Item(NamedTuple):
    checklist: str
    item: str
    label: str
    #: Paths of the records that answer the item. A path is dotted; ``name[*]`` visits each
    #: element of a list; ``~text`` at the end keeps only values that contain the text.
    paths: tuple[str, ...]
    #: Why no record answers the item when the paths find nothing.
    gap: str


_PAPER = "the paper states it; the package holds no record of it"

_ITEMS: tuple[_Item, ...] = (
    _Item("STROBE", "1", "design in the title", ("protocol.specification.title",), "no title"),
    _Item(
        "STROBE",
        "2",
        "background and rationale",
        ("protocol.specification.prior_knowledge",),
        "the plan records no prior knowledge",
    ),
    _Item(
        "STROBE",
        "3",
        "objectives and hypotheses",
        ("protocol.specification.hypotheses",),
        "the plan holds no hypothesis",
    ),
    _Item(
        "STROBE",
        "4",
        "study design",
        ("protocol.specification.classification.methods",),
        "the plan names no design",
    ),
    _Item(
        "STROBE",
        "5",
        "setting, locations and dates",
        ("provenance.data[*].uri",),
        "no data source is recorded",
    ),
    _Item(
        "STROBE",
        "6",
        "participants and eligibility",
        ("protocol.specification.exclusion_rule",),
        "the plan records no eligibility rule",
    ),
    _Item(
        "STROBE",
        "7",
        "outcomes, exposures and confounders",
        ("protocol.specification.metrics", "protocol.specification.treatments"),
        "the plan records no variable",
    ),
    _Item(
        "STROBE",
        "8",
        "data sources and measurement",
        ("provenance.data[*].sha256",),
        "no data source is recorded",
    ),
    _Item(
        "STROBE",
        "9",
        "efforts to address bias",
        (
            "design.randomization.splits",
            "results.confounding_sensitivity",
            "results.checks",
        ),
        "no split, sensitivity or check is recorded",
    ),
    _Item(
        "STROBE",
        "10",
        "study size",
        ("provenance.data[*].rows",),
        "no row count is recorded",
    ),
    _Item(
        "STROBE",
        "11",
        "quantitative variables and their units",
        ("protocol.specification.metrics[*].unit",),
        "no unit is recorded",
    ),
    _Item(
        "STROBE",
        "12",
        "statistical methods",
        ("protocol.specification.analyses[*].method",),
        "the plan names no method",
    ),
    _Item(
        "STROBE",
        "13",
        "participants at each step",
        ("results.descriptives[*].descriptive_id~-step-",),
        "no row count of a step is recorded",
    ),
    _Item(
        "STROBE",
        "14",
        "descriptive data",
        ("results.descriptives[*].descriptive_id~table-one",),
        "no table of the groups is recorded",
    ),
    _Item(
        "STROBE",
        "15",
        "outcome data",
        ("results.observations",),
        "no observation is recorded",
    ),
    _Item(
        "STROBE",
        "16",
        "main results with intervals",
        ("results.comparisons[*].ci_low",),
        "no estimate with an interval is recorded",
    ),
    _Item(
        "STROBE",
        "17",
        "other analyses",
        ("results.added_analyses", "results.comparisons[*].role~robustness"),
        "no robustness or added analysis is recorded",
    ),
    _Item(
        "STROBE",
        "18",
        "key results",
        ("results.verdicts",),
        "no verdict is recorded",
    ),
    _Item(
        "STROBE",
        "19",
        "limitations",
        ("results.flags", "quality.assurance.conditions"),
        "no flag or limit of the data is recorded",
    ),
    _Item(
        "STROBE",
        "20",
        "interpretation",
        ("protocol.specification.decision_rule",),
        "the plan records no decision rule",
    ),
    _Item("STROBE", "21", "generalisability", (), _PAPER),
    _Item("STROBE", "22", "funding", (), _PAPER),
    _Item(
        "RECORD",
        "R1.1",
        "type of data",
        ("provenance.data[*].name",),
        "no data source is recorded",
    ),
    _Item("RECORD", "R1.2", "geographic region and time frame", (), _PAPER),
    _Item(
        "RECORD",
        "R1.3",
        "linkage of databases",
        ("snapshot.source_roles",),
        "the dataset snapshot records no role of a source",
    ),
    _Item(
        "RECORD",
        "R6.1",
        "codes or algorithms that select the population",
        ("plan.hypotheses[*].program.population",),
        "no population rule is recorded",
    ),
    _Item("RECORD", "R6.2", "validation of the codes or algorithms", (), _PAPER),
    _Item("RECORD", "R6.3", "flow of a linkage", (), _PAPER),
    _Item(
        "RECORD",
        "R7.1",
        "codes or algorithms for exposures, outcomes and confounders",
        ("provenance.code[*].sha256",),
        "no program digest is recorded",
    ),
    _Item(
        "RECORD",
        "R12.1",
        "extent of access to the database population",
        ("provenance.data[*].rows",),
        "no row count is recorded",
    ),
    _Item(
        "RECORD",
        "R12.2",
        "data cleaning",
        ("snapshot.cleaning_recipe",),
        "the dataset snapshot holds no cleaning recipe",
    ),
    _Item(
        "RECORD",
        "R12.3",
        "linkage methods",
        ("snapshot.source_roles",),
        "the dataset snapshot records no role of a source",
    ),
    _Item(
        "RECORD",
        "R13.1",
        "flow diagram of the selection",
        ("figures[*].chart_key~flow_diagram",),
        "no flow diagram is recorded",
    ),
    _Item(
        "RECORD",
        "R19.1",
        "limits from data quality",
        ("snapshot.findings", "snapshot.data_checks"),
        "the dataset snapshot records no data-quality limit",
    ),
    _Item(
        "RECORD",
        "R22.1",
        "availability of the protocol, the data and the code",
        ("protocol.lock.ees_sha256", "provenance.code[*].sha256"),
        "no lock or program digest is recorded",
    ),
)


def _filled(value: Any) -> bool:
    return value not in (None, "", [], {}, _NOT_PROVIDED)


def _walk(node: Any, tokens: Sequence[str], where: str) -> Iterator[tuple[str, Any]]:
    """Every (concrete path, value) the tokens reach from ``node``."""
    if not tokens:
        yield where, node
        return
    name, rest = tokens[0], tokens[1:]
    wildcard = name.endswith("[*]")
    index = None
    if not wildcard and name.endswith("]"):
        name, _, digits = name[:-1].partition("[")
        index = int(digits)
    key = name[:-3] if wildcard else name
    if not isinstance(node, Mapping) or key not in node:
        return
    child = node[key]
    at = f"{where}.{key}" if where else key
    if wildcard:
        for i, element in enumerate(child if isinstance(child, list) else []):
            yield from _walk(element, rest, f"{at}[{i}]")
    elif index is not None:
        if isinstance(child, list) and index < len(child):
            yield from _walk(child[index], rest, f"{at}[{index}]")
    else:
        yield from _walk(child, rest, at)


def _record(records: Mapping[str, Any], spec: str) -> str | None:
    """The concrete path of the first record the path ``spec`` reaches with a value."""
    path, _, needle = spec.partition("~")
    for where, value in _walk(records, path.split("."), ""):
        if _filled(value) and (not needle or needle in str(value)):
            return where
    return None


def strobe_coverage(
    package: Mapping[str, Any],
    plan: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> dict[str, list[dict[str, str]]]:
    """The items of STROBE and RECORD that a stored record covers, and those it does not.

    ``package`` is the result package as a mapping (its ``quality`` block has no coverage yet, which
    this function adds), ``plan`` the analysis plan and ``snapshot`` the dataset snapshot, both as
    mappings. Their records are reached as ``plan.`` and ``snapshot.`` paths."""
    records = {**package, "plan": plan, "snapshot": snapshot}
    covered: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []
    for item in _ITEMS:
        found = next((r for r in (_record(records, p) for p in item.paths) if r), None)
        head = {"checklist": item.checklist, "item": item.item, "label": item.label}
        if found:
            covered.append({**head, "record": found})
        else:
            missing.append({**head, "reason": item.gap})
    return {"covered": covered, "missing": missing}
