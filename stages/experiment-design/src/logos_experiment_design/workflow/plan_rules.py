"""Code rules on the plan text: its numbers, its frozen decision rules, its resources.

Each function is pure and returns what it found; ``steps/common.py`` turns that into findings.
"""

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from logos_experiment_design.publication.experiment_index import ExperimentIndex
from logos_experiment_design.workflow.convergence import _matches, _norm, _sections

#: Sections whose numbers must come from a calculation or a source.
_NUMBER_SECTIONS = re.compile(
    r"decision[- ]rules?|stopping rules?|\bpower\b|sample[- ]size|precision|detectable|\bMDE\b",
    re.I,
)
#: Sections that hold decision rules, frozen once the first plan is written.
RULE_SECTIONS = re.compile(r"decision[- ]rules?|stopping rules?|failure rules?|falsification", re.I)
RULE_WORDS = re.compile(r"decision[- ]rules?|stopping rules?|failure rules?|falsification", re.I)
_ASSUMPTIONS = re.compile(r"assumption", re.I)
_IDENTIFIER = re.compile(r"\b[A-Za-z]{1,3}\d+[A-Za-z]?\b")
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+")
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(%?)")
_TRIVIAL = {0.0, 1.0}
# Percentile endpoints of 95% and 99% intervals follow from the declared level (alpha itself
# is a chosen value and must be declared).
_CONVENTIONAL = {2.5, 97.5, 0.5, 99.5, 0.025, 0.975}


def _parse(text: str) -> list[tuple[str, float, int, bool]]:
    """Each number as written: text, value, decimals, whether it is a percentage."""
    found = []
    for match in _NUMBER.finditer(text):
        written = match[1]
        decimals = len(written.split(".")[1]) if "." in written else 0
        found.append(
            (written + match[2], float(written.replace(",", "")), decimals, bool(match[2]))
        )
    return found


def _candidates(texts: Iterable[str], calculations: Sequence[Mapping[str, Any]]) -> set[float]:
    values: set[float] = set()
    for text in texts:
        for _, value, _, percent in _parse(text):
            values.add(value)
            if percent:  # "80%" supports 0.8 as well
                values.add(value / 100)
    for call in calculations:
        result = call.get("result", {})
        for key in ("power", "required_n_per_arm", "required_clusters_per_arm", "df", "mde"):
            if isinstance(result.get(key), int | float):
                values.add(float(result[key]))
        for key in ("ci_low", "ci_high"):
            if isinstance(result.get(key), int | float):
                values.add(float(result[key]))
        values.update(float(v) for v in result.get("adjusted") or [] if isinstance(v, int | float))
        values.update(
            float(v)
            for v in (result.get("normalized_inputs") or {}).values()
            if isinstance(v, int | float)
        )
    return values


def _supported(value: float, decimals: int, candidates: set[float]) -> bool:
    tolerance = 0.5 * 10**-decimals
    return any(
        abs(c - value) <= tolerance + 1e-12 or (decimals == 0 and math.ceil(c) == value)
        for c in candidates
    )


def _declared(plan: str) -> set[float]:
    """Numbers a plan declares as chosen: a line of an assumptions section that states the
    number with a justification (at least four words)."""
    found: set[float] = set()
    for path, bodies in _sections(plan).items():
        if not _ASSUMPTIONS.search(path.rsplit(" > ", 1)[-1]):
            continue
        for body in bodies:
            for line in body.splitlines():
                if line.lstrip().startswith("#") or len(line.split()) < 4:
                    continue
                for _, value, _, percent in _parse(_IDENTIFIER.sub(" ", line)):
                    found.add(value)
                    if percent:
                        found.add(value / 100)
    return found


def unmatched_numbers(
    plan: str,
    sources: Iterable[str],
    calculations: Sequence[Mapping[str, Any]],
    quantities: Iterable[str] = (),
) -> dict[str, list[str]]:
    """Numbers in the decision-rule, power and sample-size sections with no provenance.

    Provenance is one of: calculated (matches an accepted ``calculate`` result), source (a
    number a supplied source states) or chosen (declared with a justification in the plan's
    assumptions section). ``quantities`` are the values of the input hypotheses' typed quantities
    (any provenance, already justified upstream); a plan may reuse them without declaring them.
    Identifiers (H1, E2), list markers, the values 0 and 1 and interval percentile endpoints
    (2.5/97.5, 0.5/99.5) are exempt. Returns the unsupported numbers as written, under ``rule``
    (decision-rule sections) and ``other`` (power and sample-size sections).
    """
    candidates = _candidates([*sources, *quantities], calculations) | _declared(plan)
    missing: dict[str, dict[str, None]] = {"rule": {}, "other": {}}
    for path, bodies in _sections(plan).items():
        head = path.rsplit(" > ", 1)[-1]
        if not _NUMBER_SECTIONS.search(head):
            continue
        group = "rule" if RULE_SECTIONS.search(head) else "other"
        for body in bodies:
            for line in body.splitlines():
                if line.lstrip().startswith("#"):
                    continue
                cleaned = _IDENTIFIER.sub(" ", _LIST_MARKER.sub("", line))
                for written, value, decimals, percent in _parse(cleaned):
                    if value in _TRIVIAL or value in _CONVENTIONAL:
                        continue
                    if not _supported(value, decimals, candidates) and not (
                        percent and _supported(value / 100, decimals + 2, candidates)
                    ):
                        missing[group].setdefault(written)
    return {key: list(found) for key, found in missing.items()}


def changed_rules(old_plan: str, new_plan: str) -> list[str]:
    """Decision-rule sections of the old plan that the new plan changed or removed."""
    old, new = _sections(old_plan), _sections(new_plan)
    return [
        path
        for path, bodies in old.items()
        if RULE_SECTIONS.search(path.rsplit(" > ", 1)[-1])
        and [_norm(b) for b in bodies] != [_norm(b) for b in new.get(path, [])]
    ]


def unanswered_rule_changes(
    paths: Sequence[str],
    findings: Sequence[Mapping[str, Any]],
    responses: Sequence[Mapping[str, Any]],
) -> list[str]:
    """The changed rule sections that no ``fixed`` revision response accounts for.

    A response accounts for a section when its objection is anchored at that section or speaks
    of a decision rule.
    """
    fixed = {r.get("finding_id") for r in responses if r.get("outcome") == "fixed"}
    answered = [f for f in findings if f.get("finding_id") in fixed]
    return [
        path
        for path in paths
        if not any(
            (f.get("anchor") and _matches(str(f["anchor"]), {path}))
            or RULE_WORDS.search(f"{f.get('anchor', '')} {f.get('issue', '')}")
            for f in answered
        )
    ]


VALIDITY_SECTION = re.compile(r"threats? to validity", re.I)
VALIDITY_LENSES = {
    "benchmark choice": re.compile(r"benchmark|task selection", re.I),
    "data leakage": re.compile(r"leak|contamination", re.I),
    "metric validity": re.compile(r"metric", re.I),
    "selective reporting": re.compile(r"post-hoc|selective|cherry|best seed", re.I),
}


#: The threats of a statistical analysis plan (data role "analysis").
ANALYSIS_VALIDITY_LENSES = {
    "confounding": re.compile(r"confound", re.I),
    "selection and non-response": re.compile(r"selection|non-?response", re.I),
    "measurement validity": re.compile(r"measurement|construct validity", re.I),
    "small cells": re.compile(r"small cell|sparse|min(?:imum)? cell", re.I),
    "selective reporting": re.compile(r"post-hoc|selective|cherry|forking", re.I),
}


def uncovered_validity_lenses(plan: str, *, analysis: bool = False) -> list[str]:
    """The validity lenses the plan's Threats to validity section does not mention."""
    lenses = ANALYSIS_VALIDITY_LENSES if analysis else VALIDITY_LENSES
    text = "\n".join(
        body
        for path, bodies in _sections(plan).items()
        if VALIDITY_SECTION.search(path.rsplit(" > ", 1)[-1])
        for body in bodies
    )
    return [lens for lens, pattern in lenses.items() if not pattern.search(text)]


def _words(text: str) -> str:
    return " ".join(re.sub(r"[\W_]+", " ", text.casefold()).split())


def unapproved_resources(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[str]:
    """Datasets and baselines the index names that are not a listed resource, by id or name."""
    known = {
        _words(str(value))
        for resource in resources.get("resources", [])
        if resource.get("status") != "not_found"
        for value in (
            resource.get("resource_id"),
            resource.get("name"),
            resource.get("hf_repo_id"),
            resource.get("package"),
        )
        if value
    }
    known.discard("")

    def approved(name: str) -> bool:
        wanted = _words(name)
        return any(
            wanted == k or (len(wanted) >= 3 and len(k) >= 3 and (wanted in k or k in wanted))
            for k in known
        )

    named = dict.fromkeys(
        n for e in index.experiments for n in (*e.datasets, *e.baselines) if _words(n)
    )
    return [n for n in named if not approved(n)]
