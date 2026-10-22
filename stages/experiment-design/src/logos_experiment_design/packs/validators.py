"""Deterministic checks on declared experiment metadata, without editing the plan."""

import re
from collections.abc import Callable, Mapping
from typing import Any, Literal

from logos_contract.artifacts import DataCard, Variable

from logos_experiment_design.contracts import Finding, WorkflowError
from logos_experiment_design.packs import Pack
from logos_experiment_design.publication.experiment_index import ExperimentIndex, IndexedExperiment

Validator = Callable[[ExperimentIndex, Mapping[str, Any]], list[Finding]]


def _finding(
    rule: str,
    identifier: str,
    category: str,
    issue: str,
    suggestion: str,
    kind: Literal["fix", "needs_evidence"] = "fix",
    severity: Literal["MAJOR", "MINOR"] = "MAJOR",
    anchor: str | None = None,
) -> Finding:
    return Finding(
        kind=kind,
        id=f"{rule}-{identifier}",
        severity=severity,
        category=category,
        anchor=f"Experiment {identifier}" if anchor is None else anchor,
        issue=issue,
        consequence="The declared design leaves a material validity or reproducibility gap.",
        suggestion=suggestion,
    )


def seed_policy(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    return [
        _finding(
            "seed",
            e.experiment_id,
            "reproducibility",
            "Fewer than three seeds declared.",
            "Specify at least three seeds and how seed variability will be analyzed.",
        )
        for e in index.experiments
        if e.type in {"comparative_benchmark", "ablation"} and (e.seeds is None or e.seeds < 3)
    ]


def equal_compute(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    return [
        _finding(
            "compute",
            e.experiment_id,
            "control",
            "Comparable compute budget is unspecified.",
            "Declare and enforce equal compute budgets for the baselines.",
        )
        for e in index.experiments
        if len(e.baselines) >= 2 and e.compute_budget is None
    ]


def split_overlap(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    # Resources are not experiments: these findings anchor on the whole plan (anchor "").
    findings = []
    no_test = []
    for position, resource in enumerate(resources.get("resources", [])):
        if resource.get("kind") != "dataset":
            continue
        splits = resource.get("splits") or []
        name = resource.get("name") or str(position)
        if len(splits) != len(set(splits)):
            findings.append(
                _finding(
                    "split",
                    str(position),
                    "leakage",
                    f"Split names of {name} overlap.",
                    "Declare distinct train/validation/test splits and verify "
                    "sample-level separation.",
                    anchor="",
                )
            )
        elif "test" not in splits:
            no_test.append(name)
    if no_test:
        # A missing test split is a question, not leakage: BEIR-style hub datasets keep their
        # relevance judgments in a separate repo (live run 3, 2026-10-20), and a revision
        # cannot add a split to a card. One finding for all of them (live run 9 had six).
        findings.append(
            _finding(
                "split",
                "test",
                "leakage",
                "These datasets declare no test split: " + ", ".join(no_test) + ".",
                "State the splits: which data the evaluation uses (a test split, separate "
                "relevance judgments or held-out data) and how it is kept apart from tuning.",
                "needs_evidence",
                "MINOR",
                anchor="",
            )
        )
    return findings


def benchmark_contamination(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    high_risk = any(
        resource.get("kind") == "benchmark" and resource.get("contamination_risk") == "high"
        for resource in resources.get("resources", [])
    )
    return [
        _finding(
            "contamination",
            e.experiment_id,
            "leakage",
            "High-risk benchmark lacks a control.",
            "Specify a contamination control and disclose the remaining risk.",
        )
        for e in index.experiments
        if high_risk and not any("contamination" in control.casefold() for control in e.controls)
    ]


#: Words that show a declared control handles flaky tests (reruns are how flakiness is detected).
_FLAKY_WORDS = ("flak", "rerun", "re-run")  # "flak" covers flaky and flakiness


def flaky_tests(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    return [
        _finding(
            "flaky",
            e.experiment_id,
            "control",
            "Flaky-test handling is unspecified.",
            "Declare flaky-test detection, reruns and exclusion rules before evaluation, as a "
            "named control (for example 'Flaky-test control: three clean reruns; a failure "
            "that does not reproduce is excluded').",
        )
        for e in index.experiments
        if not any(w in control.casefold() for control in e.controls for w in _FLAKY_WORDS)
    ]


def project_diversity(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    """At least two distinct sources (hub repo, URL or name) among the dataset and benchmark
    resources; one source cannot show that a result holds across projects."""
    sources = {
        resource.get("hf_repo_id") or resource.get("source_url") or resource.get("name")
        for resource in resources.get("resources", [])
        if resource.get("kind") in {"dataset", "benchmark"}
    }
    if not sources or len(sources) >= 2:
        return []
    return [
        _finding(
            "projects",
            "all",
            "reproducibility",
            "Only one dataset or benchmark source is approved, so project diversity is not shown.",
            "Identify at least two independent projects and disclose their selection.",
            "needs_evidence",
        )
    ]


# -- data role "analysis": the data card arrives as resources["data_card"], the plan text as
# resources["plan"]. Without a card these checks have nothing to compare with and find nothing.


def _card(resources: Mapping[str, Any]) -> DataCard | None:
    card = resources.get("data_card")
    return card if isinstance(card, DataCard) else None


def _anchor(e: IndexedExperiment) -> str:
    return e.plan_section.lstrip("#").strip() or f"Experiment {e.experiment_id}"


def _used(card: DataCard, e: IndexedExperiment) -> list[Variable]:
    names = dict.fromkeys([*e.outcome, *e.exposure, *e.covariates])
    return [v for name in names if (v := card.variable(name)) is not None]


def variables_exist(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    card = _card(resources)
    if card is None:
        return []
    findings = []
    for e in index.experiments:
        names = dict.fromkeys([*e.outcome, *e.exposure, *e.covariates])
        unknown = [name for name in names if card.variable(name) is None]
        if unknown:
            findings.append(
                _finding(
                    "variables",
                    e.experiment_id,
                    "variable_validity",
                    "These variables are not in the data card: " + ", ".join(unknown) + ".",
                    "Name only variables of the data card, exactly as the card spells them.",
                    anchor=_anchor(e),
                )
            )
        absent = [
            role for role, found in (("outcome", e.outcome), ("exposure", e.exposure)) if not found
        ]
        if absent:
            findings.append(
                _finding(
                    "variables-roles",
                    e.experiment_id,
                    "variable_validity",
                    "The analysis names no " + " and no ".join(absent) + " variable.",
                    "State the outcome and the exposure of the analysis as data card variables.",
                    anchor=_anchor(e),
                )
            )
    return findings


#: Test keywords: a regex over the lower-cased test text. Specific phrases come first and are
#: removed from the text once found, so "ordinal logistic regression" does not count as "logistic".
_TESTS: dict[str, str] = {
    "ordinal regression": r"ordinal (?:logistic|regression)",
    "multinomial": r"multinomial(?: logistic| regression)*",
    "linear regression": r"linear regression",
    "wilcoxon rank-sum": r"wilcoxon rank[- ]sum",
    "t-test": r"\bt[- ]?test",
    "welch": r"welch",
    "anova": r"anova",
    "mann-whitney": r"mann[- ]whitney",
    "kruskal": r"kruskal",
    "spearman": r"spearman",
    "pearson": r"pearson",
    "chi-square": r"chi[- ]?squared?",
    # "Fisher z" (a correlation transform) is not Fisher's exact test.
    "fisher": r"fisher(?:'s)?\s+exact|exact\s+test",
    "logistic": r"logistic",
    "two-proportion": r"two[- ]proportion",
    "mcnemar": r"mcnemar",
}
_FITS: dict[str, frozenset[str]] = {
    "scale": frozenset(
        {
            "t-test",
            "welch",
            "anova",
            "linear regression",
            "mann-whitney",
            "kruskal",
            "spearman",
            "pearson",
        }
    ),
    "ordinal": frozenset(
        {
            "mann-whitney",
            "wilcoxon rank-sum",
            "kruskal",
            "spearman",
            "ordinal regression",
            "chi-square",
        }
    ),
    "nominal, 2 levels": frozenset(
        {"chi-square", "fisher", "logistic", "two-proportion", "mcnemar"}
    ),
    "nominal": frozenset({"chi-square", "multinomial"}),
}


def _fit_key(variable: Variable) -> str:
    if variable.measure != "nominal":
        return variable.measure
    listed = [level for level in variable.values if not level.missing]
    return "nominal, 2 levels" if len(listed) == 2 else "nominal"


def _named_tests(text: str) -> set[str]:
    text, found = text.casefold(), set()
    for name, pattern in _TESTS.items():
        if re.search(pattern, text):
            found.add(name)
            text = re.sub(pattern, " ", text)
    return found


def measure_fit(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    card = _card(resources)
    if card is None:
        return []
    findings = []
    for e in index.experiments:
        named = _named_tests(e.test or "")
        problems = []
        for name in e.outcome:
            variable = card.variable(name)
            if variable is None:
                continue
            wrong = sorted(named - _FITS[_fit_key(variable)])
            if wrong:
                problems.append(f"{', '.join(wrong)} for {name} ({_fit_key(variable)})")
        if problems:
            findings.append(
                _finding(
                    "measure",
                    e.experiment_id,
                    "measurement_level",
                    "The test does not fit the measurement level of the outcome: "
                    + "; ".join(problems)
                    + ".",
                    "Choose a test that fits the outcome's measurement level, or state the "
                    "coding that makes the test valid.",
                    severity="MINOR",
                    anchor=_anchor(e),
                )
            )
    return findings


_PRECISION = re.compile(r"mde|precision|detectable", re.I)


def _precision_check(e: IndexedExperiment) -> bool:
    """An exploration-rows experiment that only sizes precision or the detectable effect: the
    plan allows exploration rows for the MDE assumptions."""
    return e.rows == "exploration" and bool(
        _PRECISION.search(" ".join([e.experiment_id, e.plan_section, e.test or "", *e.metrics]))
    )


def missing_plan(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    card = _card(resources)
    if card is None:
        return []
    findings = []
    for e in index.experiments:
        if _precision_check(e):
            continue
        gaps = [v.name for v in _used(card, e) if v.summary.n_missing > 0]
        if gaps and not (e.missing_data or "").strip():
            findings.append(
                _finding(
                    "missing",
                    e.experiment_id,
                    "missing_data",
                    f"No missing-data handling is declared for {e.experiment_id}, but these "
                    "variables have missing values: " + ", ".join(gaps) + ".",
                    "State how missing values are handled, its assumption and a sensitivity "
                    "analysis.",
                    severity="MINOR",
                    anchor=_anchor(e),
                )
            )
    return findings


def split_discipline(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    card = _card(resources)
    if card is None or card.split is None:
        return []
    return [
        _finding(
            "split",
            e.experiment_id,
            "split_discipline",
            f"The data card records a split, but {e.experiment_id} does not run on the "
            "confirmation rows only.",
            "Run the confirmatory analysis once on the confirmation rows; label any analysis of "
            "the exploration rows as exploratory.",
            severity="MINOR",
            anchor=_anchor(e),
        )
        for e in index.experiments
        if e.rows != "confirmation" and not _precision_check(e)
    ]


_RESAMPLING = re.compile(r"bootstrap|permutation|simulat|resampl", re.I)


def resampling_seed(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    return [
        _finding(
            "resampling",
            e.experiment_id,
            "reproducibility",
            f"{e.experiment_id} uses a random procedure ({e.test}) but declares no seed.",
            "State the seed, so the resampling or simulation can be reproduced exactly.",
            severity="MINOR",
            anchor=_anchor(e),
        )
        for e in index.experiments
        if e.seeds is None and _RESAMPLING.search(e.test or "")
    ]


_NEAR = 250  # characters around a variable name that count as "near"
_REMEDY = re.compile(r"merg|exclud", re.I)


def _handled(plan: str, name: str) -> bool:
    return any(
        _REMEDY.search(plan[max(0, m.start() - _NEAR) : m.end() + _NEAR])
        for m in re.finditer(re.escape(name), plan, re.I)
    )


def small_cells(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    card = _card(resources)
    if card is None:
        return []
    plan = str(resources.get("plan", ""))
    findings = []
    for e in index.experiments:
        sparse = [
            v.name
            for name in dict.fromkeys(e.exposure)
            if (v := card.variable(name)) is not None
            and v.measure in {"nominal", "ordinal"}
            and any(level.count is None and not level.missing for level in v.values)
            and not _handled(plan, v.name)
        ]
        if sparse:
            findings.append(
                _finding(
                    "cells",
                    e.experiment_id,
                    "small_cells",
                    "These exposures have levels with fewer rows than the minimum cell, and the "
                    "plan does not merge or exclude them: " + ", ".join(sparse) + ".",
                    "Write the rule that merges or excludes the sparse levels before analysis.",
                    severity="MINOR",
                    anchor=_anchor(e),
                )
            )
    return findings


VALIDATORS: dict[str, Validator] = {
    "seed_policy": seed_policy,
    "equal_compute": equal_compute,
    "split_overlap": split_overlap,
    "benchmark_contamination": benchmark_contamination,
    "flaky_tests": flaky_tests,
    "project_diversity": project_diversity,
    "variables_exist": variables_exist,
    "measure_fit": measure_fit,
    "missing_plan": missing_plan,
    "split_discipline": split_discipline,
    "small_cells": small_cells,
    "resampling_seed": resampling_seed,
}


def run(pack: Pack, index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    findings = []
    for name in pack.validators:
        if name not in VALIDATORS:
            raise WorkflowError(f"Unknown pack validator {name!r}")
        findings.extend(VALIDATORS[name](index, resources))
    return findings
