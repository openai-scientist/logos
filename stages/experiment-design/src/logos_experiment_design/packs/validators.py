"""Deterministic checks on declared experiment metadata, without editing the plan."""

import math
import re
from collections.abc import Callable, Mapping
from typing import Any, Literal

from logos_contract.artifacts import SURVEY_FAMILIES, AnalysisFamily, DataCard, Variable

from logos_experiment_design.contracts import CalculationRequest, Finding, WorkflowError
from logos_experiment_design.packs import Pack
from logos_experiment_design.publication.experiment_index import ExperimentIndex, IndexedExperiment
from logos_experiment_design.publication.spec_table import HEADING
from logos_experiment_design.science.detectable import calculate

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
        # relevance judgments in a separate repo (seen in a real run), and a revision
        # cannot add a split to a card. One finding for all of them (a real run had six).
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


_FITS: dict[str, frozenset[AnalysisFamily]] = {
    "scale": frozenset(
        AnalysisFamily(name)
        for name in (
            "mean_difference",
            "rank_difference",
            "anova",
            "kruskal",
            "linear_regression",
            "pearson",
            "spearman",
        )
    ),
    "ordinal": frozenset(
        AnalysisFamily(name)
        for name in (
            "rank_difference",
            "kruskal",
            "spearman",
            "ordinal_regression",
            "chi_square",
        )
    ),
    "nominal, 2 levels": frozenset(
        AnalysisFamily(name)
        for name in (
            "chi_square",
            "fisher_exact",
            "logistic_regression",
            "two_proportion",
            "mcnemar",
        )
    ),
    "nominal": frozenset(AnalysisFamily(name) for name in ("chi_square", "multinomial_regression")),
}


def _fit_key(variable: Variable) -> str:
    if variable.measure != "nominal":
        return variable.measure
    listed = [level for level in variable.values if not level.missing]
    return "nominal, 2 levels" if len(listed) == 2 else "nominal"


# The families that take a scale exposure; every other family compares groups.
_SCALE_EXPOSURE_FAMILIES = frozenset(
    AnalysisFamily(name)
    for name in (
        "pearson",
        "spearman",
        "linear_regression",
        "logistic_regression",
        "ordinal_regression",
        "multinomial_regression",
    )
)


def is_agent_row(e: IndexedExperiment) -> bool:
    """An analysis with no registry family and a method stated in words: sealed agent code
    computes it."""
    return e.type == "analysis" and e.family is None and bool((e.method or "").strip())


def _registry_fit(card: DataCard, e: IndexedExperiment) -> list[AnalysisFamily]:
    """The registry families that fit the one outcome and the one exposure of ``e``; empty when
    either is recoded, unknown or not single."""
    recoded = {name for t in e.transforms for name in t.variables}
    if len(e.outcome) != 1 or len(e.exposure) != 1 or recoded & {*e.outcome, *e.exposure}:
        return []
    outcome, exposure = card.variable(e.outcome[0]), card.variable(e.exposure[0])
    if outcome is None or exposure is None:
        return []
    fits = _FITS[_fit_key(outcome)]
    if exposure.measure == "scale":
        return sorted(fits & _SCALE_EXPOSURE_FAMILIES, key=lambda f: f.value)
    return sorted(fits - {AnalysisFamily.pearson, AnalysisFamily.spearman}, key=lambda f: f.value)


def _agent_findings(e: IndexedExperiment, card: DataCard | None) -> list[Finding]:
    findings = []
    if not (e.metric or "").strip():
        findings.append(
            _finding(
                "agent-metric",
                e.experiment_id,
                "measurement_level",
                f"{e.experiment_id} states its method in words but names no metric.",
                "Name the metric the analysis reports, for example a mean difference or an odds "
                "ratio.",
                anchor=_anchor(e),
            )
        )
    if e.role is None:
        findings.append(
            _finding(
                "agent-role",
                e.experiment_id,
                "measurement_level",
                f"{e.experiment_id} states its method in words but has no role.",
                "Set the role to primary, secondary or exploratory.",
                anchor=_anchor(e),
            )
        )
    fits = [] if card is None else _registry_fit(card, e)
    if fits:
        findings.append(
            _finding(
                "agent-fit",
                e.experiment_id,
                "measurement_level",
                f"{e.experiment_id} states its method in words, but the registry has families "
                "that fit its outcome and exposure: " + ", ".join(f.value for f in fits) + ".",
                "Name one of these families; a method in words is only for an analysis no "
                "family fits.",
                anchor=_anchor(e),
            )
        )
    return findings


def measure_fit(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    card = _card(resources)
    findings = []
    for e in index.experiments:
        if e.type != "analysis":
            continue
        if is_agent_row(e):
            findings.extend(_agent_findings(e, card))
            continue
        if e.family is None:
            findings.append(
                _finding(
                    "family",
                    e.experiment_id,
                    "measurement_level",
                    f"{e.experiment_id} names no analysis family and states no method.",
                    "Name one family from the list, or state the method in words when no family "
                    "fits.",
                    anchor=_anchor(e),
                )
            )
            continue
        if card is None:
            continue
        # A transformed outcome is recoded before the analysis: its card level no longer applies.
        recoded = {name for t in e.transforms for name in t.variables}
        problems = []
        for name in e.outcome:
            variable = None if name in recoded else card.variable(name)
            if variable is not None and e.family not in _FITS[_fit_key(variable)]:
                problems.append(f"{e.family.value} for {name} ({_fit_key(variable)})")
        if problems:
            findings.append(
                _finding(
                    "measure",
                    e.experiment_id,
                    "measurement_level",
                    "The analysis family does not fit the measurement level of the outcome: "
                    + "; ".join(problems)
                    + ".",
                    "Choose a family that fits the outcome's measurement level, or state the "
                    "coding that makes the family valid.",
                    anchor=_anchor(e),
                )
            )
    return findings


#: Families whose two-level outcome needs the level counted as the event.
_EVENT_FAMILIES = frozenset(
    AnalysisFamily(name)
    for name in ("logistic_regression", "two_proportion", "fisher_exact", "mcnemar")
)


def _listed(variable: Variable) -> list[str]:
    return [level.value for level in variable.values if not level.missing]


# Their effect size has no sign, so no level is the one the effect is measured against.
_UNSIGNED_FAMILIES = frozenset(
    AnalysisFamily(name) for name in ("anova", "kruskal", "chi_square", "multinomial_regression")
)


def levels_named(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    card = _card(resources)
    if card is None:
        return []
    findings = []
    for e in index.experiments:
        if e.type != "analysis" or e.role != "primary":
            continue
        # A recoded variable is no longer the card's variable: its card levels do not apply.
        recoded = {name for t in e.transforms for name in t.variables}
        problems = []
        exposure = next(
            (
                v
                for name in e.exposure
                if name not in recoded
                and (v := card.variable(name)) is not None
                and v.measure != "scale"
                and len(_listed(v)) == 2
            ),
            None,
        )
        if exposure is not None and e.family not in _UNSIGNED_FAMILIES:
            if e.reference_level is None:
                problems.append(f"no reference_level for the exposure {exposure.name}")
            elif e.reference_level not in _listed(exposure):
                problems.append(
                    f"reference_level {e.reference_level!r} is not a listed value of "
                    f"{exposure.name} ({', '.join(_listed(exposure))})"
                )
        if e.family in _EVENT_FAMILIES:
            if e.event_level is None:
                problems.append("no event_level for the outcome")
            else:
                for name in e.outcome:
                    variable = None if name in recoded else card.variable(name)
                    if variable is not None and e.event_level not in _listed(variable):
                        problems.append(
                            f"event_level {e.event_level!r} is not a listed value of "
                            f"{name} ({', '.join(_listed(variable))})"
                        )
        if problems:
            findings.append(
                _finding(
                    "levels",
                    e.experiment_id,
                    "measurement_level",
                    "The primary analysis does not name its contrast: " + "; ".join(problems) + ".",
                    "Set reference_level to the level the effect is measured against and "
                    "event_level to the level counted as the event, each copied exactly as the "
                    "data card lists it.",
                    anchor=_anchor(e),
                )
            )
    return findings


def signed_effect(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    """A directional prediction needs a family whose effect has a sign, and a McNemar analysis
    names its two paired measures so the sign has a meaning."""
    known = _hypotheses(resources)
    findings = []
    for e in index.experiments:
        if e.type != "analysis":
            continue
        directional = e.role == "primary" and any(
            known.get(h, {}).get("prediction") in ("> 0", "< 0") for h in e.hypothesis_ids
        )
        if directional and e.family in _UNSIGNED_FAMILIES:
            findings.append(
                _finding(
                    "sign",
                    e.experiment_id,
                    "measurement_level",
                    f"The hypothesis predicts a direction, but {e.experiment_id} uses "
                    f"{e.family.value}, whose effect has no sign.",
                    "Choose a family with a signed effect (for example two_proportion, "
                    "logistic_regression, mean_difference) or state the prediction as != 0.",
                    anchor=_anchor(e),
                )
            )
        if e.family is AnalysisFamily.mcnemar and len(e.outcome) != 2:
            findings.append(
                _finding(
                    "paired",
                    e.experiment_id,
                    "measurement_level",
                    f"{e.experiment_id} is a McNemar analysis but lists {len(e.outcome)} "
                    "outcome variables instead of the two paired measures.",
                    "List the two paired variables in outcome, first the earlier measure; a "
                    "positive effect means more events in the second.",
                    anchor=_anchor(e),
                )
            )
    return findings


_PRECISION = re.compile(r"mde|precision|detectable", re.I)


def _precision_check(e: IndexedExperiment) -> bool:
    """An exploration-rows experiment that only sizes precision or the detectable effect: the
    plan allows exploration rows for the MDE assumptions."""
    return e.rows == "exploration" and bool(
        _PRECISION.search(" ".join([e.experiment_id, e.plan_section, *e.metrics]))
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
        if gaps:
            findings.append(
                _finding(
                    "missing",
                    e.experiment_id,
                    "missing_data",
                    f"{e.experiment_id} is analysed on complete cases, so it drops the rows "
                    "with missing values in these variables: " + ", ".join(gaps) + ".",
                    "Note how many rows each analysis loses and what the missing values may "
                    "hide; the plan does not impute.",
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
            severity="MAJOR" if e.role == "primary" else "MINOR",
            anchor=_anchor(e),
        )
        for e in index.experiments
        if e.rows != "confirmation" and not _precision_check(e)
    ]


def one_primary(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    """Each hypothesis has exactly one primary analysis; the hypotheses are the plan's own
    (``resources["hypothesis_ids"]``), else those the analysis rows name."""
    rows = [e for e in index.experiments if e.type == "analysis"]
    ids = resources.get("hypothesis_ids") or list(
        dict.fromkeys(h for e in rows for h in e.hypothesis_ids)
    )
    findings = []
    for hypothesis_id in ids:
        primaries = [e for e in rows if hypothesis_id in e.hypothesis_ids and e.role == "primary"]
        if len(primaries) != 1:
            found = ", ".join(e.experiment_id for e in primaries) or "none"
            findings.append(
                _finding(
                    "primary",
                    hypothesis_id,
                    "multiplicity",
                    f"Hypothesis {hypothesis_id} has {len(primaries)} primary analyses "
                    f"({found}); it needs exactly one.",
                    "Mark one analysis of the hypothesis as primary and the others as "
                    "secondary or exploratory.",
                    anchor=f"Hypothesis {hypothesis_id}",
                )
            )
    return findings


_RESAMPLING = re.compile(r"bootstrap|permutation|simulat|resampl", re.I)


def resampling_seed(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    return [
        _finding(
            "resampling",
            e.experiment_id,
            "reproducibility",
            f"{e.experiment_id} uses a random procedure but declares no seed.",
            "State the seed, so the resampling or simulation can be reproduced exactly.",
            severity="MINOR",
            anchor=_anchor(e),
        )
        for e in index.experiments
        if e.seeds is None and _RESAMPLING.search(" ".join([e.plan_section, *e.metrics]))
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


#: The power the plan's sample must reach for the smallest effect of interest.
TARGET_POWER = 0.8
# A number that stands alone: not the 1 of "H1" or of "v2.1"; a full stop may end it.
_NUMBER = re.compile(r"(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)(?!\w|\.\d)")
_ANY_HEADING = re.compile(r"^## ", re.M)


def _hypotheses(resources: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {h["id"]: h for h in resources.get("hypotheses") or [] if "id" in h}


def _outside_spec(plan: str) -> str:
    """The plan without its analysis specification section."""
    start = re.search(rf"^{re.escape(HEADING)}[ \t]*$", plan, re.M)
    if start is None:
        return plan
    rest = _ANY_HEADING.search(plan, start.end())
    return plan[: start.start()] + (plan[rest.start() :] if rest else "")


def _in_text(value: float, text: str) -> bool:
    return any(math.isclose(float(n), value, rel_tol=1e-9) for n in _NUMBER.findall(text))


def _mde(card: DataCard, e: IndexedExperiment) -> tuple[float, float, str] | None:
    """The minimum detectable effect and the SESOI on the same scale, with the unit's name;
    None when the family or an input is out of reach."""
    if e.sesoi is None or e.rows != "confirmation":
        return None
    n_rows = card.n_rows
    n_conf = card.split.n_confirmation if card.split else n_rows
    if e.family in {AnalysisFamily.pearson, AnalysisFamily.spearman}:
        result = calculate(
            CalculationRequest(
                calculator_id="correlation_mde",
                alpha=e.alpha,
                sidedness="two_sided",
                target_power=TARGET_POWER,
                n_total=n_conf,
            )
        )
        return (result.mde, e.sesoi, "r") if result.status == "computed" else None
    if e.family is not AnalysisFamily.mean_difference or len(e.exposure) != 1 or not e.outcome:
        return None
    exposure, outcome = card.variable(e.exposure[0]), card.variable(e.outcome[0])
    if exposure is None or outcome is None or not outcome.summary.sd or n_rows <= 0:
        return None
    levels = [level for level in exposure.values if not level.missing]
    if len(levels) != 2 or any(level.count is None for level in levels):
        return None
    sizes = [math.floor(level.count * n_conf / n_rows) for level in levels]
    result = calculate(
        CalculationRequest(
            calculator_id="mde_two_groups",
            alpha=e.alpha,
            sidedness="two_sided",
            target_power=TARGET_POWER,
            n_groups=sizes,
        )
    )
    if result.status != "computed":
        return None
    return result.mde, e.sesoi / outcome.summary.sd, "standard deviations"


def smallest_effect(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    """Each primary analysis states the smallest effect of interest with its source, and the
    confirmation sample can detect it."""
    known = _hypotheses(resources)
    card = _card(resources)
    outside = _outside_spec(str(resources.get("plan", "")))
    findings = []
    for e in index.experiments:
        if e.type != "analysis" or e.role != "primary":
            continue
        # Without the hypothesis there is no prediction to judge: nothing to check.
        predictions = [known[h].get("prediction") for h in e.hypothesis_ids if h in known]
        if not predictions or all(p == "≈ 0" for p in predictions):
            continue
        if e.sesoi is None:
            findings.append(
                _finding(
                    "sesoi",
                    e.experiment_id,
                    "effect_size",
                    f"{e.experiment_id} states no smallest effect of interest (SESOI), so the "
                    "verdict cannot tell a trivial effect from a meaningful one.",
                    "State the SESOI on the metric's scale and its source or reason.",
                    severity="MINOR",
                    anchor=_anchor(e),
                )
            )
            continue
        if not (e.sesoi_source or "").strip() or not _in_text(e.sesoi, outside):
            findings.append(
                _finding(
                    "sesoi-source",
                    e.experiment_id,
                    "effect_size",
                    f"The SESOI of {e.experiment_id} ({e.sesoi:g}) has no source or is not "
                    "written in the plan outside the analysis specification: an unsourced "
                    "number.",
                    "Write the SESOI in the plan text with the reason or source it comes from.",
                    anchor=_anchor(e),
                )
            )
        detect = None if card is None else _mde(card, e)
        if detect is not None and detect[0] > detect[1]:
            findings.append(
                _finding(
                    "sesoi-power",
                    e.experiment_id,
                    "effect_size",
                    f"The confirmation rows detect at best {detect[0]:.3f} {detect[2]} with "
                    f"{TARGET_POWER:.0%} power, which is more than the SESOI of "
                    f"{detect[1]:.3f}.",
                    "Choose a SESOI the sample can detect, or state that the analysis cannot "
                    "rule out an effect of that size.",
                    anchor=_anchor(e),
                )
            )
    return findings


def causal_adjustment(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    """A causal claim is analysed as an association adjusted for every measured confounder."""
    card = _card(resources)
    known = _hypotheses(resources)
    if card is None:
        return []
    findings = []
    for e in index.experiments:
        if e.type != "analysis" or e.role != "primary":
            continue
        named = dict.fromkeys(
            c
            for h in e.hypothesis_ids
            if known.get(h, {}).get("claim_type") == "causal"
            for c in known[h].get("confounders") or []
        )
        # A confounder adjusted through a derived variable (zscore(age) into age_z) counts.
        adjusted = set(e.covariates) | {
            name for t in e.transforms if t.into in e.covariates for name in t.variables
        }
        missing = [c for c in named if card.variable(c) is not None and c not in adjusted]
        if missing:
            findings.append(
                _finding(
                    "adjust",
                    e.experiment_id,
                    "confounding",
                    f"The hypothesis claims a cause, but {e.experiment_id} does not adjust for "
                    "these measured confounders: " + ", ".join(missing) + ".",
                    "Add the confounders to the covariates of the primary analysis.",
                    anchor=_anchor(e),
                )
            )
    return findings


def survey_design(index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    """With a survey design on the card, every family used has a design-based estimator."""
    card = _card(resources)
    if card is None or card.design is None:
        return []
    findings = []
    for e in index.experiments:
        if is_agent_row(e):
            findings.append(
                _finding(
                    "survey",
                    e.experiment_id,
                    "statistics",
                    f"The data card records a survey design, but {e.experiment_id} is computed by "
                    "agent code, which has no design-based estimator.",
                    "Use a family with a design-based estimator for this analysis.",
                    anchor=_anchor(e),
                )
            )
            continue
        used = [e.family, *(f.use for f in e.fallbacks)]
        outside = sorted({f.value for f in used if f is not None and f not in SURVEY_FAMILIES})
        if outside:
            allowed = ", ".join(sorted(f.value for f in SURVEY_FAMILIES))
            findings.append(
                _finding(
                    "survey",
                    e.experiment_id,
                    "statistics",
                    f"The data card records a survey design, but {e.experiment_id} uses "
                    + ", ".join(outside)
                    + ", which has no design-based estimator.",
                    f"Use only these families for the primary choice and the fallbacks: {allowed}.",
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
    "levels_named": levels_named,
    "signed_effect": signed_effect,
    "missing_plan": missing_plan,
    "split_discipline": split_discipline,
    "one_primary": one_primary,
    "small_cells": small_cells,
    "resampling_seed": resampling_seed,
    "smallest_effect": smallest_effect,
    "causal_adjustment": causal_adjustment,
    "survey_design": survey_design,
}


def run(pack: Pack, index: ExperimentIndex, resources: Mapping[str, Any]) -> list[Finding]:
    findings = []
    for name in pack.validators:
        if name not in VALIDATORS:
            raise WorkflowError(f"Unknown pack validator {name!r}")
        findings.extend(VALIDATORS[name](index, resources))
    return findings
