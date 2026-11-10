"""The program of a hypothesis: a row of the analysis registry (``IndexedExperiment``), built by
code from what the agent chose, and the checks that tie it to the estimand, the dataset and the
plan requirements of the snapshot."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from logos_analysis.program import program_sha256
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
from logos_engine.harness import Workspace

from logos_experiment_design.families import (
    ADJUSTING,
    CONVERGENCE_FAMILIES,
    METRIC,
    RECODING,
    TWO_LEVEL_EXPOSURE,
    metric_of,
    producing,
)
from logos_experiment_design.workspace import (
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    split_kind,
    variables_of,
    word_labels,
)


def produced_names(program: dict[str, Any], known: Collection[str]) -> set[str]:
    """Names a transform creates that the dictionary does not list."""
    return {t["into"] for t in program.get("transforms") or [] if t.get("into")} - set(known)


def read_columns(program: dict[str, Any], known: Collection[str]) -> list[str]:
    """The names the program reads, in order: outcome, exposure, covariates, the sources of its
    transforms, the variables of its filters. Names a transform creates are left out."""
    produced = produced_names(program, known)
    names = [
        *(program.get("outcome") or []),
        *(program.get("exposure") or []),
        *(program.get("covariates") or []),
        *(v for t in program.get("transforms") or [] for v in t["variables"]),
        *(f["variable"] for f in program.get("population") or []),
    ]
    return list(dict.fromkeys(n for n in names if n not in produced))


def build(ws: Workspace, hid: str, choice: dict[str, Any]) -> dict[str, Any]:
    """The registry row for ``hid`` from the agent's ``choice`` (family, covariates, levels,
    filters, transforms, fallbacks) and the estimand; code sets the rest."""
    hypothesis = hypothesis_of(ws, hid)
    estimand = mapping(ws, "estimands")[hid]
    outcome = choice.pop("outcome", None) or estimand["outcome"]["variable"]
    row = IndexedExperiment(
        experiment_id=f"{hid}-main",
        type="analysis",
        hypothesis_ids=[hid],
        datasets=["primary"],
        baselines=[],
        metrics=[],
        controls=[],
        outcome=[outcome],
        exposure=[estimand["exposure"]["variable"]],
        rows="all" if split_kind(ws) == "none" else "confirmation",
        plan_section=f"Hypothesis {hid}",
        role="primary" if hypothesis and hypothesis["primary"] else "secondary",
        alpha=limits_of(ws).alpha,
        **choice,
    )
    return row.model_dump(mode="json")


NUMERIC_OUTCOME_FAMILIES = frozenset({"mean_difference", "anova", "linear_regression", "pearson"})


def outcome_names(ws: Workspace, program: dict[str, Any]) -> set[str]:
    """Every variable that is an outcome of a hypothesis, the program's outcome, or a source of a
    score the program's outcome is made from: a filter on one selects on the outcome."""
    names = {name for h in hypotheses_of(ws) for name in h["outcome"]}
    names |= set(program.get("outcome") or [])
    for t in program.get("transforms") or []:
        if t.get("into") in (program.get("outcome") or []):
            names |= set(t["variables"])
    return names


def _is_outcome(program: dict[str, Any], variable: str) -> bool:
    """The program's outcome is the estimand's outcome, or a score a transform makes from it."""
    outcome = program.get("outcome") or []
    if outcome == [variable]:
        return True
    return len(outcome) == 1 and any(
        t.get("into") == outcome[0] and variable in t["variables"]
        for t in program.get("transforms") or []
    )


def _recoded(program: dict[str, Any], names: Collection[str]) -> bool:
    return any(
        t["kind"] in RECODING and (set(t["variables"]) | {t.get("into")}) & set(names)
        for t in program.get("transforms") or []
    )


def binarizes_outcome(program: dict[str, Any]) -> bool:
    """A binarize transform makes the program's outcome (in place, or into a new column of that
    name): its labels are "0" and "1"."""
    outcome = (program.get("outcome") or [None])[0]
    return any(
        t["kind"] == "binarize"
        and (t.get("into") == outcome or (t.get("into") is None and outcome in t["variables"]))
        for t in program.get("transforms") or []
    )


def _level_fields(
    hid: str, program: dict[str, Any], row: dict[str, Any], contrast: Any
) -> list[str]:
    """The reference level a categorical exposure needs and the event level a family of an event
    needs."""
    found: list[str] = []
    family = program.get("family")
    if (
        family in {f.value for f in TWO_LEVEL_EXPOSURE}
        and program.get("reference_level") is None
        and not (row.get("type") == "numeric" and row.get("measure") == "scale")
    ):
        use = (
            f"set reference_level to {contrast[0]!r}, the estimand's reference level"
            if isinstance(contrast, list)
            else "name the reference level"
        )
        found.append(
            f"{hid}: family {family} compares the levels of a categorical exposure and needs "
            f"reference_level; {use}"
        )
    if family in {"logistic_regression", "fisher_exact"} and program.get("event_level") is None:
        use = (
            'the outcome is binarized, so set event_level to "1"'
            if binarizes_outcome(program)
            else "set event_level to the outcome label that counts as the event"
        )
        found.append(f"{hid}: family {family} needs event_level; {use}")
    if program.get("event_level") not in (None, "1") and binarizes_outcome(program):
        found.append(
            f'{hid}: the binarize transform makes the outcome labels "0" and "1", so event_level '
            f'must be "1", not {program["event_level"]!r}'
        )
    return found


def _relabelled(hid: str, program: dict[str, Any], exposure: str, contrast: list[str]) -> list[str]:
    """A binarize or collapse transform that rewrites the exposure in place turns the estimand's
    contrast levels into other labels ("0" and "1", or a merged "A+B"), so the reference level is
    no longer a level of the exposure."""
    for t in program.get("transforms") or []:
        if exposure not in t["variables"] or (t.get("into") or exposure) != exposure:
            continue
        if t["kind"] == "binarize" or (
            t["kind"] == "collapse" and set(contrast) & set(t.get("levels") or [])
        ):
            return [
                f"{hid}: the {t['kind']} transform rewrites the labels of {exposure}, so the "
                f"estimand's contrast ({contrast[0]}, {contrast[1]}) is no longer a level of it; "
                f"remove the transform and keep the two contrast levels with a population filter "
                f"on {exposure}"
            ]
    return []


def _word_scales(
    hid: str, program: dict[str, Any], known: dict[str, dict[str, Any]], ws: Workspace
) -> list[str]:
    """A scale transform of a categorical column whose released labels are words: a score needs
    labels that are numbers."""
    found: list[str] = []
    made = produced_names(program, known)
    for t in program.get("transforms") or []:
        if t["kind"] not in ("scale_mean", "scale_sum"):
            continue
        for name in t["variables"]:
            words = word_labels(ws, name) if name in known and name not in made else []
            if words:
                found.append(
                    f"{hid}: {name} has word labels ({', '.join(words[:4])}"
                    f"{', ...' if len(words) > 4 else ''}); {t['kind']} needs labels that are "
                    "numbers; use a family that takes an ordinal outcome (ordinal_regression, "
                    "log_odds_ratio) and define the estimand with that measure"
                )
    return found


def problems(ws: Workspace, hid: str, program: dict[str, Any]) -> list[str]:
    """What is wrong with a program of ``hid``, in plain words that name the field."""
    known = variables_of(ws)
    found: list[str] = []
    allowed = (mapping(ws, "families")).get(hid) or []
    family = program.get("family")
    ends = [*(program.get("outcome") or []), *(program.get("exposure") or [])]
    if family not in allowed and not _recoded(program, ends):
        outcome = known.get((program.get("outcome") or [""])[0]) or {}
        hint = ""
        if family in NUMERIC_OUTCOME_FAMILIES and outcome.get("measure") == "ordinal":
            name = outcome["column"]
            hint = (
                f"; {name} has measure {outcome['measure']}: to analyse it as a score add the "
                f'transform {{"kind": "scale_mean", "variables": ["{name}"], "into": '
                f'"{name}_score"}} and use {name}_score as outcome'
            )
        found.append(
            f"{hid}: family {family} does not fit the measurement level of its outcome and "
            f"exposure; the families that fit are {', '.join(allowed) or 'none'}{hint}"
        )
    found += _word_scales(hid, program, known, ws)
    unknown = [n for n in read_columns(program, known) if n not in known]
    if unknown:
        found.append(f"{hid}: these variables are not in the dictionary: {', '.join(unknown)}")
    repeated = set(program.get("covariates") or []) & set(ends)
    if repeated:
        found.append(
            f"{hid}: covariates repeat the outcome or exposure: {', '.join(sorted(repeated))}"
        )
    adjusting = sorted(f.value for f in ADJUSTING)
    if program.get("covariates") and family not in adjusting:
        found.append(
            f"{hid}: family {family} ignores covariates; use a family that adjusts "
            f"({', '.join(adjusting)}) or leave covariates empty"
        )
    selected = outcome_names(ws, program) & {f["variable"] for f in program.get("population") or []}
    if selected:
        found.append(
            f"{hid}: a population filter on {', '.join(sorted(selected))} selects rows by the "
            "outcome; remove it. The program needs no filter on its outcome: the plan states "
            "a snapshot requirement on an outcome as a limitation by itself"
        )
    estimand = mapping(ws, "estimands").get(hid)
    if estimand:
        contrast = estimand["exposure"].get("contrast")
        reference = program.get("reference_level")
        if isinstance(contrast, list) and reference is not None and reference != contrast[0]:
            found.append(
                f"{hid}: reference_level {reference} is not the estimand's reference {contrast[0]}"
            )
        found += _level_fields(
            hid, program, known.get(estimand["exposure"]["variable"]) or {}, contrast
        )
        if isinstance(contrast, list):
            found += _relabelled(hid, program, estimand["exposure"]["variable"], contrast)
        if program.get("exposure") != [estimand["exposure"]["variable"]]:
            found.append(f"{hid}: the program's exposure is not the estimand's exposure")
        if not _is_outcome(program, estimand["outcome"]["variable"]):
            found.append(f"{hid}: the program's outcome is not the estimand's outcome")
        if estimand["outcome"].get("transform") == "log" and not any(
            t["kind"] == "log" and set(program.get("outcome") or []) <= set(t["variables"])
            for t in program.get("transforms") or []
        ):
            found.append(f"{hid}: the estimand takes the log of the outcome; add a log transform")
    filtered = {f["variable"] for f in program.get("population") or []}
    for requirement in ws.get("plan_requirements") or []:
        column = requirement["column"]
        if (
            column in read_columns(program, known)
            and column not in filtered
            and column not in outcome_names(ws, program)
        ):
            found.append(
                f"{hid}: the snapshot requires for {column}: {requirement['what']}; "
                f"add a population filter on {column}"
            )
    for requirement in ws.get("population_requirements") or []:
        column = requirement["column"]
        if column not in filtered:
            found.append(
                f"{hid}: the question map of the snapshot sets the population "
                f"({requirement['requirement']}) through {column}; add a population filter on "
                f"{column} that keeps the levels the population names (show_levels lists them)"
            )
    if family in {f.value for f in CONVERGENCE_FAMILIES} and not any(
        f.get("when") == "not_converged" for f in program.get("fallbacks") or []
    ):
        found.append(f"{hid}: {family} can fail to converge; declare a not_converged fallback")
    return found


def measure_problems(ws: Workspace, hid: str, program: dict[str, Any]) -> list[str]:
    """The main program's family must produce the estimand's effect measure. A robustness fork may
    change the family on purpose, so only the main program is checked."""
    estimand = mapping(ws, "estimands").get(hid)
    family = program.get("family")
    if not estimand or family is None:
        return []
    wanted, got = estimand.get("effect_measure"), metric_of(family)
    if wanted == got:
        return []
    outcome = (estimand.get("outcome") or {}).get("variable") or ""
    options = (mapping(ws, "measures").get(hid) or {}).get(wanted) or []
    if word_labels(ws, outcome):
        options = [o for o in options if o["outcome_transform"] != "scale_mean"]
    ways = [
        f"{o['family']} after the transform "
        f'{{"kind": "{o["outcome_transform"]}", "variables": ["{outcome}"], '
        f'"into": "{outcome}_score"}} with {outcome}_score as outcome'
        if o["outcome_transform"]
        else o["family"]
        for o in options
    ]
    return [
        f"{hid}: family {family} estimates {got} ({METRIC[AnalysisFamily(family)][1]}), but the "
        f"estimand's effect_measure is {wanted}; the families that produce {wanted} are "
        f"{', '.join(producing(wanted)) or 'none'} (for this hypothesis: "
        f"{'; '.join(ways) or 'none'}); use one of them, or define the estimand again with "
        f"the effect measure of {family}"
    ]


def with_rule(program: dict[str, Any], rule: dict[str, Any] | None) -> dict[str, Any]:
    """The program with the SESOI of its decision rule, when there is one."""
    if not rule:
        return program
    return {**program, "sesoi": rule["sesoi"], "sesoi_source": rule["sesoi_source"]}


def current(ws: Workspace, hid: str) -> IndexedExperiment | None:
    """The program of ``hid`` as the plan states it (with the SESOI), or None."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return None
    return IndexedExperiment.model_validate(
        with_rule(program, mapping(ws, "decision_rules").get(hid))
    )


def fork_programs(ws: Workspace, hid: str) -> list[tuple[str, IndexedExperiment]]:
    """The robustness forks of ``hid`` as (name, program) with the SESOI of the decision rule."""
    rule = mapping(ws, "decision_rules").get(hid)
    forks = (mapping(ws, "robustness").get(hid) or {}).get("forks") or []
    return [
        (f["name"], IndexedExperiment.model_validate(with_rule(f["program"], rule))) for f in forks
    ]


def sha(program: IndexedExperiment) -> str:
    return program_sha256(program)


def fixed_variables(program: dict[str, Any]) -> set[str]:
    """The variables a population filter holds at one value: one level, or a range of one point."""
    return {
        item["variable"]
        for item in program.get("population") or []
        if len(item.get("levels") or []) == 1
        or (item.get("min") is not None and item.get("min") == item.get("max"))
    }
