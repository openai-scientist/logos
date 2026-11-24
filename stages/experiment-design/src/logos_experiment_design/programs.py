"""The program of a hypothesis: a row of the analysis registry (``IndexedExperiment``), built by
code from what the agent chose, and the checks that tie it to the estimand, the dataset and the
plan requirements of the snapshot."""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any

from logos_analysis.program import program_sha256
from logos_analysis.registry.contract import version_of
from logos_analysis.registry.regression import CLUSTER_FAMILIES
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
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
    margin_source_text,
    margin_statement,
    shown_levels,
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


#: The fewest levels for which the form of an ordered exposure is a choice: with two, a trend and
#: a contrast of the two levels are the same comparison.
ORDERED_MIN_LEVELS = 3


def ordered_numbers(ws: Workspace, name: str) -> bool:
    """Whether ``name`` is an exposure with an order whose levels are numbers: a numeric column
    the dataset stage reads as an ordered scale, with at least ``ORDERED_MIN_LEVELS`` released
    levels, each a number. Such a column can be read per one step of its scale (a trend over every
    level) or as a contrast of two of its levels."""
    row = variables_of(ws).get(name) or {}
    if row.get("type") != "numeric" or row.get("measure") != "ordinal":
        return False
    column = shown_levels(ws, name) or {}
    labels = [str(level["label"]).strip() for level in column.get("levels") or []]
    return len(labels) >= ORDERED_MIN_LEVELS and all(_is_number(x) for x in labels)


def _is_number(label: str) -> bool:
    try:
        float(label)
    except ValueError:
        return False
    return True


def per_step(exposure: str) -> dict[str, Any]:
    """The transform that reads the codes of an ordered exposure as numbers, in place: the
    program then estimates one slope per step of the scale over every level (a trend)."""
    return {"kind": "scale_mean", "variables": [exposure], "into": exposure}


def reads_per_step(program: dict[str, Any]) -> bool:
    """Whether the program reads its exposure as a number through ``per_step``."""
    exposure = (program.get("exposure") or [None])[0]
    return bool(exposure) and any(
        t["kind"] == "scale_mean" and t["variables"] == [exposure] and t.get("into") == exposure
        for t in program.get("transforms") or []
    )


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
    return versioned(row.model_dump(mode="json"))


def versioned(program: dict[str, Any]) -> dict[str, Any]:
    """``program`` with the method version of its family; a family without a method contract
    records none, so its program and the plan that holds it hash as before."""
    kept = {k: v for k, v in program.items() if k != "method_version"}
    version = version_of(program.get("family"))
    return kept if version is None else {**kept, "method_version": version}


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
        and not (row.get("type") == "numeric" and row.get("measure") in NUMERIC_MEASURES)
        and not reads_per_step(program)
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


def unit_waived_of(ws: Workspace, hid: str) -> dict[str, str]:
    """The columns of mixed units that the researcher asked to keep in the program of ``hid``,
    with the reason of each (name to reason)."""
    return dict(mapping(ws, "unit_waivers").get(hid) or {})


def _filters_away(program: dict[str, Any], shift: dict[str, Any]) -> bool:
    """Whether a population filter on the context column keeps only levels that are not flagged."""
    return any(
        item["variable"] == shift["by"]
        and item.get("levels")
        and not set(item["levels"]) & set(shift["levels"])
        for item in program.get("population") or []
    )


def unit_limitations(
    ws: Workspace, hid: str, program: dict[str, Any], waived: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """The columns of mixed units that the program reads, each with how the plan treats it: the
    population ``excludes`` the flagged rows, the researcher ``keeps`` them (with their reason), or
    it is ``open``."""
    kept = unit_waived_of(ws, hid) if waived is None else waived
    known = variables_of(ws)
    reads = set(read_columns(program, known))
    found = []
    for shift in ws.get("unit_shifts") or []:
        if shift["column"] not in reads:
            continue
        if _filters_away(program, shift):
            how = "excludes"
        elif shift["column"] in kept:
            how = "keeps"
        else:
            how = "open"
        found.append({**shift, "how": how, "reason": kept.get(shift["column"], "")})
    return found


def unit_problems(
    ws: Workspace, hid: str, program: dict[str, Any], waived: dict[str, str] | None = None
) -> list[str]:
    """A column that the snapshot flags as recorded in another unit in some rows may not enter a
    program unless its population filters those rows away by the context column, or the researcher
    typed a refusal that keeps them. A covariate on the context column does not fix a slope."""
    return [
        f"{hid}: {u['column']} looks recorded in another unit where {u['by']} is "
        f"{', '.join(u['levels'])}, so its values are not comparable across rows. Add a population "
        f"filter on {u['by']} with levels that leave those rows out (show_levels lists them); "
        f"a covariate on {u['by']} does not fix a slope. If the researcher typed a refusal in "
        f"this stage that asks to keep those rows, pass waived_units with {{name: "
        f'"{u["column"]}", reason}} quoting their words'
        for u in unit_limitations(ws, hid, program, waived)
        if u["how"] == "open"
    ]


def _keeps_one_side(row_filter: dict[str, Any], item: dict[str, Any]) -> bool:
    """Whether a population filter keeps only rows on one side of a unit break: a numeric range on
    the context column that ends below the cut, or starts at or above it (the break is where the
    context column reaches the cut). A filter by levels cannot be placed against a numeric cut, so
    it does not count."""
    if row_filter["variable"] != item["by"] or item.get("cut") is None:
        return False
    low, high = row_filter.get("min"), row_filter.get("max")
    return (high is not None and high < item["cut"]) or (low is not None and low >= item["cut"])


def break_limitations(ws: Workspace, hid: str, program: dict[str, Any]) -> list[dict[str, Any]]:
    """The columns with a unit break that the program reads, each with how the plan treats it: a
    population filter on the context column is ``handled``, the break is ``kept`` after the repair
    ended, or it is ``open``. A column the program leaves out is not listed."""
    reads = set(read_columns(program, variables_of(ws)))
    kept = set(mapping(ws, "unit_breaks_kept").get(hid) or [])
    found = []
    for item in ws.get("unit_breaks") or []:
        if item["column"] not in reads:
            continue
        if any(_keeps_one_side(f, item) for f in program.get("population") or []):
            how = "handled"
        else:
            how = "kept" if item["column"] in kept else "open"
        found.append({**item, "how": how})
    return found


def break_problems(ws: Workspace, hid: str, program: dict[str, Any]) -> list[str]:
    """A column with a unit break that the snapshot records may not stay in a program unless its
    population has a filter on the context column of the break, or the program leaves it out."""
    return [
        f"{hid}: {b['column']} changes sharply where {b['by']} reaches {b['cut']:.0f} (a unit "
        f"break of the snapshot), so its values on the two sides of the cut may be in different "
        "units. "
        f"Add a population filter on {b['by']} that keeps one side of the cut, or leave "
        f"{b['column']} out of the program (outcome, exposure or covariate); if neither is "
        "possible, the plan states the break as a limitation"
        for b in break_limitations(ws, hid, program)
        if b["how"] == "open"
    ]


def unit_waiver_problems(ws: Workspace, hid: str, waived: dict[str, str]) -> list[str]:
    """Why a column of mixed units may not be kept: the researcher typed no refusal in this stage,
    the column is not flagged, or its reason does not quote them."""
    if not waived:
        return []
    words = ws.researcher_words()
    if not words:
        return [
            f"{hid}: a column recorded in another unit in some rows stays out of the program "
            "unless a population filter leaves those rows out; only a refusal the researcher "
            "typed in this stage lets it in, and they typed none"
        ]
    flagged = {u["column"] for u in ws.get("unit_shifts") or []}
    found = []
    for name, reason in waived.items():
        if name not in flagged:
            found.append(
                f"{hid}: {name} is not flagged as recorded in another unit; nothing to keep"
            )
        elif not quotes_researcher(reason, words):
            shown = "; ".join(f'"{w}"' for w in words)
            found.append(
                f"{hid}: the reason for keeping {name} must quote the researcher's words "
                f"({QUOTE_WORDS} consecutive words of them); they wrote: {shown}"
            )
    return found


def cluster_problems(ws: Workspace, hid: str, program: dict[str, Any]) -> list[str]:
    """When the snapshot names an analysis unit (a column whose units the rows repeat), the family
    and every fallback of a program must be one that clusters its standard errors by that unit; the
    others treat the rows as independent and report a precision the data do not have."""
    column = mapping(ws, "split").get("analysis_unit")
    if not column:
        return []
    clustering = sorted(f.value for f in CLUSTER_FAMILIES)
    used = [
        ("family", program.get("family")),
        *(("fallback", f.get("use")) for f in program.get("fallbacks") or []),
    ]
    return [
        f"{hid}: the rows repeat the units of {column}, and the {role} {name} does not cluster its "
        f"standard errors by them; use one of {', '.join(clustering)}"
        for role, name in used
        if name not in clustering
    ]


def _other_families(ws: Workspace, hid: str, program: dict[str, Any]) -> list[str]:
    """The families other than the program's own that fit its outcome and exposure and, when the
    rows repeat a unit, cluster by it: what a fallback could use."""
    others = [f for f in mapping(ws, "families").get(hid) or [] if f != program.get("family")]
    if mapping(ws, "split").get("analysis_unit"):
        clustering = {f.value for f in CLUSTER_FAMILIES}
        others = [f for f in others if f in clustering]
    return others


def problems(
    ws: Workspace, hid: str, program: dict[str, Any], unit_waived: dict[str, str] | None = None
) -> list[str]:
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
    found += unit_problems(ws, hid, program, unit_waived)
    found += cluster_problems(ws, hid, program)
    if any(f.get("use") == family for f in program.get("fallbacks") or []):
        found.append(
            f"{hid}: a fallback names the program's own family {family}, which would fit the same "
            "model again; name another family or leave the fallback out"
        )
    if (
        family in {f.value for f in CONVERGENCE_FAMILIES}
        and not any(f.get("when") == "not_converged" for f in program.get("fallbacks") or [])
        and (others := _other_families(ws, hid, program))
    ):
        found.append(
            f"{hid}: {family} can fail to converge; declare a not_converged fallback using one of "
            f"{', '.join(others)}"
        )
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


def with_rule(ws: Workspace, hid: str, program: dict[str, Any]) -> dict[str, Any]:
    """The program with the SESOI and recorded source of its decision rule."""
    rule = mapping(ws, "decision_rules").get(hid)
    if not rule:
        return program
    value = rule["sesoi"]
    source = margin_source_text(margin_statement(ws, hid, value), rule["sesoi_source"])
    return {**program, "sesoi": value, "sesoi_source": source}


def current(ws: Workspace, hid: str) -> IndexedExperiment | None:
    """The program of ``hid`` as the plan states it (with the SESOI), or None."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return None
    return IndexedExperiment.model_validate(with_rule(ws, hid, program))


def fork_programs(ws: Workspace, hid: str) -> list[tuple[str, IndexedExperiment]]:
    """The robustness forks of ``hid`` as (name, program) with the SESOI of the decision rule."""
    forks = (mapping(ws, "robustness").get(hid) or {}).get("forks") or []
    return [
        (f["name"], IndexedExperiment.model_validate(with_rule(ws, hid, f["program"])))
        for f in forks
    ]


def sha(program: IndexedExperiment) -> str:
    """The digest of what the program computes, which a diagnosis, a compile status or a rehearsal
    was made for: the words that say where the SESOI came from change no number, so rewording them
    keeps that work current. The lock hashes the whole program (``plan.program_hashes``)."""
    return program_sha256(program.model_copy(update={"sesoi_source": None}))


def repair_sha(ws: Workspace, hid: str, program: IndexedExperiment) -> str:
    """Keep recorded compile failures comparable across role and margin attribution changes."""
    rule = mapping(ws, "decision_rules").get(hid)
    source = rule["sesoi_source"] if rule else program.sesoi_source
    return program_sha256(program.model_copy(update={"role": "secondary", "sesoi_source": source}))


#: Consecutive words of a researcher's refusal that a waiver reason must repeat; a shorter refusal
#: is repeated whole.
QUOTE_WORDS = 4


def waived_of(ws: Workspace, hid: str) -> dict[str, str]:
    """The covariates the researcher asked to leave out of the program of ``hid``, with the reason
    of each (name to reason)."""
    return dict(mapping(ws, "waivers").get(hid) or {})


def adjusted_for(ws: Workspace, hid: str) -> set[str] | None:
    """What the claim of ``hid`` adjusts for: the adjustment set of a causal claim (``None`` while
    it has no diagram), else the covariates the hypothesis names."""
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return set()
    if hypothesis["claim_type"] != "causal":
        return set(hypothesis.get("covariates") or [])
    dag = mapping(ws, "dags").get(hid)
    return None if dag is None else set(dag["adjustment_set"])


def quotes_researcher(reason: str, words: Collection[str]) -> bool:
    """Whether ``reason`` repeats ``QUOTE_WORDS`` consecutive words of something the researcher
    typed (all of it when it is shorter), ignoring case and punctuation."""
    said = re.findall(r"\w+", reason.lower())
    for typed in words:
        tokens = re.findall(r"\w+", typed.lower())
        size = min(QUOTE_WORDS, len(tokens))
        if size and any(
            tokens[i : i + size] == said[j : j + size]
            for i in range(len(tokens) - size + 1)
            for j in range(len(said) - size + 1)
        ):
            return True
    return False


def waiver_problems(ws: Workspace, hid: str, waived: dict[str, str]) -> list[str]:
    """Why a covariate may not be left out of the program of ``hid``: the researcher typed no
    refusal in this stage, the claim does not adjust for it, or its reason does not quote them."""
    if not waived:
        return []
    words = ws.researcher_words()
    if not words:
        return [
            f"{hid}: a covariate the claim adjusts for stays in the program; only a refusal the "
            "researcher typed in this stage lets one out, and they typed none"
        ]
    adjusted = adjusted_for(ws, hid)
    if adjusted is None:
        return [f"{hid}: draw the causal diagram first; the waiver names a covariate of its set"]
    found = []
    for name, reason in waived.items():
        if name not in adjusted:
            found.append(
                f"{hid}: {name} is not a covariate the claim adjusts for, so there is "
                "nothing to waive"
            )
        elif not quotes_researcher(reason, words):
            shown = "; ".join(f'"{w}"' for w in words)
            found.append(
                f"{hid}: the reason for leaving out {name} must quote the researcher's words "
                f"({QUOTE_WORDS} consecutive words of them); they wrote: {shown}"
            )
    return found


def fixed_variables(program: dict[str, Any]) -> set[str]:
    """The variables a population filter holds at one value: one level, or a range of one point."""
    return {
        item["variable"]
        for item in program.get("population") or []
        if len(item.get("levels") or []) == 1
        or (item.get("min") is not None and item.get("min") == item.get("max"))
    }
