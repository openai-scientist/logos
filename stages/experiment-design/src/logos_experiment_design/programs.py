"""The program of a hypothesis: a row of the analysis registry (``IndexedExperiment``), built by
code from what the agent chose, and the checks that tie it to the estimand, the dataset and the
plan requirements of the snapshot."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from math import isfinite
from typing import Any

from logos_analysis.program import program_sha256
from logos_analysis.registry.contract import version_of
from logos_analysis.registry.regression import CLUSTER_FAMILIES
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.artifacts.experiment_design import PAIR_KINDS
from logos_engine.harness import Workspace

from logos_experiment_design import derived
from logos_experiment_design.families import (
    ADJUSTING,
    CONVERGENCE_FAMILIES,
    METRIC,
    RECODING,
    TWO_LEVEL_EXPOSURE,
    metric_of,
    producing,
)
from logos_experiment_design.problem_words import say
from logos_experiment_design.workspace import (
    exploring,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    reads_all_rows,
    shown_levels,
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

#: The order of the levels of a text exposure that the data card gives no order for, set with
#: set_comparison per step: ``{variable: {"labels": [{"label": ..., "value": ...}], "reason":
#: "...", "by": ..., "refs": [...]}}``. The order the Dataset stage confirmed comes first.
ORDERS = "order_choices"


def ordered_numbers(ws: Workspace, name: str) -> bool:
    """Whether the released ordinal levels have enough numeric scores to estimate a trend."""
    row = variables_of(ws).get(name) or {}
    if row.get("measure") != "ordinal":
        return False
    column = shown_levels(ws, name) or {}
    labels = [str(level["label"]).strip() for level in column.get("levels") or []]
    if row.get("type") == "numeric":
        return len(labels) >= ORDERED_MIN_LEVELS and all(_is_number(x) for x in labels)
    return len(set(labels) & ordered_scores(ws, name).keys()) >= ORDERED_MIN_LEVELS


def ordered_scores(ws: Workspace, name: str) -> dict[str, float]:
    """Scores for a text exposure: the standing Dataset coding, else the order the agent set
    (``agent_order_scores``)."""
    row = variables_of(ws).get(name) or {}
    coding = row.get("order_coding") or {}
    if row.get("type") != "string":
        return {}
    if coding.get("status") not in ("confirmed", "assumed"):
        chosen = (ws.get(ORDERS) or {}).get(name) or {}
        return {str(i["label"]): float(i["value"]) for i in chosen.get("labels") or []}
    return {
        str(item["label"]).strip(): float(item["value"])
        for item in coding.get("labels") or []
        if isinstance(item.get("label"), str)
        and isinstance(item.get("value"), (int, float))
        and isfinite(item["value"])
    }


def agent_order_scores(ws: Workspace, name: str, order: Sequence[str]) -> dict[str, float] | str:
    """Scores 1, 2, ... for ``order`` (lowest first) of a text exposure with no standing order;
    the refusal when ``order`` is not every shown level of the column once, in three or more."""
    row = variables_of(ws).get(name) or {}
    if row.get("measure") != "ordinal" or row.get("type") != "string":
        return f"{name} is not an ordered column of words"
    shown = [str(x["label"]).strip() for x in (shown_levels(ws, name) or {}).get("levels") or []]
    labels = [str(x).strip() for x in order]
    if len(set(labels)) != len(labels) or len(labels) < ORDERED_MIN_LEVELS:
        return f"order must name {ORDERED_MIN_LEVELS} or more different levels, lowest first"
    if shown and set(labels) != set(shown):
        return f"order must name every level of {name} once; its levels are {sorted(shown)}"
    return {label: float(i) for i, label in enumerate(labels, start=1)}


def _is_number(label: str) -> bool:
    try:
        float(label)
    except ValueError:
        return False
    return True


def per_step(ws: Workspace, exposure: str) -> dict[str, Any]:
    """The transform that reads the codes of an ordered exposure as numbers, in place: the
    program then estimates one slope per step of the scale over every level (a trend)."""
    scores = ordered_scores(ws, exposure)
    return {
        "kind": "scale_mean",
        "variables": [exposure],
        "into": exposure,
        **({"scores": scores} if scores else {}),
    }


def reads_per_step(program: dict[str, Any]) -> bool:
    """Whether the program reads its exposure as a number through ``per_step``."""
    exposure = (program.get("exposure") or [None])[0]
    return bool(exposure) and any(
        t["kind"] == "scale_mean" and t["variables"] == [exposure] and t.get("into") == exposure
        for t in program.get("transforms") or []
    )


def _rows(ws: Workspace) -> str:
    """The rows a program reads: the exploration rows in the first round, where nothing is
    confirmed; in the confirmation round the confirmation rows, or every row when the table has no
    split."""
    if reads_all_rows(ws):
        return "all"
    return "exploration" if exploring(ws) else "confirmation"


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
        rows=_rows(ws),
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
            say("reference_use_contrast", level=repr(contrast[0]))
            if isinstance(contrast, list)
            else say("reference_use_name")
        )
        found.append(say("reference_needed", hid=hid, family=family, use=use))
    if family in {"logistic_regression", "fisher_exact"} and program.get("event_level") is None:
        use = say("event_use_binarized" if binarizes_outcome(program) else "event_use_label")
        found.append(say("event_needed", hid=hid, family=family, use=use))
    if program.get("event_level") not in (None, "1") and binarizes_outcome(program):
        found.append(say("event_binarized_one", hid=hid, got=repr(program["event_level"])))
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
                say(
                    "relabelled",
                    hid=hid,
                    kind=t["kind"],
                    exposure=exposure,
                    reference=contrast[0],
                    compared=contrast[1],
                )
            ]
    return []


def _derived_problems(
    hid: str, program: dict[str, Any], known: dict[str, dict[str, Any]]
) -> list[str]:
    """A ratio, difference or product reads two columns of the data that are numbers and writes a
    column the data does not have."""
    found: list[str] = []
    made: set[str] = set()
    for t in program.get("transforms") or []:
        if t["kind"] not in PAIR_KINDS:
            continue
        if t.get("into") in known:
            found.append(say("derived_name_taken", hid=hid, kind=t["kind"], into=t["into"]))
        for name in t["variables"]:
            if name in made:
                continue
            row = known.get(name)
            if row is None:
                continue  # variables_unknown names it
            if row.get("type") != "numeric":
                found.append(
                    say(
                        "derived_source",
                        hid=hid,
                        kind=t["kind"],
                        into=t["into"],
                        name=name,
                        why=f"of type {row.get('type')}",
                    )
                )
        made.add(t["into"])
    return found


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
        if scores := t.get("scores"):
            name = t["variables"][0]
            if scores != ordered_scores(ws, name):
                found.append(f"{hid}: the scores for {name} differ from the Dataset coding")
            continue
        for name in t["variables"]:
            words = word_labels(ws, name) if name in known and name not in made else []
            if words:
                found.append(
                    say(
                        "word_scales",
                        hid=hid,
                        name=name,
                        words=", ".join(words[:4]),
                        more=", ..." if len(words) > 4 else "",
                        kind=t["kind"],
                    )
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
        say(
            "unit_mixed",
            hid=hid,
            column=u["column"],
            by=u["by"],
            levels=", ".join(u["levels"]),
        )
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
        say(
            "cluster_needed",
            hid=hid,
            column=column,
            role=role,
            name=name,
            clustering=", ".join(clustering),
        )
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
    first = (program.get("outcome") or [""])[0]
    if first in known and known[first].get("measure") == "ordinal" and not word_labels(ws, first):
        # an ordinal outcome of whole numbers is read as numbers, so the families of a number fit
        scored = {
            o["family"]
            for options in (mapping(ws, "measures").get(hid) or {}).values()
            for o in options
            if o["outcome_transform"]
        }
        allowed = sorted({*allowed, *scored})
    if family not in allowed and not _recoded(program, ends):
        outcome = known.get((program.get("outcome") or [""])[0]) or {}
        hint = ""
        if family in NUMERIC_OUTCOME_FAMILIES and outcome.get("measure") == "ordinal":
            name = outcome["column"]
            hint = say(
                "family_misfit_score",
                name=name,
                measure=outcome["measure"],
                transform=(
                    f'{{"kind": "scale_mean", "variables": ["{name}"], "into": "{name}_score"}}'
                ),
            )
        found.append(
            say(
                "family_misfit",
                hid=hid,
                family=family,
                allowed=", ".join(allowed) or "none",
                hint=hint,
            )
        )
    found += _word_scales(hid, program, known, ws)
    found += _derived_problems(hid, program, known)
    unknown = [n for n in read_columns(program, known) if n not in known]
    if unknown:
        found.append(say("variables_unknown", hid=hid, names=", ".join(unknown)))
    repeated = set(program.get("covariates") or []) & set(ends)
    if repeated:
        found.append(say("covariates_repeat", hid=hid, names=", ".join(sorted(repeated))))
    # a transform that renames a column into the outcome or exposure leaves the source under its
    # own name, and as a covariate it is the outcome or exposure itself
    sources = {
        v
        for t in program.get("transforms") or []
        if t.get("into") in ends
        for v in t["variables"]
        if v != t["into"]
    }
    renamed = set(program.get("covariates") or []) & sources
    if renamed:
        found.append(say("covariates_renamed", hid=hid, names=", ".join(sorted(renamed))))
    adjusting = sorted(f.value for f in ADJUSTING)
    if program.get("covariates") and family not in adjusting:
        found.append(say("family_ignores", hid=hid, family=family, adjusting=", ".join(adjusting)))
    selected = outcome_names(ws, program) & {f["variable"] for f in program.get("population") or []}
    if selected:
        found.append(say("filter_on_outcome", hid=hid, names=", ".join(sorted(selected))))
    estimand = mapping(ws, "estimands").get(hid)
    if estimand:
        contrast = estimand["exposure"].get("contrast")
        reference = program.get("reference_level")
        if isinstance(contrast, list) and reference is not None and reference != contrast[0]:
            found.append(
                say("reference_mismatch", hid=hid, reference=reference, expected=contrast[0])
            )
        found += _level_fields(
            hid, program, derived.known_of(ws).get(estimand["exposure"]["variable"]) or {}, contrast
        )
        if isinstance(contrast, list):
            found += _relabelled(hid, program, estimand["exposure"]["variable"], contrast)
        if program.get("exposure") != [estimand["exposure"]["variable"]]:
            found.append(say("exposure_mismatch", hid=hid))
        if not _is_outcome(program, estimand["outcome"]["variable"]):
            found.append(say("outcome_mismatch", hid=hid))
        if estimand["outcome"].get("transform") == "log" and not any(
            t["kind"] == "log" and set(program.get("outcome") or []) <= set(t["variables"])
            for t in program.get("transforms") or []
        ):
            found.append(say("log_missing", hid=hid))
    filtered = {f["variable"] for f in program.get("population") or []}
    for requirement in ws.get("plan_requirements") or []:
        column = requirement["column"]
        if (
            column in read_columns(program, known)
            and column not in filtered
            and column not in outcome_names(ws, program)
        ):
            found.append(say("snapshot_requires", hid=hid, column=column, what=requirement["what"]))
    for requirement in ws.get("population_requirements") or []:
        column = requirement["column"]
        if column not in filtered:
            found.append(
                say(
                    "population_requires",
                    hid=hid,
                    requirement=requirement["requirement"],
                    column=column,
                )
            )
    found += unit_problems(ws, hid, program, unit_waived)
    found += cluster_problems(ws, hid, program)
    if any(f.get("use") == family for f in program.get("fallbacks") or []):
        found.append(say("fallback_same", hid=hid, family=family))
    if (
        family in {f.value for f in CONVERGENCE_FAMILIES}
        and not any(f.get("when") == "not_converged" for f in program.get("fallbacks") or [])
        and (others := _other_families(ws, hid, program))
    ):
        found.append(say("fallback_missing", hid=hid, family=family, others=", ".join(others)))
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
        say(
            "measure_mismatch",
            hid=hid,
            family=family,
            got=got,
            unit=METRIC[AnalysisFamily(family)][1],
            wanted=wanted,
            producing=", ".join(producing(wanted)) or "none",
            ways="; ".join(ways) or "none",
        )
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
    """The digest of what the program computes, which a diagnosis or a compile status was made for:
    the words that say where the SESOI came from change no number, so rewording them keeps that
    work current. The lock hashes the whole program (``plan.program_hashes``)."""
    return program_sha256(program.model_copy(update={"sesoi_source": None}))


def repair_sha(program: IndexedExperiment) -> str:
    """The digest of the program without its role: a hypothesis that becomes the primary has the
    same program to repair."""
    return program_sha256(program.model_copy(update={"role": "secondary"}))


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


def fixed_variables(program: dict[str, Any]) -> set[str]:
    """The variables a population filter holds at one value: one level, or a range of one point."""
    return {
        item["variable"]
        for item in program.get("population") or []
        if len(item.get("levels") or []) == 1
        or (item.get("min") is not None and item.get("min") == item.get("max"))
    }
