"""The experiment result package of a run: what the writing stage reads, built from the plan, the
lock, the snapshot, the evidence bundle and the run record.

Every value comes from one of those records. A value the run did not record is left out, and the
package says so in ``quality.validation.missing_items``; no placeholder stands in for it. No data
row enters the package. The verdict of each hypothesis is the one the execution stage decided under
the interpretation table that the plan locked (``results.verdicts``).

This is not the replication package (``package.py``): that one lets a third party rerun the
confirmatory analysis. This one states results for a reader; it reads the replication package for
the seeds and the file digests instead of computing them again.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from logos_analysis.frame import card_bounds
from logos_analysis.program import outcome_sources
from logos_analysis.registry.contract import CONTRACTS, differs_in_outcome_units
from logos_analysis.registry.core import CI_LEVEL
from logos_contract import PLATFORM_EXPERIMENT_RESULT, StageModelUse
from logos_contract.artifacts import (
    AnalysisFamily,
    DataCard,
    ExperimentResultPackage,
    check_result_package,
)
from logos_contract.artifacts.experiment_result import AddedAnalysis, Interpretation
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, EvidenceBundle, Lock
from logos_contract.handoff_decisions import MARGIN, Decision, in_force
from logos_contract.handoff_finding import answer_words, next_step_words
from logos_engine.harness import Actor, Workspace
from logos_tables.split import split_seed

from logos_execution import handoff, investigation, search
from logos_execution.data.tables import column_facts, primary_source
from logos_execution.programs import MAIN, slots
from logos_execution.report.artifact_records import artifact_records
from logos_execution.report.assessment import (
    computed_once,
    second_path_differs,
    second_path_unproven,
)
from logos_execution.report.claims import (
    NOT_FILTERED,
    data_limits,
    every_row_words,
    held_claim_of,
)
from logos_execution.report.contribution import contribution, contribution_findings, differences
from logos_execution.report.figure_rows import estimate_figures, outcome_figures
from logos_execution.report.flags import NEXT_STEP_FLAGS, ROBUSTNESS_FLAGS, words_of
from logos_execution.report.judge import ADJUSTMENT_FLIPS, NO_ADJUSTMENT_FORK, SCALES_DISAGREE
from logos_execution.report.references import METHODS, methods_used
from logos_execution.report.replication_code import independence_words, replication_code
from logos_execution.report.sensitivity import confounding_sensitivity
from logos_execution.report.strobe import strobe_coverage
from logos_execution.report.student_loops import forecast_scores, next_study
from logos_execution.sensitive import FLAG as SENSITIVE_FLAG
from logos_execution.sensitive import FRAMING
from logos_execution.workspace import (
    DataUnavailable,
    base_seed,
    cards_of,
    lock_of,
    mapping,
    plan_of,
    snapshot_of,
)

PACKAGE_FILE = "experiment_result.json"
PACKAGE_SCHEMA = PLATFORM_EXPERIMENT_RESULT

_SPLIT_ID = "confirmation"
_NOT_PROVIDED = "not provided"
_SHA = re.compile(r"^[0-9a-f]{64}$")
#: What a field of a source's provenance says when nobody has established it: a stated value, with
#: the state ``unknown``, never an empty field.
NOT_ESTABLISHED = "not established"
#: The fields of a source's entry that carry a state, by the name the snapshot gives them.
_PACKAGE_FIELDS = {
    "release": "version",
    "licence": "license",
    "citation": "citation",
    "doi": "doi",
    "source_url": "uri",
    "data_kind": "data_kind",
}
#: The verdict field holding the judge's note on one result, for the flags that have one.
_NOTE_OF = {ADJUSTMENT_FLIPS: "adjustment_note", SCALES_DISAGREE: "scale_note"}
#: The verdicts of the execution stage the package keeps by name; every other one (an interval
#: that settles nothing, a program with no number) is "not shown".
_KEPT_VERDICTS = frozenset({"supported", "contradicted", "equivalent", "trivial"})
#: The claim assessments that withhold the claim of a verdict the package keeps by name.
_WITHHELD = frozenset({"invalid", "inconclusive"})
_GATES = (
    ("QG01", "Objective and metric"),
    ("QG02", "Data and environment provenance"),
    ("QG03", "Experimental design"),
    ("QG04", "Leakage and independence"),
    ("QG05", "Implementation validity"),
    ("QG06", "Comparative fairness"),
    ("QG07", "Inference and robustness"),
    ("QG08", "Provenance and reproducibility"),
    ("QG09", "Evidence completeness"),
    ("QG10", "Package and handoff"),
)
#: The diagnostics that bear on independence of the rows; a negative control bears on leakage.
#: The other diagnostics (variance, collinearity, convergence) are not about either.
_INDEPENDENCE_CHECKS = ("few_clusters",)
#: How serious a deviation is, by the type code gave it: a result left out changes what the plan
#: gets; a rerun or a reported change does not by itself.
_SEVERITY = {"result_not_used": "major"}
_EXIT_CATEGORY = {"timeout": "timeout", "out_of_memory": "resource"}


class _Missing:
    """The values the package lacks, one entry each."""

    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []
        #: items a researcher can still confirm; a gate leaves them pending, never failed
        self.pending: set[str] = set()

    def add(self, item: str, required_by: str, action: str, pending: bool = False) -> None:
        self.items.append({"item": item, "required_by": required_by, "action": action})
        if pending:
            self.pending.add(item)


_FIELD_STATES = ("confirmed", "proposed", "none_by_nature", "unknown")


def _field_state(source: Mapping[str, Any], key: str) -> str:
    """The state of one provenance field of a source: ``confirmed``, ``proposed``,
    ``none_by_nature`` or ``unknown``. The one place that reads it: a source with no recorded
    state counts a value as confirmed and no value as unknown."""
    recorded = source.get("states")
    state = recorded.get(key) if isinstance(recorded, Mapping) else None
    if state not in _FIELD_STATES:
        state = source.get(f"{key}_state")
    if state in _FIELD_STATES:
        return str(state)
    return "confirmed" if source.get(key) else "unknown"


def _generated_by() -> str:
    try:
        return f"logos-execution {version('logos-execution')}"
    except PackageNotFoundError:
        return "logos-execution"


def _when(text: Any) -> datetime | None:
    try:
        found = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return found if found.tzinfo else found.replace(tzinfo=UTC)


def _or_none(value: Any) -> str | None:
    return str(value) if value else None


def _text(value: Any) -> str:
    return ", ".join(str(v) for v in value) if isinstance(value, list) else str(value)


def _label(hypothesis: Mapping[str, Any]) -> str:
    return "confirmatory" if hypothesis.get("label") == "confirmatory" else "exploratory"


def _levels(hypothesis: Mapping[str, Any]) -> tuple[str, str]:
    """The names of the target and the reference level of the exposure of a hypothesis."""
    name = _text(hypothesis["program"]["exposure"])
    contrast = ((hypothesis.get("estimand") or {}).get("exposure") or {}).get("contrast")
    if isinstance(contrast, list) and contrast:
        reference = str(hypothesis["program"].get("reference_level") or contrast[0])
        target = next((str(c) for c in contrast if str(c) != reference), str(contrast[-1]))
        return f"{name} = {target}", f"{name} = {reference}"
    return f"{name}, one unit higher", f"{name}, at the reference value"


def _row_conditions(program: Mapping[str, Any]) -> list[str]:
    """The conditions a row must meet to enter the analysis, as the program states them."""
    parts = []
    for rule in program.get("population") or []:
        if rule.get("levels"):
            parts.append(f"{rule['variable']} is one of {_text(rule['levels'])}")
        else:
            parts.extend(
                f"{rule['variable']} {op} {rule[key]}"
                for op, key in ((">=", "min"), ("<=", "max"))
                if rule.get(key) is not None
            )
    return parts


def _population_rule(program: Mapping[str, Any]) -> str:
    return "rows where " + "; ".join(parts) if (parts := _row_conditions(program)) else "all rows"


def _exclusion_rule(hid: str, program: Mapping[str, Any]) -> str:
    """Which rows the analysis of ``hid`` leaves out, in English from the program's own fields."""
    mode = str(program.get("missing_data") or "complete_case")
    left_out = (
        "a row missing a value that the analysis reads is left out (complete case)"
        if mode == "complete_case"
        else f"missing values are handled by {mode.replace('_', ' ')}"
    )
    return f"{hid}: {_population_rule(program)}; {left_out}."


def _margin_source(records: Sequence[Decision], hid: str) -> str:
    """Who set the margin of ``hid`` and why, from its margin record in force; empty when the
    record holds no value."""
    record = in_force(records, MARGIN, hid)
    if record is None or record.value is None:
        return ""
    who = "the researcher" if record.by == "researcher" else f"the {record.by}"
    reason = f": {record.reason.rstrip('.')}" if record.reason else ""
    return f" The margin {record.value} was set by {who} ({record.status}){reason}."


def _decision_words(hid: str, label: str, rule: Mapping[str, Any], alpha: Any) -> str:
    """How the verdict of ``hid`` is read from its interval, in English from the locked rule."""
    direction = {"< 0": "below zero", "> 0": "above zero"}.get(str(rule.get("direction") or ""))
    if direction is None:
        return (
            f"{hid} ({label}): no direction was predicted, so the interval is described and no "
            f"verdict of support is given; alpha {alpha}."
        )
    margin = (
        f" and the estimate lies at least {rule['sesoi']} beyond zero"
        if rule.get("sesoi") is not None
        else ""
    )
    return (
        f"{hid} ({label}): the effect is predicted {direction}; alpha {alpha}. It is supported "
        f"when the {CI_LEVEL:.0%} confidence interval lies wholly {direction}{margin}; it is "
        "contradicted when the interval lies wholly on the other side of zero; otherwise it is "
        "not shown."
    )


_PRIOR_NOT_RECORDED = (
    "no statement of what the researcher had already seen of the data was recorded"
)
_PRIOR_WORDS = {
    "recorded": "the researcher recorded what they had already seen of the data",
    "none_seen": "the researcher stated that they had seen none of the data values",
}


def _prior_words(hid: str, prior: Mapping[str, Any]) -> str:
    """The prior-knowledge status of ``hid`` in English; the researcher's own words are not
    carried, because no English wording of them is recorded."""
    said = _PRIOR_WORDS.get(str(prior.get("status")), _PRIOR_NOT_RECORDED)
    return f"{hid}: {said}."


def _spoken(said: Mapping[str, Any] | None) -> str | None:
    """The population of the plan's ``speaks_for`` as a noun phrase (a reader writes "the study
    population was ..."): the rows the program keeps, then how they differ from the question."""
    if not said or not (said.get("asked") or said.get("rows")):
        return None
    differs = "; ".join(d["words"] for d in said.get("differs") or [])
    rows = str(said["rows_words"])
    return rows[0].upper() + rows[1:] + (f" ({differs})" if differs else "")


def _outcome(hypothesis: Mapping[str, Any]) -> str:
    return _text(hypothesis["program"]["outcome"])


def _measure(hypothesis: Mapping[str, Any]) -> str:
    """What the estimate measures, in the plan's words; else composed from the program."""
    program = hypothesis["program"]
    return str(
        (hypothesis.get("estimand") or {}).get("summary_measure")
        or f"{program['family']} estimate of {_outcome(hypothesis)} on {_text(program['exposure'])}"
    )


#: Transforms of the analysis frame that learn a parameter from the rows they are applied to: a
#: z-score always, a numeric reverse only when the card shows no bounds (``card_bounds``).
_LEARNED = {"zscore": "mean and standard deviation", "reverse": "observed minimum and maximum"}


def _entry(snapshot: DatasetSnapshot, column: str) -> Mapping[str, Any]:
    return next((d for d in snapshot.dictionary if d.get("column") == column), None) or {}


def _outcome_unit(snapshot: DatasetSnapshot, hypothesis: Mapping[str, Any]) -> str | None:
    """The unit of the outcome; of the columns it is made from when a transform writes it."""
    if unit := _entry(snapshot, _outcome(hypothesis)).get("unit"):
        return unit
    units = {_entry(snapshot, c).get("unit") for c in outcome_sources(hypothesis["program"])}
    units.discard(None)
    units.discard("")
    return units.pop() if len(units) == 1 else None


def _outcome_definition(
    snapshot: DatasetSnapshot, hypothesis: Mapping[str, Any]
) -> dict[str, Any] | None:
    """What the outcome is, from the dictionary meaning and unit of the columns it is made from
    and the transforms that make it; None when a source column has no meaning."""
    program = hypothesis["program"]
    sources = outcome_sources(program)
    said = []
    for column in sources:
        entry = _entry(snapshot, column)
        if not entry.get("meaning"):
            return None
        unit = f"; unit: {entry['unit']}" if entry.get("unit") else ""
        said.append(f"{column}: {str(entry['meaning']).rstrip('.')}{unit}")
    made = [
        f"{t['into']} = {t['kind'].replace('_', ' ')} of {', '.join(t['variables'])}"
        for t in program.get("transforms") or []
        if t.get("into")
    ]
    definition = "; ".join(said) + (f" (made as {'; '.join(made)})" if made else "")
    return {"definition": definition, "source_columns": sources}


def _learns(kind: str, column: str, card: DataCard | None) -> bool:
    """Whether a transform of ``kind`` learns a parameter from the rows of ``column``. A reverse of
    a column the card does not describe is counted as learning: it may not be stated as fixed."""
    if kind != "reverse":
        return kind in _LEARNED
    variable = card.variable(column) if card is not None else None
    if variable is None:
        return True
    return variable.type == "numeric" and card_bounds(variable) is None


def _preprocessing(
    plan: AnalysisPlan, cards: Mapping[str, DataCard] | None
) -> list[dict[str, str]]:
    """The locked transforms that learn a value from the rows; empty when none does."""
    return [
        {
            "step": f"{h['id']}: {t['kind']} of {column} ({_LEARNED[t['kind']]})",
            "fitted_on": "the rows of the estimate itself (an inferential estimate; there is no "
            "held-out set)",
        }
        for h in plan.hypotheses
        for t in h["program"].get("transforms") or []
        for column in t.get("variables") or []
        if _learns(str(t.get("kind")), column, (cards or {}).get(h["id"]))
    ]


def _known_at(snapshot: DatasetSnapshot, columns: Sequence[str]) -> str | None:
    """When the columns became known, from the timeline's confirmed tiers: the tier when they
    share one, else the tiers in order from the earliest to the latest. None when the timeline
    leaves one column unconfirmed (a model's reading is not a record)."""
    timeline = snapshot.timeline
    if timeline is None or not columns:
        return None
    tiers: set[str] = set()
    for column in columns:
        claim = timeline.columns.get(column)
        if claim is None or claim.status != "confirmed" or claim.value is None:
            return None
        tiers.add(str(claim.value))
    ordered = [t for t in timeline.tiers if t in tiers]
    return ordered[0] if len(ordered) == 1 else f"{ordered[0]} to {ordered[-1]}"


def _input_groups(
    hid: str, program: Mapping[str, Any], snapshot: DatasetSnapshot, missing: _Missing
) -> list[dict[str, Any]]:
    """The columns the estimate of ``hid`` reads besides its outcome: the exposure and the
    adjusters, each with the time it became known."""
    exposure = (
        [str(c) for c in program["exposure"]]
        if isinstance(program["exposure"], list)
        else [str(program["exposure"])]
    )
    adjusters = [str(c) for c in program.get("covariates") or []]
    found = []
    for suffix, name, names in (
        ("exposure", "Exposure", exposure),
        ("adjusters", "Adjusters", adjusters),
    ):
        if not names:
            continue
        known = _known_at(snapshot, names)
        if known is None:
            missing.add(
                f"when {', '.join(names)} became known",
                f"input group {hid}-{suffix}",
                "confirm the time order of the columns in the dataset stage",
            )
        found.append(
            {
                "group_id": f"{hid}-{suffix}",
                "name": f"{name}: {', '.join(names)}",
                "columns": len(names),
                "column_names": names,
                "known_at": known,
                "used": True,
                "note": None,
            }
        )
    return found


def _metric_unit(
    unit: str | None, family: str, rule: Mapping[str, Any], metric_id: str, missing: _Missing
) -> str:
    """The unit of the estimate in words. A family that estimates a difference in the outcome's
    units takes the outcome's unit (named missing when the dictionary has none); another family
    takes the words of its method contract."""
    try:
        contract = CONTRACTS[AnalysisFamily(family)]
    except (KeyError, ValueError):
        contract = None
    if contract is not None and not differs_in_outcome_units(contract):
        return contract.metric_words
    if unit is None:
        missing.add(
            f"unit of the outcome of {metric_id}",
            f"metric {metric_id}",
            "add the unit to the data dictionary",
        )
        return (
            contract.metric_words
            if contract is not None
            else str(rule.get("metric") or family).replace("_", " ")
        )
    return unit


def assurance_target(plan: AnalysisPlan) -> str:
    """What the locked plan aimed for: E3 when it holds a confirmatory hypothesis (S5 plans two
    independent computations of it), otherwise E1."""
    return "E3" if any(_label(h) == "confirmatory" for h in plan.hypotheses) else "E1"


def assurance_level(plan: AnalysisPlan, bundle: EvidenceBundle) -> str:
    """The assurance reached, from E1 to E3 (``quality.assurance.achieved``); E4 is never given
    here because it needs every quality gate cleared and the artifacts attached, which this
    package does not decide. Only an analysis the package classes confirmatory counts: an
    exploratory estimate, however many times computed, reaches E1.

    - E1: no confirmatory estimate was computed.
    - E2: a confirmatory estimate was computed, but at least one only once, or its second
      computation gave another number or did not run (S5: computed once is never the highest).
    - E3: every confirmatory estimate was computed on two independent paths that agree."""
    confirmatory = {h["id"] for h in plan.hypotheses if _label(h) == "confirmatory"}
    results = [
        r
        for r in bundle.confirmatory_results
        if r.get("hypothesis_id") in confirmatory
        and (r.get("estimate") or {}).get("value") is not None
    ]
    if not results:
        return "E1"
    if any(computed_once(r) or second_path_differs(r) for r in results):
        return "E2"
    return "E3"


def _reference_of(plan: AnalysisPlan, result: Mapping[str, Any] | None) -> str | None:
    """The published sources of the estimation method a main result shows it ran; None when the
    result shows none that has a source."""
    if result is None:
        return None
    keys = [
        k
        for k in methods_used(plan, {str(result.get("experiment_id")): result}, [])
        if k in ("hc3", "cluster_cr1", "welch", "tost")
    ]
    cited = "; ".join(
        f"{s['authors']} ({s['year']}). {s['title']}. {s['venue']}"
        + (f". doi:{s['doi']}" if s.get("doi") else "")
        for key in keys
        for s in METHODS[key]["sources"]
    )
    return cited or None


def _documented_end(snapshot: DatasetSnapshot, column: str, name: str) -> float | None:
    """The floor or the ceiling of a column from the scale range the researcher confirmed in the
    data checks, never from the rows (an observed extreme is an individual's value); None when no
    confirmed range names it."""
    for check in snapshot.data_checks:
        if (
            check.get("kind") == "range"
            and check.get("columns") == [column]
            and check.get("source_mark") == "researcher"
        ):
            end = (check.get("params") or {}).get("min" if name == "floor_share" else "max")
            return None if end is None else float(end)
    return None


def _outcome_end_descriptives(
    plan: AnalysisPlan, snapshot: DatasetSnapshot, run_of: Mapping[str, str]
) -> list[dict[str, Any]]:
    """The share of the rows at the zero, the floor and the ceiling of each outcome, from the
    screening findings of the snapshot (read on the whole table, the outcome alone)."""
    kinds = {
        "zero_share": "0",
        "floor_share": "lowest observed value",
        "ceiling_share": "highest observed value",
    }
    ends = {"zero_share": "", "floor_share": "floor", "ceiling_share": "ceiling"}
    found: list[dict[str, Any]] = []
    for h in plan.hypotheses:
        outcome = h["program"]["outcome"]
        outcomes = outcome if isinstance(outcome, list) else [outcome]
        # an outcome a transform makes of table columns is read on the columns it comes from
        transforms = h["program"].get("transforms") or []
        outcomes = [
            *outcomes,
            *(v for t in transforms if t.get("into") in outcomes for v in t.get("variables") or []),
        ]
        for f in snapshot.findings:
            name = f.statistic.name if f.statistic else None
            if f.check_id != "floor_ceiling" or name not in kinds or not f.columns:
                continue
            if f.columns[0] not in outcomes:
                continue
            at = f.counts.get("n_zero" if name == "zero_share" else "n_at_end")
            rows = f.counts.get("n_rows")
            shown = f.statistic.value
            if at is not None and rows and shown is not None:
                documented = _documented_end(snapshot, f.columns[0], name)
                where = (
                    f"scored {kinds[name]}"
                    if name == "zero_share"
                    else f"at the scale's {ends[name]}, {documented:g}"
                    if documented is not None
                    else f"at the {kinds[name]}"
                )
                said = f"{at} of {rows} ({shown:.1%}) of {f.columns[0]} {where}"
            else:
                said = f"Share of rows where {f.columns[0]} is {kinds[name]} (all table rows)"
            found.append(
                {
                    "descriptive_id": f"{h['id']}-outcome-{name}",
                    "analysis_id": f"{h['id']}-analysis",
                    "metric_id": None,
                    "label": said,
                    "value": f.statistic.value,
                    "n": f.counts.get("n_rows"),
                    "unit": "share",
                    "run_ids": [run_of[h["id"]]] if h["id"] in run_of else [],
                }
            )
    return found


def _specification(
    plan: AnalysisPlan,
    lock: Lock,
    snapshot: DatasetSnapshot,
    question: str | None,
    missing: _Missing,
    warnings: list[str],
    cards: Mapping[str, DataCard] | None = None,
) -> dict[str, Any]:
    planned = plan.hypotheses
    lead = next((h for h in planned if h.get("role") == "primary"), planned[0])
    labels = {_label(h) for h in planned}
    if question is None:
        question = next(
            (q.get("question") for q in snapshot.question_map if q.get("question")), None
        )
    if not question:
        missing.add("title and question", "protocol.specification", "send the research case")
        question = _NOT_PROVIDED
    claim = {"causal": "causal", "prediction": "predictive"}.get(
        held_claim_of(plan, lead), "descriptive"
    )
    metrics: list[dict[str, Any]] = []
    treatments: list[dict[str, Any]] = []
    hypotheses: list[dict[str, Any]] = []
    analyses: list[dict[str, Any]] = []
    rules: list[str] = []
    exclusions: list[str] = []
    prior: list[str] = []
    inputs: list[dict[str, Any]] = []
    interval = f"{CI_LEVEL:.0%} confidence interval"
    family = plan.family_structure
    for h in planned:
        hid, program, rule = h["id"], h["program"], h.get("decision_rule") or {}
        outcome = _outcome(h)
        direction = str(rule.get("direction") or "")
        target, reference = _levels(h)
        metric_id = f"{hid}-estimate"
        if direction not in ("< 0", "> 0"):
            warnings.append(
                f"{hid} predicts no direction ({direction or 'none'}), so its metric is shown as "
                "higher"
            )
        groups = _input_groups(hid, program, snapshot, missing)
        inputs += groups
        unit = _metric_unit(
            _outcome_unit(snapshot, h), str(program["family"]), rule, metric_id, missing
        )
        metrics.append(
            {
                "metric_id": metric_id,
                "name": f"{rule.get('metric') or program['family']} of {outcome}",
                "definition": _measure(h),
                "unit": unit,
                "direction": "lower" if direction == "< 0" else "higher",
                "aggregation": f"one {program['family']} estimate on the confirmation rows",
                "granularity": "the rows analysed",
                "primary": h.get("role") == "primary",
                "valid_min": None,
                "valid_max": None,
            }
        )
        for suffix, role, name in (
            ("target", "proposed", target),
            ("reference", "control", reference),
        ):
            treatments.append(
                {
                    "treatment_id": f"{hid}-{suffix}",
                    "name": name,
                    "role": role,
                    "model": program["family"],
                    "inputs": [g["group_id"] for g in groups],
                    "grid": {},
                }
            )
        hypotheses.append(
            {
                "hypothesis_id": hid,
                "statement": h["statement"],
                "priority": "primary"
                if h.get("role") == "primary" and _label(h) == "confirmatory"
                else "secondary",
                "status": "planned",
                # the contract asks a primary hypothesis for a confirmatory analysis, so the lead
                # of an exploratory plan is listed secondary and says why
                "reason": (
                    "the plan's primary hypothesis, listed secondary because it is labelled "
                    "exploratory" + (f": {h['label_reason']}" if h.get("label_reason") else "")
                    if h.get("role") == "primary" and _label(h) != "confirmatory"
                    else None
                ),
                "metric_ids": [metric_id],
            }
        )
        decision = None
        if direction in ("< 0", "> 0"):
            decision = {
                "null_value": 0.0,
                "direction": "less" if direction == "< 0" else "greater",
                "min_effect": rule.get("sesoi"),
            }
        analyses.append(
            {
                "analysis_id": f"{hid}-analysis",
                "analysis_class": _label(h),
                "hypothesis_ids": [hid],
                "metric_id": metric_id,
                "estimand": _measure(h),
                "comparison": f"{target} versus {reference}",
                "method": f"{program['family']}, adjusted for "
                f"{_text(program.get('covariates') or 'nothing')}",
                "interval": interval,
                "unit_of_analysis": str(snapshot.split.get("unit_column") or "row"),
                "multiplicity": (
                    f"{family['secondary_correction']} across "
                    f"{len(family.get('order') or [])} hypotheses"
                    if family.get("secondary_correction")
                    else None
                ),
                "failure_policy": "A failed program is reported with its reason, never dropped.",
                "decision": decision,
            }
        )
        rules.append(
            _decision_words(hid, _label(h), rule, rule.get("alpha"))
            + _margin_source(plan.decisions, hid)
        )
        exclusions.append(_exclusion_rule(hid, program))
        prior_of = h.get("prior_knowledge") or {}
        prior.append(_prior_words(hid, prior_of))
        if prior_of.get("text"):
            missing.add(
                f"English wording of what the researcher had seen before {hid}",
                "protocol.specification.prior_knowledge",
                "record the researcher's reply in English",
            )
    for entry in plan.set_aside:
        hypotheses.append(
            {
                "hypothesis_id": entry["id"],
                "statement": f"{entry['id']} was set aside before the lock; the plan keeps no "
                "statement of it",
                "priority": "secondary",
                "status": "deferred",
                "reason": entry.get("reason") or "set aside before the lock",
                "metric_ids": [],
            }
        )
    if family.get("secondary_correction"):
        rules.append(
            f"The secondary hypotheses are adjusted by {family['secondary_correction']} across "
            f"{len(family.get('order') or [])} hypotheses."
        )
    rules.append(
        "The verdict of each hypothesis is decided by code from the interpretation table that "
        "the plan locked before the results were opened."
    )
    missing.add("the plan as written", "protocol.specification", "attach the plan as a document")
    outcome = _outcome_definition(snapshot, lead)
    if outcome is None:
        missing.add(
            f"meaning of {_outcome(lead)}",
            "protocol.specification.outcome",
            "add the meaning of the outcome's columns to the data dictionary",
        )
    return {
        "ees_id": plan.id,
        "version": plan.version,
        "sha256": lock.spec_hash,
        "document_artifact_id": None,
        "title": question,
        "question": question,
        "objective": lead["statement"],
        "population": str(
            # what code stated the rows are, in English; the plan's free-text population is the
            # researcher's or a model's words in their language, so it is not carried
            _spoken(lead.get("speaks_for")) or _population_rule(lead["program"])
        ),
        "claim_kind": claim,
        "classification": {
            "objectives": ["comparison"],
            "methods": ["observational_evaluation"],
            "strategy": labels.pop() if len(labels) == 1 else "confirmatory",
            "result_kinds": ["empirical_finding"],
            "templates": [],
        },
        "assurance_target": None,  # set from the bundle once the results are read
        "units": [],
        "factors": [],
        "inputs": inputs,
        "treatments": treatments,
        "metrics": metrics,
        "hypotheses": hypotheses,
        "analyses": analyses,
        "decision_rule": " ".join(rules),
        "exclusion_rule": "; ".join(exclusions),
        "prior_knowledge": prior,
        **({"outcome": outcome} if outcome is not None else {}),
        # every family is fitted as locked: nothing is tuned on the data
        "tuning": "none",
        "preprocessing": _preprocessing(plan, cards),
    }


def _flow_descriptives(
    figures: Sequence[Mapping[str, Any]], hypothesis_of: Mapping[str, str], run_ids: set[str]
) -> list[dict[str, Any]]:
    """The row counts of each step of a program that has a run in the package; a dry run of a
    program that never posted names no run."""
    found: list[dict[str, Any]] = []
    for figure in figures:
        if figure.get("chart_key") != "flow_diagram":
            continue
        for experiment_id, steps in (figure["data"].get("programs") or {}).items():
            if experiment_id not in run_ids:
                continue
            for i, step in enumerate(steps):
                if isinstance(step.get("rows"), int):
                    found.append(
                        {
                            "descriptive_id": f"{experiment_id}-step-{i}",
                            "analysis_id": f"{hypothesis_of[experiment_id]}-analysis",
                            "metric_id": None,
                            "label": f"Rows after: {step['step']}",
                            "value": step["rows"],
                            "n": step["rows"],
                            "unit": "rows",
                            "run_ids": [experiment_id],
                        }
                    )
    return found


def _table_one_descriptives(
    figures: Sequence[Mapping[str, Any]],
    snapshot: DatasetSnapshot,
    hypothesis_of: Mapping[str, str],
    run_ids: set[str],
) -> list[dict[str, Any]]:
    """Table 1 of each program that has a run in the package, one descriptive per group count and
    per statistic of a covariate in a group, from the answer of ``table_one``."""
    units = {str(d.get("column")): str(d.get("unit") or "") for d in snapshot.dictionary}
    found: list[dict[str, Any]] = []
    for figure in figures:
        if figure.get("chart_key") != "table_one":
            continue
        for table in (figure["data"].get("hypotheses") or {}).values():
            entry = table["experiment_id"]
            if entry not in run_ids:
                continue
            analysis_id = f"{hypothesis_of[entry]}-analysis"
            for group in table["groups"]:
                base = f"{entry}-table-one-{group['label']}"
                where = f"{table['exposure']} = {group['label']}"
                found.append(
                    {
                        "descriptive_id": f"{base}-n",
                        "analysis_id": analysis_id,
                        "metric_id": None,
                        "label": f"Table 1, rows: {where}",
                        "value": group["n"],
                        "n": group["n"],
                        "unit": "rows",
                        "run_ids": [entry],
                    }
                )
                for column in group["columns"]:
                    name, unit = column["column"], units.get(column["column"], "")
                    stats: list[tuple[str, float, str]] = []
                    if column["kind"] == "numeric":
                        mean = column["mean"]
                        if mean is not None:
                            signed = -mean["abs"] if mean["negative"] else mean["abs"]
                            stats.append(("mean", signed, unit))
                        if column["sd"] is not None:
                            stats.append(("sd", column["sd"], unit))
                    else:
                        stats += [
                            (f"share of {level['label']}", level["share"], "share")
                            for level in column["levels"]
                        ]
                    found += [
                        {
                            "descriptive_id": f"{base}-{name}-{what}",
                            "analysis_id": analysis_id,
                            "metric_id": None,
                            "label": f"Table 1, {name} {what}: {where}",
                            "value": value,
                            "n": column["n"],
                            "unit": stat_unit,
                            "run_ids": [entry],
                        }
                        for what, value, stat_unit in stats
                    ]
    return found


def _observations(
    attempts: Sequence[Mapping[str, Any]],
    runs: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    metric_ids: set[str],
    hypothesis_of: Mapping[str, str],
    others: Mapping[str, tuple[str, float | None]],
) -> list[dict[str, Any]]:
    """One observation per attempt of each completed run: the estimate the run computed on an
    attempt that succeeded, and no value on an attempt that did not. A run that computed a number
    outside the comparisons (``others``: the Freedman-Lane p, the missing-data sensitivity
    estimate) is recorded on the metric of that number; one of them that computed none, because
    the analysis was not needed or left a gap, has nothing to record and gets no observation."""
    estimates = {c["comparison_id"]: (c["metric_id"], c["estimate"]) for c in comparisons}
    completed = {r["run_id"] for r in runs if r["status"] == "completed"}
    found: list[dict[str, Any]] = []
    for attempt in attempts:
        run_id = attempt["run_id"]
        metric_id, value = estimates.get(
            run_id, others.get(run_id, (f"{hypothesis_of.get(run_id)}-estimate", None))
        )
        if run_id not in completed or metric_id not in metric_ids:
            continue
        if run_id in others and value is None and run_id not in estimates:
            continue
        succeeded = attempt["exit_reason"] == "succeeded"
        value = value if succeeded else None
        found.append(
            {
                "observation_id": f"OBS-{attempt['attempt_id']}",
                "run_id": run_id,
                "attempt_id": attempt["attempt_id"],
                "metric_id": metric_id,
                "status": "recorded"
                if value is not None
                else "not_recorded"
                if succeeded
                else "failed",
                "value": value,
            }
        )
    return found


def _permutation_metric(hid: str) -> str:
    return f"{hid}-permutation-p"


def _other_estimates(
    bundle: EvidenceBundle, run_ids: set[str]
) -> dict[str, tuple[str, float | None]]:
    """The number each run outside the comparisons computed, as (metric id, value): the
    Freedman-Lane p of its program, and the estimate of the missing-data sensitivity run at the
    imputation shift nearest zero. None when the run computed no such number."""
    found: dict[str, tuple[str, float | None]] = {}
    for entry in bundle.robustness:
        hid = entry.get("hypothesis_id")
        if entry.get("kind") == "freedman_lane" and entry.get("experiment_id") in run_ids:
            computed = entry.get("status") == "computed"
            found[entry["experiment_id"]] = (
                _permutation_metric(hid),
                entry["p_value"] if computed else None,
            )
        elif entry.get("kind") == "missing_data_sensitivity" and f"{hid}-sensitivity" in run_ids:
            grid = entry.get("grid") or []
            row = min(grid, key=lambda r: abs(r["delta_sd"])) if grid else None
            found[f"{hid}-sensitivity"] = (
                f"{hid}-estimate",
                None if row is None else row["estimate"],
            )
    return found


def _trust(
    plan: AnalysisPlan,
    comparisons: Sequence[Mapping[str, Any]],
    checks: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Beside the grade, per hypothesis, what a reader weighs it with: how many specifications
    were computed, how many of them have the sign of the primary estimate and how many have an
    interval that excludes zero, the power of the confirmation part at the smallest effect of
    interest (None when the plan records none) and the checks that failed. Every value is read
    from a computed row; none of them changes a verdict or a grade."""
    found: dict[str, dict[str, Any]] = {}
    for h in plan.hypotheses:
        hid = h["id"]
        own = [c for c in comparisons if c["analysis_id"] == f"{hid}-analysis"]
        main = next((c for c in own if c["role"] == "primary"), None)
        found[hid] = {
            "specifications": len(own),
            "same_sign": 0
            if main is None
            else sum((c["estimate"] > 0) == (main["estimate"] > 0) for c in own),
            "exclude_zero": sum(
                c["ci_low"] is not None and not c["ci_low"] <= 0 <= c["ci_high"] for c in own
            ),
            "power_at_sesoi": (h.get("split_choice") or {}).get("power"),
            "failed_checks": [
                c["check_id"]
                for c in checks
                if c["analysis_id"] == f"{hid}-analysis" and c["status"] == "violated"
            ],
        }
    return found


def _next_step_of(verdict: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> tuple[str, str]:
    """The next step of a main verdict and why, by code: the step the finding settled; else the
    step of the first flag of the verdict that names one; else more data, when the confirmation
    part of the plan has less power at the smallest effect of interest than the plan wants. An
    empty step when none of them applies."""
    if verdict.get("next_step"):
        return str(verdict["next_step"]), str(verdict.get("next_step_note") or "")
    flags = verdict.get("flags") or []
    for name, step, why in NEXT_STEP_FLAGS:
        if name in flags:
            return step, why
    power = (hypothesis.get("split_choice") or {}).get("power")
    wanted = (hypothesis.get("decision_rule") or {}).get("mde_power")
    if power is not None and wanted is not None and power < wanted:
        return (
            "collect_more_data",
            f"power {power:g} at the SESOI, below {wanted:g}",
        )
    return "", ""


def _next_steps(package: dict[str, Any]) -> list[dict[str, str]]:
    """What to do next, each as ``{what, why, test}``: the test of each explanation of a reading,
    what would change a reading with its next study, and the draft of the next study."""
    found: list[dict[str, str]] = []
    reading = (package["results"].get("interpretation") or {}).get("readings") or []
    for item in reading:
        for e in item.get("explanations") or []:
            if e.get("test"):
                found.append({"what": e["kind"], "why": e["statement"], "test": e["test"]})
        if change := item.get("would_change"):
            found.append(
                {
                    "what": "what would change the reading",
                    "why": change["text"],
                    "test": change["next_study"],
                }
            )
    if study := package["results"].get("next_study"):
        found.append(
            {
                "what": "next study drafted from the exploration",
                "why": f"candidate {study['candidate_id']} reached tier "
                f"{study['confirmation_tier']}",
                "test": study["statement"],
            }
        )
    return found


_MARK = re.compile(r"\{\{([A-Za-z0-9_.:-]+)\}\}")


def _shown(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def resolve_marks(
    package: dict[str, Any], quoted: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """The package with each ``{{key}}`` mark of its published texts (the findings and the
    interpretation) printed from the fact of ``quoted`` (by default
    ``results.interpretation.facts``) that has that key. A mark with no fact stays as written,
    is named in ``quality.validation.warnings`` and fails the package check."""
    results = package["results"]
    if quoted is None:
        quoted = (results.get("interpretation") or {}).get("facts") or []
    facts = {f["key"]: f["value"] for f in quoted if f.get("value") is not None}
    left: list[str] = []

    def fill(match: re.Match[str]) -> str:
        if match.group(1) in facts:
            return _shown(facts[match.group(1)])
        left.append(match.group(1))
        return match.group(0)

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            return _MARK.sub(fill, node)
        if isinstance(node, list):
            return [walk(x) for x in node]
        if isinstance(node, dict):
            return {k: (v if k == "facts" else walk(v)) for k, v in node.items()}
        return node

    for key in ("findings", "interpretation", "next_steps"):
        if key in results:
            results[key] = walk(results[key])
    if left:
        warnings = package["quality"]["validation"]["warnings"]
        named = ", ".join(sorted(set(left)))
        warnings.append(f"a text quotes a fact that is not recorded: {named}")
    return package


def _added_analyses(
    bundle: EvidenceBundle,
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    clock: datetime,
    missing: _Missing,
) -> list[dict[str, Any]]:
    """One exploratory analysis per candidate found after the unseal, with its tier. A candidate
    that names no hypothesis of the plan is left out and named missing."""
    hypotheses = {h["id"]: h for h in plan.hypotheses}
    found: list[dict[str, Any]] = []
    for candidate in bundle.candidates:
        details = candidate.details
        card = details.get("card") or {}
        hid = details.get("hypothesis_id")
        if hid not in hypotheses:
            missing.add(
                f"analysis of the candidate {candidate.claim_key}",
                "results.added_analyses",
                "name the hypothesis of the candidate",
            )
            continue
        program = hypotheses[hid]["program"]
        outcome = _text(program["outcome"])
        if card.get("kind") == "redesign":
            estimand = f"{_text(program['exposure'])} on {outcome}, redesigned"
            comparison = "the main comparison with the covariates or population the redesign set"
            method = str(card["confirmation"]["test"].get("metric"))
        elif card.get("kind") == "screen":
            exposure = _text(card["exposure"])
            estimand = f"association of {outcome} with {exposure}"
            comparison = (
                f"{exposure} = {card['one']} versus the other value"
                if card.get("one") is not None
                else f"{exposure}, per standard deviation"
            )
            method = "association_coefficient"
        else:
            exposure = _text(program["exposure"])
            estimand = f"interaction of {card.get('modifier')} with {exposure} on {outcome}"
            comparison = f"{card.get('modifier')} = {card.get('level')} versus the other levels"
            method = "interaction_coefficient"
        found.append(
            {
                "analysis_id": f"cand-{candidate.claim_key}",
                "analysis_class": "exploratory",
                "hypothesis_ids": [hid],
                "metric_id": f"{hid}-estimate",
                "estimand": estimand,
                "comparison": comparison,
                "method": f"{method}, {details.get('adjustment')}",
                "interval": None,
                "unit_of_analysis": str(snapshot.split.get("unit_column") or "row"),
                "multiplicity": details.get("adjustment"),
                "failure_policy": "A candidate that fails its test is kept with its reason and "
                "never judged.",
                "decision": None,
                "added_at": (_when(card.get("added_at")) or clock).isoformat(),
                "reason": "found after the unseal as a post hoc analysis; confirmation tier "
                f"{candidate.confirmation_tier.value}"
                + (f"; {card['framing']}" if card.get("framing") else ""),
            }
        )
    return found


def _figures(
    plan: AnalysisPlan,
    bundle: EvidenceBundle,
    flow: Sequence[Mapping[str, Any]],
    descriptives: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    analyses: Sequence[Mapping[str, Any]],
    run_ids: set[str],
    units: Mapping[str, str],
    hypothesis_of: Mapping[str, str],
) -> list[dict[str, Any]]:
    questions = {s["id"]: s.get("question") or s["id"] for s in plan.figure_slots}
    found: list[dict[str, Any]] = []
    for figure in bundle.tables_and_figures:
        key, data = figure.get("chart_key"), figure.get("data") or {}
        title = questions.get(figure.get("slot_id"), str(figure.get("slot_id")))
        if key == "flow_diagram":
            rows = [
                {"program": eid, "step": str(s["step"]), "rows": s["rows"]}
                for eid, steps in (data.get("programs") or {}).items()
                for s in steps
                if isinstance(s.get("rows"), int)
            ]
            sources = [d["descriptive_id"] for d in flow]
            if rows and sources:
                found.append(
                    {
                        "figure_id": figure["slot_id"],
                        "chart_key": key,
                        "title": title,
                        "chart": "table",
                        "x": {"field": "step", "label": "Step", "unit": None},
                        "y": {"field": "rows", "label": "Rows", "unit": "rows"},
                        "group": "program",
                        "rows": rows,
                        "source_ids": sources,
                    }
                )
    tables = [
        table
        for figure in bundle.tables_and_figures
        if figure.get("chart_key") == "table_one"
        for table in (figure["data"].get("hypotheses") or {}).values()
    ]
    return [
        *found,
        *outcome_figures(tables, descriptives, units, hypothesis_of, run_ids),
        *estimate_figures(comparisons, analyses, hypothesis_of, units),
    ]


def _deviations(bundle: EvidenceBundle, run_ids: Sequence[str]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for i, entry in enumerate(bundle.deviation_log, 1):
        declared = _when(entry.get("at"))
        if not entry.get("what") or declared is None:
            continue
        kind = entry.get("type")
        named = [
            r for r in run_ids if re.search(rf"(?<![\w-]){re.escape(r)}(?![\w-])", entry["what"])
        ]
        found.append(
            {
                "deviation_id": f"D{i}",
                "kind": "error" if kind == "result_not_used" else "adjustment",
                "description": entry["what"],
                "planned": str(entry.get("original") or ""),
                "ran": str(entry.get("why") or ""),
                "found": str(entry.get("impact") or ""),
                "declared_at": declared.isoformat(),
                "severity": _SEVERITY.get(str(kind), "minor"),
                "affected_run_ids": named,
                "remediation": None,
                "check": None,
            }
        )
    return found


def result_package(
    plan: AnalysisPlan,
    lock: Lock,
    snapshot: DatasetSnapshot,
    bundle: EvidenceBundle,
    run_record: Mapping[str, Any] | None,
    question: str | None = None,
    *,
    now: datetime | None = None,
    models: Sequence[StageModelUse] = (),
    cards: Mapping[str, DataCard] | None = None,
    artifacts: Sequence[Mapping[str, Any]] = (),
) -> ExperimentResultPackage | None:
    """The package, or None when the plan has no hypothesis to state results for.

    ``run_record`` is the record of when the run started, its runs, attempts and environment; None
    when the run kept none. ``question`` is the researcher's problem in words. ``models`` names the
    model of each role of each stage; the package holds provider and model id only."""
    if not plan.hypotheses:
        return None
    missing, warnings = _Missing(), []
    record = dict(run_record or {})
    spec = _specification(plan, lock, snapshot, question, missing, warnings, cards)
    hid_of = {s.entry_id: s.hypothesis_id for s in slots(plan, sensitivity=True)}
    labels = {h["id"]: _label(h) for h in plan.hypotheses}
    seeds = (bundle.replication_package.get("seeds") or {}).get("programs") or {}
    receipts = bundle.replication_package.get("envelope_result_sha256") or {}
    units = {m["metric_id"][: -len("-estimate")]: m["unit"] for m in spec["metrics"]}
    clock = now or datetime.now(UTC)

    # environments, runs, attempts
    environments: list[dict[str, Any]] = []
    for env in record.get("environments") or []:
        if _SHA.match(str(env.get("lockfile_sha256"))):
            environments.append(env)
        else:
            missing.add(
                "environment lockfile digest",
                "provenance.environments",
                "run the stage from a checkout that holds uv.lock",
            )
    if not environments:
        missing.add(
            "environment",
            "provenance.environments",
            "record the runtime and the lockfile of the run",
        )
    environment_id = environments[0]["environment_id"] if environments else None
    started = _when(record.get("started_at"))
    if started is None:
        missing.add("start time of the run", "execution.started_at", "record the start of the run")
        started = _when(lock.locked_at) or clock
    kept = {r["run_id"]: r for r in record.get("runs") or []}
    runs: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    for slot in slots(plan, sensitivity=True):
        found = kept.get(slot.entry_id)
        if found is None and slot.entry_id not in receipts:
            continue
        job_id = (found or {}).get("job_id") or f"local-{slot.entry_id}"
        status, reason = (
            (found["status"], found.get("status_reason")) if found else ("completed", None)
        )
        if (
            status in {"failed", "skipped", "censored", "cancelled"}
            and not str(reason or "").strip()
        ):
            reason = "the run record gives no reason"
        runs.append(
            {
                "run_id": slot.entry_id,
                "job_id": job_id,
                "ees_version": plan.version,
                "phase": labels[slot.hypothesis_id],
                "status": status,
                "status_reason": reason,
            }
        )
        jobs.append(
            {
                "job_id": job_id,
                "treatment_id": f"{slot.hypothesis_id}-target",
                "levels": {},
                "seed": seeds.get(slot.entry_id),
                "split_id": _SPLIT_ID,
            }
        )
    if record.get("attempts") is None:
        missing.add(
            "attempts and exit reasons of the runs",
            "execution.attempts",
            "record each execution of a program",
        )
    run_ids = {r["run_id"] for r in runs}
    attempts = [
        {**a, "environment_id": environment_id if a.get("environment_id") else None}
        for a in record.get("attempts") or []
        if a["run_id"] in run_ids
    ]

    # design
    parts = snapshot.split.get("parts") or {}
    if _SPLIT_ID not in parts:
        missing.add(
            "rows of the confirmation part",
            "design.randomization",
            "record the split sizes in the snapshot",
        )
    split_method = snapshot.split.get("method") or snapshot.split.get("kind")
    if not split_method:
        missing.add(
            "split method", "design.randomization", "record the split method in the snapshot"
        )
    # The draw counts from the digest of the primary file. Without one the seed field (an integer
    # in the contract) holds the run's base seed and the digest is already named missing.
    primary_sha = str(primary_source(snapshot).get("sha256"))
    draw_seed = split_seed(primary_sha) if _SHA.match(primary_sha) else base_seed(lock)
    design = {
        "matrix_id": f"MX-{lock.program_hash[:8]}",
        "ees_version": plan.version,
        "sha256": lock.program_hash,
        "generation_mode": "full",
        "jobs": jobs,
        "randomization": {
            "method": str(split_method or _NOT_PROVIDED),
            # The confirmatory fits use the confirmation rows only; no part is held out of a fit.
            "seeds": sorted({j["seed"] for j in jobs if j["seed"] is not None}),
            "splits": [
                {
                    "split_id": _SPLIT_ID,
                    "seed": draw_seed,
                    "method": str(split_method or _NOT_PROVIDED),
                    "hash": lock.split_digest,
                    "n_train": 0,
                    "n_test": int(parts.get(_SPLIT_ID) or 0),
                    "facts": {k: v for k, v in parts.items() if isinstance(v, int | float)},
                }
            ],
        },
    }

    # results
    hypothesis_of = hid_of
    forks = {
        f["program"]["experiment_id"]: f
        for r in plan.robustness.values()
        for f in (r.get("forks") or [])
    }
    comparisons: list[dict[str, Any]] = []
    failed: dict[str, dict[str, Any]] = {}

    def comparison(
        entry_id: str,
        estimate: Mapping[str, Any],
        role: str,
        label: str,
        note: str | None,
        method: str | None,
    ) -> None:
        hid = hypothesis_of[entry_id]
        low, high = estimate.get("ci_low"), estimate.get("ci_high")
        level: float | None = CI_LEVEL
        if low is None or high is None or not low <= estimate["value"] <= high:
            low = high = level = None
            note = "; ".join(filter(None, [note, "the interval is not on the estimate"]))
        comparisons.append(
            {
                "comparison_id": entry_id,
                "analysis_id": f"{hid}-analysis",
                "role": role,
                "label": label,
                "metric_id": f"{hid}-estimate",
                "target_treatment_id": f"{hid}-target",
                "control_treatment_id": f"{hid}-reference",
                "run_ids": [entry_id],
                "excluded": [],
                "estimate": estimate["value"],
                "ci_low": low,
                "ci_high": high,
                "ci_level": level,
                "method": f"{estimate.get('metric')} ({method or 'standard errors not recorded'})",
                "per_seed": None,
                "note": note,
            }
        )

    for result in bundle.confirmatory_results:
        eid = result["experiment_id"]
        if eid in run_ids and (result.get("estimate") or {}).get("value") is not None:
            comparison(eid, result["estimate"], "primary", f"{eid}", None, result.get("se_method"))
            if result.get("marginal_effect"):
                comparisons[-1]["marginal_effect"] = result["marginal_effect"]
        elif eid in run_ids and result.get("not_computed"):
            failed[eid] = _failure(eid, result["not_computed"], attempts, "data")
    for entry in bundle.robustness:
        eid = entry.get("experiment_id")
        if (
            entry.get("kind") == "fork"
            and eid in run_ids
            and (entry.get("estimate") or {}).get("value") is not None
        ):
            fork = forks.get(eid) or {}
            comparison(
                eid,
                entry["estimate"],
                "robustness",
                str(fork.get("name") or eid),
                fork.get("change"),
                entry.get("se_method"),
            )
        elif entry.get("kind") == "fork" and eid in run_ids and entry.get("not_computed"):
            failed[eid] = _failure(eid, entry["not_computed"], attempts, "data")
    for slot in slots(plan, sensitivity=True):
        run = next((r for r in runs if r["run_id"] == slot.entry_id), None)
        if run and run["status"] in {"failed", "skipped", "cancelled"}:
            failed[slot.entry_id] = _failure(slot.entry_id, run["status_reason"], attempts)

    checks: list[dict[str, Any]] = []
    se_of = {
        r["experiment_id"]: r.get("se_method")
        for r in (*bundle.confirmatory_results, *bundle.robustness)
        if r.get("experiment_id") and r.get("se_method")
    }
    for d in bundle.diagnostics:
        eid = d.get("experiment_id")
        if eid in hypothesis_of and d.get("check"):
            evidence = f"value {d.get('value')}"
            if d["check"] == "heteroscedasticity" and d.get("bad") and se_of.get(eid) == "hc3":
                evidence += (
                    f". Heteroscedasticity check, p {d.get('value')}: HC3 standard errors were "
                    "used, so the interval does not assume equal variance"
                )
            checks.append(
                {
                    "check_id": f"{eid}-{d['check']}",
                    "analysis_id": f"{hypothesis_of[eid]}-analysis",
                    "assumption": str(d["check"]).replace("_", " "),
                    "status": "violated" if d.get("bad") else "met",
                    "evidence": evidence,
                }
            )
    for entry in bundle.robustness:
        if entry.get("kind") == "negative_control":
            estimate = entry.get("estimate")
            checks.append(
                {
                    "check_id": entry["experiment_id"],
                    "analysis_id": f"{entry['hypothesis_id']}-analysis",
                    "assumption": "the negative control outcome is not associated with the "
                    "exposure",
                    "status": "not_checked"
                    if estimate is None
                    else ("violated" if entry.get("associated") else "met"),
                    "evidence": entry.get("not_computed") or f"p {entry.get('p')}",
                }
            )

    main_p = {
        r["hypothesis_id"]: (r.get("estimate") or {}).get("p_value")
        for r in bundle.confirmatory_results
    }
    alpha_of = {h["id"]: (h.get("decision_rule") or {}).get("alpha", 0.05) for h in plan.hypotheses}
    for entry in bundle.robustness:
        if entry.get("kind") != "freedman_lane":
            continue
        hid = entry["hypothesis_id"]
        found = entry.get("status") == "computed" and main_p.get(hid) is not None
        agree = found and (entry["p_value"] <= alpha_of[hid]) == (main_p[hid] <= alpha_of[hid])
        checks.append(
            {
                "check_id": entry["experiment_id"],
                "analysis_id": f"{hid}-analysis",
                "assumption": "the model's p value and the Freedman-Lane permutation p value of "
                "the exposure lie on the same side of the level alpha",
                "status": "not_checked" if not found else ("met" if agree else "violated"),
                "evidence": f"permutation p {entry['p_value']}, model p {main_p[hid]}"
                if found
                else str(entry.get("gap") or "no estimate to compare with"),
            }
        )

    main_of = {s.hypothesis_id: s.entry_id for s in slots(plan) if s.kind == MAIN}
    compared = {c["comparison_id"] for c in comparisons}
    verdicts: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    estimates = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    acceptances = {
        a.hypothesis_id: a.model_dump(mode="json", exclude={"hypothesis_id"})
        for a in bundle.claim_acceptances
    }
    rules = {h["id"]: h.get("decision_rule") for h in plan.hypotheses}
    by_id = {h["id"]: h for h in plan.hypotheses}
    findings = {f.hypothesis_id: f for f in bundle.findings}
    for v in bundle.verdicts:
        hid = v["hypothesis_id"]
        if main_of.get(hid) != v["experiment_id"]:
            continue
        said = v["verdict"] if v["verdict"] in _KEPT_VERDICTS else "not_shown"
        why = v["reason"] if v.get("unresolved") else (v.get("statement") or v["reason"])
        gained = contribution(
            v["verdict"],
            (estimates.get(v["experiment_id"]) or {}).get("estimate"),
            rules.get(hid) or {},
        )
        if gained:
            why = f"{why} {gained}"
        found = v.get("assessment") or {}
        finding = findings.get(hid)
        if (
            finding is not None
            and found.get("value") in (*_WITHHELD, "conditional", "exploratory")
            and v["verdict"] in _KEPT_VERDICTS
        ):
            # the reason is the field a reader of the package is sure to read: a claim withheld
            # or conditional must not travel as the bare verdict of the planned test, so it opens
            # with the finding's own answer
            withheld = (
                f" Why: {str(found['reason']).rstrip('.')}." if found["value"] in _WITHHELD else ""
            )
            why = (
                f"{answer_words(finding)}{withheld} {next_step_words(finding)} "
                f"The planned test alone reads: {why}"
            )
        if note := v.get("adjustment_note"):
            why = f"{why} {note}"
        entry = {
            "hypothesis_id": hid,
            "verdict": said,
            "reason": why,
            "analysis_ids": [f"{hid}-analysis"],
            "comparison_ids": [v["experiment_id"]] if v["experiment_id"] in compared else [],
        }
        step, step_why = _next_step_of(v, by_id.get(hid) or {})
        if step:
            entry["next_step"] = step
            entry["next_step_note"] = step_why
        if v.get("identification"):  # absent on a bundle judged before identification existed
            entry["identification"] = v["identification"]
        # What the writing stage needs to see beside the verdict: the layers code reached and the
        # researcher's act. A claim that one computation alone produced is not confirmed, so the
        # assessment says inconclusive though the verdict word may still be supported.
        if found := v.get("assessment"):
            entry["assessment"] = {k: found[k] for k in ("value", "codes", "reason")}
        second = _second_path_of(estimates.get(v["experiment_id"]))
        if second is not None:
            entry["second_path"] = second
        entry["claim_acceptance"] = acceptances.get(hid) or {
            "accepted": False,
            "teach_back": None,
            "by": None,
            "at": None,
        }
        shown_estimate = (estimates.get(v["experiment_id"]) or {}).get("estimate")
        # absent when the plan hypothesis carries no prior-art summary
        lines = differences(
            by_id.get(hid) or {}, shown_estimate["metric"] if shown_estimate else None
        )
        if lines:
            entry["differences"] = lines
        for finding in contribution_findings(by_id.get(hid) or {}, lines):
            missing.add(
                f"contribution of {hid}: {finding}",
                "results.verdicts.differences",
                "state the prior work of the claim and the margin source in the plan",
            )
        verdicts.append(entry)
        for flag in v.get("flags") or []:
            flags.append(
                {
                    "flag_id": f"{hid}-{flag}",
                    "affected_ids": [
                        f"{hid}-analysis",
                        *([v["experiment_id"]] if v["experiment_id"] in compared else []),
                    ],
                    "severity": "warning",
                    # the judge's note for this result, in the researcher's units, over the
                    # general line of the flag
                    "rationale": v.get(_NOTE_OF.get(flag, "")) or words_of(flag),
                }
            )

    flow = _flow_descriptives(bundle.tables_and_figures, hypothesis_of, run_ids)
    descriptives = [
        *flow,
        *_table_one_descriptives(bundle.tables_and_figures, snapshot, hypothesis_of, run_ids),
        *_outcome_end_descriptives(
            plan,
            snapshot,
            {hid: eid for hid, eid in main_of.items() if eid in run_ids},
        ),
    ]
    deviations = _deviations(bundle, sorted(run_ids))
    if bundle.candidates:
        missing.add(
            "added analyses (candidates found after the unseal)",
            "results.added_analyses",
            "stamp each candidate with the time it was added",
        )
    added = _added_analyses(bundle, plan, snapshot, clock, missing)
    flags += [
        {
            "flag_id": f"{a['analysis_id']}-{SENSITIVE_FLAG}",
            "affected_ids": [a["analysis_id"]],
            "severity": "info",
            "rationale": FRAMING,
        }
        for a in added
        if any(
            f"cand-{c.claim_key}" == a["analysis_id"] and c.details.get("card", {}).get("framing")
            for c in bundle.candidates
        )
    ]

    # provenance
    data: list[dict[str, Any]] = []
    pii = bool(snapshot.sensitive_columns) or any(
        "pii" in str(a.get("kind", "")) for a in column_facts(snapshot)
    )
    for source in snapshot.sources:
        sha = str(source.get("sha256"))
        if not _SHA.match(sha):
            missing.add(
                f"digest of source {source.get('id')}",
                "provenance.data",
                "hash the file of the source",
            )
            continue
        states = source.get("states") or {}
        kind = source.get("data_kind") or "unknown"
        for key, label in (
            ("licence", "licence"),
            ("citation", "citation"),
            ("source_url", "address"),
        ):
            state = _field_state(source, key)
            if state == "none_by_nature":
                continue  # the field cannot exist for this data; its words say so
            if state == "proposed":
                missing.add(
                    f"confirmation of the {label} of source {source.get('id')}",
                    "provenance.data",
                    f"the researcher confirms the proposed {label} of the source",
                    pending=True,
                )
            elif state != "confirmed":
                missing.add(
                    f"{label} of source {source.get('id')}",
                    "provenance.data",
                    f"record the {label} of the source",
                )
        if kind in ("own_unpublished", "third_party_unpublished"):
            for key, label in (("availability", "availability"), ("ethics", "ethics basis")):
                if not source.get(key):
                    missing.add(
                        f"{label} of source {source.get('id')}",
                        "provenance.data",
                        f"the researcher states the {label} of the unpublished data",
                    )
        elif kind == "unknown" and states:
            missing.add(
                f"kind of data of source {source.get('id')}",
                "provenance.data",
                "the researcher says whether the data is published, their own or a third party's",
            )
        if not pii:
            missing.add(
                f"personal-data review of source {source.get('id')}",
                "provenance.data",
                "record whether the source holds personal data",
            )
        data.append(
            {
                "data_id": str(source["id"]),
                "name": str(source.get("filename") or source["id"]),
                "version": _or_none(source.get("release")) or NOT_ESTABLISHED,
                "uri": str(source.get("source_url") or source.get("filename") or source["id"]),
                "sha256": sha,
                "license": _or_none(source.get("licence")) or NOT_ESTABLISHED,
                "citation": _or_none(source.get("citation")) or NOT_ESTABLISHED,
                "doi": _or_none(source.get("doi")),
                "upload_id": _or_none(source.get("dataset_version_id")),
                "data_kind": kind,
                "states": {
                    package_key: states.get(key) or "unknown"
                    for key, package_key in _PACKAGE_FIELDS.items()
                },
                "availability": _or_none(source.get("availability")),
                "ethics": _or_none(source.get("ethics")),
                "personal_data": pii,
                "rows": int(source.get("rows") or 0),
                "columns": int(source.get("columns") or 0),
                "classes": {},
                "facts": {
                    k: v
                    for k, v in parts.items()
                    if isinstance(v, int) and source.get("role") == "primary"
                },
                **(
                    {"ida_summary": snapshot.ida_summary}
                    if snapshot.ida_summary and source.get("role") == "primary"
                    else {}
                ),
            }
        )
    try:
        main_source: Mapping[str, Any] | None = primary_source(snapshot)
    except ValueError:
        main_source = None
    code = replication_code(lock, main_source)
    if environments:
        library_versions = bundle.replication_package.get("library_versions")
        environments = [
            {**e, "library_versions": library_versions} if library_versions else e
            for e in environments
        ]

    for analysis in spec["analyses"]:
        hid = analysis["hypothesis_ids"][0]
        cited = _reference_of(plan, estimates.get(main_of.get(hid, "")))
        if cited is None:
            missing.add(
                f"published source of the method of {hid}",
                f"analysis {analysis['analysis_id']}",
                "run the main estimate so that its method is known",
            )
            continue
        analysis["reference"] = cited
        for treatment in spec["treatments"]:
            if treatment["treatment_id"].startswith(f"{hid}-"):
                treatment["reference"] = cited
    others = _other_estimates(bundle, run_ids)
    for hid in sorted(
        {
            metric.partition("-permutation-p")[0]
            for metric, _ in others.values()
            if metric.endswith("-permutation-p")
        }
    ):
        spec["metrics"].append(
            {
                "metric_id": _permutation_metric(hid),
                "name": f"Freedman-Lane permutation p of the exposure of {hid}",
                "definition": "the p value of the exposure from permuting the residuals of the "
                "reduced model",
                "unit": "probability",
                "direction": "lower",
                "aggregation": "one permutation p on the confirmation rows",
                "granularity": "the rows analysed",
                "primary": False,
                "valid_min": 0.0,
                "valid_max": 1.0,
            }
        )
    target = assurance_target(plan)
    spec["assurance_target"] = target

    package: dict[str, Any] = {
        "schema": PACKAGE_SCHEMA,
        "erp_id": f"ERP-{lock.spec_hash[:8]}",
        "version": bundle.version,
        "supersedes_version": bundle.version - 1 if bundle.version > 1 else None,
        "status": "partial" if verdicts else "blocked",
        "generated_at": clock.isoformat(),
        "generated_by": _generated_by(),
        "conventions": {
            "timezone": "UTC",
            "notes": [
                "An estimate is target minus reference, as the plan defines the exposure contrast.",
                f"Intervals are {CI_LEVEL:.0%} confidence intervals.",
            ],
        },
        "protocol": {
            "specification": spec,
            "lock": {
                "ees_version": plan.version,
                "ees_sha256": lock.spec_hash,
                "matrix_sha256": lock.program_hash,
                "frozen_at": (_when(lock.locked_at) or clock).isoformat(),
                "frozen_by": lock.locked_by,
            },
            "amendments": [],
            "deviations": deviations,
        },
        "design": design,
        "execution": {
            "started_at": started.isoformat(),
            "runs": runs,
            "attempts": attempts,
            "resource_usage": [],
        },
        "results": {
            "observations": _observations(
                attempts,
                runs,
                comparisons,
                {m["metric_id"] for m in spec["metrics"]},
                hypothesis_of,
                others,
            ),
            "descriptives": descriptives,
            "comparisons": comparisons,
            "checks": checks,
            "flags": flags,
            "failures": list(failed.values()),
            "added_analyses": added,
            "verdicts": verdicts,
            "confounding_sensitivity": confounding_sensitivity(plan, bundle, compared),
            "forecast_scores": forecast_scores(plan, lock, bundle),
            "next_study": next_study(plan, snapshot, bundle),
            "findings": [f.model_dump(mode="json") for f in bundle.findings],
            "claim_acceptances": [a.model_dump(mode="json") for a in bundle.claim_acceptances],
        },
        "artifacts": [dict(a) for a in artifacts],
        "figures": _figures(
            plan,
            bundle,
            flow,
            descriptives,
            comparisons,
            spec["analyses"],
            run_ids,
            units,
            hypothesis_of,
        ),
        "provenance": {
            "data": data,
            "code": code,
            "environments": environments,
            "models": [m.model_dump(mode="json") for m in models],
        },
    }
    if not artifacts:
        missing.add("artifacts", "artifacts", "attach the files the stage wrote with their digests")
    for c in comparisons:
        if c["ci_low"] is None:
            warnings.append(
                f"no interval figure for {c['comparison_id']}: its interval was not computed"
            )
    package["quality"] = {
        "gates": _gates(plan, snapshot, bundle, package, flags, missing),
        "assurance": {
            "target": target,
            "achieved": assurance_level(plan, bundle),
            "unmet": [],
            "conditions": [
                *_conditions(plan, snapshot),
                *([independence_words()] if any("second_path" in v for v in verdicts) else []),
            ],
        },
        "validation": {
            "missing_items": missing.items,
            "checksum_failures": [],
            "warnings": warnings,
        },
    }
    package["quality"]["trust"] = _trust(plan, comparisons, checks)
    package["quality"]["strobe"] = strobe_coverage(
        package, plan.model_dump(mode="json"), snapshot.model_dump(mode="json")
    )
    package = resolve_marks(package, (bundle.interpretation or {}).get("facts") or [])
    return _finish(ExperimentResultPackage.model_validate(package))


def _second_path_of(result: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The state of the second computation of a main result, as the package states it: ``equal``,
    ``differs`` or ``unproven`` with the reason it did not run. None for a result with no
    estimate: nothing was computed twice."""
    if result is None or result.get("estimate") is None:
        return None
    found = result.get("second_path") or {}
    status = found.get("status")
    if status in ("equal", "differs"):
        return {"status": status, "reason": None}
    return {"status": "unproven", "reason": second_path_unproven(result)}


def _failure(
    entry_id: str, detail: Any, attempts: Sequence[Mapping[str, Any]], category: str = "error"
) -> dict[str, Any]:
    own = [a for a in attempts if a["run_id"] == entry_id]
    last = own[-1] if own else None
    return {
        "failure_id": f"F-{entry_id}",
        "run_id": entry_id,
        "attempt_id": last["attempt_id"] if last else None,
        "category": _EXIT_CATEGORY.get(last["exit_reason"], category) if last else category,
        "detail": str(detail),
        "handling": "kept_as_failed",
    }


def _conditions(plan: AnalysisPlan, snapshot: DatasetSnapshot) -> list[str]:
    found = data_limits(snapshot, plan)
    for h in plan.hypotheses:
        hid = h["id"]
        if (said := h.get("speaks_for")) is not None:
            # code's statement of the rows, which covers every population limitation but one on
            # the outcome, which is never a filter
            found.append(f"{hid} population: {said['words']}")
            outcomes = set(h["program"].get("outcome") or [])
            found += [
                f"{hid} population: {p.get('column')}: {p.get('requirement')}"
                for p in h.get("population_limitations") or []
                if p.get("column") in outcomes
            ]
        else:
            found += [
                f"{hid} population: {every_row_words(p)}"
                if p.get("why") == NOT_FILTERED
                else f"{hid} population: {p.get('column')}: {p.get('requirement')}"
                for p in h.get("population_limitations") or []
            ]
        found += [
            f"{hid} outcome: {o.get('column')}: {o.get('what')}"
            for o in h.get("outcome_requirements") or []
        ]
        if _label(h) == "exploratory" and h.get("label_reason"):
            found.append(f"{hid} is exploratory: {h['label_reason']}")
    return found


def _gates(
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    bundle: EvidenceBundle,
    package: Mapping[str, Any],
    flags: Sequence[Mapping[str, Any]],
    missing: _Missing,
) -> list[dict[str, Any]]:
    """Each gate from the record it names. A gate whose record is absent is pending."""
    results = package["results"]
    spec = package["protocol"]["specification"]
    planned = [h for h in spec["hypotheses"] if h["status"] == "planned"]
    planned_ids = [h["hypothesis_id"] for h in planned]
    answered = {v["hypothesis_id"] for v in results["verdicts"]}
    controls = {
        e["experiment_id"] for e in bundle.robustness if e.get("kind") == "negative_control"
    }
    independence = [
        c
        for c in results["checks"]
        if c["check_id"] in controls
        or any(c["check_id"].endswith(f"-{name}") for name in _INDEPENDENCE_CHECKS)
    ]
    leakage_checked = any(c["status"] in ("met", "violated") for c in independence)
    violated = [c for c in independence if c["status"] == "violated"]
    unchecked = [c for c in independence if c["status"] == "not_checked"]
    forks = [c["comparison_id"] for c in results["comparisons"] if c["role"] == "robustness"]
    weak = [
        f for f in flags if any(f["flag_id"].endswith(x) for x in (*ROBUSTNESS_FLAGS, *_FORK_FLAGS))
    ]
    crossing = _forks_crossing_zero(plan, results["comparisons"])
    deviations = package["protocol"]["deviations"]
    replicator = bundle.replicator_report
    diagnosed = plan.design_diagnosis.get("hypotheses") or {}
    data_ids = [d["data_id"] for d in package["provenance"]["data"]]
    env_ids = [e["environment_id"] for e in package["provenance"]["environments"]]
    # the personal-data review is absent for every table with no sensitive column, so it is a note
    # in the missing items and no ground to fail the gate
    data_gaps = [
        m
        for m in missing.items
        if m["required_by"] == "provenance.data" and not m["item"].startswith("personal-data")
    ]
    data_failed = [m["item"] for m in data_gaps if m["item"] not in missing.pending]
    data_pending = [m["item"] for m in data_gaps if m["item"] in missing.pending]
    seconds = [
        (v["hypothesis_id"], v["second_path"]) for v in results["verdicts"] if v.get("second_path")
    ]
    not_agreed = [
        f"{h}: second computation {s['status']}" + (f" ({s['reason']})" if s.get("reason") else "")
        for h, s in seconds
        if s["status"] != "equal"
    ]

    def gate(number: int, ok: bool | None, refs: Sequence[str], passed: str, otherwise: str):
        """``ok`` True passes, False fails, None leaves the gate pending (the record is absent)."""
        gid, name = _GATES[number - 1]
        status = "pending" if ok is None else ("passed" if ok else "failed")
        return _gate(gid, name, status, refs, passed if ok else otherwise)

    rerun = bool(replicator.get("entries")) and replicator.get("ran", True)
    designed = all(i in diagnosed for i in planned_ids)
    major = [d["deviation_id"] for d in deviations if d["severity"] == "major"]
    return [
        gate(
            1,
            bool(planned) and all(h["metric_ids"] for h in planned),
            [m["metric_id"] for m in spec["metrics"]],
            "every planned hypothesis names its metric",
            "a planned hypothesis names no metric",
        ),
        gate(
            2,
            False if data_failed else (True if data_ids and env_ids and not data_pending else None),
            [*data_ids, *env_ids],
            "the data digest, the environment and the provenance of the data are recorded",
            ("missing: " + "; ".join(data_failed))
            if data_failed
            else (
                ("not yet confirmed: " + "; ".join(data_pending))
                if data_pending
                else "the data digest or the environment is not recorded"
            ),
        ),
        gate(
            3,
            True if designed else None,
            [package["design"]["matrix_id"]],
            "the design stage diagnosed every planned hypothesis before the lock",
            "the design diagnosis lacks a planned hypothesis",
        ),
        gate(
            4,
            not violated if leakage_checked else None,
            [c["check_id"] for c in violated],
            "no check of independence or negative control was violated",
            "; ".join(c["assumption"] for c in violated)
            or "; ".join(
                f"the negative control {c['check_id']} was attempted and did not compute "
                f"({c['evidence']})"
                for c in unchecked
            )
            or "no negative control or check of independence was recorded",
        ),
        gate(
            5,
            not major if deviations else None,
            [d["deviation_id"] for d in deviations],
            f"{len(deviations)} deviation(s) declared, none that leaves a result out",
            "a deviation left a result out" if deviations else "no deviation record was kept",
        ),
        _gate(
            *_GATES[5],
            "not_applicable",
            [],
            "the study estimates associations in one table and compares no models",
        ),
        gate(
            7,
            False if weak or crossing else (True if forks else None),
            forks,
            "a robustness fork was computed and no fork moved the answer",
            "; ".join([*(f["rationale"] for f in weak), *crossing])
            or "no robustness fork gave an estimate",
        ),
        gate(
            8,
            False if not_agreed else (replicator.get("all_equal") if rerun else None),
            ["locked-programs"],
            "the rerun matched the posted result and the second independent computation agrees",
            "; ".join(
                [
                    *(
                        ["a rerun differs from the posted result"]
                        if not rerun or not replicator.get("all_equal")
                        else []
                    ),
                    *not_agreed,
                ]
            ),
        ),
        gate(
            9,
            all(i in answered for i in planned_ids),
            planned_ids,
            "every planned hypothesis has a verdict",
            "a planned hypothesis has no verdict",
        ),
        _gate(*_GATES[9], "pending", [], "the package is being checked"),
    ]


#: Flags a comparison fork raises when it moves the answer; the gate counts them as weak.
_FORK_FLAGS = ("adjustment_dependent", ADJUSTMENT_FLIPS)


def _forks_crossing_zero(plan: AnalysisPlan, comparisons: Sequence[Mapping[str, Any]]) -> list[str]:
    """The robustness forks whose interval holds zero while the interval of the main result of the
    same hypothesis does not, as a sentence each. ``no_adjustment`` is left out: it shows the
    confounding the planned set removes and never bears on the claim. A fork that moves the answer
    against the margin is the flag ``adjustment_flips``."""
    found: list[str] = []
    main = {
        c["analysis_id"]: c
        for c in comparisons
        if c["role"] == "primary" and c["ci_low"] is not None and c["ci_high"] is not None
    }
    for c in comparisons:
        if c["role"] != "robustness" or c["ci_low"] is None or c["ci_high"] is None:
            continue
        hid = str(c["analysis_id"]).removesuffix("-analysis")
        left_out = {
            f["name"]
            for f in (plan.robustness.get(hid) or {}).get("forks") or []
            if NO_ADJUSTMENT_FORK in (f["name"], *(f.get("also") or []))
        }
        base = main.get(c["analysis_id"])
        if c["label"] in left_out or base is None:
            continue
        if not base["ci_low"] <= 0 <= base["ci_high"] and c["ci_low"] <= 0 <= c["ci_high"]:
            found.append(
                f"the fork {c['label']} has an interval [{c['ci_low']:.3g}, {c['ci_high']:.3g}] "
                "that holds zero, which the main interval does not"
            )
    return found


def _gate(
    gate_id: str, name: str, status: str, refs: Sequence[str], rationale: str
) -> dict[str, Any]:
    return {
        "gate_id": gate_id,
        "name": name,
        "status": status,
        "evidence_refs": list(refs),
        "rationale": rationale,
        "reviewer": None,
        "decided_at": None,
    }


def _finish(package: ExperimentResultPackage) -> ExperimentResultPackage:
    """Set the last gate from the check of the package itself, then list the gates not passed. A
    package that fails its own check is not published: the error is recorded as a gap by
    ``build_package``."""
    problems = check_result_package(package)
    if problems:
        raise ValueError("; ".join(problems[:5]))
    gates = list(package.quality.gates)
    gates[-1] = gates[-1].model_copy(
        update={"status": "passed", "rationale": "every id of the package resolves"}
    )
    assurance = package.quality.assurance.model_copy(
        update={
            "unmet": [
                f"{g.gate_id} {g.name}: {g.status}"
                for g in gates
                if g.status in ("pending", "failed")
            ]
        }
    )
    quality = package.quality.model_copy(update={"gates": gates, "assurance": assurance})
    finished = package.model_copy(update={"quality": quality})
    # the status is the contract's own rule: complete when the check of a complete package holds
    if finished.status == "partial":
        complete = finished.model_copy(update={"status": "complete"})
        if not check_result_package(complete):
            return complete
    return finished


_PACKAGE_GAP = "result_package_gap"
_SEARCH_GAP = "search_package_gap"


def package_gaps(ws: Workspace) -> list[str]:
    """The reason the run published no result package, when building it failed, and the limits of
    the approach search."""
    found = [ws.get(_PACKAGE_GAP), ws.get(_SEARCH_GAP), *search.gaps(ws)]
    return [gap for gap in found if gap]


def _cards(ws: Workspace) -> dict[str, DataCard] | None:
    """The card of each hypothesis, or None when the table cannot be read again."""
    try:
        return cards_of(ws.ctx, ws)
    except DataUnavailable:
        return None


def _with_search(ws: Workspace, built: ExperimentResultPackage) -> ExperimentResultPackage:
    """The package with one exploratory analysis for each approach the search tried: the
    multiverse of what the Engineer ran, every row from a run result. When the package fails its
    own check with them the package goes without them and the limit is kept as a gap."""
    rows = search.added_analyses(ws, datetime.now(UTC))
    if not rows:
        return built
    try:
        added = [*built.results.added_analyses, *(AddedAnalysis.model_validate(r) for r in rows)]
        results = built.results.model_copy(update={"added_analyses": added})
        with_search = built.model_copy(update={"results": results})
        problems = check_result_package(with_search)
    except ValueError as exc:
        problems = [f"{type(exc).__name__}: {str(exc)[:200]}"]
    if problems:
        ws.put(
            _SEARCH_GAP,
            "the approaches the search tried are in the workspace but not in the package: "
            + "; ".join(problems[:3]),
            Actor.code,
        )
        return built
    return with_search


def build_package(ws: Workspace) -> dict[str, Any] | None:
    """The package of the run as the engine publishes it, or None when the plan has nothing to
    state results for. A package that fails its own shape is not published and is recorded as a
    gap: the computed results of the run stand without it."""
    case = (ws.ctx.params or {}).get("case") or {}
    question = ((case.get("problem") or {}).get("text")) or None
    try:
        built = result_package(
            plan_of(ws),
            lock_of(ws),
            snapshot_of(ws),
            handoff.build_bundle(ws),
            mapping(ws, "run_record") or None,
            question,
            models=ws.ctx.request.inputs.stage_models,
            cards=_cards(ws),
            artifacts=artifact_records(ws.ctx, PACKAGE_FILE),
        )
        if built is not None and (written := ws.get("interpretation")) is not None:
            reading = Interpretation.model_validate(written)
            results = built.results.model_copy(update={"interpretation": reading})
            built = built.model_copy(update={"results": results})
        if built is not None:
            built = _with_search(ws, built)
    except (KeyError, TypeError, ValueError) as exc:
        reason = f"no result package for the writing stage: {type(exc).__name__}: {str(exc)[:300]}"
        ws.put(_PACKAGE_GAP, reason, Actor.code)
        return None
    return None if built is None else published(built, ws)


def published(built: ExperimentResultPackage, ws: Workspace) -> dict[str, Any]:
    """The package as the engine publishes it: with its next steps listed, the limit that no blind
    check ran before the unseal when none did (else how many ran and which hypotheses they
    covered), and each quoted fact printed."""
    package = built.model_dump(mode="json", by_alias=True)
    package["results"]["next_steps"] = _next_steps(package)
    checks = investigation.report(ws)["checks"]
    if checks:
        covered = ", ".join(dict.fromkeys(str(c["hypothesis_id"]) for c in checks))
        line = f"{len(checks)} blind checks ran before the unseal and covered {covered}"
    else:
        line = "0 blind checks ran before unseal"
    package["quality"]["assurance"]["conditions"].append(line)
    return resolve_marks(package)
