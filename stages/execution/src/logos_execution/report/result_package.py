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
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from logos_analysis.frame import card_bounds, merged_label
from logos_analysis.planned_power import planned_power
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
from logos_contract.erp import (
    DATA_INTELLIGENCE,
    DESIGN,
    PROTOCOL,
    SCIENTIFIC_FOUNDATION,
    ErpSection,
    execution_contents,
    section_key,
)
from logos_contract.handoff import (
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    Lock,
    content_hash,
)
from logos_contract.handoff_decisions import MARGIN, Decision, in_force
from logos_engine.ask_text import show_marks
from logos_engine.erp import (
    data_intelligence,
    data_intelligence_for,
    scientific_foundation,
    scientific_foundation_for,
)
from logos_engine.harness import Actor, Workspace
from logos_tables.split import split_seed

from logos_execution import handoff, search
from logos_execution.data.lockcheck import program_hash
from logos_execution.data.tables import column_facts, primary_source
from logos_execution.names import HYPOTHESIS_SET, LITERATURE
from logos_execution.programs import MAIN, slots
from logos_execution.report.artifact_records import PLAN_FILE, artifact_records, plan_document
from logos_execution.report.assessment import (
    computed_once,
    second_path_differs,
    second_path_unproven,
)
from logos_execution.report.claims import (
    NOT_FILTERED,
    claim_frame,
    data_limits,
    declared_prior,
    every_row_words,
    held_claim_of,
)
from logos_execution.report.contribution import contribution_findings, differences
from logos_execution.report.evidence import evidence_of
from logos_execution.report.figure_rows import (
    estimate_figures,
    outcome_figures,
    sensitivity_figures,
    set_figures,
    tree_figures,
)
from logos_execution.report.flags import NEXT_STEP_FLAGS, words_of
from logos_execution.report.judge import (
    ADJUSTMENT_FLIPS,
    FORK_REPORTED_ONLY,
    SCALES_DISAGREE,
    fork_purposes,
)
from logos_execution.report.paper_facts import (
    comparison_rows,
    data_status,
    filter_steps,
    flows_and_groups,
    readiness,
    row_counts,
    timing_item,
    timing_words,
    undefined_rows,
)
from logos_execution.report.plain_names import PlainNames
from logos_execution.report.references import METHODS, methods_used
from logos_execution.report.replication_code import independence_words, replication_code
from logos_execution.report.sensitivity import confounding_sensitivity
from logos_execution.report.strobe import strobe_coverage
from logos_execution.report.student_loops import forecast_scores, next_study
from logos_execution.report_words import TEMPLATES, say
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
    upstream_of,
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

    def __init__(self, language: str = "en") -> None:
        self.language = language
        self.items: list[dict[str, str]] = []
        #: items a researcher can still confirm; a gate leaves them pending, never failed
        self.pending: set[str] = set()
        #: the items that name the personal-data review, which no gate fails on
        self.personal: set[str] = set()

    def add(self, item: str, required_by: str, action: str, pending: bool = False) -> None:
        self.items.append({"item": item, "required_by": required_by, "action": action})
        if pending:
            self.pending.add(item)

    def note(
        self,
        item: str,
        required_by: str,
        action: str,
        *,
        pending: bool = False,
        by: str | None = None,
        **slots: object,
    ) -> None:
        """``add`` with the item and the action said from their keys in the run's language, the
        slots filling both; ``by`` is the key of what requires it when that is words too."""
        text = say(item, self.language, **slots)
        required = say(by, self.language, **slots) if by else required_by
        self.add(text, required, say(action, self.language, **slots), pending)
        if item == "missing_personal":
            self.personal.add(text)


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
    """The class of a hypothesis's analyses: the one the locked plan labels it, never stronger. A
    chosen finding lifts the first-round intent when the plan is built, so the plan's label
    already says it; the package does not lift it again."""
    return "confirmatory" if hypothesis.get("label") == "confirmatory" else "exploratory"


def _lock_holds(plan: AnalysisPlan, lock: Lock | None) -> bool:
    """Whether the plan in hand is the plan the lock fixed: its hash, its pin and its programs
    are the ones the lock records. With no lock (an exploration round) nothing was fixed."""
    if lock is None:
        return False
    try:
        return (
            content_hash(plan) == lock.spec_hash
            and lock.pinned.get(plan.id) == lock.spec_hash
            and program_hash(plan) == lock.program_hash
        )
    except Exception:  # noqa: BLE001 - a plan that cannot be hashed was not shown to be locked
        return False


def _design_class(
    plan: AnalysisPlan, locked: bool, estimate: Mapping[str, Any] | None, on_confirmation: bool
) -> str | None:
    """How a computed analysis was made, from records only. None when it has no estimate.
    ``exploratory`` when the plan's round ran on the exploration rows. ``confirmatory`` when the
    plan is a confirmation round, the lock holds for it and ``on_confirmation`` (the envelope
    holds the receipt of the locked program's computation, or the released confirmation of a
    chosen analysis). Otherwise None: the records do not establish it. The plan's label, its
    power and the verdict play no part."""
    if (estimate or {}).get("value") is None:
        return None
    if plan.row_mode == "explore":
        return "exploratory"
    return "confirmatory" if locked and on_confirmation else None


def _chosen_rows(
    h: Mapping[str, Any],
    main: dict[str, Any],
    searched: Sequence[Mapping[str, Any]],
    lang: str,
    design: Callable[[Mapping[str, Any] | None], str | None],
) -> list[dict[str, Any]]:
    """The analyses of the findings the researcher chose for ``h``: a registry node that is the
    main program names itself on the main analysis (``node_ids``); an own-code node is its own
    analysis of the class of the main one, run once in the sandbox, so its ``computation`` is
    computed once when it has an estimate and not computed when it has none, it has no decision
    and its ``result`` is the released estimate or why there is none. ``searched`` is the search
    as the replication package holds it."""
    rows = []
    released = {r["node_id"]: r for r in searched if r.get("chosen")}
    for a in h.get("chosen_analyses") or []:
        if a.get("approach") != "code":
            if not a.get("differs"):
                main.setdefault("node_ids", []).append(a["node_id"])
            continue
        method = a.get("method") or {}
        confirm = (released.get(a["analysis_id"]) or {}).get("confirm") or {}
        estimate = (confirm.get("released") or {}).get("estimate")
        computed = (estimate or {}).get("value") is not None
        rows.append(
            {
                **main,
                "analysis_id": a["analysis_id"],
                "analysis_class": main["analysis_class"],
                # the estimand, comparison and interval are the main program's: the own code
                # states none of its own
                "estimand": say("own_code_not_stated", lang),
                "comparison": say("own_code_not_stated", lang),
                "interval": say("own_code_not_stated", lang),
                # its own record, not the main analysis's: this one is judged on its own estimate
                "design_class": design(estimate),
                "method": say(
                    "analysis_method_code",
                    lang,
                    sha=str(method.get("code_sha256") or "")[:12],
                    modules=", ".join(method.get("imports") or []) or say("nothing", lang),
                    main=main["analysis_id"],
                ),
                "multiplicity": None,
                "decision": None,
                "node_ids": [a["node_id"]],
                "computation": (
                    {"agreed": "agreed", "computations_differ": "differs"}.get(
                        (released.get(a["analysis_id"]) or {}).get("computation"), "computed once"
                    )
                    if computed
                    else "not computed"
                ),
                "result": (
                    {k: estimate.get(k) for k in ("value", "ci_low", "ci_high", "n_used")}
                    if computed
                    else {
                        "reason": (confirm.get("released") or {}).get("reason")
                        or confirm.get("failure")
                        or confirm.get("status")
                        or "not run"
                    }
                ),
            }
        )
    return rows


def _levels(hypothesis: Mapping[str, Any], lang: str = "en") -> tuple[str, str]:
    """The names of the target and the reference level of the exposure of a hypothesis."""
    name = _text(hypothesis["program"]["exposure"])
    contrast = ((hypothesis.get("estimand") or {}).get("exposure") or {}).get("contrast")
    if isinstance(contrast, list) and contrast:
        reference = str(hypothesis["program"].get("reference_level") or contrast[0])
        target = next((str(c) for c in contrast if str(c) != reference), str(contrast[-1]))
        return f"{name} = {target}", f"{name} = {reference}"
    return say("level_unit_higher", lang, name=name), say("level_reference_value", lang, name=name)


def _row_conditions(program: Mapping[str, Any], lang: str = "en") -> list[str]:
    """The conditions a row must meet to enter the analysis, as the program states them."""
    parts = []
    for rule in program.get("population") or []:
        if rule.get("levels"):
            parts.append(
                say("row_in_levels", lang, variable=rule["variable"], levels=_text(rule["levels"]))
            )
        else:
            parts.extend(
                f"{rule['variable']} {op} {rule[key]}"
                for op, key in ((">=", "min"), ("<=", "max"))
                if rule.get(key) is not None
            )
    return parts


def _population_rule(program: Mapping[str, Any], lang: str = "en") -> str:
    if parts := _row_conditions(program, lang):
        return say("population_rows_where", lang, parts="; ".join(parts))
    return say("population_all_rows", lang)


def _exclusion_rule(hid: str, program: Mapping[str, Any], lang: str = "en") -> str:
    """Which rows the analysis of ``hid`` leaves out, from the program's own fields."""
    mode = str(program.get("missing_data") or "complete_case")
    left_out = (
        say("left_out_complete_case", lang)
        if mode == "complete_case"
        else say("left_out_handled", lang, mode=mode.replace("_", " "))
    )
    return say(
        "exclusion_line",
        lang,
        hid=hid,
        population=_population_rule(program, lang),
        left_out=left_out,
    )


def _margin_source(records: Sequence[Decision], hid: str, lang: str = "en") -> str:
    """Who set the margin of ``hid`` and why, from its margin record in force; empty when the
    record holds no value."""
    record = in_force(records, MARGIN, hid)
    if record is None or record.value is None:
        return ""
    who = (
        say("margin_who_researcher", lang)
        if record.by == "researcher"
        else say("margin_who_other", lang, by=record.by)
    )
    reason = f": {record.reason.rstrip('.')}" if record.reason else ""
    return say(
        "margin_source", lang, value=record.value, who=who, status=record.status, reason=reason
    )


def _decision_words(
    hid: str, label: str, rule: Mapping[str, Any], alpha: Any, lang: str = "en"
) -> str:
    """How the verdict of ``hid`` is read from its interval, from the locked rule."""
    direction = {"< 0": "direction_below", "> 0": "direction_above"}.get(
        str(rule.get("direction") or "")
    )
    if direction is None:
        return say("decision_no_direction", lang, hid=hid, label=label, alpha=alpha)
    margin = (
        say("decision_margin", lang, sesoi=rule["sesoi"]) if rule.get("sesoi") is not None else ""
    )
    return say(
        "decision_words",
        lang,
        hid=hid,
        label=label,
        direction=say(direction, lang),
        alpha=alpha,
        level=f"{CI_LEVEL:.0%}",
        margin=margin,
    )


_PRIOR_WORDS = {
    "recorded": "prior_recorded",
    "none_seen": "prior_none_seen",
}


def _prior_words(hid: str, prior: Mapping[str, Any], lang: str = "en") -> str:
    """The prior-knowledge status of ``hid``; a declaration carries the researcher's own words
    (their quote), the stage they said it at, and that no system record checks it."""
    said = say(_PRIOR_WORDS.get(str(prior.get("status")), "prior_not_recorded"), lang)
    if prior.get("status") == "recorded" and prior.get("text"):
        return say(
            "prior_declared",
            lang,
            hid=hid,
            said=said,
            quote=" ".join(str(prior["text"]).split()),
            stage=prior.get("declared_at_stage") or say("prior_stage_unknown", lang),
        )
    return say("prior_line", lang, hid=hid, said=said)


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


def _measure(hypothesis: Mapping[str, Any], lang: str = "en") -> str:
    """What the estimate measures, in the plan's words; else composed from the program."""
    program = hypothesis["program"]
    return str(
        (hypothesis.get("estimand") or {}).get("summary_measure")
        or say(
            "measure_composed",
            lang,
            family=program["family"],
            outcome=_outcome(hypothesis),
            exposure=_text(program["exposure"]),
        )
    )


#: Transforms of the analysis frame that learn a parameter from the rows they are applied to: a
#: z-score always, a numeric reverse only when the card shows no bounds (``card_bounds``); each
#: with the key of the words for the parameter it learns.
_LEARNED = {"zscore": "learned_zscore", "reverse": "learned_reverse"}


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
    snapshot: DatasetSnapshot, hypothesis: Mapping[str, Any], lang: str = "en"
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
        unit = say("outcome_unit", lang, unit=entry["unit"]) if entry.get("unit") else ""
        said.append(f"{column}: {str(entry['meaning']).rstrip('.')}{unit}")
    made = [
        say(
            "outcome_made_one",
            lang,
            into=t["into"],
            kind=t["kind"].replace("_", " "),
            variables=", ".join(t["variables"]),
        )
        for t in program.get("transforms") or []
        if t.get("into")
    ]
    definition = "; ".join(said) + (say("outcome_made", lang, made="; ".join(made)) if made else "")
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
    plan: AnalysisPlan, cards: Mapping[str, DataCard] | None, lang: str = "en"
) -> list[dict[str, str]]:
    """The locked transforms that learn a value from the rows; empty when none does."""
    return [
        {
            "step": say(
                "preprocessing_step",
                lang,
                hid=h["id"],
                kind=t["kind"],
                column=column,
                learned=say(_LEARNED[t["kind"]], lang),
            ),
            "fitted_on": say("preprocessing_fitted_on", lang),
        }
        for h in plan.hypotheses
        for t in h["program"].get("transforms") or []
        for column in t.get("variables") or []
        if _learns(str(t.get("kind")), column, (cards or {}).get(h["id"]))
    ]


_PROGRAM_FIELDS = (
    "family",
    "method_version",
    "outcome",
    "exposure",
    "reference_level",
    "event_level",
    "covariates",
    "rows",
    "population",
    "drop_rows",
    "missing_codes",
    "complete_on",
    "alpha",
    "sesoi",
    "sesoi_source",
)


def _program_config(entry: Mapping[str, Any], card: DataCard | None) -> dict[str, Any]:
    """The configuration of a locked program, copied from its entry of the replication package.
    Each transform says whether it learns a value from the rows."""
    program = entry["program"]
    return {
        "experiment_id": entry["experiment_id"],
        **{name: program[name] for name in _PROGRAM_FIELDS if program.get(name) is not None},
        "transforms": [
            {
                "kind": t["kind"],
                "variables": list(t.get("variables") or []),
                "levels": list(t.get("levels") or []),
                "into": t.get("into"),
                "learns": any(_learns(str(t["kind"]), v, card) for v in t.get("variables") or []),
            }
            for t in program.get("transforms") or []
        ],
        "program_sha256": entry.get("program_sha256"),
        "computation_sha256": entry.get("computation_sha256"),
    }


def _merge_rule(plan: AnalysisPlan, cards: Mapping[str, DataCard] | None) -> dict[str, Any] | None:
    """The rule by which rare levels were merged and the label the card gives each merged column,
    for the columns the programs read. None when the cards merged nothing. The levels merged and
    their counts are withheld by the card and not named."""
    found: list[dict[str, str]] = []
    threshold: int | None = None
    for h in plan.hypotheses:
        card = (cards or {}).get(h["id"])
        if card is None:
            continue
        program = h["program"]
        for column in dict.fromkeys(
            [*(program.get("exposure") or []), *(program.get("covariates") or [])]
        ):
            variable = card.variable(column)
            label = merged_label(variable) if variable is not None else None
            if label is not None:
                threshold = card.min_cell if threshold is None else min(threshold, card.min_cell)
                found.append({"hypothesis_id": h["id"], "variable": column, "label": label})
    if not found or threshold is None:
        return None
    return {"rule": "levels_below_min_cell_merged", "min_cell": threshold, "columns": found}


def _known_at(snapshot: DatasetSnapshot, columns: Sequence[str], lang: str = "en") -> str | None:
    """When the columns became known, from the confirmed record: the tier when they share one,
    else the tiers in order from the earliest to the latest, and the order the researcher gave a
    column against another. None when one column has no confirmed time (a model's reading is not
    a record)."""
    if snapshot.timeline is None or not columns:
        return None
    found = timing_item(
        {"group_id": "", "column_names": list(columns)},
        snapshot.timeline.model_dump(mode="json"),
        say("known_range", lang, first="{first}", last="{last}"),
    )
    return str(found["value"]) if found["state"] == "confirmed" else None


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
    lang = missing.language
    for suffix, name, names in (
        ("exposure", "group_exposure", exposure),
        ("adjusters", "group_adjusters", adjusters),
    ):
        if not names:
            continue
        known = _known_at(snapshot, names, lang)
        if known is None:
            missing.note(
                "missing_input_known",
                "",
                "missing_input_known_action",
                by="missing_input_group",
                names=", ".join(names),
                hid=hid,
                suffix=suffix,
            )
        group = {
            "group_id": f"{hid}-{suffix}",
            "name": say("group_name", lang, name=say(name, lang), names=", ".join(names)),
            "columns": len(names),
            "column_names": names,
            "known_at": known,
            "used": True,
            "note": None,
        }
        if known is None:
            timeline = snapshot.timeline.model_dump(mode="json") if snapshot.timeline else None
            group["note"] = timing_words(timing_item(group, timeline))
        found.append(group)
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
        missing.note(
            "missing_unit",
            "",
            "missing_unit_action",
            by="missing_metric",
            metric_id=metric_id,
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
    plan: AnalysisPlan, snapshot: DatasetSnapshot, run_of: Mapping[str, str], lang: str = "en"
) -> list[dict[str, Any]]:
    """The share of the rows at the zero, the floor and the ceiling of each outcome, from the
    screening findings of the snapshot (read on the whole table, the outcome alone)."""
    kinds = {
        "zero_share": say("end_zero", lang),
        "floor_share": say("end_floor", lang),
        "ceiling_share": say("end_ceiling", lang),
    }
    ends = {
        "zero_share": "",
        "floor_share": say("scale_floor", lang),
        "ceiling_share": say("scale_ceiling", lang),
    }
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
                    say("end_scored", lang, kind=kinds[name])
                    if name == "zero_share"
                    else say("end_documented", lang, end=ends[name], value=documented)
                    if documented is not None
                    else say("end_observed", lang, kind=kinds[name])
                )
                said = say(
                    "end_said",
                    lang,
                    at=at,
                    rows=rows,
                    shown=f"{shown:.1%}",
                    column=f.columns[0],
                    where=where,
                )
            else:
                said = say("end_share_of_rows", lang, column=f.columns[0], kind=kinds[name])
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


def _analysed(comparisons: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """The rows each primary estimate used, as a fact of the data: ``analysed`` for the only
    primary estimate, else ``analysed_<analysis>`` for each."""
    used = {
        c["analysis_id"]: c["n_used"]
        for c in comparisons
        if c["role"] == "primary" and c.get("n_used") is not None
    }
    if len(used) == 1:
        return {"analysed": next(iter(used.values()))}
    return {f"analysed_{analysis}": n for analysis, n in used.items()}


def _factors(hypotheses: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The exposure of each hypothesis as a factor with the levels its estimand contrasts; a
    hypothesis whose estimand names no levels has no factor."""
    found: list[dict[str, Any]] = []
    for h in hypotheses:
        contrast = ((h.get("estimand") or {}).get("exposure") or {}).get("contrast")
        if isinstance(contrast, list) and contrast:
            found.append(
                {
                    "factor_id": f"{h['id']}-exposure",
                    "name": _text(h["program"]["exposure"]),
                    "role": "treatment",
                    "levels": [str(c) for c in contrast],
                }
            )
    return found


def _specification(
    plan: AnalysisPlan,
    lock: Lock | None,
    sha256: str,
    snapshot: DatasetSnapshot,
    question: str | None,
    missing: _Missing,
    warnings: list[str],
    cards: Mapping[str, DataCard] | None = None,
    searched: Sequence[Mapping[str, Any]] = (),
    records: Sequence[Decision] = (),
    requests: Sequence[Mapping[str, Any]] = (),
    results: Mapping[str, Mapping[str, Any]] | None = None,
    receipts: Mapping[str, Any] | None = None,
    document: str | None = None,
) -> dict[str, Any]:
    lang = missing.language
    results, receipts = results or {}, receipts or {}
    locked = _lock_holds(plan, lock)
    planned = plan.hypotheses
    lead = next((h for h in planned if h.get("role") == "primary"), planned[0])
    labels = {_label(h) for h in planned}
    if question is None:
        question = next(
            (q.get("question") for q in snapshot.question_map if q.get("question")), None
        )
    if not question:
        missing.note("missing_title", "protocol.specification", "missing_title_action")
        question = _NOT_PROVIDED
    claim, objectives = claim_frame(held_claim_of(plan, lead))
    metrics: list[dict[str, Any]] = []
    treatments: list[dict[str, Any]] = []
    hypotheses: list[dict[str, Any]] = []
    analyses: list[dict[str, Any]] = []
    rules: list[str] = []
    exclusions: list[str] = []
    prior: list[str] = []
    inputs: list[dict[str, Any]] = []
    interval = say("interval_name", lang, level=f"{CI_LEVEL:.0%}")
    family = plan.family_structure
    for h in planned:
        hid, program, rule = h["id"], h["program"], h.get("decision_rule") or {}
        outcome = _outcome(h)
        direction = str(rule.get("direction") or "")
        target, reference = _levels(h, lang)
        metric_id = f"{hid}-estimate"
        if direction not in ("< 0", "> 0"):
            warnings.append(
                say(
                    "warn_no_direction",
                    lang,
                    hid=hid,
                    direction=direction or say("direction_none", lang),
                )
            )
        groups = _input_groups(hid, program, snapshot, missing)
        inputs += groups
        unit = _metric_unit(
            _outcome_unit(snapshot, h), str(program["family"]), rule, metric_id, missing
        )
        metrics.append(
            {
                "metric_id": metric_id,
                "name": say(
                    "metric_name",
                    lang,
                    metric=rule.get("metric") or program["family"],
                    outcome=outcome,
                ),
                "definition": _measure(h, lang),
                "unit": unit,
                "direction": "lower" if direction == "< 0" else "higher",
                "aggregation": say("metric_aggregation", lang, family=program["family"]),
                "granularity": say("rows_analysed", lang),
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
                    say("hypothesis_listed_secondary", lang)
                    + (f": {h['label_reason']}" if h.get("label_reason") else "")
                    if h.get("role") == "primary" and _label(h) != "confirmatory"
                    else None
                ),
                "metric_ids": [metric_id],
                # every rival the plan holds, whoever put it forward
                "rivals": [
                    {
                        "kind": r.get("kind"),
                        "statement": r.get("statement"),
                        "by": r.get("by"),
                        "columns": list(r.get("columns") or []),
                        "handled": r.get("handled"),
                        "settled_by": r.get("settled_by"),
                    }
                    for r in h.get("rivals") or []
                ],
            }
        )
        decision = None
        if direction in ("< 0", "> 0"):
            decision = {
                "null_value": 0.0,
                "direction": "less" if direction == "< 0" else "greater",
                "min_effect": rule.get("sesoi"),
            }
        main_analysis = {
            "analysis_id": f"{hid}-analysis",
            "analysis_class": _label(h),
            "design_class": _design_class(
                plan,
                locked,
                (results.get(program["experiment_id"]) or {}).get("estimate"),
                bool(receipts.get(program["experiment_id"]))
                and not (results.get(program["experiment_id"]) or {}).get("amendment"),
            ),
            "analysis_class_reason": _or_none(h.get("label_reason")),
            "hypothesis_ids": [hid],
            "metric_id": metric_id,
            "estimand": _measure(h, lang),
            "comparison": say("analysis_comparison", lang, target=target, reference=reference),
            "method": say(
                "analysis_method",
                lang,
                family=program["family"],
                covariates=_text(program.get("covariates") or say("nothing", lang)),
            ),
            "interval": interval,
            "unit_of_analysis": str(snapshot.split.get("unit_column") or "row"),
            "multiplicity": (
                say(
                    "multiplicity",
                    lang,
                    correction=family["secondary_correction"],
                    count=len(family.get("order") or []),
                )
                if family.get("secondary_correction")
                else None
            ),
            "failure_policy": say("failure_policy", lang),
            "decision": decision,
            "sesoi_state": rule.get("sesoi_state"),
        }
        analyses.append(main_analysis)
        analyses += _chosen_rows(
            h,
            main_analysis,
            searched,
            lang,
            lambda estimate: _design_class(plan, locked, estimate, True),
        )
        rules.append(
            _decision_words(hid, _label(h), rule, rule.get("alpha"), lang)
            + _margin_source(plan.decisions, hid, lang)
        )
        exclusions.append(_exclusion_rule(hid, program, lang))
        known = declared_prior(h.get("prior_knowledge") or {}, records)
        prior.append(_prior_words(hid, known, lang))
    if (snapshot.split.get("parts") or {}).get("confirmation"):
        # the dataset stage describes every column alone on every row; a relation of an outcome
        # with another column is refused on the rows that confirm until the unseal
        # (``logos_tables.tiers``)
        prior.append(say("data_exposure", lang))
    for entry in plan.set_aside:
        hypotheses.append(
            {
                "hypothesis_id": entry["id"],
                "statement": say("set_aside_statement", lang, id=entry["id"]),
                "priority": "secondary",
                "status": "deferred",
                "reason": entry.get("reason") or say("set_aside_reason", lang),
                "metric_ids": [],
            }
        )
    if family.get("secondary_correction"):
        rules.append(
            say(
                "rule_secondary_adjusted",
                lang,
                correction=family["secondary_correction"],
                count=len(family.get("order") or []),
            )
        )
    rules.append(say("rule_verdict_by_code", lang))
    if document is None:
        missing.note("missing_plan_as_written", "protocol.specification", "missing_plan_action")
    outcome = _outcome_definition(snapshot, lead, lang)
    if outcome is None:
        missing.note(
            "missing_outcome_meaning",
            "protocol.specification.outcome",
            "missing_outcome_meaning_action",
            outcome=_outcome(lead),
        )
    return {
        "ees_id": plan.id,
        "version": plan.version,
        "sha256": sha256,
        "document_artifact_id": document,
        "title": question,
        "question": question,
        "objective": lead["statement"],
        "population": str(
            # what code stated the rows are, in English; the plan's free-text population is the
            # researcher's or a model's words in their language, so it is not carried
            _spoken(lead.get("speaks_for")) or _population_rule(lead["program"], lang)
        ),
        "claim_kind": claim,
        "classification": {
            "objectives": objectives,
            "methods": ["observational_evaluation"],
            "strategy": labels.pop() if len(labels) == 1 else "confirmatory",
            "result_kinds": ["empirical_finding"],
            "templates": [],
            # the study's design among the Writing Bank's, as the plan chose it before the lock
            **({"design": design} if (design := (plan.design or {}).get("design")) else {}),
        },
        "assurance_target": None,  # set from the bundle once the results are read
        "units": [],
        "factors": _factors(planned),
        "inputs": inputs,
        "treatments": treatments,
        "metrics": metrics,
        "hypotheses": hypotheses,
        "analyses": analyses,
        "decision_rule": " ".join(rules),
        "exclusion_rule": "; ".join(exclusions),
        "prior_knowledge": prior,
        **({"outcome": outcome} if outcome is not None else {}),
        **({"merge_rule": rule} if (rule := _merge_rule(plan, cards)) is not None else {}),
        **({"researcher_requests": asked} if (asked := list(requests)) else {}),
        # every family is fitted as locked: nothing is tuned on the data
        "tuning": "none",
        "preprocessing": _preprocessing(plan, cards, lang),
    }


def _flow_descriptives(
    figures: Sequence[Mapping[str, Any]],
    hypothesis_of: Mapping[str, str],
    run_ids: set[str],
    lang: str = "en",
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
                            "label": say("flow_rows_after", lang, step=step["step"]),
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
    lang: str = "en",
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
                        "label": say("table_one_rows", lang, where=where),
                        "value": group["n"],
                        "n": group["n"],
                        "unit": "rows",
                        "run_ids": [entry],
                    }
                )
                for column in group["columns"]:
                    name, unit = column["column"], units.get(column["column"], "")
                    stats: list[tuple[str, float, str, str]] = []
                    if column["kind"] == "numeric":
                        mean = column["mean"]
                        if mean is not None:
                            signed = -mean["abs"] if mean["negative"] else mean["abs"]
                            stats.append(("mean", say("stat_mean", lang), signed, unit))
                        if column["sd"] is not None:
                            stats.append(("sd", say("stat_sd", lang), column["sd"], unit))
                        # a group under the firewall's statistics floor has no quantiles
                        for word, cut in (column.get("quantiles") or {}).items():
                            signed = -cut["abs"] if cut["negative"] else cut["abs"]
                            stats.append((word, say(f"stat_{word}", lang), signed, unit))
                        for i, count in enumerate((column.get("bins") or {}).get("counts") or []):
                            if count is not None:
                                stats.append(
                                    (f"bin-{i}", say("stat_bin", lang, i=i + 1), count, "rows")
                                )
                    else:
                        for level in column["levels"]:
                            share_of = f"share of {level['label']}"
                            said_of = say("stat_share_of", lang, level=level["label"])
                            stats += [(share_of, said_of, level["share"], "share")]
                            if "ci_low" in level:
                                stats += [
                                    (
                                        f"{share_of} {side}",
                                        f"{said_of} ({say(key, lang)})",
                                        cut,
                                        "share",
                                    )
                                    for side, key, cut in (
                                        ("ci low", "stat_ci_low", level["ci_low"]),
                                        ("ci high", "stat_ci_high", level["ci_high"]),
                                    )
                                ]
                    found += [
                        {
                            "descriptive_id": f"{base}-{name}-{what}",
                            "analysis_id": analysis_id,
                            "metric_id": None,
                            "label": say("table_one_stat", lang, name=name, what=said, where=where),
                            "value": value,
                            "n": column["n"],
                            "unit": stat_unit,
                            "run_ids": [entry],
                        }
                        for what, said, value, stat_unit in stats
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


def _power_at_sesoi(hypothesis: Mapping[str, Any]) -> float | None:
    """The planned power at the stated smallest effect of interest; None when none is stated or
    the plan computed none (the candidate points stay in ``planned_power``)."""
    found = planned_power(hypothesis)
    return found["points"][0]["power"] if found and found["kind"] == "at_sesoi" else None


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
            "power_at_sesoi": _power_at_sesoi(h),
            "planned_power": planned_power(h),
            "failed_checks": [
                c["check_id"]
                for c in checks
                if c["analysis_id"] == f"{hid}-analysis" and c["status"] == "violated"
            ],
        }
    return found


def _next_step_of(
    verdict: Mapping[str, Any], hypothesis: Mapping[str, Any], lang: str = "en"
) -> tuple[str, str]:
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
    power = _power_at_sesoi(hypothesis)
    wanted = (hypothesis.get("decision_rule") or {}).get("mde_power")
    if power is not None and wanted is not None and power < wanted:
        return (
            "collect_more_data",
            say("power_below_wanted", lang, power=format(power, "g"), wanted=format(wanted, "g")),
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
    package: dict[str, Any],
    quoted: Sequence[Mapping[str, Any]] | None = None,
    lang: str = "en",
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
            return _MARK.sub(fill, show_marks(node))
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
        warnings.append(say("warn_mark_not_recorded", lang, named=named))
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
    lang = missing.language
    hypotheses = {h["id"]: h for h in plan.hypotheses}
    found: list[dict[str, Any]] = []
    for candidate in bundle.candidates:
        details = candidate.details
        card = details.get("card") or {}
        hid = details.get("hypothesis_id")
        if hid not in hypotheses:
            missing.note(
                "missing_candidate",
                "results.added_analyses",
                "missing_candidate_action",
                claim=candidate.claim_key,
            )
            continue
        program = hypotheses[hid]["program"]
        outcome = _text(program["outcome"])
        if card.get("kind") == "redesign":
            estimand = say(
                "added_estimand_redesign",
                lang,
                exposure=_text(program["exposure"]),
                outcome=outcome,
            )
            comparison = say("added_comparison_redesign", lang)
            method = str(card["confirmation"]["test"].get("metric"))
        elif card.get("kind") == "screen":
            exposure = _text(card["exposure"])
            estimand = say("added_estimand_screen", lang, outcome=outcome, exposure=exposure)
            comparison = (
                say("added_comparison_one", lang, exposure=exposure, one=card["one"])
                if card.get("one") is not None
                else say("added_comparison_per_sd", lang, exposure=exposure)
            )
            method = "association_coefficient"
        else:
            exposure = _text(program["exposure"])
            estimand = say(
                "added_estimand_interaction",
                lang,
                modifier=card.get("modifier"),
                exposure=exposure,
                outcome=outcome,
            )
            comparison = say(
                "added_comparison_level",
                lang,
                modifier=card.get("modifier"),
                level=card.get("level"),
            )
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
                "failure_policy": say("added_failure_policy", lang),
                "decision": None,
                "added_at": (_when(card.get("added_at")) or clock).isoformat(),
                "reason": say("added_reason", lang, tier=candidate.confirmation_tier.value)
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
    snapshot: DatasetSnapshot,
    lang: str = "en",
) -> list[dict[str, Any]]:
    questions = {s["id"]: s.get("question") or s["id"] for s in plan.figure_slots}
    plain = PlainNames(snapshot.dictionary, lang=lang)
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
                        "kind": "flow",
                        "x": {"field": "step", "label": say("figure_step", lang), "unit": None},
                        "y": {"field": "rows", "label": say("figure_rows", lang), "unit": "rows"},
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
    tree = bundle.research_tree.model_dump(mode="json") if bundle.research_tree else None
    compared = {c["comparison_id"] for c in comparisons}
    # the main comparison is labelled with its entry id; the figure says what it is
    labels = {
        c["comparison_id"]: say("figure_primary", lang)
        if c["role"] == "primary"
        else _fork_label(str(c["label"]), lang)
        for c in comparisons
    }
    sets = {
        hid: record
        for figure in bundle.tables_and_figures
        if figure.get("chart_key") == "figure_sets"
        for hid, record in (figure["data"].get("hypotheses") or {}).items()
    }
    return [
        *found,
        *outcome_figures(tables, descriptives, units, hypothesis_of, run_ids, plain),
        *estimate_figures(comparisons, analyses, hypothesis_of, units, tree, labels, lang),
        *tree_figures(tree, {h["id"] for h in [*plan.hypotheses, *plan.set_aside]}, lang=lang),
        *sensitivity_figures(confounding_sensitivity(plan, bundle, compared), labels),
        *set_figures(
            sets,
            bundle.robustness,
            comparisons,
            analyses,
            hypothesis_of,
            run_ids,
            units,
            plain,
            lang,
        ),
    ]


def _fork_label(name: str, lang: str) -> str:
    """The words for a comparison design the plan names by a code, else its name with spaces."""
    key = f"figure_fork_{name}"
    return say(key, lang) if key in TEMPLATES else name.replace("_", " ")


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


def _composed(
    snapshot: DatasetSnapshot,
    plan: AnalysisPlan,
    lock: Lock | None,
    hypothesis_set: Mapping[str, Any] | None,
    literature: Mapping[str, Any] | None,
    lang: str,
) -> dict[str, Any]:
    """What the earlier stages own in the package: their published sections narrowed to the plan,
    with the version of each. An object saved before a stage published its section is read by the
    same builder."""
    held = [
        *snapshot.erp_sections,
        *(ErpSection.model_validate(s) for s in (hypothesis_set or {}).get("erp_sections") or []),
        *(lock.erp_sections if lock else []),
    ]
    published = {s.key: s for s in held}
    data = published.get(DATA_INTELLIGENCE)
    found = published.get(SCIENTIFIC_FOUNDATION)
    return {
        "data_intelligence": data_intelligence_for(data.content, plan)
        if data
        else data_intelligence(snapshot, plan, lang),
        "scientific_foundation": scientific_foundation_for(found.content, plan, lang)
        if found
        else scientific_foundation(hypothesis_set, literature, plan, lang),
        **(
            {"sections": [s.model_dump(mode="json", exclude={"content"}) for s in held]}
            if held
            else {}
        ),
    }


def result_package(
    plan: AnalysisPlan,
    lock: Lock | None,
    snapshot: DatasetSnapshot,
    bundle: EvidenceBundle,
    run_record: Mapping[str, Any] | None,
    question: str | None = None,
    *,
    now: datetime | None = None,
    models: Sequence[StageModelUse] = (),
    cards: Mapping[str, DataCard] | None = None,
    artifacts: Sequence[Mapping[str, Any]] = (),
    language: str = "en",
    hypothesis_set: Mapping[str, Any] | None = None,
    literature: Mapping[str, Any] | None = None,
) -> ExperimentResultPackage | None:
    """The package, or None when the plan has no hypothesis to state results for.

    ``run_record`` is the record of when the run started, its runs, attempts and environment; None
    when the run kept none. ``question`` is the researcher's problem in words. ``models`` names the
    model of each role of each stage; the package holds provider and model id only. The sentences
    code writes into it are in ``language``. ``hypothesis_set`` and ``literature`` are the earlier
    stage's objects as the run received them, None when it received none; the package states what
    they hold and names what is absent."""
    if not plan.hypotheses:
        return None
    # what the plan in hand hashes to, and the digest of its programs: the lock's when there is one
    spec_sha = lock.spec_hash if lock else content_hash(plan)
    programs_sha = lock.program_hash if lock else program_hash(plan)
    if plan.row_mode == "explore" and lock is None:
        # an exploration round with no lock fixed nothing and held nothing sealed: every analysis
        # of it is exploratory, whatever label the plan gave a hypothesis for the confirm round
        plan = plan.model_copy(
            update={"hypotheses": [{**h, "label": "exploratory"} for h in plan.hypotheses]}
        )
    lang = language
    missing, warnings = _Missing(lang), []
    record = dict(run_record or {})
    spec = _specification(
        plan,
        lock,
        spec_sha,
        snapshot,
        question,
        missing,
        warnings,
        cards,
        searched=bundle.search or bundle.replication_package.get("search") or [],
        records=bundle.decisions,
        requests=[
            e
            for e in (
                x if isinstance(x, Mapping) else x.model_dump(mode="json") for x in bundle.ledger
            )
            if e.get("kind") == "open_question"
        ],
        results={r["experiment_id"]: r for r in bundle.confirmatory_results},
        receipts=bundle.replication_package.get("envelope_result_sha256") or {},
        document=next((a["artifact_id"] for a in artifacts if a.get("uri") == PLAN_FILE), None),
    )
    hid_of = {s.entry_id: s.hypothesis_id for s in slots(plan, sensitivity=True)}
    flows, groups = flows_and_groups(bundle.tables_and_figures)
    spec["preprocessing"] += filter_steps(
        [s.entry_id for s in slots(plan) if s.kind == MAIN],
        flows,
        undefined_rows(bundle.tables_and_figures),
    )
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
            missing.note("missing_lockfile", "provenance.environments", "missing_lockfile_action")
    if not environments:
        missing.note("missing_environment", "provenance.environments", "missing_environment_action")
    environment_id = environments[0]["environment_id"] if environments else None
    started = _when(record.get("started_at"))
    if started is None:
        missing.note("missing_start", "execution.started_at", "missing_start_action")
        started = (_when(lock.locked_at) if lock else None) or clock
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
            reason = say("run_no_reason", lang)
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
        missing.note("missing_attempts", "execution.attempts", "missing_attempts_action")
    run_ids = {r["run_id"] for r in runs}
    attempts = [
        {**a, "environment_id": environment_id if a.get("environment_id") else None}
        for a in record.get("attempts") or []
        if a["run_id"] in run_ids
    ]

    # design
    parts = snapshot.split.get("parts") or {}
    if _SPLIT_ID not in parts:
        missing.note("missing_split_rows", "design.randomization", "missing_split_rows_action")
    split_method = snapshot.split.get("method") or snapshot.split.get("kind")
    if not split_method:
        missing.note("missing_split_method", "design.randomization", "missing_split_method_action")
    # The draw counts from the digest of the primary file. Without one the seed field (an integer
    # in the contract) holds the run's base seed and the digest is already named missing.
    primary_sha = str(primary_source(snapshot).get("sha256"))
    draw_seed = (
        split_seed(primary_sha) if _SHA.match(primary_sha) else (base_seed(lock) if lock else 0)
    )
    design = {
        "matrix_id": f"MX-{programs_sha[:8]}",
        "ees_version": plan.version,
        "sha256": programs_sha,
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
                    "hash": lock.split_digest
                    if lock
                    else str(snapshot.split.get("mask_digest") or _NOT_PROVIDED),
                    # the exploration rows searched before the lock, and the confirmation rows
                    # held sealed until it; facts holds every part by name
                    "n_train": int(parts.get("exploration") or 0),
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
    locked = {p["experiment_id"]: p for p in bundle.replication_package.get("programs") or []}
    fitted = {
        r["experiment_id"]: r["design"]
        for r in (*bundle.confirmatory_results, *bundle.robustness)
        if r.get("experiment_id") and r.get("design")
    }
    lead_program = {h["id"]: h["program"]["experiment_id"] for h in plan.hypotheses}

    def program_facts(entry_id: str, hid: str) -> dict[str, Any]:
        """What a checker needs to compute the estimate of ``entry_id`` again: its locked program,
        its covariates and how each variable entered the fit. A comparison with no program of its
        own (a fork on other rows) reads the covariates of the program it forks."""
        own = locked.get(entry_id)
        source = own or locked.get(lead_program.get(hid, ""))
        return {
            **(
                {"program": _program_config(own, (cards or {}).get(hid))} if own is not None else {}
            ),
            **(
                {"covariates": list(source["program"].get("covariates") or [])}
                if source is not None
                else {}
            ),
            **({"design": fitted[entry_id]} if entry_id in fitted else {}),
        }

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
            note = "; ".join(filter(None, [note, say("interval_not_on_estimate", lang)]))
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
                "method": f"{estimate.get('metric')} ({method or say('se_not_recorded', lang)})",
                "per_seed": None,
                "note": note,
                **comparison_rows(entry_id, estimate, role == "primary", flows, groups),
                **program_facts(entry_id, hid),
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
        elif (
            entry.get("kind") == "data_doubt_fork"
            and eid in run_ids
            and (entry.get("estimate") or {}).get("value") is not None
        ):
            comparison(
                eid,
                entry["estimate"],
                "robustness",
                str(eid),
                entry.get("rule"),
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
            evidence = say("check_value", lang, value=d.get("value"))
            if d["check"] == "heteroscedasticity" and d.get("bad") and se_of.get(eid) == "hc3":
                evidence += say("check_hc3", lang, value=d.get("value"))
            check = {
                "check_id": f"{eid}-{d['check']}",
                "analysis_id": f"{hypothesis_of[eid]}-analysis",
                "assumption": str(d["check"]).replace("_", " "),
                "status": "violated" if d.get("bad") else "met",
                "evidence": evidence,
            }
            # the measured number as a number, so a reader of the package cites it from here
            value = d.get("value")
            if isinstance(value, int | float) and not isinstance(value, bool):
                check["value"] = float(value)
            checks.append(check)
    for entry in bundle.robustness:
        if entry.get("kind") == "negative_control":
            estimate = entry.get("estimate")
            checks.append(
                {
                    "check_id": entry["experiment_id"],
                    "analysis_id": f"{entry['hypothesis_id']}-analysis",
                    "assumption": say("check_negative_control", lang),
                    "status": "not_checked"
                    if estimate is None
                    else ("violated" if entry.get("associated") else "met"),
                    "evidence": entry.get("not_computed") or say("check_p", lang, p=entry.get("p")),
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
                "assumption": say("check_freedman_lane", lang),
                "status": "not_checked" if not found else ("met" if agree else "violated"),
                "evidence": say(
                    "check_permutation_evidence",
                    lang,
                    permutation=entry["p_value"],
                    model=main_p[hid],
                )
                if found
                else str(entry.get("gap") or say("check_nothing_to_compare", lang)),
            }
        )

    main_of = {s.hypothesis_id: s.entry_id for s in slots(plan) if s.kind == MAIN}
    compared = {c["comparison_id"] for c in comparisons}
    verdicts: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    estimates = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    acceptances = {
        a.hypothesis_id: a.model_dump(mode="json", exclude={"hypothesis_id"})
        for a in [*bundle.claim_rejections, *bundle.claim_acceptances]
    }
    by_id = {h["id"]: h for h in plan.hypotheses}
    crossing: dict[str, list[str]] = {}
    for crossed, sentence in _forks_crossing_zero(plan, comparisons, lang):
        crossing.setdefault(crossed, []).append(sentence)
    for v in bundle.verdicts:
        hid = v["hypothesis_id"]
        if main_of.get(hid) != v["experiment_id"]:
            continue
        said = v["verdict"] if v["verdict"] in _KEPT_VERDICTS else "not_shown"
        why = v["reason"] if v.get("unresolved") else (v.get("statement") or v["reason"])
        found = v.get("assessment") or {}
        if found.get("value") in (*_WITHHELD, "conditional", "exploratory") and (
            v["verdict"] in _KEPT_VERDICTS
        ):
            # the reason is the field a reader of the package is sure to read: a claim withheld
            # or conditional must not travel as the bare verdict of the planned test, so it opens
            # with the state of the claim assessment
            withheld = (
                say("verdict_why_prefix", lang, reason=str(found["reason"]).rstrip("."))
                if found["value"] in _WITHHELD
                else ""
            )
            why = say(
                "verdict_planned_alone",
                lang,
                assessment=say(f"assess_{found['value']}", lang),
                withheld=withheld,
                why=why,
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
        step, step_why = _next_step_of(v, by_id.get(hid) or {}, lang)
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
        entry["evidence_state"] = evidence_of(v, estimates.get(v["experiment_id"]))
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
            missing.note(
                "missing_contribution",
                "results.verdicts.differences",
                "missing_contribution_action",
                hid=hid,
                finding=finding,
            )
        verdicts.append(entry)
        for sentence in crossing.get(hid, []):
            flags.append(
                {
                    "flag_id": f"{hid}-fork_crosses_zero",
                    "affected_ids": [f"{hid}-analysis"],
                    "severity": "warning",
                    "rationale": sentence,
                }
            )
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

    judged = {v["hypothesis_id"]: v for v in verdicts}
    evidence_states = [
        {
            "hypothesis_id": h["id"],
            "evidence_state": judged[h["id"]]["evidence_state"]
            if h["id"] in judged
            else evidence_of(None, None, h["program"]["experiment_id"]),
        }
        for h in plan.hypotheses
    ]

    flow = _flow_descriptives(bundle.tables_and_figures, hypothesis_of, run_ids, lang)
    descriptives = [
        *flow,
        *_table_one_descriptives(bundle.tables_and_figures, snapshot, hypothesis_of, run_ids, lang),
        *_outcome_end_descriptives(
            plan,
            snapshot,
            {hid: eid for hid, eid in main_of.items() if eid in run_ids},
            lang,
        ),
    ]
    deviations = _deviations(bundle, sorted(run_ids))
    if bundle.candidates:
        missing.note("missing_added", "results.added_analyses", "missing_added_action")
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
            missing.note(
                "missing_digest",
                "provenance.data",
                "missing_digest_action",
                id=source.get("id"),
            )
            continue
        states = source.get("states") or {}
        kind = source.get("data_kind") or "unknown"
        for key, label in (
            ("licence", "label_licence"),
            ("citation", "label_citation"),
            ("source_url", "label_address"),
        ):
            state = _field_state(source, key)
            if state == "none_by_nature":
                continue  # the field cannot exist for this data; its words say so
            if state == "proposed":
                missing.note(
                    "missing_confirm_field",
                    "provenance.data",
                    "missing_confirm_field_action",
                    pending=True,
                    label=say(label, lang),
                    id=source.get("id"),
                )
            elif state != "confirmed":
                missing.note(
                    "missing_field",
                    "provenance.data",
                    "missing_field_action",
                    label=say(label, lang),
                    id=source.get("id"),
                )
        if kind in ("own_unpublished", "third_party_unpublished"):
            for key, label in (("availability", "label_availability"), ("ethics", "label_ethics")):
                if not source.get(key):
                    missing.note(
                        "missing_field",
                        "provenance.data",
                        "missing_stated",
                        label=say(label, lang),
                        id=source.get("id"),
                    )
        elif kind == "unknown" and states:
            missing.note(
                "missing_data_kind",
                "provenance.data",
                "missing_data_kind_action",
                id=source.get("id"),
            )
        if not pii:
            missing.note(
                "missing_personal",
                "provenance.data",
                "missing_personal_action",
                id=source.get("id"),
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
                }
                | {
                    key: states.get(key) or "unknown"
                    for key in ("availability", "ethics")
                    if kind in ("own_unpublished", "third_party_unpublished")
                },
                "availability": _or_none(source.get("availability")),
                "ethics": _or_none(source.get("ethics")),
                "personal_data": pii,
                "rows": int(source.get("rows") or 0),
                "columns": int(source.get("columns") or 0),
                "classes": {},
                "facts": {
                    **{
                        k: v
                        for k, v in parts.items()
                        if isinstance(v, int) and source.get("role") == "primary"
                    },
                    **(_analysed(comparisons) if source.get("role") == "primary" else {}),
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
    code = replication_code(programs_sha, main_source)
    if environments:
        library_versions = bundle.replication_package.get("library_versions")
        environments = [
            {**e, "library_versions": library_versions} if library_versions else e
            for e in environments
        ]

    for analysis in spec["analyses"]:
        if "computation" in analysis:
            # an own-code analysis: the main program's estimation method is not its method
            continue
        hid = analysis["hypothesis_ids"][0]
        cited = _reference_of(plan, estimates.get(main_of.get(hid, "")))
        if cited is None:
            missing.note(
                "missing_method_source",
                "",
                "missing_method_source_action",
                by="missing_method_source_by",
                hid=hid,
                id=analysis["analysis_id"],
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
                "name": say("permutation_metric_name", lang, hid=hid),
                "definition": say("permutation_metric_definition", lang),
                "unit": "probability",
                "direction": "lower",
                "aggregation": say("permutation_metric_aggregation", lang),
                "granularity": say("rows_analysed", lang),
                "primary": False,
                "valid_min": 0.0,
                "valid_max": 1.0,
            }
        )
    target = assurance_target(plan)
    spec["assurance_target"] = target
    exploration = bundle.research_tree
    has_exploratory_estimates = (
        plan.row_mode == "explore"
        and exploration is not None
        and any(node.estimate and node.status == "good" for node in exploration.nodes)
    )

    package: dict[str, Any] = {
        "schema": PACKAGE_SCHEMA,
        "erp_id": f"ERP-{spec_sha[:8]}",
        "version": bundle.version,
        "supersedes_version": bundle.version - 1 if bundle.version > 1 else None,
        "status": "partial" if verdicts or has_exploratory_estimates else "blocked",
        "generated_at": clock.isoformat(),
        "generated_by": _generated_by(),
        "conventions": {
            "timezone": "UTC",
            "notes": [
                say("convention_estimate", lang),
                say("convention_interval", lang, level=f"{CI_LEVEL:.0%}"),
            ],
        },
        "protocol": {
            "specification": spec,
            "lock": (
                {
                    "ees_version": plan.version,
                    "ees_sha256": lock.spec_hash,
                    "matrix_sha256": lock.program_hash,
                    "frozen_at": (_when(lock.locked_at) or clock).isoformat(),
                    "frozen_by": lock.locked_by,
                }
                if lock
                else None
            ),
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
            "evidence_states": evidence_states,
            "confounding_sensitivity": confounding_sensitivity(plan, bundle, compared),
            "forecast_scores": forecast_scores(plan, lock, bundle) if lock else [],
            "next_study": next_study(plan, snapshot, bundle),
            "findings": [f.model_dump(mode="json") for f in bundle.findings],
            "claim_acceptances": [a.model_dump(mode="json") for a in bundle.claim_acceptances],
            "row_counts": row_counts(
                int(main_source.get("rows") or 0) if main_source else None, parts
            ),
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
            snapshot,
            # the manuscript is English, so its figures are; the Platform translates a download
            "en",
        ),
        "provenance": {
            "data": data,
            "code": code,
            "environments": environments,
            "models": [m.model_dump(mode="json") for m in models],
            "data_status": data_status(
                data,
                spec["inputs"],
                snapshot.timeline.model_dump(mode="json") if snapshot.timeline else None,
                NOT_ESTABLISHED,
            ),
            "trace_artifact_id": next(
                (a["artifact_id"] for a in artifacts if a.get("kind") == "trace"), None
            ),
        },
        **_composed(snapshot, plan, lock, hypothesis_set, literature, lang),
    }
    if not artifacts:
        missing.note("missing_artifacts", "artifacts", "missing_artifacts_action")
    for c in comparisons:
        if c["ci_low"] is None:
            warnings.append(say("warn_no_interval_figure", lang, id=c["comparison_id"]))
    package["quality"] = {
        "gates": _gates(plan, snapshot, bundle, package, flags, missing),
        "assurance": {
            "target": target,
            "achieved": assurance_level(plan, bundle),
            "unmet": [],
            "conditions": [
                *_conditions(
                    plan,
                    snapshot,
                    lang,
                    {r["experiment_id"]: r for r in bundle.confirmatory_results},
                    spec["analyses"],
                ),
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
    package = resolve_marks(package, (bundle.interpretation or {}).get("facts") or [], lang)
    return _finish(ExperimentResultPackage.model_validate(package), lang)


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


def _conditions(
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    lang: str = "en",
    results: Mapping[str, Mapping[str, Any]] | None = None,
    analyses: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
    computed = [
        (h["program"], r.get("estimate"))
        for h in plan.hypotheses
        if (r := (results or {}).get(h["program"].get("experiment_id")))
    ]
    found = data_limits(snapshot, plan, computed)
    for h in plan.hypotheses:
        hid = h["id"]

        def population(text: str, hid: str = hid) -> str:
            return say("condition_population", lang, hid=hid, text=text)

        if (said := h.get("speaks_for")) is not None:
            # code's statement of the rows, which covers every population limitation but one on
            # the outcome, which is never a filter
            found.append(population(said["words"]))
            outcomes = set(h["program"].get("outcome") or [])
            found += [
                population(f"{p.get('column')}: {p.get('requirement')}")
                for p in h.get("population_limitations") or []
                if p.get("column") in outcomes
            ]
        else:
            found += [
                population(every_row_words(p))
                if p.get("why") == NOT_FILTERED
                else population(f"{p.get('column')}: {p.get('requirement')}")
                for p in h.get("population_limitations") or []
            ]
        found += [
            say("condition_outcome", lang, hid=hid, column=o.get("column"), what=o.get("what"))
            for o in h.get("outcome_requirements") or []
        ]
        if _label(h) == "exploratory" and h.get("label_reason"):
            found.append(say("condition_exploratory", lang, hid=hid, reason=h["label_reason"]))
        main = next((a for a in analyses if a.get("analysis_id") == f"{hid}-analysis"), None)
        if main is not None and main.get("design_class") == "confirmatory":
            # each sentence is written only from a fact the package records
            said = [say("condition_design_fixed", lang, hid=hid)]
            if main["analysis_class"] == "exploratory" and main.get("analysis_class_reason"):
                reason = str(main["analysis_class_reason"]).strip().rstrip(".")
                said.append(say("condition_design_legacy_class", lang, reason=reason))
            second = _second_path_of((results or {}).get(h["program"].get("experiment_id")))
            if second is not None:
                said.append(
                    say(
                        {
                            "equal": "condition_design_second_agreed",
                            "differs": "condition_design_second_differs",
                        }.get(second["status"], "condition_design_second_once"),
                        lang,
                    )
                )
            said.append(say("condition_design_not_confirmed", lang))
            found.append(" ".join(said))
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
    lang = missing.language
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
        if m["required_by"] == "provenance.data" and m["item"] not in missing.personal
    ]
    data_failed = [m["item"] for m in data_gaps if m["item"] not in missing.pending]
    data_pending = [m["item"] for m in data_gaps if m["item"] in missing.pending]
    seconds = [
        (v["hypothesis_id"], v["second_path"]) for v in results["verdicts"] if v.get("second_path")
    ]
    not_agreed = [
        say(
            "gate_second_not_equal",
            lang,
            hid=h,
            status=s["status"],
            reason=f" ({s['reason']})" if s.get("reason") else "",
        )
        for h, s in seconds
        if s["status"] != "equal"
    ]

    def gate(number: int, ok: bool | None, refs: Sequence[str], passed: str, otherwise: str):
        """``ok`` True passes, False fails, None leaves the gate pending (the record is absent)."""
        gid = _GATES[number - 1][0]
        status = "pending" if ok is None else ("passed" if ok else "failed")
        return _gate(gid, say(f"gate_{gid}", lang), status, refs, passed if ok else otherwise)

    rerun = bool(replicator.get("entries")) and replicator.get("ran", True)
    designed = all(i in diagnosed for i in planned_ids)
    major = [d["deviation_id"] for d in deviations if d["severity"] == "major"]
    return [
        gate(
            1,
            bool(planned) and all(h["metric_ids"] for h in planned),
            [m["metric_id"] for m in spec["metrics"]],
            say("gate_1_pass", lang),
            say("gate_1_fail", lang),
        ),
        gate(
            2,
            False if data_failed else (True if data_ids and env_ids and not data_pending else None),
            [*data_ids, *env_ids],
            say("gate_2_pass", lang),
            say("gate_2_missing", lang, items="; ".join(data_failed))
            if data_failed
            else (
                say("gate_2_pending", lang, items="; ".join(data_pending))
                if data_pending
                else say("gate_2_fail", lang)
            ),
        ),
        gate(
            3,
            True if designed else None,
            [package["design"]["matrix_id"]],
            say("gate_3_pass", lang),
            say("gate_3_fail", lang),
        ),
        gate(
            4,
            not violated if leakage_checked else None,
            [c["check_id"] for c in violated],
            say("gate_4_pass", lang),
            "; ".join(c["assumption"] for c in violated)
            or "; ".join(
                say("gate_4_unchecked", lang, id=c["check_id"], evidence=c["evidence"])
                for c in unchecked
            )
            or say("gate_4_none", lang),
        ),
        gate(
            5,
            not major if deviations else (True if not bundle.deviation_log else None),
            [d["deviation_id"] for d in deviations],
            say("gate_5_pass", lang, count=len(deviations))
            if deviations
            else say("gate_5_clean", lang),
            say("gate_5_fail", lang) if deviations else say("gate_5_unread", lang),
        ),
        _gate(_GATES[5][0], say("gate_QG06", lang), "not_applicable", [], say("gate_6", lang)),
        gate(
            7,
            True if forks else None,
            forks,
            say("gate_7_pass", lang),
            say("gate_7_none", lang),
        ),
        gate(
            8,
            False if not_agreed else (replicator.get("all_equal") if rerun else None),
            ["locked-programs"],
            say("gate_8_pass", lang),
            "; ".join(
                [
                    *(
                        [say("gate_8_rerun_differs", lang)]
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
            say("gate_9_pass", lang),
            say("gate_9_fail", lang),
        ),
        _gate(_GATES[9][0], say("gate_QG10", lang), "pending", [], say("gate_10", lang)),
    ]


def _forks_crossing_zero(
    plan: AnalysisPlan, comparisons: Sequence[Mapping[str, Any]], lang: str = "en"
) -> list[tuple[str, str]]:
    """The robustness forks whose interval holds zero while the interval of the main result of the
    same hypothesis does not, as the hypothesis id and a sentence each. ``no_adjustment`` is left
    out: it shows the confounding the planned set removes and never bears on the claim. A fork that
    moves the answer against the margin is the flag ``adjustment_flips``."""
    found: list[tuple[str, str]] = []
    main = {
        c["analysis_id"]: c
        for c in comparisons
        if c["role"] == "primary" and c["ci_low"] is not None and c["ci_high"] is not None
    }
    for c in comparisons:
        if c["role"] != "robustness" or c["ci_low"] is None or c["ci_high"] is None:
            continue
        hid = str(c["analysis_id"]).removesuffix("-analysis")
        left_out = {f["name"] for f, why in fork_purposes(plan, hid) if why == FORK_REPORTED_ONLY}
        base = main.get(c["analysis_id"])
        if c["label"] in left_out or base is None:
            continue
        if not base["ci_low"] <= 0 <= base["ci_high"] and c["ci_low"] <= 0 <= c["ci_high"]:
            found.append(
                (
                    hid,
                    say(
                        "fork_crosses_zero",
                        lang,
                        label=c["label"],
                        low=f"{c['ci_low']:.3g}",
                        high=f"{c['ci_high']:.3g}",
                    ),
                )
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


def _finish(package: ExperimentResultPackage, lang: str = "en") -> ExperimentResultPackage:
    """Set the last gate from the check of the package itself, then list the gates not passed. A
    package that fails its own check is still the package of the run: it is ``blocked``, its last
    gate fails with the problems and the problems are in the validation warnings, so the failure
    is stated and no result is lost."""
    problems = check_result_package(package)
    gates = list(package.quality.gates)
    gates[-1] = gates[-1].model_copy(
        update=(
            {
                "status": "failed",
                "rationale": say("gate_10_failed", lang, problems="; ".join(problems[:5])),
            }
            if problems
            else {"status": "passed", "rationale": say("gate_10_passed", lang)}
        )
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
    validation = package.quality.validation.model_copy(
        update={"warnings": [*package.quality.validation.warnings, *problems]}
    )
    quality = package.quality.model_copy(
        update={"gates": gates, "assurance": assurance, "validation": validation}
    )
    finished = package.model_copy(
        update={"quality": quality, **({"status": "blocked"} if problems else {})}
    )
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


def tree_analyses(
    tree: Mapping[str, Any], analyses: Sequence[Mapping[str, Any]], now: datetime
) -> list[dict[str, Any]]:
    """One exploratory analysis for each node of the round-1 tree that ran (computed an estimate
    or failed), outside the plan: the tries that chose what the confirmation tests. Estimand,
    comparison, interval and unit are those of the hypothesis's planned analysis; the words carry
    no number. A node that never ran is not an analysis."""
    planned = {a["analysis_id"]: a for a in analyses}
    tests = (tree.get("multiplicity") or {}).get("tests")
    found: list[dict[str, Any]] = []
    for node in tree.get("nodes") or []:
        main = planned.get(f"{node.get('hypothesis_id')}-analysis")
        if main is None or not (node.get("estimate") or node.get("status") == "buggy"):
            continue
        ran = "computed an estimate" if node.get("estimate") else "failed before it computed"
        found.append(
            {
                "analysis_id": f"tree-{node['node_id']}",
                "analysis_class": "exploratory",
                "hypothesis_ids": [node["hypothesis_id"]],
                "metric_id": main["metric_id"],
                "estimand": main["estimand"],
                "comparison": main["comparison"],
                "method": f"a try of the search ({node['stage']}, {node['kind']}); its program "
                "is kept with the round-1 evidence",
                "interval": main["interval"],
                "unit_of_analysis": main["unit_of_analysis"],
                "multiplicity": (
                    f"{tree['multiplicity'].get('method')} over the tests of the exploration round"
                    if tests
                    else None
                ),
                "failure_policy": main["failure_policy"],
                "decision": None,
                "added_at": now.isoformat(),
                "reason": f"a direction the search tried on the exploration rows: it {ran} and "
                f"its status is {node['status']}",
            }
        )
    return found


def _with_tree(built: ExperimentResultPackage, tree: Mapping[str, Any]) -> ExperimentResultPackage:
    """The package with the tries of the round-1 tree as exploratory analyses; the package
    without them when it fails its own check with them."""
    rows = tree_analyses(tree, [a.model_dump() for a in built.analyses()], datetime.now(UTC))
    if not rows:
        return built
    try:
        added = [*built.results.added_analyses, *(AddedAnalysis.model_validate(r) for r in rows)]
        results = built.results.model_copy(update={"added_analyses": added})
        with_tree = built.model_copy(update={"results": results})
        return with_tree if not check_result_package(with_tree) else built
    except ValueError:
        return built


#: The workspace record of a run that stopped before it finished (a budget, an error, a finish with
#: no answer): ``{"kind": ..., "reason": ...}``, written by whoever stopped it. The package states
#: it as a condition of the assurance and is never ``complete``.
STOP = "stop"


def minimal_package(ws: Workspace, reason: str) -> dict[str, Any]:
    """The package of a run whose result could not be assembled: valid in shape, ``blocked``, with
    ``assembly failed: <reason>`` as its one condition, the last gate failed and every other
    group empty or not computed. It holds no number, so it claims nothing."""
    lang = ws.ctx.language
    now = datetime.now(UTC).isoformat()
    line = say("condition_assembly_failed", lang, reason=reason)
    none = say("not_computed", lang)
    gates = [_gate(gid, say(f"gate_{gid}", lang), "pending", [], none) for gid, _ in _GATES[:-1]]
    gates.append(_gate(_GATES[-1][0], say("gate_QG10", lang), "failed", [], line))
    package: dict[str, Any] = {
        "schema": PACKAGE_SCHEMA,
        "erp_id": f"ERP-{(ws.ctx.run_id or 'none')[:8]}",
        "version": 1,
        "supersedes_version": None,
        "status": "blocked",
        "generated_at": now,
        "generated_by": _generated_by(),
        "conventions": {"timezone": "UTC", "notes": []},
        "protocol": {
            "specification": {
                "ees_id": "EES-none",
                "version": 1,
                "document_artifact_id": None,
                "sha256": "0" * 64,
                "title": none,
                "question": none,
                "objective": none,
                "population": none,
                "claim_kind": "descriptive",
                "classification": {
                    "objectives": [],
                    "methods": [],
                    "strategy": "exploratory",
                    "result_kinds": [],
                    "templates": [],
                },
                "assurance_target": None,
                "units": [],
                "factors": [],
                "inputs": [],
                "treatments": [],
                "metrics": [
                    {
                        "metric_id": "none",
                        "name": none,
                        "definition": none,
                        "unit": "",
                        "direction": "higher",
                        "aggregation": none,
                        "granularity": none,
                        "primary": True,
                        "valid_min": None,
                        "valid_max": None,
                    }
                ],
                "hypotheses": [],
                "analyses": [],
                "decision_rule": none,
                "exclusion_rule": none,
                "prior_knowledge": [],
            },
            "lock": None,
            "amendments": [],
            "deviations": [],
        },
        "design": {
            "matrix_id": "none",
            "ees_version": 1,
            "sha256": "0" * 64,
            "generation_mode": "full",
            "jobs": [],
            "randomization": {"method": none, "seeds": [], "splits": []},
        },
        "execution": {"started_at": now, "runs": [], "attempts": [], "resource_usage": []},
        "results": {
            "observations": [],
            "descriptives": [],
            "comparisons": [],
            "checks": [],
            "flags": [],
            "failures": [],
            "added_analyses": [],
        },
        "artifacts": [],
        "figures": [],
        "provenance": {"data": [], "code": [], "environments": []},
        # no data_intelligence or scientific_foundation: this package claims nothing and holds no
        # record of the earlier stages, because it is built when the run's records could not be
        # read together
        "quality": {
            "gates": gates,
            "assurance": {
                "target": None,
                "achieved": None,
                "unmet": [f"{g['gate_id']} {g['name']}: {g['status']}" for g in gates],
                "conditions": [line],
            },
            "validation": {"missing_items": [], "checksum_failures": [], "warnings": [line]},
        },
    }
    return ExperimentResultPackage.model_validate(package).model_dump(mode="json", by_alias=True)


def assemble(
    ws: Workspace, bundle: EvidenceBundle | None = None
) -> tuple[dict[str, Any] | None, EvidenceBundle | None]:
    """The package and the bundle of the run, built together from the records of the workspace;
    the one entry the engine calls to publish the result.

    The numbers are the records' (the unsealed results, the exploration results, the diagnostics,
    the second computation, the trace of the session); the verdict of a program is the locked
    rule's; the readings and the claim acceptances are the agent's and the researcher's own. A
    run that stopped before the unseal, or before it finished, still has a package: its status
    says what is missing (``partial`` can carry computed exploration, never ``complete`` after a
    ``STOP``), and a
    package that fails its own check is ``blocked`` with the problems stated. The package is never
    None: when it cannot be built, ``minimal_package`` is published, ``blocked`` with the reason as
    a condition, and ``package_gaps`` says why. The bundle is None when it could not be built.
    ``bundle`` is the bundle of the round when the caller built it (an exploration round's)."""
    case = (ws.ctx.params or {}).get("case") or {}
    question = ((case.get("problem") or {}).get("text")) or None
    try:
        bundle = bundle or handoff.build_bundle(ws)
        built = result_package(
            plan_of(ws),
            lock_of(ws) if ws.get("lock") is not None else None,
            snapshot_of(ws),
            bundle,
            mapping(ws, "run_record") or None,
            question,
            models=ws.ctx.request.inputs.stage_models,
            cards=_cards(ws),
            artifacts=[
                *artifact_records(ws.ctx, PACKAGE_FILE),
                *([found] if (found := plan_document(ws.ctx)) else []),
            ],
            language=ws.ctx.language,
            hypothesis_set=upstream_of(ws.ctx, HYPOTHESIS_SET),
            literature=upstream_of(ws.ctx, LITERATURE),
        )
        if built is None:
            raise ValueError(say("assembly_no_hypothesis", ws.ctx.language))
        if (written := ws.get("interpretation")) is not None:
            reading = Interpretation.model_validate(written)
            results = built.results.model_copy(update={"interpretation": reading})
            built = built.model_copy(update={"results": results})
        built = _with_search(ws, built)
        if bundle.research_tree is not None:
            built = _with_tree(built, bundle.research_tree.model_dump(mode="json", by_alias=True))
    except Exception as exc:  # noqa: BLE001 - whatever broke the build, the run still has a package
        reason = f"{type(exc).__name__}: {str(exc)[:300]}"
        ws.put(_PACKAGE_GAP, f"no full result package for the writing stage: {reason}", Actor.code)
        return minimal_package(ws, reason), bundle
    package = published(built, ws)
    if bundle.research_tree is not None:
        # the writing stage reads the tree's counts from the package, not from the bundle
        package["research_tree"] = bundle.research_tree.model_dump(mode="json", by_alias=True)
    package["quality"]["readiness"] = readiness(
        package, snapshot_of(ws).dictionary, say("se_not_recorded", ws.ctx.language)
    )
    if stop := ws.get(STOP):
        line = say(
            "condition_stopped",
            ws.ctx.language,
            kind=stop.get("kind") or "unknown",
            reason=stop.get("reason") or say("run_no_reason", ws.ctx.language),
        )
        package["quality"]["assurance"]["conditions"].append(line)
        if package["status"] == "complete":
            package["status"] = "partial"
    _own_sections(package)
    return package, bundle


def _own_sections(package: dict[str, Any]) -> None:
    """Add the versions of the sections this stage builds, each on the earlier sections it read."""
    earlier = {section_key(s["key"]): s["sha256"] for s in package.get("sections") or []}
    reads = (PROTOCOL, DESIGN, DATA_INTELLIGENCE, SCIENTIFIC_FOUNDATION)
    built_from = {k: v for k, v in earlier.items() if k.partition(":")[2] in reads}
    own = [
        ErpSection.build(key, content, built_from).model_dump(mode="json", exclude={"content"})
        for key, content in execution_contents(package).items()
    ]
    package["sections"] = [*(package.get("sections") or []), *own]


def build_package(ws: Workspace) -> dict[str, Any] | None:
    """The package of ``assemble`` alone, for an output that publishes only the package."""
    return assemble(ws)[0]


def published(built: ExperimentResultPackage, ws: Workspace) -> dict[str, Any]:
    """The package as the engine publishes it: with its next steps listed, the limit that no blind
    check ran before the unseal, and each quoted fact printed."""
    package = built.model_dump(mode="json", by_alias=True)
    lang = ws.ctx.language
    package["results"]["next_steps"] = _next_steps(package)
    choice = mapping(ws, "finding_choice")
    proposal = choice.get("proposal") or {}
    if proposal and not choice.get("chosen"):
        # a study that ends at exploration still says what was learned and what would add to it;
        # a reference mark names a value the tree holds and is no quoted fact of the package
        why, test = (
            re.sub(r"\{\{ref:([^}]*)\}\}", r"\1", str(proposal.get(key) or ""))
            for key in ("reasons", "next_step")
        )
        package["results"]["next_steps"].append(
            {"what": say("x_next_what", lang), "why": why, "test": test}
        )
    line = say("condition_no_blind_checks", lang)
    package["quality"]["assurance"]["conditions"].append(line)
    return resolve_marks(package, lang=lang)
