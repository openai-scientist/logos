"""The analysis plan, assembled from the workspace.

Every render and every check of the lock reads only the plan this module builds. It works on an
incomplete workspace: a part the agent has not written yet is empty, so the hand-off can be
published with gaps."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

from logos_analysis.finding import UNCONFIRMED_KINDS
from logos_analysis.program import program_sha256
from logos_analysis.rivals import REGRESSION_TO_MEAN, closed_by, rtm_closed, rtm_proposals
from logos_contract.artifacts import IndexedExperiment
from logos_contract.handoff import AnalysisPlan, Forecast, Lock, content_hash
from logos_contract.handoff_dataset import FLOOR_CEILING
from logos_contract.handoff_decisions import (
    CHOSEN_EXPLORATION_ONLY,
    Decision,
    unmeasured_causes,
)
from logos_engine import research_ledger
from logos_engine.harness import Workspace

from logos_experiment_design import (
    adjustment,
    answer_findings,
    collinearity,
    covariates,
    if_then,
    ledger,
    programs,
    rival_tests,
)
from logos_experiment_design.chosen import INTENT_GAP, exploratory_findings, intent_limit
from logos_experiment_design.chosen import analyses_of as chosen_analyses_of
from logos_experiment_design.families import metric_of
from logos_experiment_design.pairing import unpaired
from logos_experiment_design.report.figures import figure_slots
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.report.structure import family_structure
from logos_experiment_design.science.noncentrality import detectable_effect
from logos_experiment_design.speaks_for import speaks_for
from logos_experiment_design.timing import (
    code_forks,
    column_orders,
    timing_entry,
    unadjusted_notes,
)
from logos_experiment_design.workbench import outlook
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workbench.choices import (
    adjustment_lines,
    applied_population,
    not_filtered,
)
from logos_experiment_design.workspace import (
    ALL_ROWS,
    aside_of,
    dated_before,
    diagnosis_alpha,
    emulation_held,
    exploring,
    findings_of,
    floor_dated,
    hypotheses_of,
    hypothesis_of,
    intent_ceiling,
    label_limits_of,
    limits_of,
    mapping,
    part_rows,
    prior_knowledge_of,
    row_mode_of,
    seen_limits,
    sensitivity_requests_of,
    split_choice_of,
    split_kind,
    timeline_of,
    validation_sources_of,
    variables_of,
)

PLAN_ID = "analysis-plan"
LOCK_ID = "analysis-lock"
RELEASE_KEYS = (
    "id",
    "job_id",
    "op",
    "columns",
    "related",
    "population",
    "args",
    "answer_sha256",
    "at",
    "args_sha256",
)


def current_diagnosis(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The design diagnosis of ``hid`` when it was made for the program, SESOI, direction and test
    level the plan states now; a diagnosis made for an earlier one is not part of the plan."""
    entry = mapping(ws, "diagnosis").get(hid)
    rule = mapping(ws, "decision_rules").get(hid)
    # a light diagnosis (the twin and the golden output) needs no decision rule
    if entry is None or (rule is None and not entry.get("light")):
        return None
    program = main_program(ws, hid)
    if program is None:
        return None
    made_for = (entry.get("program_sha256"), entry.get("sesoi"), entry.get("direction"))
    states = (
        programs.sha(program),
        rule["sesoi"] if rule else None,
        rule["direction"] if rule else None,
    )
    if made_for != states or entry.get("alpha") != diagnosis_alpha(ws, hid):
        return None
    return entry


def margin_unit(ws: Workspace, hid: str) -> str:
    """The unit the margin of ``hid`` is stated in, in words: the outcome's units for a difference
    of groups or a slope (a slope per one unit of the exposure as recorded), a log odds ratio per
    one unit of a numeric exposure, else the metric itself, which has no units."""
    estimand = mapping(ws, "estimands").get(hid) or {}
    program = mapping(ws, "programs").get(hid)
    metric = estimand.get("effect_measure") or (metric_of(program["family"]) if program else None)
    if not metric:
        return ""
    exposure = estimand.get("exposure") or {}
    outcome = (estimand.get("outcome") or {}).get("variable")
    contrast = exposure.get("contrast")
    per_unit = (
        f" per one unit of {exposure['variable']}"
        if exposure.get("variable") and not isinstance(contrast, list)
        else ""
    )
    if metric in ("mean_difference", "linear_coefficient") and outcome:
        return f"{outcome} units" + (per_unit or ", between the two groups")
    if metric == "log_odds_ratio":
        return f"log odds ratio{per_unit}"
    return f"{metric}, which has no units"


def _rule(ws: Workspace, hid: str) -> dict[str, Any] | None:
    from logos_experiment_design.tools import margin  # noqa: PLC0415

    rule = mapping(ws, "decision_rules").get(hid)
    if rule is None:
        return None
    diagnosis = current_diagnosis(ws, hid)
    shown = {
        "alpha": limits_of(ws).alpha,
        "sesoi": rule["sesoi"],
        "sesoi_source": rule["sesoi_source"],
        "sesoi_source_kind": rule["sesoi_source_kind"],
        "sesoi_state": rule.get("sesoi_state"),
        "direction": rule["direction"],
        "metric": (diagnosis or {}).get("metric", ""),
    }
    if rule.get("sesoi_range"):
        shown["sesoi_range"] = rule["sesoi_range"]
    if rule.get("power_curve"):
        shown["power_curve"] = rule["power_curve"]
    if rule.get("sesoi_range_gap"):
        shown["sesoi_range_gap"] = rule["sesoi_range_gap"]
    if unit := margin_unit(ws, hid):
        shown["sesoi_unit"] = unit
    if rule.get("sesoi_carried"):
        shown["sesoi_carried"] = rule["sesoi_carried"]
    typed = margin.read(ws, hid) or {}
    said = typed.get("stated")
    if said and rule["sesoi_source_kind"] == "researcher":
        # the margin on the scale the researcher stated it, before code converted it: execution
        # compares the estimate on that scale too, when the result has one
        shown["sesoi_stated"] = {
            "value": said["value"],
            "unit": said["unit"],
            "event": said["event"],
            "share": said["share"],
        }
    if diagnosis is not None and not diagnosis.get("light") and rule["direction"] != "≈ 0":
        needed = limits_of(ws).min_power
        power = diagnosis["power"]
        mde = detectable_effect(
            rule["sesoi"], power["value"], diagnosis["alpha"], needed, int(power["reps"])
        )
        if mde is not None:
            shown["mde"] = float(f"{mde:.4g}")
            shown["mde_power"] = needed
    if rule.get("sesoi_card_id") is not None:
        shown["sesoi_card_id"] = rule["sesoi_card_id"]
    if rule.get("sesoi_revisions"):
        shown["sesoi_revisions"] = rule["sesoi_revisions"]
    stated = typed.get("sesoi")
    if rule["sesoi_source_kind"] == "agent" or (
        rule["sesoi_source_kind"] in ("instrument", "convention") and stated != rule["sesoi"]
    ):
        shown["sesoi_unconfirmed"] = True
    if rule.get("sesoi_set_by"):
        shown["sesoi_set_by"] = rule["sesoi_set_by"]
        shown["sesoi_reason"] = rule["sesoi_reason"]
    return shown


def label_reason(ws: Workspace, hid: str, rule: dict[str, Any] | None) -> str:
    """Why the label holds: any limit of the diagnosis, and the diagnosed power as a fact that sets
    no label, written by code; without a current diagnosis, the sentence saying it has not run."""
    if rule is None:
        return ""
    if (intent := intent_ceiling(ws, hid)) is not None:
        return (
            f"You said this is {'an' if intent == 'exploratory' else 'a'} {intent} analysis, so "
            "the label is exploratory whatever the power. " + _power_reason(ws, hid, rule)
        ).strip()
    return _power_reason(ws, hid, rule)


def _power_reason(ws: Workspace, hid: str, rule: dict[str, Any]) -> str:
    diagnosis = current_diagnosis(ws, hid)
    if diagnosis is None:
        return "The design diagnosis has not run for the current program and SESOI."
    if diagnosis.get("light"):
        when = (
            "yet: code measures it for the design that is locked, before the lock question"
            if rule.get("sesoi") is not None
            else "because no smallest effect that matters was stated"
        )
        return (
            f"The power is not measured {when}. The design diagnosis is light: it holds the twin "
            "and the golden output, so nothing here shows the design can detect the SESOI."
        )
    power = diagnosis["power"]["value"]
    reason = f"The diagnosed power at the SESOI is {power:.3f}; it does not set the label"
    limits = label_limits_of(ws, hid, diagnosis)
    if limits:
        return f"{reason}, but a limit keeps the label exploratory: {'; '.join(limits)}."
    return f"{reason}."


def _binarized(ws: Workspace, hid: str) -> set[str]:
    """The columns the main program of ``hid`` binarizes: it places every level of each, as the
    event, the level compared against or a row left out of the comparison, so a requirement that
    the question leaves levels of the column unplaced is met."""
    program = mapping(ws, "programs").get(hid) or {}
    return {
        t["variables"][0]
        for t in program.get("transforms") or []
        if t.get("kind") == "binarize" and t.get("variables")
    }


def exploratory_why(ws: Workspace, hid: str) -> str:
    """Why a test is labelled exploratory, in words with no digit, for the sentence the researcher
    reads with the result. A reason the result may already be known comes first: it holds
    whatever the design check found."""
    # a reason the result may already be known; its count of earlier runs stays in the plan
    reasons = [re.sub(r"\b\d+\s+", "", text) for text in seen_limits(ws, hid)]
    diagnosis = current_diagnosis(ws, hid)
    if diagnosis is None:
        reasons.append("the design was never checked on the twin")
    elif diagnosis.get("light"):
        if (mapping(ws, "decision_rules").get(hid) or {}).get("sesoi") is not None:
            reasons.append(
                "whether the design can detect the smallest effect that matters is measured for "
                "the design that is locked, and is not measured yet"
            )
        else:
            reasons.append(
                "no smallest effect that matters was stated, so nobody measured whether the "
                "design could detect one"
            )
    elif diagnosis.get("label_limits"):
        reasons.append("the design check found a limit of the twin it ran on")
    return "; ".join(reasons)


#: The statistic of a floor or ceiling finding, by the end of the scale it names.
_ENDS = {"floor_share": "floor", "ceiling_share": "ceiling"}


def floor_timing_notes(ws: Workspace, hid: str) -> list[str]:
    """One limit for each column of the floor rule whose time against the outcome the timeline does
    not confirm: the rule reads it as measured earlier, and the plan says that is not confirmed."""
    line = timeline_of(ws)
    rules = (mapping(ws, "programs").get(hid) or {}).get("drop_rows") or []
    return [
        f"{hid}: the time of {name} against {rule['variable']} is not confirmed"
        for rule in rules
        for name in rule["when_above"]
        if not floor_dated(line, name, rule["variable"])
    ]


def floor_ceiling_limitations(ws: Workspace, outcomes: list[str]) -> list[dict[str, Any]]:
    """Each end of an outcome's scale that the snapshot's screening found many rows piled at: a
    change past that end cannot show, so the plan states it as a limitation. The share is the
    finding's own number."""
    return [
        {"column": column, "end": _ENDS[f.statistic.name], "share": f.statistic.value}
        for f in findings_of(ws)
        if f.check_id == FLOOR_CEILING and f.statistic is not None and f.statistic.name in _ENDS
        for column in f.columns
        if column in outcomes
    ]


#: The checks of the snapshot's screening that say the values of a column are not what a model of
#: the outcome assumes: zeros beyond its fit, zeros that stand for missing, answers outside its
#: scale, and values that are missing.
OUTCOME_ISSUE_CHECKS = ("zero_inflation", "outcome_zero_missing", "scale_outside", "missing")


def outcome_data_issues(ws: Workspace, outcomes: list[str]) -> list[dict[str, Any]]:
    """Each finding of the snapshot's screening about an outcome column of the hypothesis that
    its values are zero-heavy, outside the scale or missing, with the sentence code wrote for it.
    The plan carries them so that execution reads the same limit the dataset stage found."""
    return [
        {"column": column, "check": f.check_id, "text": f.text}
        for f in findings_of(ws)
        if f.check_id in OUTCOME_ISSUE_CHECKS and f.text
        for column in f.columns
        if column in outcomes
    ]


def sensitivity_requests_for(ws: Workspace, program: dict[str, Any]) -> list[dict[str, Any]]:
    """The snapshot's requests to analyse a column both ways, for the columns ``program`` reads."""
    read = set(programs.read_columns(program, variables_of(ws)))
    return [r.model_dump(mode="json") for r in sensitivity_requests_of(ws) if r.column in read]


def _workbench_entry(ws: Workspace, hid: str) -> dict[str, Any]:
    """What the design built by code adds to a hypothesis: the first answer on the exploration
    rows, the state of the second path of its family and a mark for the renders."""
    family = (mapping(ws, "programs").get(hid) or {}).get("family")
    menu = next(
        (o for o in (ws.get(workbench.MENU) or {}).get(hid, []) if o["family"] == family), None
    )
    answer = (ws.get(workbench.FIRST_ANSWERS) or {}).get(hid)
    return {
        "workbench": True,
        **({"second_path": menu["second_path"]} if menu else {}),
        **({"first_answer": answer} if answer else {}),
        **({"tried_designs": tried} if (tried := (ws.get(workbench.TRIED) or {}).get(hid)) else {}),
        # what the plan was expected to conclude before the lock, so a reader of the result sees
        # what was foreseen and what was not
        **({"outlook": seen} if (seen := outlook.outlook(ws, hid)) and seen["lines"] else {}),
    }


def rivals_of(
    h: dict[str, Any],
    program: dict[str, Any] | None,
    after: frozenset[str] = frozenset(),
    records: Sequence[Decision] = (),
    proposed: Sequence[dict[str, Any]] = (),
    forks: Sequence[dict[str, Any]] = (),
    untested: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Each rival explanation the hypothesis stage named, with whether the design handles it, by
    the one rule of ``logos_analysis.rivals.closed_by``: a confounder is handled when every column
    it names is a covariate of the program; a reverse order when the decision records in force
    settle that each exposure came before each outcome; a selection when no row rule of the
    program filters or requires a value on a column of it (``complete_on``); a confounder or a
    reverse order also when the records hold
    the exposure as assigned at random. ``settled_by`` says on what ground. A confounder with no
    column stays open unless the exposure was assigned at random: such a cause is named by the
    causes the records hold (``unmeasured_causes``). A mediator, a direct effect and a measurement
    error are never handled: they do not lower the claim and are stated as limits. A
    column in ``after`` (the researcher said the exposure could have changed it) is no common
    cause: it is listed apart as ``after_exposure`` and the rival is judged on its other columns,
    since adjusting for such a column would bias the estimate. ``proposed`` are the rivals code
    proposes (``rtm_proposals``), listed last as code's own; a regression to the mean is handled
    when the design adjusts for its earlier measure (``rtm_closed``). ``test`` is what the plan
    holds to tell a rival from its hypothesis (``rival_tests.test_of``): the fork the agent
    designed, with what each explanation predicts, or the agent's reason that the table cannot
    tell them apart; absent when the plan holds neither, so such a plan keeps its hash."""
    adjusted = set((program or {}).get("covariates") or [])
    # the rows record is written from this program (its chosen filter is one of the population's),
    # so the program's population is every row rule that record could hold
    rows_kept = (
        {
            "population": program.get("population") or [],
            "complete_on": program.get("complete_on") or [],
        }
        if program is not None
        else None
    )
    pairs = [(e, o) for e in h.get("exposure") or [] for o in h.get("outcome") or []]
    named_causes = list(
        dict.fromkeys(str(c.value) for pair in pairs for c in unmeasured_causes(records, *pair))
    )
    found = []
    # the rivals the hypothesis stage named, then the ones a person or code added as records
    # (``RIVAL``), each with who wrote it
    listed = rival_tests.listed(h, records)
    listed += [(r, "code") for r in proposed]
    for rival, by in listed:
        named = [str(c) for c in rival.get("columns") or []]
        kind = str(rival.get("kind") or "")
        confounder = kind == "confounder"
        late = [c for c in named if c in after] if confounder else []
        columns = [c for c in named if c not in late]
        handled, why = closed_by(
            records,
            str(h.get("id")),
            {"kind": kind, "columns": columns},
            rows_kept,
            adjusted=adjusted,
            pairs=pairs,
        )
        if kind == REGRESSION_TO_MEAN:
            handled = rtm_closed({"kind": kind, "columns": columns}, adjusted)
            late = [str(c) for c in rival.get("after_exposure") or []]
        statement = str(rival.get("statement") or "")
        extra: dict[str, Any] = {"settled_by": why} if why else {}
        told = rival_tests.test_of(rival, forks, untested or {}, named=by is None)
        # what the hypothesis stage judged of a rival it named: kept beside the plan's own test
        said = {
            k: rival[k]
            for k in ("distinguishable", "distinguishing_note", "prediction")
            if k in rival
        }
        if confounder and not named and named_causes:
            statement = (
                "A cause of both that no column of the table measures, such as "
                f"{', '.join(named_causes)}, may produce the relation."
            )
        found.append(
            {
                "statement": statement,
                "kind": kind,
                "columns": columns,
                "handled": handled,
                # absent when the researcher placed no column of the rival after the exposure
                **({"after_exposure": late} if late else {}),
                # absent unless the records settle a reverse order
                **extra,
                **({"test": told} if told else {}),
                **(said if by is None else {}),
                # absent for a rival the hypothesis stage named, so such a plan keeps its hash
                **({"by": by} if by else {}),
            }
        )
    return found


def _earlier_measures(ws: Workspace, h: dict[str, Any]) -> list[dict[str, Any]]:
    """The regression-to-the-mean rivals of ``h``: a column in the outcome's stated series (the
    dictionary), with a grounded order with the exposure (``timeline_of``)."""
    exposure = list(h.get("exposure") or [])
    timeline = timeline_of(ws)
    rows = list(variables_of(ws).values())
    before = {r["column"] for r in rows if dated_before(timeline, r["column"], exposure)}
    after = {r["column"] for r in rows if timeline.after_any(r["column"], exposure)}
    return rtm_proposals(
        rows,
        exposure,
        list(h.get("outcome") or []),
        before=before,
        after=after - before,
    )


def _changed_by_exposure(ws: Workspace, h: dict[str, Any]) -> frozenset[str]:
    """The columns the researcher said an exposure of ``h`` could have changed."""
    exposure = set(h.get("exposure") or [])
    said = column_orders(ws)[1]
    return frozenset(column for first, column in said if first in exposure)


def _estimand(ws: Workspace, hid: str, said: dict[str, Any] | None) -> dict[str, Any]:
    """The estimand of ``hid``. When code states what the result speaks for, its population is
    the rows the program reads, in code's words (every row when it filters none), so the estimand
    never names rows the program does not read; the words the hypothesis gave are kept beside them
    as ``population_described``, since they explain and are not the source."""
    estimand = dict(mapping(ws, "estimands").get(hid) or {})
    if said is None or not estimand:
        return estimand
    described = estimand.get("population")
    population = said["rows_words"][0].upper() + said["rows_words"][1:]
    return {**estimand, "population": population, "population_described": described}


def _protocol(ws: Workspace, hid: str, said: dict[str, Any] | None) -> dict[str, Any]:
    """The protocol of ``hid``; who it is about is the rows the program reads, as the estimand
    states them, when code states what the result speaks for."""
    protocol = dict(mapping(ws, "protocols").get(hid) or {})
    if said is None:
        return protocol
    rows = said["rows_words"][0].upper() + said["rows_words"][1:]
    for key in ("population", "eligibility"):
        if key in protocol:
            protocol[key] = rows
    return protocol


def _hypothesis(ws: Workspace, h: dict[str, Any]) -> dict[str, Any]:
    hid = h["id"]
    rule = mapping(ws, "decision_rules").get(hid)
    shown = _rule(ws, hid)
    program = main_program(ws, hid)
    units = programs.unit_limitations(ws, hid, program.model_dump(mode="json")) if program else []
    breaks = programs.break_limitations(ws, hid, program.model_dump(mode="json")) if program else []
    chosen = applied_population(ws, hid)
    said = speaks_for(
        ws,
        program.model_dump(mode="json") if program else None,
        chosen["reason"] if chosen else None,
        h,
    )
    piled = floor_ceiling_limitations(ws, h["outcome"])
    issues = outcome_data_issues(ws, h["outcome"])
    doubts = sensitivity_requests_for(ws, program.model_dump(mode="json")) if program else []
    return {
        "id": hid,
        "claim_key": h["claim_key"],
        "statement": h["statement"],
        "claim_type": h["claim_type"],
        **({"stratifiers": h["stratifiers"]} if h.get("stratifiers") else {}),
        "role": "primary" if h["primary"] else "secondary",
        "contribution_type": h["contribution_type"],
        # absent when no card covers the claim, so such a plan keeps its hash
        **({"prior_art_summary": found} if (found := h.get("prior_art_summary")) else {}),
        # absent when the cards quote no effect for the pair, so such a plan keeps its hash
        **({"prior_effect_range": found} if (found := h.get("prior_effect_range")) else {}),
        # left out unless the student stated the claim, so every other plan keeps its hash
        **({"origin": h["origin"]} if h.get("origin") == "student" else {}),
        # left out unless the researcher approved a claim the review proposed
        **({"approved_by": "researcher"} if h.get("approved_by") == "researcher" else {}),
        "label": rule["label"] if rule else None,
        "label_reason": label_reason(ws, hid, rule),
        # a requirement on the outcome is never a filter; the plan states it as a limitation
        "outcome_requirements": [
            {"column": r["column"], "what": r["what"]}
            for r in ws.get("plan_requirements") or []
            if r["column"] in h["outcome"] and r["column"] not in _binarized(ws, hid)
        ],
        # a population the question names and the program does not filter: the result speaks for
        # every row, and the plan says so (the plan may lock such a design)
        "population_limitations": [
            *(ws.get("population_limitations") or []),
            *not_filtered(ws, hid),
        ],
        "prior_knowledge": prior_knowledge_of(ws),
        # absent until the researcher answered the split question, so other plans keep their hash
        **({"split_choice": found} if (found := split_choice_of(ws)) else {}),
        "estimand": _estimand(ws, hid, said),
        # what the result speaks for, stated by code from the program; left out when the question
        # names no population and the program keeps every row, so those plans keep their hash
        **({"speaks_for": said} if said else {}),
        "protocol": _protocol(ws, hid, said),
        "dag": mapping(ws, "dags").get(hid),
        "tail_choices": mapping(ws, "tail_choices").get(hid) or {},
        "waived_covariates": programs.waived_of(ws, hid),
        "added_covariates": covariates.added_of(ws, hid),
        "covariate_notes": [
            # the adjustment the agent or the researcher set, from its record in force
            *adjustment_lines(ws, hid),
            *covariates.limitation_texts(ws, hid),
            *unadjusted_notes(ws, hid),
            *adjustment.copy_check_notes(ws, hid),
            *floor_timing_notes(ws, hid),
        ],
        **({"collinearity": found} if (found := collinearity.plan_entry(ws, hid)) else {}),
        # absent when no program reads a column of mixed units, so a plan without one is unchanged
        **({"unit_limitations": units} if units else {}),
        **({"break_limitations": breaks} if breaks else {}),
        # both absent when the snapshot has none for this hypothesis, so such a plan keeps its hash
        **({"floor_ceiling_limitations": piled} if piled else {}),
        **({"outcome_data_issues": issues} if issues else {}),
        **({"sensitivity_requests": doubts} if doubts else {}),
        # absent when the researcher's answers matched the agent's, so such a plan keeps its hash
        **({"answer_findings": found} if (found := answer_findings.findings_of(ws, hid)) else {}),
        "program": program.model_dump(mode="json") if program else {},
        # the findings the researcher chose for this hypothesis, each its own confirmatory
        # analysis with the method its node ran; absent in a plan with none, so it keeps its hash
        **(
            {"chosen_analyses": found}
            if (
                found := chosen_analyses_of(
                    ws, hid, program.model_dump(mode="json") if program else {}
                )
            )
            else {}
        ),
        # absent when the hypothesis stage named no rival, so such a plan keeps its hash
        **(
            {"rivals": found}
            if (
                found := rivals_of(
                    h,
                    program.model_dump(mode="json") if program else None,
                    _changed_by_exposure(ws, h),
                    ledger.records(ws),
                    _earlier_measures(ws, h),
                    robustness_forks(ws, hid),
                    rival_tests.untested(ws, hid),
                )
            )
            else {}
        ),
        **_workbench_entry(ws, hid),
        "decision_rule": shown or {},
        "interpretation": (
            interpretation(
                hid,
                shown,
                rule["label"],
                emulation_held(ws, hid),
                bool(covariates.unadjusted_many_level(ws, hid)),
                exploratory_why(ws, hid),
            )
            if shown and rule
            else []
        ),
    }


#: What makes two forks the same computation: the program without its id, section and role.
_NOT_COMPUTED = {"experiment_id", "plan_section", "role"}


def _computes(program: IndexedExperiment) -> str:
    """The key of what a fork computes: family, outcome, exposure, covariate set, row filter and
    transforms (and every other field that changes a number), whatever the fork is called."""
    body = program.model_dump(mode="json", exclude={*_NOT_COMPUTED, "complete_on"})
    body["covariates"] = sorted(body["covariates"])
    return json.dumps(body, sort_keys=True)


def _weight(fork: dict[str, Any]) -> int:
    """Which of equal forks the plan keeps: one whose kind execution finds an unconfirmed order by,
    then one that is a comparison, then the first."""
    kind = fork.get(adjustment.COMPARISON)
    return 0 if kind in UNCONFIRMED_KINDS else 1 if kind else 2


def _common_rows(program: IndexedExperiment, columns: set[str]) -> IndexedExperiment:
    """``program`` that also needs a value in each of ``columns`` it does not use itself."""
    own = {*program.outcome, *program.exposure, *program.covariates}
    return program.model_copy(update={"complete_on": sorted(columns - own)})


def main_program(ws: Workspace, hid: str) -> IndexedExperiment | None:
    """The program of ``hid`` as the plan carries it: it reads the rows that are complete on the
    covariates of the main program and of every adjustment fork that answers the same question,
    the rows of the design that uses most."""
    main = programs.current(ws, hid)
    if main is None:
        return None
    return _common_rows(main, _used_columns(ws, hid, main))


def on_common_rows(ws: Workspace, hid: str, program: dict[str, Any]) -> dict[str, Any]:
    """``program`` (a dump, as the workbench tries it) on the rows the plan reads for the main
    program and its comparable forks."""
    main = programs.current(ws, hid)
    if main is None or set(program["covariates"]) == set(adjustment.wide_set(ws, program)):
        return program
    comparison = IndexedExperiment.model_validate(program)
    if not _can_share_rows(ws, hid, main, comparison):
        return program
    shared = _common_rows(comparison, _used_columns(ws, hid, main))
    return {**program, "complete_on": shared.complete_on}


def _is_wide(fork: dict[str, Any]) -> bool:
    return adjustment.WIDE_ADJUSTMENT in (fork["name"], *fork.get("also", []))


def _can_share_rows(
    ws: Workspace, hid: str, main: IndexedExperiment, comparison: IndexedExperiment
) -> bool:
    """A sensitivity fit on another population or with a barred adjustment has its own rows.
    So has a fit that adds a column the timeline does not settle as before the exposure: requiring
    a value in it in the main fit would select the main fit's rows on a variable that the
    exposure may have changed."""
    if comparison.population != main.population:
        return False
    extra = set(comparison.covariates) - set(main.covariates)
    if not extra:
        return True
    return not (_not_before_exposure(ws, hid, main, extra) or _barred(ws, hid, extra))


def _barred(ws: Workspace, hid: str, columns: set[str]) -> bool:
    return any(ledger.barred_by_role(ws, hid, column) for column in columns)


def _not_before_exposure(
    ws: Workspace, hid: str, main: IndexedExperiment, columns: set[str]
) -> list[str]:
    """The ``columns`` the timeline does not settle as before every exposure of ``hid``."""
    timeline = timeline_of(ws)
    exposures = (hypothesis_of(ws, hid) or {}).get("exposure") or main.exposure
    return sorted(c for c in columns if not dated_before(timeline, c, exposures))


def _used_columns(ws: Workspace, hid: str, main: IndexedExperiment) -> set[str]:
    """The covariates of the main program and the forks that share its complete cases."""
    return {
        *main.covariates,
        *(
            c
            for f in _forks(ws, hid)
            if not _is_wide(f) and _can_share_rows(ws, hid, main, f["program"])
            for c in f["program"].covariates
        ),
    }


def robustness_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The forks of ``hid``, with shared complete cases applied where appropriate.
    Programs are models; ``plan_forks`` dumps them."""
    forks = _forks(ws, hid)
    main = programs.current(ws, hid)
    if main is None:
        return forks
    columns = _used_columns(ws, hid, main)
    return [
        f
        if _is_wide(f)
        else {**f, "program": _common_rows(f["program"], columns)}
        if _can_share_rows(ws, hid, main, f["program"])
        else _own_rows(ws, hid, main, f)
        for f in forks
    ]


def _own_rows(
    ws: Workspace, hid: str, main: IndexedExperiment, fork: dict[str, Any]
) -> dict[str, Any]:
    """``fork`` that says why it reads its own complete cases, when the reason is a column the
    timeline does not settle as before the exposure: the main program's rows are not selected on
    it."""
    program = fork["program"]
    extra = set(program.covariates) - set(main.covariates)
    if program.population != main.population or not extra:
        return fork
    late = _not_before_exposure(ws, hid, main, extra)
    if not late:
        return fork
    return {
        **fork,
        "own_rows": f"{', '.join(late)} not settled as before the exposure: this fit reads the "
        "rows complete on its own columns, and the main program's rows are not selected on them",
    }


def _forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The forks of ``hid`` as the plan carries them, each computation once. Equal forks (an
    agent's fork and a comparison, a timing fork and an adjustment fork) become one fork that
    lists the other names in ``also``, so a lookup by any of the names finds it."""
    entry = mapping(ws, "robustness").get(hid) or {}
    forks = {name: p for name, p in programs.fork_programs(ws, hid)}
    given = [
        {
            "name": f["name"],
            "change": f["change"],
            "program": forks[f["name"]],
            **({"purpose": f["purpose"]} if f.get("purpose") else {}),
            **({"reason": f["reason"]} if f.get("reason") else {}),
            **({"rival": f["rival"]} if f.get("rival") else {}),
        }
        for f in entry.get("forks") or []
    ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for fork in [*given, *code_forks(ws, hid)]:
        groups.setdefault(_computes(fork["program"]), []).append(fork)
    main = (mapping(ws, "programs").get(hid) or {}).get("covariates") or []
    found = []
    for same in groups.values():
        kept = min(same, key=_weight)
        names = [f["name"] for f in same if f is not kept]
        merged = {**kept, "also": names} if names else kept
        # the reason the agent gave stays when code's own fork of the same computation is the one
        # kept
        if "reason" not in merged and (
            said := next((f["reason"] for f in same if f.get("reason")), None)
        ):
            merged = {**merged, "reason": said}
        # every rival that one computation answers stays, each with its own predictions;
        # ``rival`` is the first of them
        if told := [f["rival"] for f in same if f.get("rival")]:
            merged = {**merged, "rival": told[0], "rivals": told}
        found.append(_with_purpose(merged, same, main))
    return found


def _with_purpose(
    fork: dict[str, Any], same: list[dict[str, Any]], main: list[str]
) -> dict[str, Any]:
    """``fork`` with what it is for (``adjustment.PURPOSES``) and who said: the purpose the agent
    gave to any fork that computes the same, else code's: the two forks that only show how the
    estimate moves are reported, any other adjustment set is a comparison, anything else a check
    of an analysis choice."""
    if said := next((f["purpose"] for f in same if f.get("purpose")), None):
        return {**fork, "purpose": said, "purpose_by": "agent"}
    names = {fork["name"], *fork.get("also", [])}
    if names & {adjustment.NO_ADJUSTMENT, adjustment.WIDE_ADJUSTMENT}:
        purpose = adjustment.REPORTED_ONLY
    elif fork.get(adjustment.COMPARISON) or set(fork["program"].covariates) != set(main):
        purpose = adjustment.ADJUSTMENT_COMPARISON
    else:
        purpose = adjustment.ROBUSTNESS_CHECK
    return {**fork, "purpose": purpose, "purpose_by": "code"}


def plan_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    return [
        {**f, "program": f["program"].model_dump(mode="json")} for f in robustness_forks(ws, hid)
    ]


def _robustness(ws: Workspace) -> dict[str, Any]:
    result: dict[str, Any] = {}
    active = {h["id"] for h in hypotheses_of(ws)}
    for hid, entry in mapping(ws, "robustness").items():
        if hid not in active:
            continue
        result[hid] = {**entry, **timing_entry(ws, hid), "forks": plan_forks(ws, hid)}
    return result


def _diagnosis(ws: Workspace) -> dict[str, Any]:
    found = {}
    for h in hypotheses_of(ws):
        entry = current_diagnosis(ws, h["id"])
        if entry is not None:
            found[h["id"]] = entry
    scope = (ws.get("explore_scope") or {}).get("scope")
    return {
        "releases": [{k: r[k] for k in RELEASE_KEYS} for r in ws.get("releases") or []],
        "hypotheses": found,
        # the split is the run's, not a hypothesis's: a hypothesis with no diagnosis still keeps
        # the confirmation part, so the plan's table reads it here
        "split": {
            "kind": (kind := split_kind(ws)),
            "n_confirmation": None
            if kind in ("none", ALL_ROWS)
            else part_rows(ws, "confirmation", complete=True),
        },
        # how far the first round tries directions (narrow, wide or free), as the researcher
        # approved it; the execution stage reads it for the tree of that round
        **({"explore_scope": scope} if scope and exploring(ws) else {}),
    }


def assemble(ws: Workspace) -> AnalysisPlan:
    from logos_experiment_design.tools import bank_design  # noqa: PLC0415  (tools import plan)

    inputs = mapping(ws, "inputs")
    hypotheses = [_hypothesis(ws, h) for h in hypotheses_of(ws)]
    external = {
        hid: entry
        for hid, entry in mapping(ws, "external_validation").items()
        if hid not in aside_of(ws) and not unpaired(ws, hid, entry.get("source_id"))[0]
    }
    return AnalysisPlan(
        id=PLAN_ID,
        version=1,
        # the first round reads the exploration rows only; the plan of the chosen findings
        # confirms them (the contract's own default)
        row_mode=row_mode_of(ws),
        pinned={inputs[k]["id"]: inputs[k]["hash"] for k in ("snapshot", "set") if k in inputs},
        hypotheses=hypotheses,
        robustness=_robustness(ws),
        design_diagnosis=_diagnosis(ws),
        external_validation=external if external and validation_sources_of(ws) else None,
        figure_slots=figure_slots(hypotheses),
        family_structure=family_structure(hypotheses, limits_of(ws).alpha),
        set_aside=[{"id": hid, **record} for hid, record in aside_of(ws).items()],
        not_studied=list(ws.get("not_studied") or []),
        if_then=if_then.build(limits_of(ws)),
        design=design_of(ws),
        threat_readings=mapping(ws, bank_design.THREAT_READINGS),
        open_gaps=[
            *workbench.gaps_of(ws),
            *(
                {"kind": CHOSEN_EXPLORATION_ONLY, "field": aid, "text": reason}
                for aid, reason in exploratory_findings(ws).items()
            ),
            # what the plan owes the question asked and the bank's design of the study
            *(
                {"kind": "question", "field": "question", "text": t}
                for t in bank_design.question_gaps(ws)
            ),
            *(
                {"kind": "design_threat", "field": "design", "text": t}
                for t in bank_design.threat_gaps(ws)
            ),
            # the first-round intent a chosen finding no longer lets cap the label, kept as a limit
            *(
                {"kind": INTENT_GAP, "field": h["id"], "text": text}
                for h in hypotheses_of(ws)
                if (text := intent_limit(ws, h["id"]))
            ),
        ],
        # the set's records with their present status, then the design's own
        decisions=ledger.records(ws),
        ledger=research_ledger.carry(ws),
        earlier_judgements=research_ledger.earlier_judgements(ws),
    )


def design_of(ws: Workspace) -> dict[str, Any] | None:
    """The study's design as the plan chose it among the bank's, with the bank's release."""
    from logos_experiment_design.tools import bank_design  # noqa: PLC0415  (tools import plan)

    chosen = bank_design.chosen_design(ws)
    if chosen is None:
        return None
    return {
        "design": chosen["design"],
        "reason": chosen["reason"],
        "release": mapping(ws, bank_design.BANK_DESIGN).get("release"),
    }


def program_hashes(ws: Workspace) -> list[str]:
    """The hash of every program of the plan (the hypotheses' and the robustness forks')."""
    found = []
    for h in hypotheses_of(ws):
        main = main_program(ws, h["id"])
        if main is not None:
            found.append(program_sha256(main))
        found += [program_sha256(f["program"]) for f in robustness_forks(ws, h["id"])]
    return sorted(found)


def plan_program_hashes(plan: AnalysisPlan) -> list[str]:
    """The hash of every program the plan itself holds: each hypothesis's and each robustness
    fork's. The lock pins these, so that the stage which runs the plan finds the same programs in
    it; a fork the workspace knows and the plan does not carry is not pinned."""
    found = []
    for h in plan.hypotheses:
        if h.get("program"):
            found.append(program_sha256(IndexedExperiment.model_validate(h["program"])))
        for fork in (plan.robustness.get(h["id"]) or {}).get("forks") or []:
            found.append(program_sha256(IndexedExperiment.model_validate(fork["program"])))
    return sorted(found)


def golden_hashes(ws: Workspace) -> list[str]:
    return [
        entry["golden"]["sha256"]
        for h in hypotheses_of(ws)
        if (entry := current_diagnosis(ws, h["id"])) is not None
    ]


def _sha(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def lock_for(ws: Workspace, plan: AnalysisPlan, locked_by: str, locked_at: str) -> Lock:
    """The lock that pins ``plan`` and the programs, golden outputs, snapshot version and split."""
    inputs = mapping(ws, "inputs")
    digest = (mapping(ws, "split").get("mask_digest")) or "none"
    stored = mapping(ws, "forecasts")
    student = mapping(ws, "student_forecasts")
    said = mapping(ws, "teach_back")
    return Lock(
        forecasts=[
            Forecast(hypothesis_id=h["id"], **stored[h["id"]])
            for h in hypotheses_of(ws)
            if h["id"] in stored
        ],
        # the student's number stands whether or not the model wrote a forecast for the claim
        student_forecasts={
            h["id"]: student[h["id"]] for h in hypotheses_of(ws) if h["id"] in student
        },
        id=LOCK_ID,
        version=1,
        pinned={plan.id: content_hash(plan)},
        spec_hash=content_hash(plan),
        program_hash=_sha(plan_program_hashes(plan)),
        golden_outputs_hash=_sha(golden_hashes(ws)),
        snapshot_version=inputs["snapshot"]["version"],
        split_digest=digest,
        locked_by=locked_by,
        locked_at=locked_at,
        teach_back=str(said.get("text") or ""),
        teach_back_by=str(said.get("by") or ""),
    )
