"""Typed reads of the workspace objects of a run, and the one way to write them.

Code writes (the prelude): ``inputs``, ``snapshot``, ``hypotheses``, ``variables``, ``families``,
``limits``, ``prior_unseals``, ``split``, ``validation_sources``, ``plan_requirements``,
``findings``, ``sensitivity_requests`` and ``decisions`` (the records, ``ledger``). The tools write
``estimands`` (with ``estimand_approval``), ``protocols``, ``dags``, ``programs``,
``decision_rules``, ``robustness``, ``external_validation``, ``forecasts`` and, after a diagnosis,
``releases``, ``release_answers``, ``diagnosis`` and ``compile_status``; ``lock_plan`` writes
``lock``. Every value is JSON-able aggregates; no row of a table is ever in one."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from typing import Any

from logos_contract import Inputs, PriorUnseal, SplitKind
from logos_contract.handoff_dataset import Finding, SensitivityRequest, Timeline
from logos_contract.handoff_decisions import (
    CHOSEN_EXPLORATION_ONLY,
    PRIOR_LOOK,
    PRIOR_LOOK_SUBJECT,
    in_force,
    settled_order,
)
from logos_engine.decisions import of_workspace, researcher_answer
from logos_engine.harness import Actor, CheckResult, Workspace, prose_numbers

from logos_experiment_design import live_events
from logos_experiment_design.settings import ExperimentDesignSettings

#: The workspace object that holds the researcher's reply to the timing question.
TIMING = "timing"

CLAIM_TYPES = ("causal", "association")
DIRECTIONS = ("> 0", "< 0", "!= 0", "≈ 0")
LABELS = ("confirmatory", "exploratory")
#: The fields of the protocol of each claim type; a causal claim emulates a target trial.
PROTOCOL_FIELDS: dict[str, tuple[str, ...]] = {
    "causal": (
        "eligibility",
        "treatment_strategies",
        "assignment",
        "time_zero",
        "follow_up",
        "outcome",
        "causal_contrast",
        "assumptions",
    ),
    "association": ("population", "variables", "summary"),
}
LIMIT_FIELDS = (
    "alpha",
    "min_power",
    "power_reps",
    "fpr_low",
    "fpr_high",
    "coverage_min",
    "bias_tolerance",
    "power_mcse_factor",
    "twin_tv_max",
    "twin_corr_max",
    "tail_ratio_limit",
    "max_levels",
    "min_cell",
    "covariate_alpha",
    "covariate_filled_min",
    "collinearity_vif",
    "max_questions",
    "branch_sparse_rows",
    "branch_row_tolerance",
    "branch_missing_share",
)


def put(ws: Workspace, name: str, value: Any, actor: Actor = Actor.agent, **given: Any) -> None:
    """``Workspace.put``; ``given`` is the answer a write as the researcher rests on."""
    ws.put(name, json.loads(json.dumps(value, default=str)), actor, **given)
    live_events.after_put(ws, name)


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def limits_of(ws: Workspace) -> ExperimentDesignSettings:
    """The thresholds the prelude copied from the settings; a missing one has its default."""
    return ExperimentDesignSettings.model_validate(ws.get("limits") or {})


def mapping(ws: Workspace, name: str) -> dict[str, Any]:
    return dict(ws.get(name) or {})


def aside_of(ws: Workspace) -> dict[str, Any]:
    """The hypotheses set aside, by id: why, and which primary replaced one set aside."""
    return mapping(ws, "set_aside")


def hypotheses_of(ws: Workspace) -> list[dict[str, Any]]:
    """The hypotheses the plan covers: those of the set that were not set aside. When the primary
    was set aside, the first one left is the primary."""
    aside = aside_of(ws)
    found = [h for h in ws.get("hypotheses") or [] if h["id"] not in aside]
    if found and not any(h["primary"] for h in found):
        found[0] = {**found[0], "primary": True}
    return found


def hypothesis_of(ws: Workspace, hid: str) -> dict[str, Any] | None:
    return next((h for h in hypotheses_of(ws) if h["id"] == hid), None)


def diagnosis_alpha(ws: Workspace, hid: str) -> float:
    """The level the design diagnosis tests ``hid`` at: alpha divided by the number of hypotheses
    of the family, the level of the worst step of the Holm correction every hypothesis is tested
    with. A rule stores the nominal alpha."""
    alpha = limits_of(ws).alpha
    if hypothesis_of(ws, hid) is None:
        return alpha
    return alpha / len(hypotheses_of(ws))


def variables_of(ws: Workspace) -> dict[str, dict[str, Any]]:
    """The dictionary rows of the snapshot by column name."""
    return {row["column"]: row for row in ws.get("variables") or []}


def number_free(ws: Workspace, text: str) -> CheckResult:
    """Whether the agent's words hold no research number: a number inside a column name or a
    hypothesis id names an object, and a number the researcher typed is theirs."""
    names = [*variables_of(ws), *(h["id"] for h in hypotheses_of(ws))]
    return prose_numbers(text, names, ws.researcher_words(with_approved=True))


def findings_of(ws: Workspace) -> list[Finding]:
    """The facts the dataset stage's code measured about the table."""
    return [Finding.model_validate(f) for f in ws.get("findings") or []]


def sensitivity_requests_of(ws: Workspace) -> list[SensitivityRequest]:
    """The doubts about the values of a column that the dataset stage asks to analyse both ways."""
    return [SensitivityRequest.model_validate(r) for r in ws.get("sensitivity_requests") or []]


class _AnsweredTimeline(Timeline):
    """A timeline with the orders the researcher's recorded reply settled."""

    answered: frozenset[tuple[str, str]] = frozenset()

    def precedes(self, first: str, second: str) -> bool:
        return (first, second) in self.answered or super().precedes(first, second)


def dataset_timeline(ws: Workspace) -> Timeline:
    """The timeline as the dataset stage published it; a snapshot without one orders nothing."""
    return Timeline.of_snapshot(ws.get("snapshot") or {})


def timeline_of(ws: Workspace) -> Timeline:
    """The timeline every reading of an order uses: what the dataset stage confirmed plus what the
    researcher answered, a column they placed before an exposure and a column they said the
    exposure could have changed, and the order of an exposure and its outcome that a decision
    record in force settles on a ground a reader can see (``settled_order``). The order in force
    of a column on such a ground (``grounded_time``) counts too, wherever it was said; it names
    no exposure, so it is read against every exposure whose hypothesis lists the column
    (``exposures_for``). Nothing else confirms an order, a model's proposed tier least of all.
    Nothing is stored: the records are the only source."""
    held = of_workspace(ws)
    said = [
        [e, o]
        for h in hypotheses_of(ws)
        for e in h.get("exposure") or []
        for o in h.get("outcome") or []
        if settled_order(held, e, o) is not None
    ]
    from logos_experiment_design.timing import column_orders  # noqa: PLC0415

    before, after = column_orders(ws)
    return _AnsweredTimeline(
        **dataset_timeline(ws).model_dump(),
        answered=frozenset((a, b) for a, b in [*said, *before, *after]),
    )


def proposed_not_before(ws: Workspace, name: str, exposure: Iterable[str]) -> bool:
    """Whether the dataset stage proposed ``name`` in the tier of an exposure or a later one. A
    proposal never puts a column into a set (``timeline_of`` reads only confirmed orders), but it
    is enough to leave one out of a comparison set that would hold a mediator or a collider."""
    timeline = dataset_timeline(ws)
    column = timeline.columns.get(name)
    if column is None or column.status != "proposed" or column.value not in timeline.tiers:
        return False
    at = timeline.tiers.index(str(column.value))
    return any(
        (first := timeline.columns.get(e)) is not None
        and first.value in timeline.tiers
        and at >= timeline.tiers.index(str(first.value))
        for e in exposure
    )


def floor_dated(timeline: Timeline, name: str, other: str) -> bool:
    """Whether the timeline settles the order of the two columns: both are confirmed, or the
    researcher's reply placed one before the other."""
    a, b = timeline.columns.get(name), timeline.columns.get(other)
    both = a is not None and b is not None and a.status == "confirmed" and b.status == "confirmed"
    return both or timeline.precedes(name, other) or timeline.precedes(other, name)


def dated_before(timeline: Timeline, name: str, exposure: Sequence[str]) -> bool:
    """Whether a confirmed order on the timeline puts ``name`` before every column of
    ``exposure``."""
    return bool(exposure) and all(timeline.precedes(name, first) for first in exposure)


def margin_said(ws: Workspace, hid: str) -> str | None:
    """The margin of ``hid`` as the researcher typed it and what code made of it, when code
    converted it: "5 percentage points on the share of >50K, which is a log odds ratio of 0.2565
    at a share of 24.1%". None when the value the test reads is the value typed."""
    from logos_experiment_design.tools.margin import read  # noqa: PLC0415

    statement = read(ws, hid) or {}
    said, value = statement.get("stated"), statement.get("sesoi")
    if not said or not isinstance(value, int | float):
        return None
    words = (
        f"{said['value']:g} {said['unit']} on the share of {said['event']}, which is a log odds "
        f"ratio of {value:.4g} at a share of {100 * said['share']:.3g}%"
    )
    if per := said.get("per_sd"):
        # the same margin over the spread of the exposure: a reader sees whether any effect
        # could reach it
        words += (
            f"; it is for each unit of {per['column']}, so {per['value']:.3g} {said['unit']} "
            f"across one standard deviation of {per['column']} ({per['sd']:.3g})"
        )
    return words


def split_of(ws: Workspace) -> dict[str, Any]:
    return mapping(ws, "split")


#: The round of the stage: ``explore`` is the first experiment brief (no finding was chosen
#: yet, programs read the exploration rows), ``confirm`` is the plan of the findings the
#: researcher chose after the experiment tree. A workspace with no round object is ``confirm``,
#: the way the stage has always worked.
ROUND = "round"
EXPLORE, CONFIRM = "explore", "confirm"


def chosen_findings(request: Any) -> list[dict[str, Any]]:
    """The findings the researcher chose to confirm, as the execution stage sent them back
    (``{node_id, hypothesis_id, line, method}``); empty on the first round."""
    return [f.model_dump(mode="json") for f in request.inputs.chosen_findings]


def round_of(ws: Workspace) -> dict[str, Any]:
    return mapping(ws, ROUND)


def row_mode_of(ws: Workspace) -> str:
    return EXPLORE if round_of(ws).get("row_mode") == EXPLORE else CONFIRM


def exploring(ws: Workspace) -> bool:
    """Whether this is the first round: the researcher approves a direction and no confirmation
    row is read."""
    return row_mode_of(ws) == EXPLORE


def chosen_of(ws: Workspace) -> list[dict[str, Any]]:
    """The findings the confirmation round tests, each
    ``{node_id, hypothesis_id, line, method}``."""
    return list(round_of(ws).get("chosen") or [])


def exploration_rows(ws: Workspace) -> int | None:
    """The one count of exploration rows every line of the stage states: the rows the first
    answers read, else the split's own count; None when neither is known."""
    counts = [int(a["n_rows"]) for a in (ws.get("first_answers") or {}).values() if a.get("n_rows")]
    if counts:
        return max(counts)
    return part_rows(ws, "exploration") or None


SPLIT_CHOICE = "split_choice"
ALL_ROWS = SplitKind.exploratory_all.value


def split_choice_of(ws: Workspace) -> dict[str, Any]:
    """The researcher's answer about the split (``{kind, option, power, reason}``); empty until
    they answered. Only a researcher's recorded reply counts."""
    return dict(ws.get(SPLIT_CHOICE) or {})


def part_rows(ws: Workspace, name: str, *, complete: bool = False) -> int | None:
    """The rows the split drew into ``name``, as the dataset stage counted them, else the planned
    share. ``complete`` asks for the rows a test can use: when some rows of the file miss a cell
    of the question, the drawn count would overstate them, so the planned share of the complete
    rows is the count. None when neither is known."""
    split = split_of(ws)
    drawn, planned = (split.get("parts") or {}).get(name), (split.get("sizes") or {}).get(name)
    incomplete = split.get("n_rows") is not None and split.get("n_rows") != split.get("n_complete")
    if complete and incomplete and planned:
        return int(planned)
    found = drawn if drawn is not None else planned
    return None if found is None else int(found)


def split_kind(ws: Workspace) -> str:
    """The kind of split the plan uses: the dataset's, or ``exploratory_all`` when the researcher
    chose every row with no confirmation part."""
    if split_choice_of(ws).get("kind") == ALL_ROWS:
        return ALL_ROWS
    return str(split_of(ws).get("kind") or "none")


def no_split(ws: Workspace) -> bool:
    """Whether the dataset made no split, so a release reads every row. A researcher who chose
    every row still has the dataset's mask: a release keeps off its confirmation part."""
    return str(split_of(ws).get("kind") or "none") == SplitKind.none.value


def reads_all_rows(ws: Workspace) -> bool:
    """Whether the programs read every row: the dataset made no split, or the researcher chose
    every row."""
    return split_kind(ws) in (SplitKind.none.value, ALL_ROWS)


NOT_ASKED = "the researcher was not asked, or did not reply"


def prior_knowledge_of(ws: Workspace) -> dict[str, Any]:
    """The researcher's reply about the data they have already seen. Without a reply the plan
    says the knowledge is not recorded; an agent's text is never a reply. A statement of theirs,
    at any question of this stage or an earlier one, that they have seen data or results of the
    file (a ``prior_look`` record) is recorded with their words whatever the reply here, with the
    stage they said it at and that it is their declaration, not a check: no system record
    corroborates it, so ``verified`` is false."""
    stored = ws.get("prior_knowledge")
    said = in_force(of_workspace(ws), PRIOR_LOOK, PRIOR_LOOK_SUBJECT)
    if said is not None and said.by == "researcher" and (stored or {}).get("status") != "recorded":
        return {
            "status": "recorded",
            "text": said.reason,
            "reason": "",
            "declared_by": said.by,
            "declared_at_stage": said.stage,
            "verified": False,
        }
    if stored is None:
        return {"status": "not_recorded", "text": "", "reason": NOT_ASKED}
    return dict(stored)


def own_earlier_runs(ws: Workspace) -> list[str]:
    """The researcher's own earlier runs on this file that unsealed results, whatever their
    claims: the researcher saw those results before this run chose its claims."""
    return sorted({run_id for p in prior_unseals_of(ws) for run_id in p.run_ids})


def prior_unseals_of(ws: Workspace) -> list[PriorUnseal]:
    return Inputs(prior_unseals=ws.get("prior_unseals") or []).prior_unseals


def seen_limits(ws: Workspace, hid: str) -> list[str]:
    """The reasons the result of ``hid`` may already be known, which keep its label exploratory:
    the researcher said they looked at the data, an earlier run on this file unsealed the same
    claim, or the researcher's earlier runs on this file unsealed other results before this claim
    was chosen. A claim that is not fresh cannot be a test of what the data do not yet show; one
    chosen after results on the same rows were seen is chosen with them in view."""
    found: list[str] = []
    if (choice := split_choice_of(ws)).get("limit"):
        found.append(str(choice["limit"]))
    prior = prior_knowledge_of(ws)
    if prior["status"] == "recorded":
        found.append(
            "the researcher has already looked at this data, so the result may be known before "
            "the test"
        )
    claim_key = str((hypothesis_of(ws, hid) or {}).get("claim_key") or "")
    if claim_key and (
        earlier := Inputs(prior_unseals=ws.get("prior_unseals") or []).earlier_runs(claim_key)
    ):
        runs = f"{earlier.count} earlier run" + ("" if earlier.count == 1 else "s")
        found.append(f"the claim is not fresh: {runs} on this file already saw its result")
    elif own := own_earlier_runs(ws):
        runs = f"{len(own)} earlier run" + ("" if len(own) == 1 else "s")
        found.append(
            f"the claim is not fresh: it was chosen after {runs} of the researcher on this file "
            "unsealed results on the same rows"
        )
    return found


def label_limits_of(ws: Workspace, hid: str, entry: dict[str, Any]) -> list[str]:
    """Every limit that keeps the label exploratory: those the diagnosis recorded (a twin whose
    spread falls short of the release) and those of a result that may be seen."""
    return [*(entry.get("label_limits") or []), *seen_limits(ws, hid)]


def whole_hypothesis(ws: Workspace, hid: str) -> str:
    """The value of the researcher's record that keeps the whole hypothesis ``hid`` exploratory,
    beside the code digests the same record kind holds for the own code of a chosen finding. It
    names the claim, so a record carried into a later run never reaches another claim that holds
    the same id there."""
    return f"hypothesis:{(hypothesis_of(ws, hid) or {}).get('claim_key') or hid}"


def kept_exploratory(ws: Workspace, hid: str) -> bool:
    """Whether the researcher typed 'exploration <hid>: <reason>' at the lock: the hypothesis stays
    in the plan and runs, but its test is labelled exploratory, whatever a chosen finding of it or
    the diagnosis would allow. Only the researcher's record counts (S4)."""
    found = researcher_answer(of_workspace(ws), CHOSEN_EXPLORATION_ONLY, hid)
    return found is not None and found.value == whole_hypothesis(ws, hid)


def intent_ceiling(ws: Workspace, hid: str) -> str | None:
    """What the student said the analysis of ``hid`` is for, when that is less than a test
    (``exploratory`` or ``descriptive``): the label cannot be stronger than it. A stated
    ``confirmatory`` intent, or none, sets no ceiling and never raises a label a limit lowered.
    A confirmation round that tests a finding the researcher chose for ``hid`` sets none either:
    its rows are untouched and the plan is locked first; the answer stays a limit
    (``chosen.intent_limit``)."""
    if kept_exploratory(ws, hid):
        return "exploratory"
    if not exploring(ws) and any(c.get("hypothesis_id") == hid for c in chosen_of(ws)):
        return None
    intent = (hypothesis_of(ws, hid) or {}).get("intent")
    return str(intent) if intent in ("exploratory", "descriptive") else None


def emulation_held(ws: Workspace, hid: str) -> bool:
    """False when the diagram of ``hid`` carries the limitation that the target trial emulation
    does not hold; the plan then reads the claim as an adjusted association."""
    dag = mapping(ws, "dags").get(hid) or {}
    return all(item.get("kind") != "emulation_not_held" for item in dag.get("limitations") or [])


def validation_sources_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("validation_sources") or [])


def release_log(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("releases") or [])


def shown_levels(ws: Workspace, name: str) -> dict[str, Any] | None:
    """The released column of ``name`` (``levels`` with counts, ``merged``) from a release of that
    column alone (over the rows the releases read: every row outside the confirmation part, or
    every row when the run has no split); None when no such release exists."""
    for entry in release_log(ws):
        if entry["columns"] == [name] and not entry["population"]:
            column = (mapping(ws, "release_answers").get(entry["id"]) or {}).get("columns", {})
            if name in column and column[name]["kind"] == "categorical":
                return column[name]
    return None


def population_choice(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The rows the agent chose for ``hid`` (``{filter, reason}``), or None."""
    return (ws.get("population_choices") or {}).get(hid)


def population_rows(ws: Workspace, hid: str) -> dict[str, int] | None:
    """The rows a chosen levels filter of ``hid`` keeps and leaves out, counted over the rows the
    releases read (none of the confirmation part): ``{kept, left_out}``; a cell that is missing or
    in the merged rare levels is left out. None for a range or when no release lists the levels."""
    rows = (population_choice(ws, hid) or {}).get("filter") or {}
    column = shown_levels(ws, rows.get("variable", "")) if rows.get("levels") else None
    if column is None:
        return None
    kept = set(rows["levels"])
    counts = {str(x["label"]): int(x["count"]) for x in column.get("levels") or []}
    inside = sum(n for label, n in counts.items() if label in kept)
    other = sum(n for label, n in counts.items() if label not in kept)
    other += int((column.get("merged") or {}).get("count") or 0)
    other += int(column.get("n_missing") or 0)
    return {"kept": inside, "left_out": other}


def word_labels(ws: Workspace, name: str) -> list[str]:
    """The released labels of ``name`` when they are known and not all numbers (the merged
    rare-levels group is not a label here); else an empty list."""
    column = shown_levels(ws, name)
    labels = [str(level["label"]).strip() for level in (column or {}).get("levels") or []]
    for label in labels:
        try:
            float(label)
        except ValueError:
            return labels
    return []


def short_list(names: list[str], shown: int = 6) -> str:
    """Names for a reason text: the first few, then how many are left."""
    head = ", ".join(names[:shown])
    return head + (f" and {len(names) - shown} more" if len(names) > shown else "")


#: Every object of the workspace holds aggregates and the researcher's words, never a data row, so
#: an agent reads each as it is stored. ``release_answers`` is the one exception: the answers of the
#: data host are read by code alone, and the spec hides them. An object with no entry is not
#: readable, so a new object stays closed until it is named here.
READABLE = (
    "answer_findings", "collinearity",
    "compile_status", "dags", "decision_rules", "decisions", "default_covariates",
    "diagnosis", "objections",
    "estimand_approval", "estimands", "exposure_copies", "external_validation", "families",
    "findings", "forecasts",
    "hypotheses", "hypothesis_variables", "inputs", "limits", "lock", "lock_renders", "measures",
    "not_studied", "partition", "plan_requirements", "population_limitations",
    "population_requirements", "question_population",
    "prior_knowledge", "prior_unseals", "programs", "protocols", "releases",
    "robustness", "sensitivity_requests", "set_aside",
    "snapshot", "split", "split_choice", "student_forecasts", "tail_choices", "timing",
    "unit_breaks", "unit_breaks_kept", "unit_shifts", "unit_waivers", "validation_sources",
    "variables", "waivers",
    "outcome_floors", "floor_choices", "missing_code_answers",
    "family_menu", "first_answers", "lock_reminded", "teach_back", "round",
    "tried_designs", "workbench", "research_ledger", "evidence_cards",
    "workbench_gaps", "derived_choices", "population_choices", "negative_control_choices",
    "fork_choices",
    "rival_untested",
    "bank_design", "design_choice", "threat_readings", "study_question",
)  # fmt: skip


def _as_stored(_ws: Workspace, value: Any) -> Any:
    return value


def _open_gaps(ws: Workspace, _value: Any) -> Any:
    """The gaps that stand now: a gap the agent closed stays recorded, because a rebuild may open
    it again, and is not shown while it is closed."""
    from logos_experiment_design.workbench.state import gaps_of  # noqa: PLC0415

    return gaps_of(ws)


def _without_sections(ws: Workspace, value: Any) -> Any:
    """The snapshot or the lock as a model reads it: without the package sections it carries,
    which repeat what the rest of the object says."""
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if k != "erp_sections"}


AGENT_VIEWS = {
    **dict.fromkeys(READABLE, _as_stored),
    "snapshot": _without_sections,
    "workbench_gaps": _open_gaps,
}
