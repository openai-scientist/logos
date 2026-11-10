"""Whether the timing of the planned set of a hypothesis is confirmed, and the words the plan prints
for it.

The plan adjusts for the columns the dictionary marks ``before``. That mark is a reading of which
columns the exposure could not have changed, and the data cannot confirm it. Only the researcher's
recorded reply (``tools.timing``), or a time axis that the data file or a codebook gave on every
column of the planned set, confirms it. A mark of a model confirms nothing.

A snapshot with a timeline replaces that mark: only ``Timeline.precedes`` orders two columns, the
order of each exposure and outcome the timeline leaves open is asked too, and an order nobody
confirms holds the claim at an association (``claim_ceiling``). A tier a model proposed stays a
proposal even with a quote; only the researcher's answer settles the order."""

from __future__ import annotations

from itertools import product
from typing import Any, NamedTuple

from logos_contract.artifacts import IndexedExperiment
from logos_engine.harness import Workspace

from logos_experiment_design import adjustment, covariates, programs
from logos_experiment_design.families import ADJUSTING, measures
from logos_experiment_design.workspace import (
    TIMING,
    dataset_timeline,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    timeline_of,
    variables_of,
)

#: The workspace object that holds the researcher's reply.
KEY = TIMING
#: The sources of ``timing_source`` in the plan.
RESEARCHER, FILE_OR_CODEBOOK, NOT_CONFIRMED = "researcher", "file_or_codebook", "not_confirmed"
TIMELINE = "timeline"
#: The marks of a time axis that a person or a document gave, not a model.
GIVEN_MARKS = ("file", "codebook")
#: What the plan says when the timing is not confirmed; a limitation of every verdict that adjusts.
UNCONFIRMED_NOTE = (
    "The timing of the columns is not confirmed. The plan keeps the dictionary's reading of which "
    "columns came before the exposure, and the data cannot tell a confounder from a mediator or "
    "a collider, so a verdict that adjusts rests on that reading."
)
CONFIRMED_NOTES = {
    RESEARCHER: (
        "The researcher confirmed which columns of the planned set came before the exposure."
    ),
    FILE_OR_CODEBOOK: (
        "The data file or a codebook gave the timing of every column of the planned set."
    ),
    TIMELINE: "The confirmed timeline orders every column of the planned set before the exposure.",
}
#: The word of a recorded reply that places a column, or an exposure, first.
BEFORE = "before"
#: The word of a recorded reply that says the exposure could have changed the column.
CHANGED = "changed"
#: Ranks the order of an exposure and outcome above every column: a p value is never below it.
ORDER_RANK = -1.0
CAUSAL, ASSOCIATION, DESCRIPTIVE = "causal", "association", "descriptive"
#: What must hold in a pair, beside its time order, for a causal ceiling.
_HOLDING = ("measurement", "sample_strength", "missing", "positivity", "cluster")
CEILING_WORDS = {
    CAUSAL: "The order of the exposure and the outcome is confirmed, so a causal claim is open.",
    ASSOCIATION: (
        "The claim stands as an association at most: the order of the exposure, the outcome and "
        "the columns that matter is not confirmed, or the table limits the pair."
    ),
    DESCRIPTIVE: "The table can only describe this pair; it cannot test an association.",
}


def adjusting_ids(ws: Workspace) -> list[str]:
    """The hypotheses whose program adjusts for covariates: only their verdict depends on timing."""
    programs = mapping(ws, "programs")
    return [
        h["id"]
        for h in hypotheses_of(ws)
        if (programs.get(h["id"]) or {}).get("family") in {f.value for f in ADJUSTING}
    ]


def planned_set(ws: Workspace, hid: str) -> list[str]:
    """The covariates of the main program of ``hid``."""
    return list((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])


class DecisionKind(NamedTuple):
    """A kind of decision the stage takes. ``domain`` is fixed here, never set by a model: a domain
    decision belongs to the researcher and may be asked; a method decision belongs to code and is
    only listed. ``expert_view`` is the sentence a question of this kind prints."""

    domain: bool
    expert_view: str


DECISION_KINDS: dict[str, DecisionKind] = {
    "timing_label": DecisionKind(
        True,
        "Practitioners ask when each column was measured relative to the exposure, and keep out "
        "any column the exposure could have changed.",
    ),
    "family": DecisionKind(False, "The method family follows from the outcome and the estimand."),
    "forks": DecisionKind(False, "Code adds the comparison forks; they are never the verdict."),
    "holm": DecisionKind(False, "The correction for several tests follows from the family."),
    "diagnosis": DecisionKind(False, "The diagnosis runs on the stand-in data by fixed rules."),
}
#: Prefix of the name of a fork that code adds for one column whose timing is not confirmed; a fork
#: of the agent may not take it.
TIMING_FORK = "timing_"
#: The fork that adds every unconfirmed impact column at once, and the kind execution reads it by.
UNCONFIRMED_FORK = f"{TIMING_FORK}unconfirmed_set"
UNCONFIRMED_KIND = "unconfirmed_timing"
#: The kind of the fork that moves one column whose timing is not confirmed; it names the column.
COLUMN_KIND = "unconfirmed_timing_column"
#: What the researcher does to reopen a decision code kept; the answer is a typed reply to the lock
#: question.
REOPEN = (
    "To reopen it, answer the lock question with no and type what you know about when the column "
    "was measured; the agent revises the plan."
)


def _given(ws: Workspace, hid: str, name: str) -> bool:
    """Whether the place of ``name`` is settled without asking: confirmed on either side of the
    exposure of ``hid`` by the published timeline or, without a timeline, dated by the file or a
    codebook. A researcher's answer is no part of this: it is what asking produced."""
    timeline = dataset_timeline(ws)
    if timeline is not None:
        exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
        return bool(exposure) and all(
            timeline.precedes(name, e) or timeline.precedes(e, name) for e in exposure
        )
    row = variables_of(ws).get(name) or {}
    return (row.get("source_marks") or {}).get("time_axis") in GIVEN_MARKS


def p_values(ws: Workspace, hid: str) -> dict[str, float]:
    """The p value of the relation of each screened column with the exposure of ``hid``."""
    record = covariates.record_of(ws, hid)
    return {**(record.get("not_before_tested") or {}), **(record.get("tested") or {})}


def candidates_of(ws: Workspace, hid: str) -> list[str]:
    """The columns of the wide set of ``hid`` whose time axis neither the data file nor a codebook
    gave: a model or nobody marked them."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return []
    return [name for name in adjustment.wide_set(ws, program) if not _given(ws, hid, name)]


def impact_of(ws: Workspace, hid: str) -> dict[str, float]:
    """The candidates of ``hid`` that the screen found related to its exposure, with the p value.
    Only these can change what the plan adjusts for in a way that matters; the relation with the
    outcome plays no part."""
    seen = p_values(ws, hid)
    alpha = limits_of(ws).covariate_alpha
    return {n: seen[n] for n in candidates_of(ws, hid) if n in seen and seen[n] < alpha}


def adjusting_family_fits(ws: Workspace, hid: str) -> bool:
    """Whether some family that adjusts for covariates fits the outcome and the exposure of
    ``hid`` in the dictionary (an ordinal outcome also through a score). None does when the program
    compares three or more exposure levels: the release check refuses covariates there."""
    if covariates.compares_many_levels(ws, hid):
        return False
    hypothesis = hypothesis_of(ws, hid) or {}
    rows = variables_of(ws)
    outcome = rows.get((hypothesis.get("outcome") or [None])[0])
    exposure = rows.get((hypothesis.get("exposure") or [None])[0])
    return any(
        entry["adjusts_for_covariates"]
        for found in measures(outcome, exposure).values()
        for entry in found
    )


def unplaced_problems(ws: Workspace) -> list[str]:
    """On a snapshot with a timeline the default is empty, so no covariate makes the family of a
    program adjust. A hypothesis whose exposure is related to a column the timeline does not place
    must still use a family that adjusts, as it must when the default is not empty. When no family
    that adjusts fits its variables the program passes, and the plan says it is not adjusted."""
    if timeline_of(ws) is None:
        return []
    adjusting = {f.value for f in ADJUSTING}
    found = []
    for h in hypotheses_of(ws):
        program = mapping(ws, "programs").get(h["id"])
        if program is None or program["family"] in adjusting:
            continue
        if (columns := impact_of(ws, h["id"])) and adjusting_family_fits(ws, h["id"]):
            found.append(
                f"{h['id']}: the family {program['family']} does not adjust, but the exposure is "
                f"related to {', '.join(columns)}, which the timeline does not place, so the "
                f"program needs a family that adjusts ({', '.join(sorted(adjusting))})"
            )
    return found


def unadjusted_notes(ws: Workspace, hid: str) -> list[str]:
    """What the plan says of the columns related to the exposure that a timeline does not place
    when the family of ``hid`` does not adjust: no family that adjusts fits its variables, or the
    check would have refused the program. The estimate is not adjusted for them and the claim stays
    an association. Empty without a timeline, with a family that adjusts, or without such
    columns."""
    program = mapping(ws, "programs").get(hid)
    if timeline_of(ws) is None or program is None:
        return []
    if program.get("family") in {f.value for f in ADJUSTING}:
        return []
    if not (impact := impact_of(ws, hid)):
        return []
    return [
        f"The estimate is not adjusted for {', '.join(impact)}: they are related to "
        f"{', '.join(program.get('exposure') or [])}, the timeline does not place them, and the "
        f"family {program.get('family')} does not adjust, so the claim stays an association."
    ]


def untested_columns(ws: Workspace, hid: str) -> dict[str, str]:
    """The candidates of ``hid`` whose relation with the exposure no screen gave because it could
    not run, each with why. They are neither related nor unrelated: nobody knows."""
    record = covariates.record_of(ws, hid)
    failed, late = record.get("failed"), record.get("not_before_failed") or {}
    seen = p_values(ws, hid)
    return {
        name: late.get(name) or failed
        for name in candidates_of(ws, hid)
        if name not in seen and (name in late or failed)
    }


def unscreened_columns(ws: Workspace, hid: str) -> dict[str, str]:
    """The candidates of ``hid`` that no screen tested although none failed, each with why. Nobody
    knows whether they relate to the exposure, and they could not adjust either way, so they do
    not hold the claim at an association."""
    seen, failed = p_values(ws, hid), untested_columns(ws, hid)
    return {
        name: covariates.not_tested_reason(ws, hid, name)
        for name in candidates_of(ws, hid)
        if name not in seen and name not in failed
    }


def words_of(ws: Workspace, hid: str) -> dict[str, str]:
    """The word the researcher gave for each column listed for ``hid``, ``before`` or ``changed``.
    It is written once; whether the plan matches it is read from the plan (``settled``)."""
    return dict(((ws.get(KEY) or {}).get("words") or {}).get(hid) or {})


def settled(ws: Workspace, hid: str) -> set[str]:
    """The columns of ``hid`` whose recorded answer the plan matches as it stands now: a column
    placed before the exposure is in the set the plan adjusts for, and a column the exposure could
    have changed is outside it. The set is the program's covariates and, for a causal claim with
    a diagram, the adjustment set of that diagram too. A drawing or a program that moves a column
    changes the result; the answer itself never changes."""
    planned = set(planned_set(ws, hid))
    dag = mapping(ws, "dags").get(hid)
    drawn = set(dag.get("adjustment_set") or []) if dag else planned
    return {
        name
        for name, word in words_of(ws, hid).items()
        if (name in planned & drawn if word == BEFORE else name not in planned | drawn)
    }


def unsettled(ws: Workspace, hid: str) -> list[str]:
    """The columns related to the exposure of an adjusting ``hid`` that no recorded answer settles
    now, strongest relation first; none before the question is put."""
    if ws.get(KEY) is None or hid not in adjusting_ids(ws):
        return []
    impact, done = impact_of(ws, hid), settled(ws, hid)
    return sorted((n for n in impact if n not in done), key=lambda n: (impact[n], n))


def unconfirmed_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns that the wide set of ``hid`` adds over its planned set, whose timing the
    student has not settled (unknown, only a dictionary mark, or an answer the plan does not
    match) and that the screen found related to the exposure. They are the columns whose
    adjustment can flip the verdict."""
    planned = set(planned_set(ws, hid))
    done = settled(ws, hid)
    return [name for name in impact_of(ws, hid) if name not in planned and name not in done]


def after_related(ws: Workspace, hid: str) -> list[str]:
    """The columns that a model labelled ``after`` the exposure of ``hid``, that the screen found
    related to the exposure, and that no file or codebook dated: the wide set leaves them out and
    the planned set does not hold them, so the label alone decides that the plan does not adjust
    for them. A column that a population filter holds at one value, a key, a filter, a date or an
    outcome is no candidate."""
    program = mapping(ws, "programs").get(hid)
    if program is None or timeline_of(ws) is not None:
        return []
    keep_out = {
        *planned_set(ws, hid),
        *programs.fixed_variables(program),
        *programs.outcome_names(ws, program),
    }
    rows = variables_of(ws)
    return [
        name
        for name in covariates.record_of(ws, hid).get("not_before") or []
        if name not in keep_out
        and (rows.get(name) or {}).get("time_axis") == "after"
        and (rows.get(name) or {}).get("role") not in ("key", "filter")
        and (rows.get(name) or {}).get("type") != "date"
        and not _given(ws, hid, name)
    ]


class Ranked(NamedTuple):
    column: str
    p_value: float  # the smallest across the hypotheses; ranks the question, never printed
    hypotheses: list[str]


def order_key(exposure: str, outcome: str) -> str:
    """The name of the line that asks the order of one exposure and outcome."""
    return f"{exposure} before {outcome}"


def open_orders(ws: Workspace) -> list[Ranked]:
    """One entry per exposure and outcome of a selected hypothesis that the timeline neither way
    orders. Empty without a timeline: the old question asks about columns only."""
    timeline = dataset_timeline(ws)
    if timeline is None:
        return []
    found: dict[str, Ranked] = {}
    for h in hypotheses_of(ws):
        for exposure, outcome in product(h["exposure"], h["outcome"]):
            if timeline.precedes(exposure, outcome) or timeline.precedes(outcome, exposure):
                continue
            key = order_key(exposure, outcome)
            old = found.get(key)
            found[key] = Ranked(key, ORDER_RANK, [*(old.hypotheses if old else []), h["id"]])
    return sorted(found.values(), key=lambda r: r.column)


def ranked_columns(ws: Workspace) -> list[Ranked]:
    """The lines of the question: every open order of an exposure and outcome first, then one entry
    per column with impact on some adjusting hypothesis, lowest p value first. Code computes the
    rank; a model plays no part in it."""
    found: dict[str, Ranked] = {}
    for hid in adjusting_ids(ws):
        for name, p in impact_of(ws, hid).items():
            old = found.get(name)
            found[name] = Ranked(
                name, min(p, old.p_value) if old else p, [*(old.hypotheses if old else []), hid]
            )
    return [*open_orders(ws), *sorted(found.values(), key=lambda r: (r.p_value, r.column))]


def default_in(ws: Workspace, name: str) -> bool:
    """Whether the label of ``name`` puts it in the planned set: the dictionary says ``before``. A
    column asked on a snapshot with a timeline is not ordered before the exposure, so it starts
    out of the set."""
    if timeline_of(ws) is not None:
        return False
    return (variables_of(ws).get(name) or {}).get("time_axis") == "before"


def timing_of(ws: Workspace, hid: str) -> tuple[bool, str]:
    """Whether the timing of the planned set of ``hid`` is confirmed, and by whom. It is confirmed
    when the plan matches the researcher's answer on every column of the wide set that the screen
    found related to the exposure and no file or codebook dated; or when the data file or a
    codebook gave the time axis of every column of a planned set that is not empty. A mark of a
    model confirms nothing."""
    impact = impact_of(ws, hid)
    if impact:
        return (True, RESEARCHER) if set(impact) <= settled(ws, hid) else (False, NOT_CONFIRMED)
    planned = planned_set(ws, hid)
    if planned and all(_given(ws, hid, name) for name in planned):
        return True, TIMELINE if timeline_of(ws) is not None else FILE_OR_CODEBOOK
    return False, NOT_CONFIRMED


def _order_confirmed(ws: Workspace, hypothesis: dict[str, Any]) -> bool:
    """Whether every exposure of the hypothesis came before every outcome: on the timeline, or by
    the researcher's recorded reply."""
    timeline = timeline_of(ws)
    pairs = list(product(hypothesis["exposure"], hypothesis["outcome"]))
    return timeline is not None and bool(pairs) and all(timeline.precedes(e, o) for e, o in pairs)


def claim_ceiling(ws: Workspace, hid: str) -> str | None:
    """How far the claim of ``hid`` can go; None on a snapshot that states no pair. A pair the
    dataset stage can only describe stays there. Otherwise the claim is causal only when the order
    of exposure and outcome is confirmed, every column the question listed is settled, the screens
    of the columns that matter ran and the other dimensions of the pair hold; anything else, a
    not-knowing above all, is an association. A hypothesis whose family does not adjust is never
    asked about its columns, so a column related to its exposure that no one placed keeps it at an
    association (the program is refused unless no family that adjusts fits its variables)."""
    hypothesis = hypothesis_of(ws, hid)
    rows = (ws.get("snapshot") or {}).get("pair_fitness") or []
    if hypothesis is None or not rows:
        return None
    pairs = [
        p
        for p in rows
        if p["exposure"] in hypothesis["exposure"] and p["outcome"] in hypothesis["outcome"]
    ]
    if any(p["claim_ceiling"] == DESCRIPTIVE for p in pairs):
        return DESCRIPTIVE
    record = covariates.record_of(ws, hid)
    if (
        pairs
        and _order_confirmed(ws, hypothesis)
        and not record.get("failed")
        and not record.get("not_before_failed")
        and set(impact_of(ws, hid)) <= settled(ws, hid)
        and all(p[name]["status"] == "ok" for p in pairs for name in _HOLDING)
    ):
        return CAUSAL
    return ASSOCIATION


def ceiling_words(ceiling: str) -> str:
    """The sentence the plan prints for the ceiling of one hypothesis."""
    return CEILING_WORDS[ceiling]


def timing_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The comparison forks of ``hid`` for the columns it keeps at the code default without the
    researcher's confirmation: the planned set with that one column moved. A set equal to the
    main program's or to another comparison is left out."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return []
    columns = unsettled(ws, hid)
    main = list(program.get("covariates") or [])
    seen = [main, *(f["program"].covariates for f in adjustment.comparison_forks(ws, hid))]
    found: list[dict[str, Any]] = []
    for name in columns:
        moved = [c for c in main if c != name] if name in main else [*main, name]
        if any(sorted(moved) == sorted(other) for other in seen):
            continue
        seen.append(moved)
        change = (
            f"Comparison added by code: {name} taken out of the planned set."
            if name in main
            else f"Comparison added by code: {name} added to the planned set."
        )
        row = {
            **program,
            "experiment_id": f"{hid}-fork-{TIMING_FORK}{name}",
            "plan_section": f"Hypothesis {hid} robustness",
            "role": "exploratory",
            "covariates": moved,
        }
        fork = programs.with_rule(row, mapping(ws, "decision_rules").get(hid))
        found.append(
            {
                "name": f"{TIMING_FORK}{name}",
                "change": change,
                "program": IndexedExperiment.model_validate(fork),
                adjustment.COMPARISON: COLUMN_KIND,
                "column": name,
            }
        )
    return [*found, *after_forks(ws, hid, seen), *unconfirmed_fork(ws, hid)]


def after_forks(ws: Workspace, hid: str, seen: list[list[str]]) -> list[dict[str, Any]]:
    """The comparison forks of ``hid`` that add back, one at a time, a column the dictionary labels
    ``after`` the exposure and the screen found related to it (``after_related``). The label is a
    model's reading and a wrong one leaves a confounder out, so the plan shows what the estimate
    does with the column in. A set equal to one in ``seen`` is left out. Execution does not withhold
    a verdict for these forks; they are a comparison."""
    program = mapping(ws, "programs").get(hid)
    if program is None or program.get("family") not in {f.value for f in ADJUSTING}:
        return []
    main = list(program.get("covariates") or [])
    found: list[dict[str, Any]] = []
    for name in after_related(ws, hid):
        added = [*main, name]
        if any(sorted(added) == sorted(other) for other in seen):
            continue
        seen.append(added)
        row = {
            **program,
            "experiment_id": f"{hid}-fork-{TIMING_FORK}{name}",
            "plan_section": f"Hypothesis {hid} robustness",
            "role": "exploratory",
            "covariates": added,
        }
        fork = programs.with_rule(row, mapping(ws, "decision_rules").get(hid))
        found.append(
            {
                "name": f"{TIMING_FORK}{name}",
                "change": (
                    f"Comparison added by code: {name}, which the dictionary labels as measured "
                    "after the exposure and which relates to it, added to the planned set."
                ),
                "program": IndexedExperiment.model_validate(fork),
                adjustment.COMPARISON: adjustment.COMPARISON_KIND,
                "column": name,
            }
        )
    return found


def unconfirmed_fork(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The one comparison fork that adds every unconfirmed impact column of ``hid`` to its planned
    set (none when it has none). Execution judges it under the locked table and withholds a
    ``supported`` verdict that it does not bear out. It is kept even when its set equals another
    comparison's, because execution finds it by its kind."""
    program = mapping(ws, "programs").get(hid)
    columns = unconfirmed_columns(ws, hid)
    if program is None or not columns or program.get("family") not in {f.value for f in ADJUSTING}:
        return []  # a family that cannot adjust gains nothing from added covariates
    row = {
        **program,
        "experiment_id": f"{hid}-fork-{UNCONFIRMED_FORK}",
        "plan_section": f"Hypothesis {hid} robustness",
        "role": "exploratory",
        "covariates": [*(program.get("covariates") or []), *columns],
    }
    fork = programs.with_rule(row, mapping(ws, "decision_rules").get(hid))
    return [
        {
            "name": UNCONFIRMED_FORK,
            "change": (
                "Comparison added by code: every column whose timing is not confirmed and that "
                f"relates to the exposure is added to the planned set ({', '.join(columns)})."
            ),
            "program": IndexedExperiment.model_validate(fork),
            adjustment.COMPARISON: UNCONFIRMED_KIND,
        }
    ]


def _unmatched_lines(ws: Workspace, hid: str) -> list[dict[str, str]]:
    """One line per column whose recorded answer the plan does not match now. Each is written when
    it is read, so that a line never outlives the diagram or the program it describes."""
    dag = mapping(ws, "dags").get(hid)
    nodes = {node["name"] for node in (dag or {}).get("nodes") or []}
    exposure = " or ".join((hypothesis_of(ws, hid) or {}).get("exposure") or []) or "the exposure"
    done = settled(ws, hid)
    lines = []
    for name, word in words_of(ws, hid).items():
        if name in done:
            continue
        found = (
            f"The researcher placed {name} before {exposure}, and the plan does not adjust for it"
            if word == BEFORE
            else f"The researcher said {exposure} could have changed {name}, and the plan still "
            "adjusts for it"
        )
        if word == BEFORE and dag is not None and name not in nodes:
            reason = (
                "The claim is causal and its diagram has no node for the column; the diagram is "
                "drawn by the agent, so code does not add one."
            )
        else:
            reason = (
                "The agent's diagram or program holds the column on the other side of the answer, "
                "and code does not move it, so its timing is not confirmed."
            )
        lines.append(
            {
                "kind": "diagram" if dag is not None else "program",
                "column": name,
                "decision": f"{found}; added the comparison {TIMING_FORK}{name}.",
                "reason": reason,
                "reopen": REOPEN,
            }
        )
    return lines


def decided_by_code(ws: Workspace, hid: str) -> list[dict[str, str]]:
    """The decisions code kept for ``hid`` without asking, each with the reason and how to reopen
    it: the lines of the stored record that name ``hid``, then the answers the plan does not
    match now."""
    return [
        *(
            {k: v for k, v in line.items() if k != "hypotheses"}
            for line in (ws.get(KEY) or {}).get("decided_by_code") or []
            if hid in line["hypotheses"]
        ),
        *_unmatched_lines(ws, hid),
    ]


def timing_entry(ws: Workspace, hid: str) -> dict[str, Any]:
    """The fields the plan keeps in the robustness entry of ``hid``: the timing status and, when
    code kept a decision without asking, the list of them (left out otherwise, so a plan without
    one keeps its hash). ``timing_unconfirmed`` names the columns that the verdict rule of
    execution adds to the planned set; it is left out when there are none."""
    confirmed, source = timing_of(ws, hid)
    kept = decided_by_code(ws, hid)
    columns = unconfirmed_columns(ws, hid)
    ceiling = claim_ceiling(ws, hid)
    return {
        "timing_confirmed": confirmed,
        "timing_source": source,
        **({"timing_unconfirmed": columns} if columns else {}),
        **({"code_decided": kept} if kept else {}),
        **({"claim_ceiling": ceiling} if ceiling else {}),
    }


def timing_words(confirmed: bool, source: str) -> str:
    """The sentence the plan prints for the timing status of one hypothesis."""
    return CONFIRMED_NOTES[source] if confirmed and source in CONFIRMED_NOTES else UNCONFIRMED_NOTE
