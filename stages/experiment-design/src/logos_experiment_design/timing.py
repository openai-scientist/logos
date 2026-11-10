"""Whether the timing of the planned set of a hypothesis is confirmed, and the words the plan prints
for it.

The plan adjusts for the columns the dictionary marks ``before``. That mark is a reading of which
columns the exposure could not have changed, and the data cannot confirm it. Only the researcher's
recorded reply (``tools.timing``), or a time axis that the data file or a codebook gave on every
column of the planned set, confirms it. A mark of a model confirms nothing."""

from __future__ import annotations

from typing import Any, NamedTuple

from logos_contract.artifacts import IndexedExperiment
from logos_engine.harness import Workspace

from logos_experiment_design import adjustment, covariates, programs
from logos_experiment_design.families import ADJUSTING
from logos_experiment_design.workspace import hypotheses_of, limits_of, mapping, variables_of

#: The workspace object that holds the researcher's reply.
KEY = "timing"
#: The sources of ``timing_source`` in the plan.
RESEARCHER, FILE_OR_CODEBOOK, NOT_CONFIRMED = "researcher", "file_or_codebook", "not_confirmed"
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


def _given(ws: Workspace, name: str) -> bool:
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
    return [name for name in adjustment.wide_set(ws, program) if not _given(ws, name)]


def impact_of(ws: Workspace, hid: str) -> dict[str, float]:
    """The candidates of ``hid`` that the screen found related to its exposure, with the p value.
    Only these can change what the plan adjusts for in a way that matters; the relation with the
    outcome plays no part."""
    seen = p_values(ws, hid)
    alpha = limits_of(ws).covariate_alpha
    return {n: seen[n] for n in candidates_of(ws, hid) if n in seen and seen[n] < alpha}


def unconfirmed_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns that the wide set of ``hid`` adds over its planned set, whose timing the
    student has not confirmed (unknown, or only a dictionary mark) and that the screen found
    related to the exposure. They are the columns whose adjustment can flip the verdict."""
    planned = set(planned_set(ws, hid))
    done = set(((ws.get(KEY) or {}).get("confirmed") or {}).get(hid) or [])
    return [name for name in impact_of(ws, hid) if name not in planned and name not in done]


def after_related(ws: Workspace, hid: str) -> list[str]:
    """The columns that a model labelled ``after`` the exposure of ``hid``, that the screen found
    related to the exposure, and that no file or codebook dated: the wide set leaves them out and
    the planned set does not hold them, so the label alone decides that the plan does not adjust
    for them. A column that a population filter holds at one value, a key, a filter, a date or an
    outcome is no candidate."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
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
        and not _given(ws, name)
    ]


class Ranked(NamedTuple):
    column: str
    p_value: float  # the smallest across the hypotheses; ranks the question, never printed
    hypotheses: list[str]


def ranked_columns(ws: Workspace) -> list[Ranked]:
    """One entry per column with impact on some adjusting hypothesis, lowest p value first."""
    found: dict[str, Ranked] = {}
    for hid in adjusting_ids(ws):
        for name, p in impact_of(ws, hid).items():
            old = found.get(name)
            found[name] = Ranked(
                name, min(p, old.p_value) if old else p, [*(old.hypotheses if old else []), hid]
            )
    return sorted(found.values(), key=lambda r: (r.p_value, r.column))


def default_in(ws: Workspace, name: str) -> bool:
    """Whether the label of ``name`` puts it in the planned set: the dictionary says ``before``."""
    return (variables_of(ws).get(name) or {}).get("time_axis") == "before"


def timing_of(ws: Workspace, hid: str) -> tuple[bool, str]:
    """Whether the timing of the planned set of ``hid`` is confirmed, and by whom. It is confirmed
    when the researcher confirmed every column of the wide set that the screen found related to the
    exposure and no file or codebook dated; or when the data file or a codebook gave the time axis
    of every column of a planned set that is not empty. A mark of a model confirms nothing."""
    stored = ws.get(KEY) or {}
    impact = impact_of(ws, hid)
    if impact:
        done = set((stored.get("confirmed") or {}).get(hid) or [])
        return (True, RESEARCHER) if set(impact) <= done else (False, NOT_CONFIRMED)
    planned = planned_set(ws, hid)
    if planned and all(_given(ws, name) for name in planned):
        return True, FILE_OR_CODEBOOK
    return False, NOT_CONFIRMED


def timing_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The comparison forks of ``hid`` for the columns it keeps at the code default without the
    researcher's confirmation: the planned set with that one column moved. A set equal to the
    main program's or to another comparison is left out."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return []
    columns = ((ws.get(KEY) or {}).get("unconfirmed") or {}).get(hid) or []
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
    if program is None or not columns:
        return []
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


def decided_by_code(ws: Workspace, hid: str) -> list[dict[str, str]]:
    """The decisions code kept for ``hid`` without asking, each with the reason and how to reopen
    it: the lines of the stored record that name ``hid``."""
    return [
        {k: v for k, v in line.items() if k != "hypotheses"}
        for line in (ws.get(KEY) or {}).get("decided_by_code") or []
        if hid in line["hypotheses"]
    ]


def timing_entry(ws: Workspace, hid: str) -> dict[str, Any]:
    """The fields the plan keeps in the robustness entry of ``hid``: the timing status and, when
    code kept a decision without asking, the list of them (left out otherwise, so a plan without
    one keeps its hash). ``timing_unconfirmed`` names the columns that the verdict rule of
    execution adds to the planned set; it is left out when there are none."""
    confirmed, source = timing_of(ws, hid)
    kept = decided_by_code(ws, hid)
    columns = unconfirmed_columns(ws, hid)
    return {
        "timing_confirmed": confirmed,
        "timing_source": source,
        **({"timing_unconfirmed": columns} if columns else {}),
        **({"code_decided": kept} if kept else {}),
    }


def timing_words(confirmed: bool, source: str) -> str:
    """The sentence the plan prints for the timing status of one hypothesis."""
    return CONFIRMED_NOTES[source] if confirmed and source in CONFIRMED_NOTES else UNCONFIRMED_NOTE
