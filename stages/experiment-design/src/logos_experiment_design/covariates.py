"""The default adjustment set of each hypothesis, built by code before the agent starts.

The agent no longer proposes covariates. The covariates the hypothesis stage states, the columns its
claim is conditional on, start the set of each hypothesis unless the table or a confirmed answer of
the researcher bars one (``held_out_reason``); the agent keeps or drops each with a reason, and
nothing is dropped unsaid. For each hypothesis code lists the dictionary columns that
may adjust and keeps the columns the timeline confirms before the exposure that are not a key, not
the exposure or outcome of this hypothesis, not a near copy of its outcome, and not flagged as
recorded in another unit (a ``scale_shift`` or a
``unit_break``). The table adds its own bars: filled in at least half the rows, numeric or with at
most ``max_levels`` levels, not constant. A column that another hypothesis uses as its exposure may
adjust.

The default is a function of the labels and of those bars, never of a p value: the same table at
any number of rows gives the same default. A causal claim's diagram decides its adjustment set; the
default is the starting point and the set of a claim that is not causal.

The relation of each candidate with the exposure is a diagnostic. It is one ``covariate_screen``
call of ``logos_tables.ops`` per distinct exposure, over the rows outside the confirmation part
(every row when the run has no split), so a Platform file and a runner file give the same answer.
It also applies the table's bars. The relation with the outcome never picks a column, and the data
host is never asked for it: the call names the exposure and the candidates only.

The default is written over the ``covariates`` of the hypothesis in the workspace. Every later
check reads it there. A screen that cannot run leaves the hypothesis with no default and a
limitation that says so; it never stops the run."""

from __future__ import annotations

from typing import Any

from logos_analysis.twin import release_kind
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace

from logos_experiment_design import adjustment, ledger, programs, releases
from logos_experiment_design.families import MANY_LEVEL_EXPOSURE
from logos_experiment_design.workbench.state import ADJUSTMENT as ADJUSTMENT_CHOICES
from logos_experiment_design.workspace import (
    dataset_timeline,
    dated_before,
    hypothesis_of,
    limits_of,
    mapping,
    put,
    timeline_of,
    variables_of,
)

SCREEN = "covariate_screen"
DEFAULTS = "default_covariates"
ADDITIONS = "additions"
#: What each reason of the operation says in plain words.
SKIPPED = {
    "mostly_missing": "filled in fewer than half of the rows",
    "constant": "has one value",
    "many_levels": "has too many levels",
    "too_few_rows": "has too few rows that hold it and the exposure",
    "no_exposure_variation": "the exposure has one value",
}
_UNSEEN = "the screen could not run"
_NOT_NAMED = "the hypothesis names more than one exposure or outcome"


def _column(ws: Workspace, name: str) -> dict[str, Any]:
    row = variables_of(ws)[name]
    return {
        "name": name,
        "kind": release_kind(row),
        "levels": [],
        "missing": list(row.get("missing_values") or []),
    }


def flagged_columns(ws: Workspace) -> set[str]:
    """The columns the snapshot flags as recorded in another unit in some rows."""
    return {s["column"] for s in ws.get("unit_shifts") or []} | {
        b["column"] for b in ws.get("unit_breaks") or []
    }


def role_set(ws: Workspace, hypothesis: dict[str, Any]) -> list[str]:
    """The default set of ``hypothesis`` derived by code from the roles the researcher confirmed
    and the timeline, in dictionary order. In: the columns the timeline places before the exposure
    and the columns the researcher called a common cause that no order puts after it. Out: a column
    the researcher called a mediator or a collider (unless they decided to keep adjusting for
    it), a column the timeline puts after the outcome or after the exposure, and every column the
    structural bars of the module text remove."""
    hid = hypothesis.get("id", "")
    causes = set(ledger.common_causes_of(ws, hid))
    entering = {
        *_eligible(ws, hypothesis, before=True),
        *(n for n in _eligible(ws, hypothesis, before=False) if n in causes),
    }
    timeline = timeline_of(ws)
    return [
        name
        for name in variables_of(ws)
        if name in entering
        and ledger.barred_by_role(ws, hid, name) is None
        and not any(timeline.precedes(o, name) for o in hypothesis["outcome"])
    ]


def candidates_of(ws: Workspace, hypothesis: dict[str, Any]) -> list[str]:
    """The dictionary columns that may adjust the claim of ``hypothesis``, before the table's own
    bars (see the module text), in dictionary order: ``role_set``."""
    return role_set(ws, hypothesis)


def not_before_of(ws: Workspace, hypothesis: dict[str, Any]) -> list[str]:
    """The columns that pass every bar of ``candidates_of`` except the time axis: the dictionary
    says they are not measured before the exposure and no role of the researcher's brings them
    in. The outcome of any hypothesis of the set is not one: the study measures it after the
    exposure on purpose."""
    outcomes = {name for h in ws.get("hypotheses") or [] for name in h["outcome"]}
    entering = set(role_set(ws, hypothesis))
    return [
        name
        for name in _eligible(ws, hypothesis, before=False)
        if name not in outcomes and name not in entering
    ]


def _eligible(ws: Workspace, hypothesis: dict[str, Any], before: bool) -> list[str]:
    outcomes = set(hypothesis["outcome"])
    barred = {
        *hypothesis["exposure"],
        *outcomes,
        *adjustment.near_copies_of(ws, outcomes),
        *adjustment.exposure_copies_of(ws, hypothesis["exposure"]),
        *flagged_columns(ws),
    }
    timeline = timeline_of(ws)
    exposure = hypothesis["exposure"]
    return [
        name
        for name, row in variables_of(ws).items()
        if dated_before(timeline, name, exposure) is before
        and row.get("role") != "key"
        and name not in barred
        # a column the timeline confirms after the exposure can only be a mediator or a collider
        and (before or not timeline.after_any(name, exposure))
    ]


def screen_args(ws: Workspace, exposure: str, candidates: list[str]) -> dict[str, Any]:
    """The arguments of the ``covariate_screen`` call: the exposure and the candidates, over the
    rows a release may read. They name no outcome."""
    limits = limits_of(ws)
    return releases.with_rows(
        ws,
        {
            "exposure": _column(ws, exposure),
            "candidates": [_column(ws, name) for name in candidates],
            "min_cell": limits.min_cell,
            "max_levels": limits.max_levels,
            "filled_min": limits.covariate_filled_min,
        },
    )


def stated_of(ws: Workspace, hypothesis: dict[str, Any]) -> list[str]:
    """The columns the hypothesis stage stated as the ones its claim is conditional on, as they
    were handed over: kept in the record of the first screen, because the workspace holds the set
    chosen from them afterwards."""
    held = record_of(ws, hypothesis.get("id", "")).get("stated")
    return list(hypothesis.get("covariates") or []) if held is None else list(held)


def held_out_reason(ws: Workspace, hypothesis: dict[str, Any], name: str) -> str | None:
    """Why code cannot start the adjustment set from the stated covariate ``name``; None when it
    can. Only what the table or the researcher's confirmed answers settle bars a column here: a
    column the timeline does not place is not barred, and the agent may still keep or drop it."""
    row = variables_of(ws).get(name)
    if row is None:
        return "it is not a column of the table"
    ends = {*hypothesis["exposure"], *hypothesis["outcome"]}
    if name in ends:
        return "it is the exposure or the outcome of this hypothesis"
    if row.get("role") == "key":
        return "it is a key"
    if name in adjustment.near_copies_of(ws, set(hypothesis["outcome"])):
        return "it is a near copy of the outcome"
    if name in adjustment.exposure_copies_of(ws, hypothesis["exposure"]):
        return "it is a copy of the exposure"
    if name in flagged_columns(ws):
        return "it is flagged as recorded in another unit"
    if (bad := ledger.barred_by_role(ws, hypothesis.get("id", ""), name)) is not None:
        return bad
    timeline = timeline_of(ws)
    if timeline.after_any(name, hypothesis["exposure"]) or any(
        timeline.precedes(o, name) for o in hypothesis["outcome"]
    ):
        return "the timeline places it after the exposure, so it may be a mediator or a collider"
    return None


def _split_stated(
    ws: Workspace, hypothesis: dict[str, Any]
) -> tuple[list[str], list[dict[str, str]]]:
    """The stated covariates that start the set, and each one that cannot with why."""
    usable, held = [], []
    for name in stated_of(ws, hypothesis):
        if (why := held_out_reason(ws, hypothesis, name)) is None:
            usable.append(name)
        else:
            held.append({"column": name, "why": why})
    return usable, held


def _record(
    ws: Workspace,
    hypothesis: dict[str, Any],
    answer: dict[str, Any] | None,
    failed: str | None,
    held_out: list[dict[str, str]],
) -> dict[str, Any]:
    """What the screen of one hypothesis found, as the workspace keeps it. ``stated`` is what the
    hypothesis stage handed over; ``held_out`` lists each stated column that did not start the set,
    with why."""
    named = stated_of(ws, hypothesis)
    record: dict[str, Any] = {
        "exposure": (hypothesis["exposure"] or [""])[0],
        "chosen": [],
        "tested": {},
        "left_out": [],
        "stated": named,
        "held_out": held_out,
        "failed": failed,
    }
    if answer is None:
        record["held_out"] = [
            *held_out,
            *(
                {"column": n, "why": failed or _UNSEEN}
                for n in named
                if n not in {h["column"] for h in held_out}
            ),
        ]
        return record
    found = answer["covariate_screen"]
    tested = {t["column"]: t["p_value"] for t in found["tests"]}
    order = [name for name in variables_of(ws) if name in tested]
    chosen = order
    record["chosen"] = chosen
    record["tested"] = {name: tested[name] for name in order}
    record["left_out"] = [
        {"column": s["column"], "why": SKIPPED[s["reason"]]} for s in found["skipped"]
    ]
    why = {item["column"]: item["why"] for item in record["left_out"]}
    barred = {item["column"] for item in held_out}
    record["held_out"] = [
        *held_out,
        *(
            {"column": n, "why": why.get(n, "the screen did not test it")}
            for n in named
            if n not in chosen and n not in barred
        ),
    ]
    return record


def _related_late(
    ws: Workspace, asked: dict[str, str], answers: dict[str, dict[str, Any]]
) -> list[str]:
    """The columns the dictionary says are not measured before the exposure whose screen passed the
    level of the default, smallest p value first. A column whose answer is missing, an error or
    skipped is not listed."""
    alpha = limits_of(ws).covariate_alpha
    p_values = _late_p_values(asked, answers)
    return [name for p, name in sorted((p, n) for n, p in p_values.items()) if p < alpha]


def _late_p_values(asked: dict[str, str], answers: dict[str, dict[str, Any]]) -> dict[str, float]:
    """The p value of each not-before column whose screen answered."""
    found: dict[str, float] = {}
    for name, key in asked.items():
        answer = answers.get(key)
        if answer is None or "error" in answer:
            continue
        for t in answer["covariate_screen"]["tests"]:
            if t["column"] == name:
                found[name] = t["p_value"]
    return found


def _late_skipped(asked: dict[str, str], answers: dict[str, dict[str, Any]]) -> dict[str, str]:
    """The not-before columns the screen answered on but skipped by a bar of the table, each with
    why in plain words."""
    found: dict[str, str] = {}
    for name, key in asked.items():
        answer = answers.get(key)
        if answer is None or "error" in answer:
            continue
        for s in answer["covariate_screen"]["skipped"]:
            if s["column"] == name:
                found[name] = SKIPPED[s["reason"]]
    return found


def not_tested_reason(ws: Workspace, hid: str, name: str) -> str:
    """Why no screen tested the column ``name`` of ``hid`` although none failed: a bar of the table
    skipped it, it is flagged as recorded in another unit, or it is the outcome of another
    hypothesis, which the screens do not take."""
    record = record_of(ws, hid)
    skipped = {item["column"]: item["why"] for item in record.get("left_out") or []}
    skipped |= record.get("not_before_skipped") or {}
    if name in skipped:
        return skipped[name]
    if name in flagged_columns(ws):
        return "it is flagged as recorded in another unit"
    return "it is the outcome of another hypothesis"


def _unanswered(
    asked: dict[str, str], answers: dict[str, dict[str, Any]], failure: str | None
) -> dict[str, str]:
    """The not-before columns whose screen gave no answer (the job failed, or the data host
    answered with an error), each with why."""
    found: dict[str, str] = {}
    for name, key in asked.items():
        answer = answers.get(key)
        if answer is None:
            found[name] = failure or _UNSEEN
        elif "error" in answer:
            found[name] = f"the data host answered: {answer['error']}"
    return found


def not_before_problems(ws: Workspace, hid: str) -> list[str]:
    """One line for the columns the dictionary says are not measured before the exposure of
    ``hid`` and that are related to the exposure: the estimate is confounded by one if the
    dictionary is wrong. The default, the labels and the verdicts do not change."""
    exposure = record_of(ws, hid).get("exposure") or "the exposure"
    program = mapping(ws, "programs").get(hid) or {}
    dag = mapping(ws, "dags").get(hid) or {}
    adjusted = {*(program.get("covariates") or []), *(dag.get("adjustment_set") or [])}
    # a column the researcher placed before the exposure is adjusted for now: no note says it is not
    names = [n for n in record_of(ws, hid).get("not_before") or [] if n not in adjusted]
    if not names:
        return []
    if len(names) == 1:
        return [
            f"{hid}: the timeline does not confirm that {names[0]} came before {exposure}, and "
            f"{names[0]} is related to {exposure}, so the plan does not adjust for it unless the "
            "researcher places it. If it did come first, the estimate is confounded by it."
        ]
    return [
        f"{hid}: the timeline does not confirm that these {len(names)} columns came before "
        f"{exposure}, and each is related to {exposure}: {', '.join(names)}. The plan does not "
        "adjust for them unless the researcher places them; if one did come first, the estimate "
        "is confounded by it."
    ]


def untested_problems(ws: Workspace, hid: str) -> list[str]:
    """The one line for the columns the dictionary or the timeline dates late whose screen could
    not run: nobody knows whether they relate to the exposure, so the plan cannot say they do not
    confound the estimate. Empty when every late screen answered."""
    record = record_of(ws, hid)
    if not (untested := record.get("not_before_failed") or {}):
        return []
    exposure = record.get("exposure") or "the exposure"
    return [
        f"{hid}: whether {', '.join(untested)} relate to {exposure} was not tested "
        f"({'; '.join(dict.fromkeys(untested.values()))}), so the plan cannot say that they do "
        "not confound the estimate, and the claim stays an association."
    ]


def apply_defaults(ctx: RunContext, ws: Workspace) -> None:
    """Screen every hypothesis, write the default over its ``covariates`` and keep what was found
    (and each stated covariate that did not start the set, with why) under
    ``default_covariates``."""
    hypotheses = list(ws.get("hypotheses") or [])
    calls: dict[str, dict[str, Any]] = {}
    wanted: dict[str, str] = {}
    late: dict[str, dict[str, str]] = {}
    for h in hypotheses:
        if len(h["exposure"]) != 1 or len(h["outcome"]) != 1:
            continue
        usable, _ = _split_stated(ws, h)
        candidates = list(dict.fromkeys([*candidates_of(ws, h), *usable]))
        if candidates:
            args = screen_args(ws, h["exposure"][0], candidates)
            wanted[h["id"]] = releases.sha256_of(args)
            calls.setdefault(wanted[h["id"]], args)
        for name in not_before_of(ws, h):
            args = screen_args(ws, h["exposure"][0], [name])
            late.setdefault(h["id"], {})[name] = releases.sha256_of(args)
            calls.setdefault(late[h["id"]][name], args)
    answers: dict[str, dict[str, Any]] = {}
    failure: str | None = None
    job_id: str | None = None
    if calls:
        try:
            job_id, results = releases.ask(ctx, ws, list(calls.values()), op=SCREEN)
            answers = dict(zip(calls, results, strict=True))
        except StepError as exc:
            failure = str(exc)
    records: dict[str, Any] = {}
    for h in hypotheses:
        answer, why = answers.get(wanted.get(h["id"], "")), None
        asked_late = late.get(h["id"], {})
        unanswered = _unanswered(asked_late, answers, failure)
        if len(h["exposure"]) != 1 or len(h["outcome"]) != 1:
            why = _NOT_NAMED
        elif h["id"] in wanted and answer is None:
            why = failure or _UNSEEN
        elif answer is not None and "error" in answer:
            why, answer = f"the data host answered: {answer['error']}", None
        elif h["id"] not in wanted and asked_late and len(unanswered) == len(asked_late):
            # a timeline leaves no column to screen for the default, so only the late screens ran
            why = next(iter(unanswered.values()))
        records[h["id"]] = {
            **_record(ws, h, answer, why, _split_stated(ws, h)[1]),
            "not_before": _related_late(ws, asked_late, answers),
            "not_before_tested": _late_p_values(asked_late, answers),
            "not_before_failed": unanswered,
            "not_before_skipped": _late_skipped(asked_late, answers),
            "job_id": job_id,
        }
    put(ws, DEFAULTS, records, Actor.code)
    put(
        ws,
        "hypotheses",
        [{**h, "covariates": records[h["id"]]["chosen"]} for h in hypotheses],
        Actor.code,
    )
    named = {
        v
        for h in ws.get("hypotheses")
        for v in (*h["exposure"], *h["outcome"], *h["covariates"], *h.get("stratifiers", []))
    }
    body = ws.get("snapshot")["dictionary"]
    put(
        ws,
        "hypothesis_variables",
        {
            "rows": [r for r in body if r["column"] in named],
            "other_columns": sorted({r["column"] for r in body} - named),
        },
        Actor.code,
    )


def prelude_covariates(ctx: RunContext, ws: Workspace) -> None:
    apply_defaults(ctx, ws)


# -- reads --------------------------------------------------------------------------------------


def record_of(ws: Workspace, hid: str) -> dict[str, Any]:
    return dict(mapping(ws, DEFAULTS).get(hid) or {})


def default_of(ws: Workspace, hid: str) -> list[str]:
    """The columns code chose for ``hid``."""
    return list(record_of(ws, hid).get("chosen") or [])


def added_of(ws: Workspace, hid: str) -> dict[str, str]:
    """The columns the researcher asked to add to the adjustment of ``hid``, with the reason."""
    return dict(mapping(ws, ADDITIONS).get(hid) or {})


def chosen_for_claim(ws: Workspace, hypothesis: dict[str, Any]) -> set[str]:
    """The covariates a claim that is not causal adjusts for: the default and what the researcher
    added."""
    return set(hypothesis.get("covariates") or []) | set(added_of(ws, hypothesis["id"]))


def compares_many_levels(ws: Workspace, hid: str) -> bool:
    """Whether ``hid`` is a claim that is not causal whose program's family compares three or more
    exposure levels and keeps that many, which no registry family does while adjusting."""
    hypothesis = hypothesis_of(ws, hid)
    program = mapping(ws, "programs").get(hid)
    return (
        hypothesis is not None
        and program is not None
        and hypothesis["claim_type"] != "causal"
        and program.get("family") in {f.value for f in MANY_LEVEL_EXPOSURE}
        and not releases.exposure_level_problems(ws, hid, program)
    )


def unadjusted_many_level(ws: Workspace, hid: str) -> list[str]:
    """The covariates a claim that is not causal goes without because its program's family
    compares three or more exposure levels (``compares_many_levels``): the default and the columns
    added, less a waived one. Empty for any other claim or program."""
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None or not compares_many_levels(ws, hid):
        return []
    return sorted(chosen_for_claim(ws, hypothesis) - set(programs.waived_of(ws, hid)))


def extra_in_diagram(ws: Workspace, hid: str) -> list[str]:
    """The columns the diagram of a causal claim holds in its adjustment set beyond the default."""
    dag = mapping(ws, "dags").get(hid)
    if dag is None:
        return []
    return sorted(set(dag["adjustment_set"]) - set(default_of(ws, hid)))


def left_out_by_diagram(ws: Workspace, hid: str) -> list[str]:
    """The default columns the diagram of a causal claim leaves out of its adjustment set. The
    diagram decides the set; a column the researcher waived is not listed."""
    dag = mapping(ws, "dags").get(hid)
    if dag is None:
        return []
    return sorted(
        set(default_of(ws, hid)) - set(dag["adjustment_set"]) - set(programs.waived_of(ws, hid))
    )


def question_tag(ws: Workspace, hid: str) -> str:
    """The short note the lock question puts after what the estimate adjusts for: how many
    candidates code left out and how many stated covariates did not start the set; nothing when
    none. The plan holds the full text (see ``limitation_texts``)."""
    record = record_of(ws, hid)
    if not record:
        return ""
    if record.get("failed"):
        return " (the screen failed)"
    left, ignored = len(record.get("left_out") or []), len(record.get("held_out") or [])
    if not left and not ignored:
        return ""
    parts = ["code chose", *([f"{left} left out"] if left else [])]
    parts += [f"{ignored} stated held out"] if ignored else []
    return f" ({', '.join(parts)})"


def named_confounders_in_plan(ws: Workspace, hid: str) -> list[str]:
    """The columns the program of ``hid`` adjusts for that neither the default screen nor the
    diagram chose and no agent set: code took each from a confounder the hypothesis stage named,
    once the timeline placed it before the exposure. Without a sentence for them the plan would
    adjust for columns it gives no reason for."""
    if hid in (ws.get(ADJUSTMENT_CHOICES) or {}):
        return []  # the gap of the agent's choice states the whole set and its reason
    held = (mapping(ws, "programs").get(hid) or {}).get("covariates") or []
    told = {*default_of(ws, hid), *extra_in_diagram(ws, hid)}
    return [name for name in held if name not in told]


def _placed_by_researcher_only(ws: Workspace, chosen: list[str], exposure: list[str]) -> list[str]:
    """One line for the chosen columns whose place before the exposure rests on the researcher's
    answer alone: the timeline the data stage published does not confirm it, and says what it
    holds for the column instead."""
    published, placed = dataset_timeline(ws), timeline_of(ws)
    held = {}
    for name in chosen:
        # a common cause the researcher named is not placed by an order: it is said as such above
        if dated_before(published, name, exposure) or not dated_before(placed, name, exposure):
            continue
        claim = published.columns.get(name)
        held[name] = (
            "no tier"
            if claim is None or claim.value is None
            else f"{claim.value}, {claim.status} by {claim.source}"
        )
    if not held:
        return []
    return [
        "The data timeline does not confirm that "
        + "; ".join(f"{name} ({said})" for name, said in held.items())
        + f" {'was' if len(held) == 1 else 'were'} fixed before {', '.join(exposure)}: the "
        "researcher's answer places " + ("it" if len(held) == 1 else "them") + " there."
    ]


def _stated_lines(ws: Workspace, hid: str, record: dict[str, Any]) -> list[str]:
    """What became of each covariate the hypothesis stage stated: the ones that started the set and
    are still in the program, the ones code could not start from (with why), and the ones the agent
    took out (with the reason it gave for the column, or that it gave none). Nothing is silent."""
    stated = record.get("stated") or []
    if not stated:
        return []
    held = {item["column"]: item["why"] for item in record.get("held_out") or []}
    program = (mapping(ws, "programs").get(hid) or {}).get("covariates")
    roles = ((ws.get(ADJUSTMENT_CHOICES) or {}).get(hid) or {}).get("roles") or {}
    lines = []
    for name in stated:
        if name in held:
            lines.append(
                f"The hypothesis stage stated {name} as a covariate; it did not start the set: "
                f"{held[name]}."
            )
        elif program is not None and name not in program:
            said = ((roles.get(name) or {}).get("reason") or "").strip()
            lines.append(
                f"The hypothesis stage stated {name} as a covariate and it started the set; the "
                "design took it out. "
                + (f"The reason given: {said}" if said else "No reason was recorded for it.")
            )
    kept = [n for n in stated if n not in held and (program is None or n in program)]
    if kept:
        lines.append(
            f"The hypothesis stage stated {', '.join(kept)} as covariates: they started the set."
        )
    return lines


def limitation_texts(ws: Workspace, hid: str) -> list[str]:
    """What the plan says of the covariates of ``hid``, written by code: the columns code chose and
    why, the candidates left out and why, what became of each covariate the hypothesis stage
    stated, and what the diagram adds beyond the default."""
    record = record_of(ws, hid)
    hypothesis = hypothesis_of(ws, hid)
    if not record or hypothesis is None:
        return []
    exposure = record.get("exposure") or "the exposure"
    chosen = record.get("chosen") or []
    lines = []
    if record.get("failed"):
        lines.append(
            f"Code could not screen the columns related to {exposure} ({record['failed']}), so "
            "the plan has no default covariates for this hypothesis."
        )
    elif by_code := [c for c in chosen if c not in (record.get("stated") or [])]:
        lines.append(
            f"Code chose the covariates {', '.join(by_code)}: each is placed before {exposure} (or "
            "is called a common cause by the researcher) and is not a key or a near copy of the "
            f"outcome. Neither the relation with {exposure} nor the relation with the outcome "
            "picked a column."
        )
        lines += _placed_by_researcher_only(ws, chosen, hypothesis["exposure"])
    elif not chosen:
        lines.append(
            f"Code found no column placed before {exposure} that the table can use, so the plan "
            "has no default covariates."
        )
    if unadjusted := unadjusted_many_level(ws, hid):
        lines.append(
            f"The estimate is not adjusted for {', '.join(unadjusted)}: no registry family adjusts "
            f"an exposure with three or more levels, so the program compares the groups of "
            f"{exposure} without covariates and the estimate is an unadjusted association."
        )
    alpha = limits_of(ws).covariate_alpha
    tested = record.get("tested") or {}
    lines += [
        f"{name} is related to {exposure} (p = {tested[name]:.2g}). If {name} affects the "
        f"outcome only through {exposure}, it is an instrument, and adjusting for it can add bias. "
        "This relation does not pick or drop a column."
        for name in chosen
        if name in tested and tested[name] < alpha
    ]
    left = record.get("left_out") or []
    if left:
        lines.append(
            "Left out of the default: "
            + "; ".join(f"{item['column']} ({item['why']})" for item in left)
            + "."
        )
    lines += not_before_problems(ws, hid)
    lines += untested_problems(ws, hid)
    if record.get("removed_by_researcher"):
        lines.append(
            f"The researcher said {exposure} may have changed "
            f"{', '.join(record['removed_by_researcher'])}; code took them out of the planned set."
        )
    if record.get("added_by_researcher"):
        lines.append(
            f"The researcher said {exposure} did not change "
            f"{', '.join(record['added_by_researcher'])}; code added them to the planned set."
        )
    if named := named_confounders_in_plan(ws, hid):
        timeline = timeline_of(ws)
        unplaced = [n for n in named if not dated_before(timeline, n, hypothesis["exposure"])]
        lines.append(
            f"The planned set also holds {', '.join(named)}: the hypothesis stage named each as "
            "the column of a confounder of this hypothesis."
            + (
                f" The timeline does not place {', '.join(unplaced)} before {exposure}, so "
                f"{'it stays' if len(unplaced) == 1 else 'they stay'} a proposed confounder "
                "(timing not confirmed)."
                if unplaced
                else f" The timeline places each before {exposure}."
            )
        )
    lines += _stated_lines(ws, hid, record)
    if dropped := left_out_by_diagram(ws, hid):
        lines.append(
            f"The diagram leaves {', '.join(dropped)} out of the adjustment set: each is a default "
            "covariate, and the diagram decides the set of a causal claim."
        )
    if extra := extra_in_diagram(ws, hid):
        lines.append(
            f"The diagram adds {', '.join(extra)} to the adjustment set beyond the default; "
            "each passed the check that the set blocks every backdoor path."
        )
    return lines
