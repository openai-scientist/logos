"""The plan review: the plan the researcher is asked to lock, as one structured object, and its
text.

``build`` reads the workspace once and returns the object; ``text`` writes the whole of it in the
language of the run and reads nothing else, so the screen and the text cannot differ and nothing
is cut. The object holds the agent's summary, one entry per hypothesis, every decision with its
id, who decided and why, the open uncertainties with the plan for each, what the lock fixes, what
changed since the researcher's last look and the edits of theirs the agent has not rebuilt yet.

The object only reads. An edit is the researcher naming a decision's id in their reply; the
lock question's ``record_objection`` keeps it, the agent chooses the part again with its tool and
that record is the researcher's (``ledger.decider``). Reading the plan here changes no record."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.handoff_decisions import FORK, MARGIN, in_force
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel, Field

from logos_experiment_design import covariates, ledger, programs, timing
from logos_experiment_design import plan as plan_module
from logos_experiment_design.plan_review_words import say
from logos_experiment_design.tools import bank_design
from logos_experiment_design.workbench import choices, risks, state
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workspace import (
    exploring,
    hypotheses_of,
    mapping,
)

#: The version of the shape of the object, for a reader that keeps one.
REVIEW_VERSION = 1
#: The workspace key of the plan the researcher saw before they began to edit it.
BASELINE = "review_baseline"
#: A decision of the ledger that the researcher may edit by naming its id.
EDITABLE = "editable"
#: A part that is not a ledger record (a fork, the negative control): the researcher sends it
#: back in words.
SEND_BACK = "send_back"


class Decision(BaseModel):
    id: str
    kind: str
    subject: str
    value: Any = None
    by: str
    reason: str = ""
    source: list[str] = Field(default_factory=list)
    status: str = ""
    editable: bool = False
    #: How a change of it is made: ``agent_rebuilds`` (the agent chooses the part again from the
    #: researcher's words), ``code_applies`` (a typed line code reads), or ``send_back``.
    change_by: str = SEND_BACK


class Uncertainty(BaseModel):
    id: str
    kind: str
    subject: str = ""
    text: str
    #: What the agent built for it (a comparison design, a check, its answer to a finding); empty
    #: when it built none, which the text states.
    plan: str = ""


class Hypothesis(BaseModel):
    id: str
    primary: bool = False
    claim: str = ""
    claim_type: str = ""
    estimand: dict[str, Any] = Field(default_factory=dict)
    method: dict[str, Any] = Field(default_factory=dict)
    exposure: dict[str, Any] = Field(default_factory=dict)
    adjusted_for: list[dict[str, str]] = Field(default_factory=list)
    not_adjusted_for: list[dict[str, str]] = Field(default_factory=list)
    forks: list[dict[str, Any]] = Field(default_factory=list)
    sesoi: dict[str, Any] = Field(default_factory=dict)
    power: dict[str, Any] | None = None
    negative_control: dict[str, Any] = Field(default_factory=dict)
    exploration_estimates: list[dict[str, Any]] = Field(default_factory=list)
    decision_ids: list[str] = Field(default_factory=list)


class Summary(BaseModel):
    question: str = ""
    agent_reading: str = ""
    primary: dict[str, Any] = Field(default_factory=dict)
    support: dict[str, Any] = Field(default_factory=dict)
    refutation: str = ""


class LockScope(BaseModel):
    round: str
    fixed: list[str] = Field(default_factory=list)
    open: list[str] = Field(default_factory=list)
    rows: str = ""


class PlanReview(BaseModel):
    version: int = REVIEW_VERSION
    language: str = "en"
    summary: Summary
    hypotheses: list[Hypothesis]
    decisions: list[Decision]
    uncertainties: list[Uncertainty] = Field(default_factory=list)
    lock_scope: LockScope
    #: What changed since the last version of the plan the researcher was shown, by decision id.
    changes: list[dict[str, Any]] = Field(default_factory=list)
    #: The researcher's edits, by decision id, that the agent has not chosen again yet.
    pending_edits: list[dict[str, str]] = Field(default_factory=list)


def _estimate(entry: Mapping[str, Any], covariates_: Sequence[str]) -> dict[str, Any]:
    return {
        "covariates": list(covariates_),
        "metric": entry.get("metric"),
        "estimate": entry.get("estimate"),
        "ci_low": entry.get("ci_low"),
        "ci_high": entry.get("ci_high"),
        "n_used": entry.get("n_used"),
    }


def _estimates(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The estimate of each adjustment tried on the exploration rows, the plan's own first; an
    adjustment already shown is shown once. Only exploration rows are read (S2)."""
    first = (ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}
    program = mapping(ws, "programs").get(hid) or {}
    found: list[dict[str, Any]] = []
    shown: set[str] = set()
    if "estimate" in first:
        if key := first.get("program_sha256"):
            shown.add(key)
        found.append({**_estimate(first, program.get("covariates") or []), "plan_own": True})
    for tried in (ws.get(state.TRIED) or {}).get(hid) or []:
        key = tried.get("program_sha256")
        if tried.get("estimate") is not None and key not in shown:
            if key:
                shown.add(key)
            found.append(
                {**_estimate(tried, sorted(tried.get("covariates") or [])), "plan_own": False}
            )
    return found


def _fork_by(ws: Workspace, hid: str, fork: Mapping[str, Any]) -> str:
    """Who decided the fork: the researcher when their record of it stands, else who gave it its
    purpose."""
    held = in_force(ledger.records(ws), FORK, f"{hid}:{fork['name']}")
    if held is not None and held.by == "researcher":
        return "researcher"
    return str(fork.get("purpose_by") or "agent")


def _decisions(ws: Workspace) -> list[Decision]:
    """Every record of the plan in force, then the parts that are no record."""
    sources = {r.id: list(r.evidence_refs) for r in ledger.records(ws)}
    found = [
        Decision(
            id=r["id"],
            kind=r["kind"],
            subject=r["subject"],
            value=r["value"],
            by=r["by"],
            reason=r["reason"],
            source=sources.get(r["id"], []),
            status=r["status"],
            editable=True,
            change_by="code_applies" if r["kind"] == MARGIN else "agent_rebuilds",
        )
        for r in ledger.plan_records(ws, ())
    ]
    for h in hypotheses_of(ws):
        hid = h["id"]
        entry = mapping(ws, "robustness").get(hid) or {}
        for fork in plan_module.robustness_forks(ws, hid):
            chosen = choices.fork_choices(ws, hid).get(fork["name"]) or {}
            found.append(
                Decision(
                    id=f"fork:{hid}:{fork['name']}",
                    kind="fork",
                    subject=hid,
                    value=fork.get("change"),
                    by=_fork_by(ws, hid, fork),
                    reason=str(chosen.get("reason") or fork.get("reason") or ""),
                    status="proposed",
                    editable=True,
                    change_by="agent_rebuilds",
                )
            )
        control = entry.get("negative_control") or {}
        if control.get("variable") or control.get("none_reason"):
            found.append(
                Decision(
                    id=f"negative_control:{hid}",
                    kind="negative_control",
                    subject=hid,
                    value=control.get("variable"),
                    by="agent",
                    reason=str(control.get("reason") or control.get("none_reason") or ""),
                    status="proposed",
                    editable=True,
                    change_by="agent_rebuilds",
                )
            )
    return found


def _not_adjusted(ws: Workspace, hid: str) -> list[dict[str, str]]:
    """The columns the design does not adjust for, each with why: a cause code or the agent could
    not measure or may not block, one the researcher asked to leave out, one placed before the
    exposure that the plan does not hold, one the family cannot adjust for."""
    dag = mapping(ws, "dags").get(hid) or {}
    found: dict[str, dict[str, str]] = {}

    def put(column: str, why: str, by: str) -> None:
        found.setdefault(column, {"column": column, "why": why, "by": by})

    for column, reason in sorted(programs.waived_of(ws, hid).items()):
        put(column, reason, "researcher")
    for column in dag.get("residual_confounders") or []:
        put(column, "a cause the data cannot measure, so the design cannot block it", "code")
    for column in dag.get("barred_confounders") or []:
        put(column, "a measured cause code bars from adjustment", "code")
    for column, reason in plan_left_out(ws, hid).items():
        put(column, reason or "placed before the exposure and not held in the plan", "agent")
    for column in timing.unadjusted_columns(ws, hid):
        put(column, "the method does not adjust for columns", "code")
    return list(found.values())


def plan_left_out(ws: Workspace, hid: str) -> dict[str, str]:
    from logos_experiment_design.tools.lock import left_out  # noqa: PLC0415

    return left_out(ws, hid)


def _adjusted(ws: Workspace, hid: str, held: Mapping[str, Decision]) -> list[dict[str, str]]:
    program = mapping(ws, "programs").get(hid) or {}
    dag = mapping(ws, "dags").get(hid) or {}
    columns = list(dag.get("adjustment_set") or program.get("covariates") or [])
    added = covariates.added_of(ws, hid)
    own = held.get(f"adjustment_set:{hid}")
    return [
        {
            "column": c,
            "why": added.get(c) or (own.reason if own else ""),
            "by": "researcher" if c in added else (own.by if own else "code"),
        }
        for c in columns
    ]


def _sesoi(ws: Workspace, hid: str) -> dict[str, Any]:
    rule = plan_module._rule(ws, hid)  # noqa: SLF001
    if rule is None:
        return {}
    from logos_experiment_design.tools import margin  # noqa: PLC0415

    kind = rule.get("sesoi_source_kind")
    # the record holds the margin on the scale it was given (percentage points of the share of an
    # event), the rule as the test reads it: both are shown, so they are not read as two sizes
    stated = (margin.read(ws, hid) or {}).get("stated")
    return {
        **({"stated": {k: stated[k] for k in ("value", "unit", "event")}} if stated else {}),
        "value": rule.get("sesoi"),
        "unit": rule.get("sesoi_unit") or rule.get("metric"),
        "direction": rule.get("direction"),
        "set_by": rule.get("sesoi_set_by")
        or ("researcher" if kind == "researcher" else ("code" if kind else "agent")),
        "source_kind": kind,
        "source": rule.get("sesoi_reason") or rule.get("sesoi_source"),
    }


def _power(ws: Workspace, hid: str) -> dict[str, Any] | None:
    entry = plan_module.current_diagnosis(ws, hid) or {}
    power = entry.get("power") or {}
    if entry.get("light") or "value" not in power:
        return None
    return {"value": power["value"], "mcse": power.get("mcse"), "reps": power.get("reps")}


def _control(ws: Workspace, hid: str) -> dict[str, Any]:
    control = (mapping(ws, "robustness").get(hid) or {}).get("negative_control") or {}
    if control.get("variable"):
        return {"variable": control["variable"], "reason": control.get("reason", "")}
    if control.get("none_reason"):
        return {"variable": None, "reason": control["none_reason"]}
    return {}


def _forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    return [
        {
            "name": f["name"],
            "purpose": f.get("purpose"),
            "change": f.get("change"),
            "reason": (choices.fork_choices(ws, hid).get(f["name"]) or {}).get("reason")
            or f.get("reason")
            or "",
            "family": getattr(f.get("program"), "family", None),
        }
        for f in plan_module.robustness_forks(ws, hid)
    ]


def _levels_used(program: Mapping[str, Any]) -> list[str] | None:
    """Every level of the exposure the analysis reads, lowest first when it reads a score per
    step; None when the program names no more than the contrast."""
    exposure = (program.get("exposure") or [None])[0]
    for t in program.get("transforms") or []:
        if t["kind"] == "scale_mean" and t["variables"] == [exposure] and t.get("scores"):
            return [k for k, _ in sorted(t["scores"].items(), key=lambda kv: kv[1])]
    for f in program.get("population") or []:
        if f.get("variable") == exposure and f.get("levels"):
            return [str(x) for x in f["levels"]]
    return None


def _exposure(ws: Workspace, hid: str, held: Mapping[str, Decision]) -> dict[str, Any]:
    program = mapping(ws, "programs").get(hid) or {}
    estimand = mapping(ws, "estimands").get(hid) or {}
    form = held.get(f"exposure_form:{hid}")
    contrast = (estimand.get("exposure") or {}).get("contrast")
    return {
        "variable": (estimand.get("exposure") or {}).get("variable"),
        "form": form.value if form else None,
        "measure": _levels_used(program) or contrast,
        "order": program.get("levels") or program.get("order") or contrast,
        "reference_level": program.get("reference_level"),
    }


def _hypothesis(
    ws: Workspace, h: Mapping[str, Any], held: Mapping[str, Decision], ids: Sequence[str]
) -> Hypothesis:
    hid = h["id"]
    estimand = mapping(ws, "estimands").get(hid) or {}
    program = mapping(ws, "programs").get(hid) or {}
    family = held.get(f"family:{hid}")
    analysis = held.get(f"analysis:{hid}")
    return Hypothesis(
        id=hid,
        primary=bool(h.get("primary")),
        claim=str(h.get("statement") or ""),
        claim_type=str(h.get("claim_type") or ""),
        estimand={
            "exposure": (estimand.get("exposure") or {}).get("variable"),
            "outcome": (estimand.get("outcome") or {}).get("variable"),
            "effect_measure": estimand.get("effect_measure"),
            "summary_measure": estimand.get("summary_measure"),
            "population": estimand.get("population"),
        },
        method={
            "family": (family.value if family else None) or program.get("family"),
            "contrast": ((analysis.value or {}).get("contrast") if analysis else None),
            "program_sha256": ((analysis.value or {}).get("program_sha256") if analysis else None),
        },
        exposure=_exposure(ws, hid, held),
        adjusted_for=_adjusted(ws, hid, held),
        not_adjusted_for=_not_adjusted(ws, hid),
        forks=_forks(ws, hid),
        sesoi=_sesoi(ws, hid),
        power=_power(ws, hid),
        negative_control=_control(ws, hid),
        exploration_estimates=_estimates(ws, hid),
        decision_ids=list(ids),
    )


def _uncertainties(ws: Workspace) -> list[Uncertainty]:
    """The gaps, the open review findings and the questions the plan answers differently from how
    they were asked, each with what the agent built for it."""
    forks = {h["id"]: [f["name"] for f in _forks(ws, h["id"])] for h in hypotheses_of(ws)}
    found: list[Uncertainty] = []
    for gap in workbench.gaps_of(ws):
        hid = str(gap["field"]).split(".")[0]
        plan = ", ".join(forks.get(hid) or [])
        found.append(
            Uncertainty(
                id=f"gap:{gap['kind']}:{gap['field']}",
                kind=gap["kind"],
                subject=hid if hid in forks else "",
                text=workbench.gap_text(gap),
                plan=f"comparison designs: {plan}" if plan else "",
            )
        )
    for i, text in enumerate(bank_design.question_gaps(ws) + bank_design.threat_gaps(ws), 1):
        found.append(Uncertainty(id=f"limit:{i}", kind="limit", text=text))
    answers = {
        c.id: c.answer for r in ledger.records(ws) for c in r.challenges if c.state != "open"
    }
    for finding in risks.open_findings(ws):
        found.append(
            Uncertainty(
                id=f"finding:{finding['anchor']}",
                kind="review_finding",
                subject=str(finding["anchor"]),
                text=str(finding["failure_scenario"]),
                plan=answers.get(str(finding.get("challenge") or ""), ""),
            )
        )
    return found


def keep_baseline(ws: Workspace) -> None:
    """Keep the records of the plan as the researcher saw them, once, before their first edit
    since the last lock; ``changes`` shows what the agent's rebuild did against them."""
    with ws.exclusive():
        if ws.get(BASELINE) is None:
            ws.put(BASELINE, _snapshot(ws), Actor.code)


def clear_baseline(ws: Workspace) -> None:
    """The plan was locked: the next edit starts from the locked plan."""
    if ws.get(BASELINE) is not None:
        ws.put(BASELINE, None, Actor.code)


def _snapshot(ws: Workspace) -> dict[str, dict[str, Any]]:
    return {
        r["id"]: {k: r[k] for k in ("value", "by", "reason")} for r in ledger.plan_records(ws, ())
    }


def _changes(ws: Workspace) -> list[dict[str, Any]]:
    """What differs between the plan the researcher saw before editing and now, by id. A part
    chosen again is a new record with a new id, so it shows as the old one removed and the new one
    added, with the same kind and subject."""
    before = ws.get(BASELINE)
    if before is None:
        return []
    now = _snapshot(ws)
    found = []
    for rid in sorted({*before, *now}):
        was, is_ = before.get(rid), now.get(rid)
        if was == is_:
            continue
        found.append(
            {
                "id": rid,
                "change": "added" if was is None else "removed" if is_ is None else "changed",
                "before": was,
                "after": is_,
            }
        )
    return found


def _pending(ws: Workspace) -> list[dict[str, str]]:
    return [
        {"id": rid, "words": said["words"]}
        for rid, said in sorted((ws.get(ledger.OBJECTIONS) or {}).items())
    ]


def _summary(ws: Workspace, hypotheses: Sequence[Hypothesis], reading: str) -> Summary:
    from logos_experiment_design.tools.bank_design import STUDY_QUESTION  # noqa: PLC0415

    primary = next((h for h in hypotheses if h.primary), hypotheses[0] if hypotheses else None)
    sets = {h["id"]: h for h in hypotheses_of(ws)}
    return Summary(
        question=str((mapping(ws, STUDY_QUESTION).get("text")) or "").strip(),
        agent_reading=reading.strip(),
        primary=({"id": primary.id, "claim": primary.claim} if primary else {}),
        support=(
            {
                "direction": primary.sesoi.get("direction"),
                "margin": primary.sesoi.get("value"),
                "unit": primary.sesoi.get("unit"),
            }
            if primary and primary.sesoi
            else {}
        ),
        refutation=str((sets.get(primary.id) or {}).get("falsification") or "") if primary else "",
    )


def _scope(ws: Workspace) -> LockScope:
    from logos_experiment_design.tools.lock import _split_words  # noqa: PLC0415

    first = exploring(ws)
    return LockScope(
        round="explore" if first else "confirm",
        fixed=["hypotheses", "methods", "adjustment_columns", "rows_and_split", "decision_rules"],
        open=["exploration_directions"] if first else [],
        rows=_split_words(ws),
    )


def build(ws: Workspace, reading: str = "") -> PlanReview:
    """The plan as the researcher is asked to lock it."""
    decisions = _decisions(ws)
    held = {d.id.rsplit("#", 1)[0]: d for d in decisions}
    hypotheses = [
        _hypothesis(ws, h, held, [d.id for d in decisions if d.subject == h["id"]])
        for h in hypotheses_of(ws)
    ]
    return PlanReview(
        language=ws.ctx.language,
        summary=_summary(ws, hypotheses, reading),
        hypotheses=hypotheses,
        decisions=decisions,
        uncertainties=_uncertainties(ws),
        lock_scope=_scope(ws),
        changes=_changes(ws),
        pending_edits=_pending(ws),
    )


def _value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, dict | list):
        import json  # noqa: PLC0415

        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _num(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, int | float) else "-"


def _hypothesis_lines(h: Mapping[str, Any], lang: str) -> list[str]:
    estimand, exposure, method = h["estimand"], h["exposure"], h["method"]
    lines = [
        say(
            "hypothesis",
            lang,
            hid=h["id"],
            primary=say("primary_tag", lang) if h["primary"] else "",
            claim=h["claim"],
        ),
        say(
            "estimand",
            lang,
            exposure=_value(estimand.get("exposure")),
            outcome=_value(estimand.get("outcome")),
            measure=_value(estimand.get("effect_measure")),
            summary=_value(estimand.get("summary_measure")),
            population=_value(estimand.get("population")),
        ),
        say(
            "method",
            lang,
            family=_value(method.get("family")),
            contrast=_value(method.get("contrast")),
        ),
        say(
            "exposure",
            lang,
            form=_value(exposure.get("form")),
            measure=_value(exposure.get("measure")),
            order=_value(exposure.get("order")),
        ),
    ]
    adjusted = h["adjusted_for"]
    lines.append(
        say(
            "adjusted",
            lang,
            columns=", ".join(a["column"] for a in adjusted) or say("nothing", lang),
        )
    )
    lines += [say("adjusted_reason", lang, reason=a["why"]) for a in adjusted if a["why"]][:1]
    lines += [
        say("not_adjusted", lang, column=n["column"], why=n["why"]) for n in h["not_adjusted_for"]
    ]
    if h["forks"]:
        lines.append(say("forks", lang))
        lines += [
            say("fork", lang, name=f["name"], change=_value(f["change"]), reason=f["reason"])
            for f in h["forks"]
        ]
    else:
        lines.append(say("no_forks", lang))
    sesoi = h["sesoi"]
    if sesoi and sesoi.get("value") is not None:
        lines.append(
            say(
                "margin",
                lang,
                value=_margin_value(sesoi, lang),
                by=sesoi["set_by"],
                reason=_value(sesoi.get("source")),
            )
        )
    else:
        lines.append(say("margin_unset", lang))
    power = h["power"]
    lines.append(
        say("power", lang, value=_num(power["value"]), mcse=_num(power.get("mcse")))
        if power
        else say("power_none", lang)
    )
    control = h["negative_control"]
    if control.get("variable"):
        lines.append(
            say("control", lang, variable=control["variable"], reason=control.get("reason", ""))
        )
    elif control:
        lines.append(say("control_none", lang, reason=control.get("reason", "")))
    else:
        lines.append(say("control_unset", lang))
    estimates = h["exploration_estimates"]
    if not estimates:
        lines.append(say("no_estimate", lang))
    for e in estimates:
        lines.append(
            say(
                "estimate",
                lang,
                covariates=", ".join(e["covariates"]) or say("nothing", lang),
                value=_num(e["estimate"]),
                low=_num(e["ci_low"]),
                high=_num(e["ci_high"]),
                n=e["n_used"] if e["n_used"] is not None else "-",
            )
        )
    return lines


def _margin_value(sesoi: Mapping[str, Any], lang: str) -> str:
    """The margin as the test reads it, in its unit, and as it was stated when code converted it."""
    shown = f"{_value(sesoi['value'])} {sesoi.get('unit') or ''}".strip()
    said = sesoi.get("stated")
    return f"{shown} ({say('margin_stated', lang, **said)})" if said else shown


def text(review: Mapping[str, Any]) -> str:
    """The whole review in the language of the object, from the object alone; no part is cut."""
    lang = review["language"]
    summary = review["summary"]
    lines = [say("title", lang)]
    if summary["question"]:
        lines.append(say("question", lang, text=summary["question"]))
    if summary["agent_reading"]:
        lines.append(say("reading", lang, text=summary["agent_reading"]))
    if summary["primary"]:
        lines.append(
            say("primary", lang, hid=summary["primary"]["id"], claim=summary["primary"]["claim"])
        )
    support = summary["support"]
    if support:
        key = "supports" if support.get("margin") is not None else "supports_no_margin"
        lines.append(
            say(
                key,
                lang,
                direction=_value(support.get("direction")),
                margin=f"{_value(support.get('margin'))} {support.get('unit') or ''}".strip(),
            )
        )
    lines.append(
        say("refutes", lang, text=summary["refutation"])
        if summary["refutation"]
        else say("no_refutation", lang)
    )
    for h in review["hypotheses"]:
        lines += ["", *_hypothesis_lines(h, lang)]
    lines += ["", say("decisions", lang)]
    stated = {
        h["id"]: h["sesoi"]["stated"] for h in review["hypotheses"] if h["sesoi"].get("stated")
    }
    for d in review["decisions"]:
        said = stated.get(d["subject"]) if d["kind"] == MARGIN else None
        lines.append(
            say(
                "decision",
                lang,
                id=d["id"],
                value=say("margin_stated", lang, **said) if said else _value(d["value"]),
                by=d["by"],
                status=d["status"],
                editable=say("editable" if d["editable"] else "not_editable", lang),
                reason=d["reason"],
            )
        )
    if review["uncertainties"]:
        lines += ["", say("uncertainties", lang)]
        for u in review["uncertainties"]:
            lines.append(say("uncertainty", lang, id=u["id"], text=u["text"]))
            lines.append(
                say("plan_for", lang, plan=u["plan"]) if u["plan"] else say("no_plan", lang)
            )
    if review["changes"]:
        lines += ["", say("changes", lang)]
        for c in review["changes"]:
            after, before = c["after"], c["before"]
            if c["change"] == "added":
                lines.append(
                    say(
                        "change_added",
                        lang,
                        id=c["id"],
                        after=_value(after["value"]),
                        by=after["by"],
                    )
                )
            elif c["change"] == "removed":
                lines.append(
                    say("change_removed", lang, id=c["id"], before=_value(before["value"]))
                )
            else:
                lines.append(
                    say(
                        "change",
                        lang,
                        id=c["id"],
                        before=_value(before["value"]),
                        after=_value(after["value"]),
                        by=after["by"],
                    )
                )
    if review["pending_edits"]:
        lines += ["", say("pending", lang)]
        lines += [say("pending_line", lang, **p) for p in review["pending_edits"]]
    scope = review["lock_scope"]
    lines += ["", say("scope", lang)]
    lines.append(
        say("fixed", lang, items=", ".join(say(_FIXED_WORDS[k], lang) for k in scope["fixed"]))
    )
    lines.append(
        say("open", lang, items=", ".join(say("scope_exploration", lang) for _ in scope["open"]))
        if scope["open"]
        else say("open_none", lang)
    )
    lines.append(say("rows", lang, text=scope["rows"]))
    lines.append(say("after", lang))
    lines += ["", say("how", lang)]
    return "\n".join(lines)


_FIXED_WORDS = {
    "hypotheses": "fixed_hypotheses",
    "methods": "fixed_methods",
    "adjustment_columns": "fixed_adjustment",
    "rows_and_split": "fixed_rows",
    "decision_rules": "fixed_rules",
}
