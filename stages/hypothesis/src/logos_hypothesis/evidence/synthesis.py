"""The synthesis of the effect sizes of a cell: the agent says which studies are alike enough to
pool and why; code puts their effects on one scale and computes the random-effects pool with its
heterogeneity.

The agent decides whether to pool, on which scale and which results; it never writes a number. Code
reads each result's value and interval from the card, says which cannot be put on the scale and
why, and, when two or more can, pools them (DerSimonian-Laird) and reports the between-study
variance, I-squared, Cochran's Q and the prediction interval beside the estimate. A cell the agent
chose not to pool, or whose results cannot be pooled, is recorded with the reason: "not pooled" is
a stated result, never a silent gap."""

from __future__ import annotations

import json
from typing import Any, Literal

from logos_analysis import meta
from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.ask_text import agent_text_problems, citable_ids
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis.evidence.concept import CONCEPT_MATCH
from logos_hypothesis.evidence.evidence_map import refuted_effects, set_aside_cards

SYNTHESISE = ActionType(name="hypothesis.synthesise_effects", group=ActionGroup.content_judgment)
#: The workspace object: one entry per cell the agent decided on.
OBJECT = "syntheses"
#: How a reported interval is read, stated with every synthesis.
INTERVAL_BASIS = "a confidence interval is read as 95% unless the study states its level"
#: The pooled k below which the between-study variance is too uncertain to rely on.
SMALL_K = 3
_REASON_CHARS = 600
_HELD = ("cards", "evidence_map", "protocol", "appraisals")
_ROUND = 6


class Study(BaseModel):
    card_id: str
    effect: int = Field(ge=1, description="The position of the result in the card, from 1.")
    reverse: bool = Field(
        False,
        description="Read the result the other way round (1/OR, minus d) because its outcome "
        "is worded in the opposite orientation to the others.",
    )
    ci_level: float | None = Field(
        None,
        gt=0,
        lt=1,
        description="The confidence level of the result's interval when the paper states one "
        "other than 95% (0.9 for a 90% interval); leave empty when it states none.",
    )


class SynthesiseArgs(BaseModel):
    exposure: str = Field(description="The key of the exposure concept of the cell.")
    outcome: str = Field(description="The key of the outcome concept of the cell.")
    decision: Literal["pool", "not_pool"] = Field(
        description="pool when the studies ask the same question of similar people and measures "
        "closely enough that one average means something; not_pool otherwise."
    )
    reason: str = Field(
        min_length=10,
        description="Why the studies are or are not alike enough to pool: the populations, the "
        "exposure and outcome as measured, the designs. Plain sentences, no number.",
    )
    scale: meta.Scale | None = Field(
        None,
        description="With pool: log_ratio for odds, risk or hazard ratios, smd for standardised "
        "mean differences, fisher_z for correlations, difference for raw differences in one unit.",
    )
    studies: list[Study] = Field(
        default_factory=list,
        description="With pool: the results to pool, at most one per study.",
    )


def _cell(ws: Workspace, exposure: str, outcome: str) -> dict[str, Any] | None:
    return next(
        (
            c
            for c in (ws.get("evidence_map") or {}).get("cells") or []
            if (c["exposure"], c["outcome"]) == (exposure, outcome)
        ),
        None,
    )


def _effects_of(
    ws: Workspace, exposure: str, outcome: str
) -> dict[tuple[str, int], dict[str, Any]]:
    """The effects of the pair that the map places (not refuted by a check), by card id and
    position."""
    refuted = refuted_effects(ws.get("quote_support"), ws.get(CONCEPT_MATCH))
    aside = set_aside_cards(ws)
    return {
        (card["card_id"], n): effect
        for card in ws.get("cards") or []
        if card["card_id"] not in aside
        for n, effect in enumerate(card.get("effects") or [], start=1)
        if (effect["exposure"], effect["outcome"]) == (exposure, outcome)
        and (card["card_id"], n) not in refuted
    }


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), _ROUND)


def _pooled(scale: meta.Scale, found: meta.Pooled) -> dict[str, Any]:
    """The pool on the reported scale, with the heterogeneity that always goes with it."""
    back = meta.from_scale
    both = found.prediction_low is not None and found.prediction_high is not None
    return {
        "k": found.k,
        "estimate": _round(back(scale, found.estimate)),
        "ci_low": _round(back(scale, found.ci_low)),
        "ci_high": _round(back(scale, found.ci_high)),
        "on_scale": {"estimate": _round(found.estimate), "se": _round(found.se)},
        "tau2": _round(found.tau2),
        "i2": _round(found.i2),
        "q": _round(found.q),
        "q_df": found.q_df,
        "q_p": _round(found.q_p),
        "prediction_low": _round(back(scale, found.prediction_low)) if both else None,
        "prediction_high": _round(back(scale, found.prediction_high)) if both else None,
    }


def _refusal(ws: Workspace, args: SynthesiseArgs) -> str | None:
    if _cell(ws, args.exposure, args.outcome) is None:
        return f"{args.exposure} x {args.outcome} is not a cell of the evidence map"
    reason = args.reason.strip()
    if len(reason) > _REASON_CHARS:
        return f"the reason is longer than {_REASON_CHARS} characters; say it shorter"
    held = [json.dumps(ws.get(k), ensure_ascii=False, default=str) for k in _HELD]
    found = agent_text_problems(
        [reason], held, language=getattr(ws.ctx, "language", None), cite_ids=citable_ids(ws)
    )
    if found:
        return "; ".join(found)
    if args.decision == "not_pool":
        return None
    if args.scale is None:
        return "name the scale of the pool: " + ", ".join(meta.SCALES)
    if len(args.studies) < 2:
        return "a pool needs at least two studies; name them, or decide not_pool and say why"
    known = _effects_of(ws, args.exposure, args.outcome)
    problems = [
        f"{s.card_id} result {s.effect} is no result of {args.exposure} x {args.outcome} on the "
        "map (it does not exist, is of another pair, or a check refuted it)"
        for s in args.studies
        if (s.card_id, s.effect) not in known
    ]
    cards = [s.card_id for s in args.studies]
    record_of = {c["card_id"]: c.get("record_id") for c in ws.get("cards") or []}
    records = [record_of.get(c) for c in cards]
    if same := sorted({str(r) for r in records if r is not None and records.count(r) > 1}):
        problems.append(
            f"one result per study: cards of the same paper ({', '.join(same)}) would count it "
            "twice"
        )
    if twice := sorted({c for c in cards if cards.count(c) > 1}):
        problems.append(f"one result per study: {', '.join(twice)} is named more than once")
    return "; ".join(problems) or None


def _warnings(studies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What the pooled studies differ in or lack, as data: shown beside the pool, never a block."""
    found: list[dict[str, Any]] = []
    for kind, field in (("mixed_measure", "measure"), ("mixed_unit", "unit")):
        values = sorted({str(s[field]) for s in studies if s.get(field) is not None})
        if len(values) > 1:
            found.append({"kind": kind, "values": values})
    if assumed := [s["card_id"] for s in studies if s["ci_level_assumed"]]:
        found.append({"kind": "ci_level_assumed_95", "card_ids": assumed})
    if len(studies) < SMALL_K:
        found.append({"kind": "small_k", "k": len(studies)})
    return found


def _entry(ws: Workspace, args: SynthesiseArgs) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": f"syn-{args.exposure}-{args.outcome}",
        "exposure": args.exposure,
        "outcome": args.outcome,
        "by": "agent",
        "reason": args.reason.strip(),
        "interval_basis": INTERVAL_BASIS,
        "scale": args.scale if args.decision == "pool" else None,
        "studies": [],
        "excluded": [],
        "pooled": None,
    }
    if args.decision == "not_pool":
        entry["decision"] = "not_pooled"
        entry["not_pooled_because"] = f"agent: {entry['reason']}"
        return entry
    assert args.scale is not None  # the refusal asks for it first
    known = _effects_of(ws, args.exposure, args.outcome)
    usable: list[meta.OnScale] = []
    for s in args.studies:
        effect = known[(s.card_id, s.effect)]
        shown = {
            "card_id": s.card_id,
            "effect": s.effect,
            "measure": effect["measure"],
            "unit": effect.get("unit"),
            "value": effect.get("value"),
            "ci_low": effect.get("ci_low"),
            "ci_high": effect.get("ci_high"),
            "reverse": s.reverse,
            "ci_level": s.ci_level if s.ci_level is not None else 0.95,
            "ci_level_assumed": s.ci_level is None,
        }
        got = meta.to_scale(
            args.scale,
            effect.get("value"),
            effect.get("ci_low"),
            effect.get("ci_high"),
            reverse=s.reverse,
            level=shown["ci_level"],
        )
        if isinstance(got, str):
            entry["excluded"].append({**shown, "reason": got})
            continue
        usable.append(got)
        entry["studies"].append({**shown, "y": _round(got.y), "se": _round(got.se)})
    if len(usable) < 2:
        why = "; ".join(f"{e['card_id']}: {e['reason']}" for e in entry["excluded"])
        entry["decision"] = "not_pooled"
        entry["not_pooled_because"] = f"code: fewer than two results can be put on {args.scale}"
        entry["not_pooled_because"] += f" ({why})" if why else ""
        return entry
    entry["decision"] = "pooled"
    entry["warnings"] = _warnings(entry["studies"])
    entry["pooled"] = _pooled(args.scale, meta.pool(usable))
    return entry


def _synthesise(ctx: RunContext, args: SynthesiseArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get("evidence_map") is None:
        return {"error": "the evidence map is not built, so there is no cell to synthesise"}
    if problem := _refusal(ws, args):
        return {"error": problem}
    entry = _entry(ws, args)
    held = [e for e in ws.get(OBJECT) or [] if e["id"] != entry["id"]]
    ws.put(OBJECT, [*held, entry], Actor.agent)
    return {"ok": True, **entry}


def summary_of(ws: Workspace, exposure: str, outcome: str) -> dict[str, Any] | None:
    """What the agent decided for the cell, short enough to sit beside a hypothesis: the id of
    the full entry, the decision, and for a pool its estimate and heterogeneity; None when the
    cell has no entry."""
    entry = next(
        (e for e in ws.get(OBJECT) or [] if (e["exposure"], e["outcome"]) == (exposure, outcome)),
        None,
    )
    if entry is None:
        return None
    keep = ("k", "estimate", "ci_low", "ci_high", "tau2", "i2", "prediction_low", "prediction_high")
    pooled = entry["pooled"] or {}
    return {
        "id": entry["id"],
        "decision": entry["decision"],
        "scale": entry["scale"],
        **{k: pooled[k] for k in keep if k in pooled},
        **({"not_pooled_because": entry["not_pooled_because"]} if not pooled else {}),
    }


def open_cells(ws: Workspace) -> list[str]:
    """The cells with at least two placed results that each give a value and an interval, from
    different studies, and no decision on pooling: a count, not a verdict."""
    decided = {(e["exposure"], e["outcome"]) for e in ws.get(OBJECT) or []}
    found = []
    for cell in (ws.get("evidence_map") or {}).get("cells") or []:
        pair = (cell["exposure"], cell["outcome"])
        if pair in decided:
            continue
        sized = {
            card_id
            for (card_id, _), e in _effects_of(ws, *pair).items()
            if None not in (e.get("value"), e.get("ci_low"), e.get("ci_high"))
        }
        if len(sized) >= 2:
            found.append(f"{pair[0]} x {pair[1]}")
    return found


def synthesis_gaps(ws: Workspace) -> list[str]:
    if cells := open_cells(ws):
        return [
            "synthesis: "
            + ", ".join(cells)
            + " hold two or more results with an interval and no decision to pool or not"
        ]
    return []


def synthesis_tools() -> list[HarnessTool]:
    tool = Tool(
        "synthesise_effects",
        "Decide whether the effect sizes of one cell of the evidence map can be pooled, and give "
        "the reason. To pool, name the scale (log_ratio, smd, fisher_z or difference) and at "
        "most one result per study, as card id and the position of the result in the card. Code "
        "puts each result on the scale from its value and interval, tells you which cannot go "
        "there and why, and computes the random-effects pool with the between-study variance, "
        "I-squared, Q and the prediction interval; read the heterogeneity before you rely on the "
        "average. Pool only studies that ask the same question; ratios of different kinds, or "
        "results about different people or measures, are not alike. Choose not_pool and say why "
        "when they are not. A cell written again replaces its entry. You never write a number.",
        SynthesiseArgs,
        _synthesise,
        mutates=True,
    )
    return [HarnessTool(tool, SYNTHESISE.name)]
