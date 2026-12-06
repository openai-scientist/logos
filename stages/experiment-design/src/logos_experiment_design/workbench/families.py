"""The family of each hypothesis: the menu code lists, the one model call that picks from it, and
the change of a pick before the lock.

Code lists, for each hypothesis, the registry families its variables fit that code can build a
program for, each with the state of its second path read from the recompute package: ``covered``
when that package recomputes the family, ``computed_once`` when it does not. Logistic regression
is on the menu of an outcome with two labels or more: the model names the label that counts as the
event in the same call that picks the family, and code checks that it is one of them. With more
than two labels the program reads the named label against all the others together. A
family that may not converge or whose event code cannot check is left off the menu."""

from __future__ import annotations

from typing import Any

from logos_engine import Finish
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.calls import CallSpec, call_blocking
from pydantic import BaseModel

from logos_experiment_design import families, releases
from logos_experiment_design.families import COMPUTED_ONCE_MEANS, COVERED, second_path_of
from logos_experiment_design.workbench import state
from logos_experiment_design.workbench.gap_words import say
from logos_experiment_design.workspace import hypotheses_of, mapping

#: Families the menu leaves out: they may fail to converge or need a choice code does not check.
LEFT_OFF = frozenset({"fisher_exact", "ordinal_regression", "multinomial_regression"})

CALL = CallSpec(
    name="workbench_family",
    rules=[],
    fallback="code takes the first family of each menu and records the gap family_not_chosen",
    timeout_s=120,
)


class Pick(BaseModel):
    families: dict[str, str]
    events: dict[str, str] = {}
    #: For an outcome of more than two labels, the labels the event is compared with when the
    #: hypothesis compares it with some of them only; left out, all the others together.
    against: dict[str, list[str]] = {}
    #: Why each family fits its hypothesis, one plain sentence each: the plan states it as the
    #: reason of the agent's choice.
    reasons: dict[str, str] = {}


#: The key of the reasons the model gave with its pick, by hypothesis.
REASONS = "family_reasons"
#: The shortest reason that says something.
_SHORTEST_REASON = 20


def against_rest(ws: Workspace, hid: str) -> bool:
    """Whether the outcome of ``hid`` has more than two labels, so a family of an event reads the
    named label against all the others together."""
    return len((ws.get(state.EVENT_OPTIONS) or {}).get(hid) or []) > 2


def event_options(
    ctx: Any, ws: Workspace, *, hypothesis_id: str | None = None
) -> dict[str, list[str]]:
    """The labels of the outcome of each hypothesis whose outcome has two labels or more, the more
    frequent first. With more than two, the label named as the event is read against all the
    others together. A hypothesis whose labels cannot be released, or with one label,
    has no entry, so no family of an event is on its menu."""
    found: dict[str, list[str]] = {}
    for h in hypotheses_of(ws):
        if hypothesis_id is not None and h["id"] != hypothesis_id:
            continue
        measures = mapping(ws, "measures").get(h["id"]) or {}
        offered = {o["family"] for options in measures.values() for o in options}
        if len(h["outcome"]) != 1 or not offered & state.NEEDS_EVENT:
            continue
        outcome = h["outcome"][0]
        if releases.release_missing(ctx, ws, [releases.levels_args(ws, outcome)]):
            continue
        levels = (releases.shown_levels(ws, outcome) or {}).get("levels") or []
        if len(levels) >= 2:
            ordered = sorted(levels, key=lambda x: (-x["count"], str(x["label"])))
            found[h["id"]] = [str(x["label"]) for x in ordered]
    return found


def event_choice(
    ws: Workspace, hid: str, labels: list[str], named: str | None = None
) -> str | None:
    """Keep a named label, or default to the rarer of two with a visible gap. Never guess among
    several labels."""
    if named in labels:
        return named
    if len(labels) > 2:
        state.add_gap(
            ws,
            state.EVENT_NOT_CHOSEN,
            hid,
            say("event_not_chosen_many", hid=hid, labels=", ".join(map(repr, labels))),
        )
        return None
    chosen = labels[-1]
    state.add_gap(
        ws,
        state.EVENT_NOT_CHOSEN,
        hid,
        say("event_not_chosen", hid=hid, event=repr(chosen)),
    )
    return chosen


def menu(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The families of ``hid`` that code builds a program for. A claim with default covariates is
    offered the families that adjust when any fits. The first family is the one code takes when
    nobody chooses: a family with a covered second path comes before one computed once."""
    offered = []
    for effect_measure, options in (mapping(ws, "measures").get(hid) or {}).items():
        for option in options:
            if option["family"] in LEFT_OFF or effect_measure == "likelihood_ratio":
                continue
            if option["family"] in state.NEEDS_EVENT and hid not in (
                ws.get(state.EVENT_OPTIONS) or {}
            ):
                continue
            offered.append(
                {
                    "family": option["family"],
                    "effect_measure": effect_measure,
                    "adjusts_for_covariates": option["adjusts_for_covariates"],
                    "outcome_transform": option["outcome_transform"],
                    "second_path": second_path_of(option["family"]),
                    "meaning": families.metric_words(option["family"]),
                }
            )
    wants_adjustment = bool(
        (mapping(ws, "default_covariates").get(hid) or {}).get("chosen")
        or next(
            (h for h in hypotheses_of(ws) if h["id"] == hid and h["claim_type"] == "causal"), None
        )
    )
    if wants_adjustment and any(o["adjusts_for_covariates"] for o in offered):
        offered = [o for o in offered if o["adjusts_for_covariates"]]
    return sorted(
        offered,
        key=lambda o: (
            o["second_path"] != COVERED,
            o["outcome_transform"] is not None,
            o["family"],
        ),
    )


def _schema(menus: dict[str, list[dict[str, Any]]], events: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "families": {
                "type": "object",
                "properties": {
                    hid: {"type": "string", "enum": [o["family"] for o in options]}
                    for hid, options in menus.items()
                },
                "required": list(menus),
                "additionalProperties": False,
            },
            "events": {
                "type": "object",
                "properties": {
                    hid: {"type": "string", "enum": labels} for hid, labels in events.items()
                },
                "required": list(events),
                "additionalProperties": False,
            },
            "against": {
                "type": "object",
                "properties": {
                    hid: {
                        "type": "array",
                        "items": {"type": "string", "enum": labels},
                        "minItems": 1,
                        "uniqueItems": True,
                    }
                    for hid, labels in events.items()
                    if len(labels) > 2
                },
                "additionalProperties": False,
            },
            "reasons": {
                "type": "object",
                "properties": {
                    hid: {"type": "string", "minLength": _SHORTEST_REASON} for hid in menus
                },
                "required": list(menus),
                "additionalProperties": False,
            },
        },
        "required": ["families", "events", "reasons"],
        "additionalProperties": False,
    }


def _task(
    ws: Workspace, menus: dict[str, list[dict[str, Any]]], events: dict[str, list[str]]
) -> str:
    lines = [
        "Pick one family for each hypothesis from its menu. Each family shows what its effect "
        "measure means and whether a second, independent path recomputes it (covered) or not "
        f"(computed_once: {COMPUTED_ONCE_MEANS}). Prefer a covered family that answers the "
        "question. Use the quantity in the question to choose: a correlation measures a crude "
        "association, while a change per unit or a comparison that separates rival explanations "
        "needs a family that estimates that contrast and can adjust for the relevant columns. "
        "In 'reasons', say for each hypothesis in one plain sentence why its family fits the "
        "question; the researcher reads it in the plan.",
        "",
    ]
    for h in hypotheses_of(ws):
        if h["id"] not in menus:  # a hypothesis with no family that fits has nothing to pick
            continue
        lines.append(f"{h['id']}: {h['statement']}")
        lines.append(f"  exposure {', '.join(h['exposure'])}; outcome {', '.join(h['outcome'])}")
        lines.append(f"  claim type: {h['claim_type']}")
        for rival in (h.get("inquiry") or {}).get("rivals") or []:
            if rival.get("statement"):
                lines.append(f"  rival: {rival['statement']}")
        for o in menus[h["id"]]:
            lines.append(f"  - {o['family']}: {o['meaning']}; second path {o['second_path']}")
        if h["id"] in events and len(events[h["id"]]) > 2:
            labels = ", ".join(repr(label) for label in events[h["id"]])
            lines.append(
                f"  the outcome has {len(events[h['id']])} labels, {labels}: name in 'events' the "
                "one the hypothesis speaks of; a family of an event compares it with all the other "
                "labels together, unless you name in 'against' the labels the hypothesis compares "
                "it with (read the statement: 'A rather than B' compares A with B only). Rows of a "
                "label in neither are then left out of the comparison, and the plan says so"
            )
        elif h["id"] in events:
            labels = " or ".join(repr(label) for label in events[h["id"]])
            lines.append(
                f"  the outcome has two labels, {labels}: name in 'events' the one that counts as "
                "the event the hypothesis speaks of, whatever family you pick"
            )
        if h["id"] in events:
            lines += _event_grounds(h)
    return "\n".join(lines)


def _event_grounds(h: dict[str, Any]) -> list[str]:
    """What the hypothesis says of its outcome, in the words the hypothesis stage kept: a statement
    may name only the column ("lower outcome"), so the label it speaks of is read from these."""
    draft = h.get("draft_estimand") or {}
    parts = str(h.get("claim_key") or "").split("|")
    concept = parts[1].replace("_", " ") if len(parts) == 3 else ""
    found = [
        f"  {name}: {text}"
        for name, text in (
            ("the outcome the hypothesis speaks of", concept),
            ("its outcome in the draft estimand", draft.get("outcome")),
            ("the researcher's question", draft.get("student_quote")),
            ("its expected sign", h.get("prediction")),
        )
        if text
    ]
    if found:
        found.append(
            "  the sign of the effect is read against the label you name, so name the label the "
            "hypothesis's direction speaks of"
        )
    return found


def _validate(menus: dict[str, list[dict[str, Any]]], events: dict[str, list[str]]):
    def check(raw: dict[str, Any], _trace: Any) -> tuple[Pick | None, list[str]]:
        try:
            pick = Pick.model_validate(raw)
        except ValueError as exc:
            return None, [str(exc).splitlines()[0]]
        problems = [
            f"{hid}: {pick.families.get(hid)!r} is not on its menu "
            f"({', '.join(o['family'] for o in options)})"
            for hid, options in menus.items()
            if pick.families.get(hid) not in {o["family"] for o in options}
        ]
        problems += [
            f"{hid}: the event {pick.events.get(hid)!r} is not a label of its outcome "
            f"({', '.join(labels)})"
            for hid, labels in events.items()
            if pick.events.get(hid) not in labels
        ]
        problems += [
            f"{hid}: 'against' names labels of the outcome other than the event "
            f"({', '.join(x for x in events.get(hid, []) if x != pick.events.get(hid))})"
            for hid, named in pick.against.items()
            if hid not in events
            or not named
            or pick.events.get(hid) in named
            or not set(named) <= set(events[hid])
        ]
        problems += [
            f"{hid}: give in 'reasons' one plain sentence of why this family fits the question"
            for hid in menus
            if len((pick.reasons.get(hid) or "").strip()) < _SHORTEST_REASON
        ]
        return (None if problems else pick), problems

    return check


def choose(ctx: Any, ws: Workspace, system: str) -> dict[str, str]:
    """The family of every hypothesis that has a menu: the model's pick in one call, else the first
    family of the menu, with the gap ``family_not_chosen``. A hypothesis with an empty menu has no
    family and a gap that says why. The same call names the event of each outcome with two labels;
    without an answer code takes the less frequent label, with the gap
    ``event_level_not_chosen``."""
    ws.put(state.EVENT_OPTIONS, event_options(ctx, ws), Actor.code)
    menus = {h["id"]: menu(ws, h["id"]) for h in hypotheses_of(ws)}
    ws.put(state.MENU, menus, Actor.code)
    open_ids = {hid: options for hid, options in menus.items() if options}
    for hid in menus.keys() - open_ids.keys():
        state.add_gap(ws, "no_family", hid, say("no_family", hid=hid))
    if not open_ids:
        return {}
    options = ws.get(state.EVENT_OPTIONS) or {}
    events = {hid: labels for hid, labels in options.items() if hid in open_ids}
    result = call_blocking(
        ctx,
        CALL,
        system=system,
        role="stage",
        task=_task(ws, open_ids, events),
        finish=Finish(
            Pick,
            lambda output, trace: [],
            validate=_validate(open_ids, events),
            parameters=_schema(open_ids, events),
        ),
        repairs=1,
        finish_name="submit_families",
    )
    output = result.output if result is not None else None
    picked = output.families if output is not None else None
    reasons = {k: v.strip() for k, v in (output.reasons if output is not None else {}).items()}
    ws.put(REASONS, reasons, Actor.code)
    named: dict[str, str] = {}
    for hid, labels in events.items():
        said = output.events.get(hid) if output is not None else None
        if (chosen_event := event_choice(ws, hid, labels, said)) is not None:
            named[hid] = chosen_event
    ws.put(state.EVENTS, named, Actor.code)
    # the labels each event is compared with; all the others together when they are all named
    said_against = output.against if output is not None else {}
    ws.put(
        state.AGAINST,
        {
            hid: list(labels)
            for hid, labels in said_against.items()
            if hid in named and set(labels) < set(events[hid]) - {named[hid]}
        },
        Actor.code,
    )
    chosen = {}
    for hid, options in open_ids.items():
        if hid in events and hid not in named:
            options = [o for o in options if o["family"] not in state.NEEDS_EVENT]
            if not options:
                state.add_gap(ws, "no_family", hid, say("no_family", hid=hid))
                continue
        if picked is not None and picked.get(hid) in {o["family"] for o in options}:
            chosen[hid] = picked[hid]
        else:
            chosen[hid] = options[0]["family"]
            state.add_gap(
                ws,
                state.FAMILY_NOT_CHOSEN,
                hid,
                say("family_not_chosen", hid=hid, family=chosen[hid]),
            )
    return chosen
