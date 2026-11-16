"""The family of each hypothesis: the menu code lists, the one model call that picks from it, and
the change of a pick before the lock.

Code lists, for each hypothesis, the registry families its variables fit that code can build a
program for, each with the state of its second path read from the recompute package: ``covered``
when that package recomputes the family, ``computed_once`` when it does not. A family that needs a
choice only the researcher can make (the event level of a binary outcome) or that may not converge
is left off the menu."""

from __future__ import annotations

from typing import Any

from logos_engine import Finish
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.calls import CallSpec, call_blocking
from logos_recompute.core import CLUSTERED_FAMILIES, FAMILIES as RECOMPUTED
from pydantic import BaseModel

from logos_experiment_design import families
from logos_experiment_design.workbench import state
from logos_experiment_design.workspace import hypotheses_of, mapping

COVERED, COMPUTED_ONCE = "covered", "computed_once"
#: Families that need an event level or may fail to converge: the menu leaves them out.
LEFT_OFF = frozenset({"logistic_regression", "fisher_exact", "ordinal_regression", "multinomial_regression"})

CALL = CallSpec(
    name="workbench_family",
    rules=[],
    fallback="code takes the first family of each menu and records the gap family_not_chosen",
    timeout_s=120,
)


class Pick(BaseModel):
    families: dict[str, str]


def second_path_of(family: str) -> str:
    """``covered`` when the recompute package recomputes the family, else ``computed_once``."""
    return COVERED if family in RECOMPUTED or family in CLUSTERED_FAMILIES else COMPUTED_ONCE


def menu(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The families of ``hid`` that code builds a program for. A claim with default covariates is
    offered the families that adjust when any fits. The first family is the one code takes when
    nobody chooses: a family with a covered second path comes before one computed once."""
    offered = []
    for effect_measure, options in (mapping(ws, "measures").get(hid) or {}).items():
        for option in options:
            if option["family"] in LEFT_OFF or effect_measure == "likelihood_ratio":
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
        or next((h for h in hypotheses_of(ws) if h["id"] == hid and h["claim_type"] == "causal"), None)
    )
    if wants_adjustment and any(o["adjusts_for_covariates"] for o in offered):
        offered = [o for o in offered if o["adjusts_for_covariates"]]
    return sorted(offered, key=lambda o: (o["second_path"] != COVERED, o["outcome_transform"] is not None, o["family"]))


def write_menus(ws: Workspace) -> None:
    ws.put(state.MENU, {h["id"]: menu(ws, h["id"]) for h in hypotheses_of(ws)}, Actor.code)


def _schema(menus: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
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
            }
        },
        "required": ["families"],
        "additionalProperties": False,
    }


def _task(ws: Workspace, menus: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "Pick one family for each hypothesis from its menu. Each family shows what its effect "
        "measure means and whether a second, independent path recomputes it (covered) or not "
        "(computed_once: the plan says the number was computed once).",
        "",
    ]
    for h in hypotheses_of(ws):
        lines.append(f"{h['id']}: {h['statement']}")
        lines.append(f"  exposure {', '.join(h['exposure'])}; outcome {', '.join(h['outcome'])}")
        for o in menus[h["id"]]:
            lines.append(f"  - {o['family']}: {o['meaning']}; second path {o['second_path']}")
    return "\n".join(lines)


def _validate(menus: dict[str, list[dict[str, Any]]]):
    def check(raw: dict[str, Any], _trace: Any) -> tuple[Pick | None, list[str]]:
        try:
            pick = Pick.model_validate(raw)
        except ValueError as exc:
            return None, [str(exc).splitlines()[0]]
        problems = [
            f"{hid}: {pick.families.get(hid)!r} is not on its menu ({', '.join(o['family'] for o in options)})"
            for hid, options in menus.items()
            if pick.families.get(hid) not in {o["family"] for o in options}
        ]
        return (None if problems else pick), problems

    return check


def choose(ctx: Any, ws: Workspace, system: str) -> dict[str, str]:
    """The family of every hypothesis that has a menu: the model's pick in one call, else the first
    family of the menu, with the gap ``family_not_chosen``. A hypothesis with an empty menu has no
    family and a gap that says why."""
    menus = {h["id"]: menu(ws, h["id"]) for h in hypotheses_of(ws)}
    ws.put(state.MENU, menus, Actor.code)
    open_ids = {hid: options for hid, options in menus.items() if options}
    for hid in menus.keys() - open_ids.keys():
        state.add_gap(ws, "no_family", hid, f"{hid}: no registry family that code builds fits its variables")
    if not open_ids:
        return {}
    result = call_blocking(
        ctx,
        CALL,
        system=system,
        role="stage",
        task=_task(ws, open_ids),
        finish=Finish(
            Pick,
            lambda output, trace: [],
            validate=_validate(open_ids),
            parameters=_schema(open_ids),
        ),
        repairs=1,
        finish_name="submit_families",
    )
    picked = result.output.families if result is not None and result.output is not None else None
    chosen = {}
    for hid, options in open_ids.items():
        if picked is not None:
            chosen[hid] = picked[hid]
        else:
            chosen[hid] = options[0]["family"]
            state.add_gap(
                ws,
                state.FAMILY_NOT_CHOSEN,
                hid,
                f"{hid}: no family was chosen, so code took {chosen[hid]}, the first of the menu",
            )
    return chosen
