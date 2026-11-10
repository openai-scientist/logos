"""Accept the fitness verdict. Code computes the verdict, its reasons and the rules that fired;
the call only accepts it, and the level it needs follows the verdict."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import Level
from logos_contract.artifacts import (
    InfoTier,
    Signal,
    SignalKind,
    SignalRefs,
    SignalSeverity,
)
from logos_contract.handoff import Fitness
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    HarnessTool,
    Workspace,
    add_signal,
    answered_by,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_dataset.derived import verdict
from logos_dataset.tools.common import refuse
from logos_dataset.workspace import outcome_column, put

ACCEPT_FITNESS = "dataset.accept_fitness"
_LEVEL = {
    Fitness.fit: None,
    Fitness.fit_with_limits: Level.do_then_review,
    Fitness.not_fit: Level.must_ask,
}


class AcceptArgs(BaseModel):
    note: str = Field("", description="Anything the researcher should read with the verdict.")


def _hint(args: Any) -> Level | None:
    computed = verdict(current_workspace())
    return None if computed is None else _LEVEL[computed[0]]


def _accept_fitness(ctx: RunContext, args: AcceptArgs) -> dict[str, Any]:
    ws = current_workspace()
    computed = verdict(ws)
    if computed is None:
        return refuse(
            "the verdict needs the question map, the split and the source attributes first"
        )
    kind, reasons, rules = computed
    put(
        ws,
        "fitness",
        {
            "verdict": kind.value,
            "reasons": reasons,
            "rules": rules,
            "accepted": True,
            # a fit_with_limits verdict is accepted by the agent and reviewed afterwards
            "accepted_by": answered_by(),
            "note": args.note.strip(),
        },
    )
    if kind is Fitness.not_fit:
        raise_fitness_signal(ws, ctx.engine_key, reasons)
    return {"ok": True, "verdict": kind.value, "reasons": reasons, "rules": rules}


def raise_fitness_signal(ws: Workspace, engine_key: str, reasons: list[str]) -> None:
    outcome = outcome_column(ws)
    add_signal(
        ws,
        Signal(
            kind=SignalKind.dataset_fitness,
            layer="L2",
            severity=SignalSeverity.blocking,
            stage=engine_key,
            refs=SignalRefs(object="fitness", columns=[outcome] if outcome else []),
            info_tier=InfoTier.i0,
            detail="; ".join(reasons),
        ),
    )


def signal_not_fit(ws: Workspace) -> None:
    """Put the ``dataset_fitness`` signal in the ledger when code computes a not_fit verdict,
    whether or not the verdict was accepted. With no verdict yet nothing is raised: the
    snapshot then names the missing inputs."""
    computed = verdict(ws)
    if computed is not None and computed[0] is Fitness.not_fit:
        raise_fitness_signal(ws, ws.ctx.engine_key, computed[1])


def fitness_tools() -> list[HarnessTool]:
    tool = Tool(
        "accept_fitness",
        "Accept the fitness verdict that code computed from the question map, the split, the "
        "source attributes and the plan requirements. Call it when the other items are met. A "
        "verdict of fit_with_limits is reviewed afterwards; not_fit needs the researcher.",
        AcceptArgs,
        _accept_fitness,
        mutates=True,
    )
    return [HarnessTool(tool, ACCEPT_FITNESS, hint=_hint)]
