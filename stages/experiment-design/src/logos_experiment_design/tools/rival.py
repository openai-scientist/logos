"""add_rival: a rival explanation of a hypothesis, put into the plan before the lock.

The check and the write are ``logos_engine.rival_records.add``, shared with the hypothesis stage.
The researcher's own rival is the words of a request they made: the agent passes the request's id
and those words, code records them as the researcher's and closes the request. A rival the agent
adds without a request is recorded as the agent's. The plan merges each record into the rivals of
its hypothesis (``plan.rivals_of``). The test that tells it from the hypothesis is a design the
agent makes with set_fork (``rival_tests``); the execution stage reads that locked design. Nothing
here says which rival is right."""

from __future__ import annotations

from functools import partial
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff import RivalKind
from logos_engine import Tool, rival_records
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, current_workspace
from logos_engine.harness.tool_rules import accepted
from pydantic import BaseModel, Field

from logos_experiment_design import ledger
from logos_experiment_design.tools.common import refuse, unknown_hypothesis
from logos_experiment_design.workspace import variables_of

ADD_RIVAL = ActionType(name="experiment_design.add_rival", group=ActionGroup.object_drafting)


class RivalArgs(BaseModel):
    hypothesis_id: str
    kind: str = Field(description=f"One of: {', '.join(k.value for k in RivalKind)}.")
    statement: str = Field(
        min_length=10,
        description="The rival in one plain sentence. For a request of the researcher, words of "
        "the request exactly as typed.",
    )
    columns: list[str] = Field(
        default_factory=list, description="Columns of the table that the rival names."
    )
    request_id: str = Field(
        "",
        description="The id of the researcher's open request this rival answers; the request is "
        "closed with it.",
    )


def _add(ctx: RunContext, args: RivalArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := unknown_hypothesis(ws, args.hypothesis_id):
        return refuse(reason)
    done = rival_records.add(
        ws,
        partial(ledger.write, ws),
        hid=args.hypothesis_id,
        kind=args.kind,
        statement=args.statement,
        columns=args.columns,
        dictionary=variables_of(ws),
        request_id=args.request_id,
        entry=ADD_RIVAL.name,
    )
    if "error" in done:
        return refuse(done["error"])
    return accepted(
        hypothesis_id=args.hypothesis_id,
        rival=done["record"],
        by=done["by"],
        request_closed=done["request_closed"],
        **(
            {"not_recorded_as_researcher": done["not_recorded_as_researcher"]}
            if "not_recorded_as_researcher" in done
            else {}
        ),
        note="the plan lists this rival with who wrote it; set_fork makes the design that tells it "
        "from the hypothesis, or says why none can",
    )


def rival_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "add_rival",
                "Add a rival explanation of one hypothesis to the plan, before the lock: its kind, "
                "its words and the columns of the table it names. When the researcher asked for "
                "it, pass the request's id and their words exactly: it is recorded as theirs and "
                "the request is closed. Without a request it is recorded as yours.",
                RivalArgs,
                _add,
                mutates=True,
            ),
            ADD_RIVAL.name,
        )
    ]
