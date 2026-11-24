"""add_rival: a rival explanation the student asks for, or the agent adds, beside the ones the
review named.

The check and the write are ``logos_engine.rival_records.add``, shared with the design stage. With
a ``request_id`` the statement is words of the researcher's open request, recorded as theirs, and
the request is closed; without one the rival is the agent's. The record is a decision of kind
``rival`` that the hand-off carries and the design stage merges into the plan's rivals."""

from __future__ import annotations

from functools import partial
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff import RivalKind
from logos_contract.handoff_dataset import Timeline
from logos_engine import Tool, rival_records
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace, requests
from pydantic import BaseModel, Field

from logos_hypothesis import ledger, snapshot_view
from logos_hypothesis.evidence import rivals
from logos_hypothesis.hypotheses import SAME_PAIR, _hypotheses

ADD_RIVAL = ActionType(name="hypothesis.add_rival", group=ActionGroup.object_drafting)
TOOL = "add_rival"


class RivalArgs(BaseModel):
    hypothesis_id: str
    kind: str = Field(description=f"One of: {', '.join(k.value for k in RivalKind)}.")
    statement: str = Field(
        min_length=10,
        description="The rival in one plain sentence. For a request of the researcher, words of "
        "the request exactly as typed.",
    )
    columns: list[str] = Field(
        default_factory=list, description="Columns of the dictionary that the rival names."
    )
    request_id: str = Field(
        "",
        description="The id of the researcher's open request this rival answers; the request is "
        "closed with it.",
    )
    observable: str = Field(
        "",
        description="What this rival predicts we would see in the data that the hypothesis does "
        "not, in one plain sentence.",
    )


def _write(ws: Workspace, **fields: Any) -> Any:
    """The record in force after writing, or None when the writer refused it."""
    if ledger.note(ws, **fields) is not None:
        return None
    return ledger.in_force(ledger.held(ws), fields["kind"], fields["subject"])


def _tell_same_pair(ctx: RunContext, ws: Workspace, args: RivalArgs) -> None:
    """When the request asked for a hypothesis that was refused for sharing the pair of
    ``args.hypothesis_id``, say in one decided line that it is kept as that hypothesis's rival,
    and how the table tells the two apart (code's own word)."""
    same = (ws.get(SAME_PAIR) or {}).get(args.request_id)
    if not same or same["hypothesis"] != args.hypothesis_id:
        return
    h = next(h for h in _hypotheses(ws) if h["id"] == args.hypothesis_id)
    snapshot = ws.get("snapshot") or {}
    rival = {"kind": args.kind, "columns": list(dict.fromkeys(args.columns)), "card_ids": []}
    _, how = rivals.distinguish(
        rival,
        h,
        Timeline.of_snapshot(snapshot),
        snapshot_view.dictionary(snapshot),
    )
    ws.note_decided(rival_records.same_pair_line(same["label"], same["pair"], h["id"], how))


def _asks_a_hypothesis(ws: Workspace, request_id: str) -> bool:
    """Whether the open request ``request_id`` is bound to a hypothesis and no proposal of it was
    refused for sharing the columns of an earlier claim: a hypothesis the researcher asked for
    stays one, and is a rival only when the pair is already claimed."""
    request = next((r for r in requests.open_of(ws) if r["id"] == request_id), None)
    asks = any(b.get("kind") == "hypothesis" for b in (request or {}).get("binds") or [])
    return asks and request_id not in (ws.get(SAME_PAIR) or {})


def _add(ctx: RunContext, args: RivalArgs) -> dict[str, Any]:
    ws = current_workspace()
    ids = [h["id"] for h in _hypotheses(ws)]
    if args.hypothesis_id not in ids:
        return {"error": f"{args.hypothesis_id} is not a hypothesis; the hypotheses are {ids}"}
    if args.request_id and _asks_a_hypothesis(ws, args.request_id):
        return {
            "error": f"request {args.request_id} asks for a hypothesis, not a rival: call "
            "propose_hypothesis with this request_id. If it refuses for the columns of an earlier "
            "claim of the researcher, add the rival then"
        }
    done = rival_records.add(
        ws,
        partial(_write, ws),
        hid=args.hypothesis_id,
        kind=args.kind,
        statement=args.statement,
        columns=args.columns,
        dictionary=snapshot_view.dictionary(ws.get("snapshot") or {}),
        request_id=args.request_id,
        observable=args.observable,
        entry=ADD_RIVAL.name,
    )
    if "error" in done:
        return {"error": done["error"]}
    _tell_same_pair(ctx, ws, args)
    return {"ok": True, "hypothesis_id": args.hypothesis_id, **done}


def tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                TOOL,
                "Add a rival explanation of one hypothesis: its kind, its words and the columns "
                "of the dictionary it names. When the researcher asked for it, pass the request's "
                "id and their words exactly: it is recorded as theirs and the request is closed. "
                "Say what the rival predicts we would see in the data. A hypothesis they asked "
                "for on the same columns as an earlier one of theirs is added here too. "
                "Without a request it is recorded as yours.",
                RivalArgs,
                _add,
                mutates=True,
            ),
            ADD_RIVAL.name,
        )
    ]
