"""dominance and propose_dominance: after the unseal, which declared block of columns explains most
of an outcome, on the exploration rows only, kept with the post hoc analyses and never judged."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.actions import CATALOGUE
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_tables.dominance import MAX_BLOCKS
from logos_tables.firewall import screened_call
from pydantic import BaseModel, Field

from logos_execution import handoff, names, programs
from logos_execution.data.subgroups import unit_column
from logos_execution.data.tables import part_rows, primary_source, split_unit
from logos_execution.report.dominance import uncertain_pairs, wording_problem
from logos_execution.tools.common import number_refusal, refuse, sealed_refusal
from logos_execution.workspace import (
    DataUnavailable,
    base_seed,
    held,
    listing,
    lock_of,
    plan_of,
    put,
    snapshot_of,
)

EXPLORE = CATALOGUE["execution.explore"]
KIND = "dominance"
#: What the operation answers in place of weights, in plain words.
_REASONS = {
    "too_few_rows": "the exploration rows left after the missing cells are too few for the model",
    "constant": "the outcome does not vary on the exploration rows",
    "many_levels": "a categorical column has too many levels to be one block",
}


class DominanceArgs(BaseModel):
    hypothesis_id: str = Field(
        description="The hypothesis whose single outcome the blocks explain."
    )
    blocks: dict[str, list[str]] = Field(
        description="Between 2 and 8 blocks, each a name and the columns it holds. A block is a "
        "set of columns that belong together, such as a group of related survey answers. The "
        "outcome is in no block."
    )


def _columns(ws: Workspace, wanted: list[str]) -> tuple[list[dict[str, Any]], str | None]:
    """The columns as the snapshot's dictionary describes them, or the reason one is not there."""
    rows = {r.get("column"): r for r in snapshot_of(ws).dictionary}
    found = []
    for name in wanted:
        row = rows.get(name)
        if row is None:
            return [], f"the snapshot's dictionary does not describe the column {name}"
        found.append(
            {
                "name": name,
                "kind": "numeric" if row.get("type") == "numeric" else "categorical",
                "missing": list(row.get("missing_values") or []),
            }
        )
    return found, None


def _dominance(ctx: RunContext, args: DominanceArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := sealed_refusal(ws):
        return refuse(reason)
    plan = plan_of(ws)
    if not any(h["id"] == args.hypothesis_id for h in plan.hypotheses):
        return refuse(f"{args.hypothesis_id} is not a hypothesis of the plan")
    main = programs.main_program(plan, args.hypothesis_id)
    if len(main.outcome) != 1:
        return refuse(f"{args.hypothesis_id} has {len(main.outcome)} outcomes; dominance needs one")
    outcome = main.outcome[0]
    if not 2 <= len(args.blocks) <= MAX_BLOCKS:
        return refuse(f"give between 2 and {MAX_BLOCKS} blocks, not {len(args.blocks)}")
    if any(not columns for columns in args.blocks.values()):
        return refuse("every block needs at least one column")
    if outcome in {c for columns in args.blocks.values() for c in columns}:
        return refuse(f"the outcome {outcome} is in a block; leave it out")
    described, reason = _columns(
        ws, [outcome, *dict.fromkeys(c for b in args.blocks.values() for c in b)]
    )
    if reason:
        return refuse(reason)
    by_name = {c["name"]: c for c in described}
    if by_name[outcome]["kind"] != "numeric":
        return refuse(f"the outcome {outcome} is not numeric; dominance needs a numeric outcome")
    try:
        data = held(ctx, ws)
    except DataUnavailable as error:
        return refuse(str(error))
    if not part_rows(data.labels, names.EXPLORATION).any():
        return refuse("the split has no exploration rows to read")
    snapshot, done = snapshot_of(ws), listing(ws, "post_hoc")
    unit = unit_column(data.primary)
    seed = base_seed(lock_of(ws)) + handoff.POST_HOC_OFFSET + len(done)
    answered = screened_call(
        data.primary,
        KIND,
        {
            "outcome": by_name[outcome],
            "blocks": [
                {"name": name, "columns": [by_name[c] for c in columns]}
                for name, columns in args.blocks.items()
            ],
            "rows": {
                "seed_sha256": str(primary_source(snapshot)["sha256"]),
                "fractions": snapshot.split["fractions"],
                "unit_column": split_unit(snapshot),
                "outcomes": snapshot.split.get("outcomes") or [],
                "parts": [names.EXPLORATION],
            },
            **({"unit": unit} if unit is not None else {}),
            "seed": seed,
        },
    )
    if "error" in answered:
        return refuse(f"the table could not answer: {answered['error']}")
    result = answered[KIND]
    if "reason" in result:
        return refuse(_REASONS.get(result["reason"], f"no weights: {result['reason']}"))
    entry = {
        "experiment_id": f"{KIND}-{len(done) + 1}",
        "analysis": KIND,
        "role": "exploratory",
        "hypothesis_id": args.hypothesis_id,
        "rows": names.EXPLORATION,
        "seed": seed,
        "result": result,
        "proposal": None,
    }
    put(ws, "post_hoc", [*done, entry])
    return {
        "ok": True,
        "label": "exploratory, post hoc",
        **entry,
        "next": "call propose_dominance with this experiment_id and one sentence",
    }


class ProposeDominanceArgs(BaseModel):
    experiment_id: str = Field(description="The experiment_id that dominance returned.")
    statement: str = Field(
        description="One plain sentence that names the block with the largest weight as a "
        "hypothesis for a later study. It may hold no number, and no word that states a cause."
    )


def _top_block(entry: dict[str, Any]) -> str:
    blocks = entry["result"]["blocks"]
    return max(blocks, key=lambda b: b["weight"])["name"]


def _propose(ctx: RunContext, args: ProposeDominanceArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := sealed_refusal(ws):
        return refuse(reason)
    entries = listing(ws, "post_hoc")
    entry = next((e for e in entries if e["experiment_id"] == args.experiment_id), None)
    if entry is None or entry.get("analysis") != KIND:
        return refuse(f"{args.experiment_id} is not a dominance analysis of this run")
    if entry["proposal"] is not None:
        return refuse(f"{args.experiment_id} has its proposal already")
    statement = args.statement.strip()
    if not statement:
        return refuse("give the sentence in words")
    block = _top_block(entry)
    unreliable = any(block in pair for pair in uncertain_pairs(entry["result"]["blocks"]))
    if reason := wording_problem(statement, uncertain=unreliable, whole=False):
        return refuse(f"{reason}; propose the block as a hypothesis for a later study")
    if block.lower() not in statement.lower():
        return refuse(f"name the block with the largest weight, {block}")
    known = statement
    for word in (block, *(b["name"] for b in entry["result"]["blocks"])):
        known = re.sub(re.escape(word), " ", known, flags=re.IGNORECASE)
    if reason := number_refusal(ws, known):
        return refuse(reason)
    put(
        ws,
        "post_hoc",
        [{**e, "proposal": statement} if e is entry else e for e in entries],
    )
    return {"ok": True, "proposal": statement}


def dominance_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "dominance",
                "After request_unseal, ask which of 2 to 8 blocks of columns that you name "
                "explains most of the outcome of one hypothesis. Code reads the exploration rows "
                "only and answers each block's general dominance weight (the mean gain in R "
                "squared when the block joins the others) with an interval and rank "
                "probabilities. It is labelled exploratory and post hoc and is never a verdict. "
                "A weight is not an effect.",
                DominanceArgs,
                _dominance,
                memo=False,
                mutates=True,
            ),
            EXPLORE.name,
        ),
        HarnessTool(
            Tool(
                "propose_dominance",
                "Record one sentence that proposes the block with the largest weight as a "
                "hypothesis for a later study. The sentence names the block, holds no number "
                "and, when the interval of that block overlaps the next block, says the two "
                "blocks cannot be told apart. It holds no word that states a cause (cause, "
                "drive, determine, produce, trigger, influence, affect, impact, increase, "
                "decrease, reduce, raise, improve, because, "
                "due to, responsible for, lead to, result in).",
                ProposeDominanceArgs,
                _propose,
                mutates=True,
            ),
            EXPLORE.name,
        ),
    ]
