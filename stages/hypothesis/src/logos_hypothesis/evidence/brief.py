"""The decision brief: what the field says about each pair of the question that the table cannot
say, as premises the design stage reads.

For each testable cell of the evidence map the agent writes, each claim resting on cards:

- the common causes, mediators and colliders the field names for the relation, each mapped to a
  column of the table or kept as a rival the table does not measure;
- the direction the field expects and how settled it is;
- a short set of cards to cite in an introduction.

Code adds the size of the effect: the published range of the cell's cards in a measure it can put
on the table's scale (a correlation or a standardized mean difference), and the margin it
suggests, or the reason there is none. The agent never writes a number.

Each role and each direction is a decision record (``logos_engine.decisions``) with its cards as
evidence; the agent states a role in its parts and code derives it. A role stands only where the
dataset timeline places its column as the role needs (a common cause before the exposure, a
mediator between the exposure and the outcome, a collider not before the outcome); a rival no
column measures, a column the timeline does not place, and a direction the field has not settled
stay proposed."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff_dataset import Timeline
from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COVARIATE_ROLE,
    DIRECTION,
    Decision,
    RoleParts,
    missing_parts,
    role_subject,
)
from logos_engine import Tool, decisions
from logos_engine.context import RunContext
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis import ledger, snapshot_view
from logos_hypothesis.evidence.concept import CONCEPT_MATCH
from logos_hypothesis.evidence.evidence_map import (
    indirect_card_ids,
    placed_effects,
    prior_effect_range,
)
from logos_hypothesis.evidence.models import Card
from logos_hypothesis.falsification import sesoi_suggestion

WRITE_BRIEF = ActionType(name="hypothesis.write_brief", group=ActionGroup.content_judgment)
#: The workspace object of the brief: one entry per cell.
OBJECT = "brief"
#: The most cards one cell's citable set holds.
CITABLE_MAX = 8
#: Where a role's column must sit on the timeline: (exposure tier, column tier, outcome tier).
_PLACED = {
    "common_cause": lambda e, c, o: c < e,
    "mediator": lambda e, c, o: e < c <= o,
    "collider": lambda e, c, o: c > e and c >= o,
}
_NO_SIZE = (
    "no card of the cell reports the effect as a correlation or a standardized mean difference, "
    "the measures code can put on the table's scale"
)


class ThirdVariable(BaseModel):
    concept: str = Field(min_length=1, description="What the field calls it, in its words.")
    parts: RoleParts | None = Field(
        None,
        description="What it is to the pair, in its parts, each with one sentence and the card "
        "it is known from (card:<id>) or no source when you assume it. Code derives the role "
        "(common cause, mediator, collider) from them; a role without its parts is refused.",
    )
    column: str | None = Field(
        None,
        description="The dataset column that measures it; leave empty when the table does not "
        "measure it, and it is kept as a rival the table cannot rule out.",
    )
    card_ids: list[str] = Field(min_length=1, description="The cards that name it.")


class FieldDirection(BaseModel):
    expected: Literal["> 0", "< 0", "≈ 0", "unknown"] = Field(
        description="The direction of the effect of the exposure on the outcome column the "
        "field expects; unknown when the cards do not say."
    )
    settled: Literal["settled", "mixed", "open"] = Field(
        description="settled when the cards agree, mixed when they disagree, open when few or "
        "none speak to it."
    )
    card_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class PairBrief(BaseModel):
    exposure: str = Field(description="The key of the exposure concept of the cell.")
    outcome: str = Field(description="The key of the outcome concept of the cell.")
    third_variables: list[ThirdVariable] = Field(default_factory=list)
    direction: FieldDirection
    citable: list[str] = Field(
        default_factory=list,
        max_length=CITABLE_MAX,
        description="The cards an introduction would cite for this pair.",
    )


class WriteBriefArgs(BaseModel):
    pairs: list[PairBrief] = Field(min_length=1)


def depth(ws: Workspace) -> str:
    """The depth of the review; a workspace from before the setting gets the default, a brief."""
    return str((ws.get("limits") or {}).get("review_depth") or "brief")


def _cells(ws: Workspace) -> list[dict[str, Any]]:
    """The cells a brief covers: the testable cells of the map, or every cell without a dataset."""
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    if ws.get("snapshot") is None:
        return list(cells)
    return [c for c in cells if c.get("testable")]


def _concept_columns(ws: Workspace) -> dict[str, list[str]]:
    protocol = ws.get("protocol") or {}
    return {
        c["key"]: list(c.get("columns") or [])
        for c in [*protocol.get("exposures", []), *protocol.get("outcomes", [])]
    }


def _placed_cards(ws: Workspace) -> list[dict[str, Any]]:
    """The cards as the map counts them: without the effects judged unsupported or off concept."""
    found = placed_effects(
        [Card.model_validate(c) for c in ws.get("cards") or []],
        ws.get("quote_support"),
        ws.get(CONCEPT_MATCH),
    )
    return [c.model_dump(mode="json") for c in found]


def size_range(
    ws: Workspace, exposure: str, outcome: str, exposure_columns: list[str] | None = None
) -> dict[str, Any] | None:
    """The published range of the effect of the cell in a brief, from every card of the cell and
    only in a measure code can put on the table's scale; None in a systematic review, or when the
    cards report none."""
    if depth(ws) != "brief":
        return None
    cell = next(
        (
            c
            for c in (ws.get("evidence_map") or {}).get("cells") or []
            if (c["exposure"], c["outcome"]) == (exposure, outcome)
        ),
        None,
    )
    if cell is None:
        return None
    found = prior_effect_range(
        _placed_cards(ws),
        list(cell.get("card_ids") or []),
        exposure,
        outcome,
        None,
        exposure_columns,
        indirect_card_ids(ws.get("appraisals"), ws.get(CONCEPT_MATCH)),
    )
    if found is None or sesoi_suggestion(found).get("value") is None:
        return None
    return found


def _tier(held: list[Decision], timeline: Timeline, column: str) -> tuple[int | None, str | None]:
    """The place of ``column`` on the timeline, and the id of the record it rests on: the tier
    of a record that stands or is confirmed (``decisions.usable``), else the snapshot's when the
    researcher confirmed it. A proposed tier places nothing: it is a hint, never a ground."""
    record = decisions.usable(held, COLUMN_TIME, column)
    if record is not None:
        value, ref = record.value, record.id
    else:
        claim = timeline.columns.get(column)
        confirmed = claim is not None and claim.status == "confirmed"
        value, ref = (claim.value if confirmed else None), None
    return (timeline.tiers.index(str(value)) if value in timeline.tiers else None), ref


def _placed(
    ws: Workspace, role: str, column: str | None, exposure: str, outcome: str
) -> tuple[bool, list[str]]:
    """Whether the timeline places ``column`` where ``role`` needs it for the pair, and the ids
    of the time records that place it."""
    if column is None:
        return False, []
    held = ledger.held(ws)
    timeline = Timeline.of_snapshot(ws.get("snapshot") or {})
    found = [_tier(held, timeline, c) for c in (exposure, column, outcome)]
    tiers = [t for t, _ in found]
    if any(t is None for t in tiers):
        return False, []
    e, c, o = tiers
    placed = role in _PLACED and bool(_PLACED[role](e, c, o))
    return placed, [ref for _, ref in found if ref] if placed else []


def _write(ws: Workspace, **fields: Any) -> tuple[str | None, str | None]:
    """Write one record; the id of the record in force after it, or why it was refused."""
    try:
        found = decisions.note(ws, ledger.upstream(ws), stage=ledger.STAGE, **fields)
    except decisions.DecisionRefused as refused:
        return None, str(refused)
    return found.id, None


def _refusal(ws: Workspace, args: WriteBriefArgs) -> str | None:
    cells = {(c["exposure"], c["outcome"]) for c in _cells(ws)}
    if not cells:
        return "the evidence map has no cell to brief; build the map first"
    cards = {c["card_id"] for c in ws.get("cards") or []}
    columns = _concept_columns(ws)
    known = set(snapshot_view.dictionary(ws.get("snapshot") or {})) if ws.get("snapshot") else set()
    problems: list[str] = []
    for pair in args.pairs:
        name = f"{pair.exposure} x {pair.outcome}"
        if (pair.exposure, pair.outcome) not in cells:
            problems.append(f"{name} is not a testable cell of the map")
            continue
        own = {*columns.get(pair.exposure, []), *columns.get(pair.outcome, [])}
        cited = [
            *(c for v in pair.third_variables for c in v.card_ids),
            *pair.direction.card_ids,
            *pair.citable,
        ]
        if unknown := sorted({c for c in cited if c not in cards}):
            problems.append(f"{name}: these cards do not exist: {', '.join(unknown)}")
        for v in pair.third_variables:
            if v.parts is None:
                problems.append(
                    f"{name}: {v.concept} gives its role as a bare word: state its parts "
                    f"({', '.join(missing_parts(None))})"
                )
            else:
                problems += [
                    f"{name}: {v.concept}: {p}"
                    for p in ledger.source_problems(ws, v.parts, [v.column or "", *own])
                ]
            if v.column is not None and v.column not in known:
                problems.append(f"{name}: {v.column} is not a column of the dataset")
            elif v.column in own:
                problems.append(f"{name}: {v.column} is a column of the pair itself")
        if pair.direction.expected != "unknown" and not pair.direction.card_ids:
            problems.append(
                f"{name}: a direction the field expects rests on cards; name them, or say unknown"
            )
    pairs = [(p.exposure, p.outcome) for p in args.pairs]
    if twice := sorted({f"{e} x {o}" for e, o in pairs if pairs.count((e, o)) > 1}):
        problems.append("each cell is briefed once; repeated: " + ", ".join(twice))
    return "; ".join(problems) or None


def _column_pairs(ws: Workspace, exposure: str, outcome: str) -> list[tuple[str, str]]:
    columns = _concept_columns(ws)
    found = [(e, o) for e in columns.get(exposure, []) for o in columns.get(outcome, [])]
    return found or [(exposure, outcome)]


def _entry(ws: Workspace, pair: PairBrief) -> tuple[dict[str, Any], list[str]]:
    """The stored entry of one cell with the ids of its records, and the refused writes."""
    refused: list[str] = []
    entry: dict[str, Any] = pair.model_dump(mode="json")
    for variable, stored in zip(pair.third_variables, entry["third_variables"], strict=True):
        stored["records"], stored["placed"] = [], []
        assert variable.parts is not None  # the refusal asks for the parts first
        fields = ledger.role_fields(variable.parts, [f"card:{c}" for c in variable.card_ids])
        stored["role"] = fields["value"]
        for e, o in _column_pairs(ws, pair.exposure, pair.outcome):
            placed, rests_on = _placed(ws, fields["value"], variable.column, e, o)
            found, why = _write(
                ws,
                kind=COVARIATE_ROLE,
                subject=role_subject(e, o, variable.column or variable.concept),
                by="agent",
                guess=not placed,
                rests_on=rests_on,
                **fields,
            )
            stored["records"] += [found] if found else []
            stored["placed"].append(placed)
            refused += [why] if why else []
        stored["placed"] = all(stored["placed"])
    entry["direction"]["records"] = []
    if pair.direction.expected != "unknown":
        for e, o in _column_pairs(ws, pair.exposure, pair.outcome):
            found, why = _write(
                ws,
                kind=DIRECTION,
                subject=f"{e}->{o}",
                value=pair.direction.expected,
                by="agent",
                reason=pair.direction.reason,
                evidence_refs=[f"card:{c}" for c in pair.direction.card_ids],
                guess=pair.direction.settled != "settled",
            )
            entry["direction"]["records"] += [found] if found else []
            refused += [why] if why else []
    exposures = _concept_columns(ws).get(pair.exposure) or None
    found = size_range(ws, pair.exposure, pair.outcome, exposures)
    entry["effect_size"] = {
        "range": found,
        "margin": sesoi_suggestion(found) if found else {"value": None, "limitation": _NO_SIZE},
    }
    return entry, refused


def _write_brief(ctx: RunContext, args: WriteBriefArgs) -> dict[str, Any]:
    ws = current_workspace()
    if depth(ws) != "brief":
        return {"error": "this review is systematic, so it writes no brief"}
    if reason := _refusal(ws, args):
        return {"error": reason}
    held = {(e["exposure"], e["outcome"]): e for e in ws.get(OBJECT) or []}
    refused: list[str] = []
    for pair in args.pairs:
        entry, why = _entry(ws, pair)
        held[(pair.exposure, pair.outcome)] = entry
        refused += why
    ws.put(OBJECT, list(held.values()), Actor.agent)
    result: dict[str, Any] = {
        "ok": True,
        "briefed": [f"{e} x {o}" for e, o in held],
        "sizes": {
            f"{e['exposure']} x {e['outcome']}": e["effect_size"]["margin"] for e in held.values()
        },
    }
    if refused:
        result["refused"] = refused
    return result


def check_brief(ws: Workspace) -> CheckResult:
    """Every testable cell of the map has an entry whose cards exist. A systematic review writes
    no brief, and a review with no card has nothing to brief."""
    if depth(ws) != "brief":
        return CheckResult(True, "a systematic review writes no brief", not_applicable=True)
    if ws.get("evidence_map") is None:
        return CheckResult(False, "the evidence map is not built yet, so there is no cell to brief")
    if not ws.get("cards"):
        return CheckResult(
            True,
            "no study was included, so no claim can rest on a card",
            not_applicable=True,
            empty="0 cards: no direction, effect range or third variable was briefed",
        )
    held = {(e["exposure"], e["outcome"]): e for e in ws.get(OBJECT) or []}
    missing = [
        f"{c['exposure']} x {c['outcome']}"
        for c in _cells(ws)
        if (c["exposure"], c["outcome"]) not in held
    ]
    if missing:
        return CheckResult(False, "write the brief of these cells: " + ", ".join(missing))
    cards = {c["card_id"] for c in ws.get("cards") or []}
    gone = sorted(
        {
            c
            for e in held.values()
            for c in [
                *(i for v in e["third_variables"] for i in v["card_ids"]),
                *e["direction"]["card_ids"],
                *e["citable"],
            ]
            if c not in cards
        }
    )
    if gone:
        return CheckResult(False, "the brief cites cards that are gone: " + ", ".join(gone))
    return CheckResult(True)


def brief_gaps(ws: Workspace) -> list[str]:
    """What the brief could not say, in words written by code."""
    if depth(ws) != "brief":
        return []
    if not ws.get("cards"):
        return [
            "brief: no study was included, so the field gives no common cause, mediator, "
            "collider, direction or size for any pair"
        ]
    found: list[str] = []
    for e in ws.get(OBJECT) or []:
        name = f"brief {e['exposure']} x {e['outcome']}"
        if not e["third_variables"]:
            found.append(f"{name}: the cards name no common cause, mediator or collider")
        if e["direction"]["expected"] == "unknown":
            found.append(f"{name}: the cards give no expected direction")
        margin = e["effect_size"]["margin"]
        if margin.get("value") is None:
            found.append(
                f"{name}: no size of the effect on the table's scale: {margin['limitation']}"
            )
    return found


def records_of(ws: Workspace) -> set[str]:
    """The ids of the records the brief wrote."""
    return {
        r
        for e in ws.get(OBJECT) or []
        for r in [
            *(i for v in e["third_variables"] for i in v.get("records") or []),
            *(e["direction"].get("records") or []),
        ]
    }


def brief_tools() -> list[HarnessTool]:
    tool = Tool(
        "write_brief",
        "Write the brief of testable cells of the evidence map, from the cards. For each cell: "
        "the common causes, mediators and colliders the field names for the relation, each with "
        "the cards that name it and the dataset column that measures it (none when the table "
        "does not); the direction the field expects and how settled it is; up to eight cards to "
        "cite. Every claim names its cards, and a card that says nothing of a role is no ground "
        "for it. The roles are premises the design stage reads, so name the strongest common "
        "cause first. Call it for every testable cell once the map exists. Code computes the "
        "size of the effect from the cards and records each role and direction as a premise for "
        "the design; a cell written again replaces its entry.",
        WriteBriefArgs,
        _write_brief,
        mutates=True,
    )
    return [HarnessTool(tool, WRITE_BRIEF.name)]
