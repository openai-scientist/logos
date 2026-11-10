"""The choice of gaps before any hypothesis is proposed. Code ranks the gaps of the evidence map and
asks the researcher to pick one to three; a model then writes six checked sentences for each chosen
gap. The question never blocks: an away researcher and an auto run take the top gap and record that
nobody confirmed it. A failed check of the sentences is retried once, then kept as a finding."""

from __future__ import annotations

import json
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_contract.handoff_dataset import Timeline
from logos_engine import Finish, Tool, run_call
from logos_engine.agent import Trace
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.actions import MAX_REFUSALS
from logos_engine.harness.checkpoint import render
from logos_engine.harness.permissions import policy_for
from pydantic import BaseModel, Field

from logos_hypothesis import gaps, hypotheses, time_order
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.framing import RULE, frame, nonce_for
from logos_hypothesis.hypotheses import _dictionary
from logos_hypothesis.student_claim import KEY as CLAIM_KEY
from logos_hypothesis.student_claim import _cell_keys

SELECT_GAPS = ActionType(name="hypothesis.select_gaps", group=ActionGroup.pinned)
RECORD_GAPS = ActionType(name="hypothesis.record_gaps", group=ActionGroup.read_compute)
TOOL = "record_gap_choice"
CHOOSE, TOP = "choose", "top"
_OPTIONS = [
    AskOption(id=CHOOSE, label="Work on the gaps I name (send their ids)"),
    AskOption(id=TOP, label="Work on the top-ranked gap"),
]
_WHY = (
    "The gaps are ranked by code. The hypotheses are proposed only for the gaps you choose; the "
    "run never waits for a choice."
)
#: The most gaps the question lists; the rest are counted.
_SHOWN = 12
#: The most cards and records the model reads for one gap, and the most column names.
_CARDS, _RECORDS, _COLUMNS = 8, 8, 200

ANATOMY_SYSTEM = f"""\
You explain one gap in the literature in exactly six sentences. The task gives the gap (an
exposure and an outcome), the studies of the evidence map, the records the search found and the
columns of the data card.

Rules, all checked by code:
- Answer by calling finish with sentences (a list of exactly six strings) and
  changes_understanding (true or false).
- Sentence 1: what is already known. Sentence 2: why the gap exists. Both must cite the id of a
  stored card or search record from the task, written exactly as given. Cite no other id.
- Sentence 3: what evidence would fill the gap.
- Sentence 4: which part of the gap this table can give and which part becomes a limitation. Put
  each dataset column you name in backticks, and name only columns of the data card of the task.
- Sentence 5: what a positive result, a negative result and a null result would each say. Use the
  words positive, negative and null. When no result would change what is known, say so and set
  changes_understanding to false.
- Sentence 6: which assumption lies under the gap.
- Write plain sentences. Write no number that the task does not give.
- Tag a gap only when a card of the task shows it: give tags (a list, empty when none) of kind
  (measurement, heterogeneity or theory) and card_id (a card of the task). Every tag cites a card.

{RULE}"""


class _NoArgs(BaseModel):
    pass


class _Tag(BaseModel):
    kind: str = Field(description="measurement, heterogeneity or theory")
    card_id: str = Field(description="A card of the task that shows the kind.")


class _Anatomy(BaseModel):
    sentences: list[str] = Field(description="Exactly six sentences, in the order of the rules.")
    changes_understanding: bool = Field(
        True, description="False when no possible result would change what is known."
    )
    tags: list[_Tag] = Field(
        default_factory=list,
        description="Kinds of the gap: measurement, heterogeneity or theory, each with a card.",
    )


# -- the question -------------------------------------------------------------------------------


def question(
    found: dict[str, Any], refusal: str = "", own: dict[str, list[str]] | None = None
) -> str:
    """The question in the frame of a decision. Every line comes from stored fields by code.
    ``own`` holds, for each outcome the researcher approved, the gaps on it, best first."""
    ranked = found["ranked"]
    lines = [gaps.line(g) for g in ranked[:_SHOWN]]
    if (more := len(ranked) - _SHOWN) > 0:
        lines.append(f"- and {more} more, lower in the ranking")
    content = (
        (f"Your last answer was refused: {refusal}. " if refusal else "")
        + f"The review found {len(ranked)} gaps the dataset can answer, best first:\n"
        + "\n".join(lines)
        + f"\nTo choose, send one to {gaps.MAX_PICKS} ids, for example G1 and G2."
    )
    if pairs := [f"{column} -> {ids[0]}" for column, ids in (own or {}).items() if ids]:
        content += (
            f"\nAn outcome you approved always has its own gap: {', '.join(pairs)}. A gap you "
            "name that reads the same outcome takes its place."
        )
    if found["left_out"]:
        content += (
            f"\n{len(found['left_out'])} more cells are left out: the dataset cannot test them."
        )
    return render(CHECKPOINTS[SELECT_GAPS.name], content)


def _student_cell(ws: Workspace) -> tuple[str, str] | None:
    claim = ws.get(CLAIM_KEY)
    raw = ws.get("protocol")
    if not claim or claim.get("status") != "stated" or raw is None:
        return None
    return _cell_keys(ws, Protocol.model_validate(raw), claim["exposure"], claim["outcome"])


def _outcome_gaps(ws: Workspace, ranked: list[dict[str, Any]]) -> dict[str, list[str]]:
    """For each outcome column the researcher approved, the ids of the ranked gaps whose outcome
    concept of the protocol lists that column, best first."""
    raw = ws.get("protocol")
    if raw is None:
        return {}
    columns_of = {o.key: o.columns for o in Protocol.model_validate(raw).outcomes}
    return {
        column: [g["id"] for g in ranked if column in columns_of.get(g["outcome"], [])]
        for need in hypotheses.outcome_needs(ws)
        if need["approved"]
        for column in need["columns"]
    }


def _selection(
    ranked: list[dict[str, Any]],
    picked: list[str],
    confirmed: bool,
    by: str,
    own: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """The gap of the student's claim and the ones picked, then for each approved outcome that no
    kept gap reads, the best-ranked gap on it. ``for_outcome`` says which outcome each added gap
    is there for. An outcome with no gap on it adds nothing."""
    kept = {g["id"] for g in ranked if g["student"] or g["id"] in picked}
    for_outcome: dict[str, str] = {}
    for column, ids in (own or {}).items():
        if ids and kept.isdisjoint(ids):
            kept.add(ids[0])
            for_outcome[ids[0]] = column
    wanted = [g for g in ranked if g["id"] in kept]
    return {
        "ids": [g["id"] for g in wanted],
        "cells": [{"exposure": g["exposure"], "outcome": g["outcome"]} for g in wanted],
        "confirmed": confirmed,
        "by": by,
        "for_outcome": for_outcome,
    }


async def _decide(
    ctx: RunContext, found: dict[str, Any], own: dict[str, list[str]] | None = None
) -> tuple[list[str], bool, str]:
    """The ids picked, whether the researcher confirmed them, and who decided."""
    ranked = found["ranked"]
    top = ranked[0]["id"]
    if policy_for(ctx.request).presence is Presence.away:
        ctx.assume(
            "Which gaps does the researcher choose?",
            [o.label for o in _OPTIONS],
            _OPTIONS[1].label,
            "the researcher is away",
        )
        return [top], False, "code"
    refusal = ""
    for _ in range(MAX_REFUSALS + 1):
        answer = await ctx.ask_async(
            question(found, refusal, own), _OPTIONS, TOP, _WHY, counted=False
        )
        if answer.by != "researcher":
            return [top], False, "code"  # an auto run applies the recommended option
        if answer.option_id == TOP:
            return [top], True, "researcher"
        if answer.option_id != CHOOSE:
            refusal = "choose one of the two options"
            continue
        picked = answer.params.get("ids", [])
        if isinstance(picked, str):
            picked = [p.strip() for p in picked.split(",") if p.strip()]
        if (refusal := gaps.pick_refusal(picked, ranked) or "") == "":
            return list(picked), True, "researcher"
    return [top], False, "code"


# -- the six sentences --------------------------------------------------------------------------


def _task(ws: Workspace, gap: dict[str, Any], nonce: str) -> dict[str, Any]:
    protocol = Protocol.model_validate(ws.get("protocol"))
    titles = {r["record_id"]: r["title"] for r in ws.get("records") or []}
    members = [c for c in ws.get("cards") or [] if c["card_id"] in gap["card_ids"]]
    concepts = [
        *(c for c in protocol.exposures if c.key == gap["exposure"]),
        *(c for c in protocol.outcomes if c.key == gap["outcome"]),
    ]
    dictionary = _dictionary(ws.get("snapshot") or {})
    timeline = Timeline.of_snapshot(ws.get("snapshot") or {})
    return {
        "gap": {
            "label": gap["label"],
            "meaning": gaps.KIND_WORDS[gap["kind"]],
            "studies": gap["studies"],
            "certainty_floor": gap["certainty"],
        },
        "review_population": protocol.peco.population,
        "cards": [
            {
                "card_id": c["card_id"],
                "title": frame(titles.get(c["record_id"], ""), nonce),
                "effects": [
                    {k: e.get(k) for k in ("exposure", "outcome", "direction", "value", "measure")}
                    for e in c.get("effects") or []
                ],
            }
            for c in members[:_CARDS]
        ],
        "records": [
            {"record_id": r["record_id"], "title": frame(r["title"], nonce)}
            for r in (ws.get("records") or [])[:_RECORDS]
        ],
        "data_card": frame(
            json.dumps(
                {
                    "cell_columns": [
                        time_order.column_fields(dictionary[col], timeline)
                        for concept in concepts
                        for col in concept.columns
                        if col in dictionary
                    ],
                    "columns": list(dictionary)[:_COLUMNS],
                },
                ensure_ascii=False,
            ),
            nonce,
        )
        if dictionary
        else None,
    }


async def _explain(ctx: RunContext, ws: Workspace, gap: dict[str, Any]) -> dict[str, Any]:
    """The six sentences of one gap and the findings of their checks. A check that still fails
    after one retry stays as a finding."""
    known, columns = gaps.known_ids(ws), gaps.dictionary_columns(ws)
    card_ids = list(gap["card_ids"])

    def sentence_problems(answer: _Anatomy) -> list[str]:
        return gaps.anatomy_problems(answer.sentences, known, columns)

    def tag_pairs(answer: _Anatomy) -> list[tuple[str, str]]:
        return [(t.kind, t.card_id) for t in answer.tags]

    def check(answer: _Anatomy, trace: Trace) -> list[str]:
        problems = [*sentence_problems(answer), *gaps.tag_problems(tag_pairs(answer), card_ids)]
        return [] if trace.final else problems

    name = f"gap-anatomy-{gap['id']}"
    result = await run_call(
        ctx,
        name,
        role="stage",
        system=ANATOMY_SYSTEM,
        task=_task(ws, gap, nonce_for(ctx, name)),
        finish=Finish(_Anatomy, check),
        repairs=1,
    )
    record: dict[str, Any] = {
        "gap_id": gap["id"],
        "exposure": gap["exposure"],
        "outcome": gap["outcome"],
        "label": gap["label"],
        "sentences": [],
        "findings": [],
        "tags": [],
    }
    if result.output is None:
        record["findings"] = [f"the model gave no explanation: {result.reason}"]
        return record
    answer = result.output
    record["sentences"] = list(answer.sentences)
    record["findings"] = [
        *sentence_problems(answer),
        *gaps.tag_problems(tag_pairs(answer), card_ids),
    ]
    # A tag that fails its check is a finding and is not kept.
    record["tags"] = [
        {"kind": kind, "card_id": card_id}
        for kind, card_id in tag_pairs(answer)
        if not gaps.tag_problems([(kind, card_id)], card_ids)
    ]
    if not answer.changes_understanding:
        record["findings"].append(
            "the explanation says no result would change what is known; consider dropping the gap"
        )
    return record


def anatomy_findings(ws: Workspace) -> list[str]:
    """The failed checks of the explanations, as gaps of the stage."""
    return [f"gap {a['label']}: {f}" for a in ws.get(gaps.ANATOMY) or [] for f in a["findings"]]


# -- the call -----------------------------------------------------------------------------------


async def _choose(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    found = gaps.candidates(ws, _student_cell(ws))
    ws.put(gaps.CANDIDATES, found, Actor.code)
    ranked = found["ranked"]
    chosen = ws.get(gaps.SELECTED)
    on_map = {(c["exposure"], c["outcome"]) for c in found["ranked"]}
    if chosen is None or any((c["exposure"], c["outcome"]) not in on_map for c in chosen["cells"]):
        if ranked:
            own = _outcome_gaps(ws, ranked)
            picked, confirmed, by = await _decide(ctx, found, own)
            chosen = _selection(ranked, picked, confirmed, by, own)
        else:
            chosen = {"ids": [], "cells": [], "confirmed": False, "by": "code"}
        ws.put(gaps.SELECTED, chosen, Actor.user if chosen["confirmed"] else Actor.code)
    for gap in ranked:
        if (
            gap["id"] in chosen["ids"]
            and gaps.anatomy_of(ws, gap["exposure"], gap["outcome"]) is None
        ):
            record = await _explain(ctx, ws, gap)
            ws.put(gaps.ANATOMY, [*(ws.get(gaps.ANATOMY) or []), record], Actor.agent)
    return {"ids": chosen["ids"], "confirmed": chosen["confirmed"]}


def gaps_call(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The call the contract item makes once the evidence map exists and no gap is chosen."""
    if ws.get("evidence_map") is None or gaps.check_selected_gaps(ws).ok:
        return None
    return TOOL, _NoArgs()


def gap_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                TOOL,
                "Ask the researcher which gaps to work on, then explain each chosen gap in six "
                "sentences. Code calls it; you do not.",
                _NoArgs,
                _choose,
                mutates=True,
            ),
            RECORD_GAPS.name,
        )
    ]
