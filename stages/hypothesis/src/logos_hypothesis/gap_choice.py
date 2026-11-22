"""The choice of gaps before any hypothesis is proposed. Code ranks the gaps of the evidence map and
asks the researcher to pick one to three; for each chosen gap code writes four sentences and a model
two checked ones. The question never blocks: an away researcher and an auto run take the gaps the
question asks about (the top gap when it names none) and record that nobody confirmed them. A
failed check of the sentences is retried once, then kept as a finding."""

from __future__ import annotations

import json
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_contract.activity.hypothesis import Gap, RankedGap, SynthesisRanked
from logos_contract.handoff_dataset import Timeline
from logos_engine import Finish, Tool, run_call
from logos_engine.agent import Trace
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.actions import MAX_REFUSALS
from logos_engine.harness.checkpoint import render
from logos_engine.harness.permissions import policy_for
from pydantic import BaseModel, Field

from logos_hypothesis import earlier, gaps, hypotheses, ledger, snapshot_view, time_order
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.framing import RULE, frame, nonce_for
from logos_hypothesis.student_claim import KEY as CLAIM_KEY
from logos_hypothesis.student_claim import _cell_keys

SELECT_GAPS = ActionType(name="hypothesis.select_gaps", group=ActionGroup.pinned)
RECORD_GAPS = ActionType(name="hypothesis.record_gaps", group=ActionGroup.read_compute)
TOOL = "record_gap_choice"
CHOOSE, TOP, QUESTION = "choose", "top", "question"
_OPTIONS = [
    AskOption(id=CHOOSE, label="Work on the gaps I name (send their ids)"),
    AskOption(id=TOP, label="Work on the top-ranked gap"),
]
#: Offered, and recommended, when the question names column pairs that are gaps.
_ASKED = AskOption(id=QUESTION, label="Work on every gap my question asks about")
_WHY = (
    "The gaps are ranked by code. The hypotheses are proposed only for the gaps you choose; the "
    "run never waits for a choice."
)
#: The most gaps the question lists; the rest are counted.
_SHOWN = 12
#: The most cards and records the model reads for one gap, and the most column names.
_CARDS, _RECORDS, _COLUMNS = 8, 8, 200
#: The columns of a gap that is a column pair.
_COLUMN_KEYS = ("exposure_column", "outcome_column")

ANATOMY_SYSTEM = f"""\
You write two sentences that explain one gap in the literature. Code writes the others: what is
known, why the gap exists, what the table can give and what each result would mean. The task gives
the gap (an exposure and an outcome), the studies of the evidence map, the records the search
found and the columns of the data card.

Rules, all checked by code:
- Answer by calling finish with evidence_needed and assumption.
- evidence_needed says what evidence would fill the gap. assumption says which assumption lies
  under the gap. Neither is empty.
- Write plain sentences. Write no number in either sentence.
- Tag a gap only when a card of the task shows it: give tags (a list, empty when none) of kind
  (measurement, heterogeneity or theory) and card_id (a card of the task). Every tag cites a card.

{RULE}"""


class _NoArgs(BaseModel):
    pass


class _Tag(BaseModel):
    kind: str = Field(description="measurement, heterogeneity or theory")
    card_id: str = Field(description="A card of the task that shows the kind.")


class _Anatomy(BaseModel):
    evidence_needed: str = Field(description="What evidence would fill the gap, with no number.")
    assumption: str = Field(description="Which assumption lies under the gap, with no number.")
    tags: list[_Tag] = Field(
        default_factory=list,
        description="Kinds of the gap: measurement, heterogeneity or theory, each with a card.",
    )


# -- the question -------------------------------------------------------------------------------


def question(
    found: dict[str, Any],
    refusal: str = "",
    own: dict[str, list[str]] | None = None,
    asked: list[str] | None = None,
) -> str:
    """The question in the frame of a decision. Every line comes from stored fields by code.
    ``own`` holds, for each outcome the researcher approved, the gaps on it, best first;
    ``asked`` the gaps on a column pair the question names."""
    ranked = found["ranked"]
    lines = [gaps.line(g) for g in ranked[:_SHOWN]]
    if (more := len(ranked) - _SHOWN) > 0:
        lines.append(f"- and {more} more, lower in the ranking")
    content = (
        (f"Your last answer was refused: {refusal}. " if refusal else "")
        + f"The review found {len(ranked)} gaps, those the table can answer first:\n"
        + "\n".join(lines)
        + f"\nTo choose, send one to {gaps.MAX_PICKS} ids, for example G1 and G2."
    )
    if asked:
        content += (
            f"\nYour question asks about {len(asked)} of them: {', '.join(asked)}. Choose "
            f'"{_ASKED.label}" to propose a hypothesis on each, so no part of the question is '
            "left out without a reason."
        )
    if pairs := [f"{column} -> {ids[0]}" for column, ids in (own or {}).items() if ids]:
        content += (
            f"\nAn outcome you approved always has its own gap: {', '.join(pairs)}. A gap you "
            "name that reads the same outcome takes its place."
        )
    if found["left_out"]:
        content += (
            f"\n{len(found['left_out'])} more cells are left out: the table cannot answer them."
        )
    return render(CHECKPOINTS[SELECT_GAPS.name], content)


def _student_cell(ws: Workspace) -> tuple[str, str] | None:
    claim = ws.get(CLAIM_KEY)
    raw = ws.get("protocol")
    if not claim or claim.get("status") != "stated" or raw is None:
        return None
    return _cell_keys(ws, Protocol.model_validate(raw), claim["exposure"], claim["outcome"])


def _student_columns(ws: Workspace) -> tuple[str, str] | None:
    claim = ws.get(CLAIM_KEY)
    return (claim["exposure"], claim["outcome"]) if _student_cell(ws) else None


def _outcome_gaps(ws: Workspace, ranked: list[dict[str, Any]]) -> dict[str, list[str]]:
    """For each outcome column the researcher approved, the ids of the ranked gaps whose outcome
    concept of the protocol lists that column, best first."""
    raw = ws.get("protocol")
    if raw is None:
        return {}
    columns_of = {o.key: o.columns for o in Protocol.model_validate(raw).outcomes}
    return {
        column: [
            g["id"]
            for g in ranked
            if column in columns_of.get(g["outcome"], [])
            and g.get("outcome_column", column) == column
        ]
        for need in hypotheses.outcome_needs(ws)
        if need["approved"]
        for column in need["columns"]
    }


def _question_gaps(ws: Workspace, ranked: list[dict[str, Any]]) -> list[str]:
    """The ids of the ranked gaps whose exposure column and outcome column the question map of
    the snapshot names as an exposure and an outcome of the question, best first. Empty when the
    question names no such pair or a gap holds no columns (a run without a dataset)."""
    named = hypotheses.question_columns(ws)
    return [
        g["id"]
        for g in ranked
        if g.get("exposure_column") in named["exposure"]
        and g.get("outcome_column") in named["outcome"]
    ]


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
        "cells": [
            {k: g[k] for k in ("exposure", "outcome", *_COLUMN_KEYS) if k in g} for g in wanted
        ],
        "confirmed": confirmed,
        "by": by,
        "for_outcome": for_outcome,
    }


#: The start of a kept choice of named gaps: their column pairs, since a gap's id belongs to one
#: run and its columns do not.
_PAIRS = "pairs:"


def _pairs_word(ranked: list[dict[str, Any]], picked: list[str]) -> str | None:
    """The gaps picked by name as the word the project keeps, by their column pairs; None when a
    gap holds no columns (a run without a dataset)."""
    by_id = {g["id"]: g for g in ranked}
    pairs = []
    for gap_id in picked:
        gap = by_id.get(gap_id) or {}
        if not all(gap.get(k) for k in _COLUMN_KEYS):
            return None
        pairs.append(f"{gap['exposure_column']}|{gap['outcome_column']}")
    return _PAIRS + ";".join(pairs) if pairs else None


#: The earlier choice in words, as the researcher reads it back.
_CHOICE_WORDS = {TOP: "the top-ranked gap", QUESTION: "every gap your question asks about"}


def carried_choice(
    ctx: RunContext, ws: Workspace, ranked: list[dict[str, Any]], asked: list[str]
) -> list[str] | None:
    """The gaps of the researcher's earlier answer to the same research question on this file,
    noted as used; None when there is none or it does not fit the gaps this run found."""
    found = earlier.earlier_answer(ctx, ws, earlier.GAPS_TOPIC)
    if found is None or not ranked:
        return None
    if found.word == TOP:
        picked = [ranked[0]["id"]]
    elif found.word == QUESTION and asked:
        picked = list(asked)
    elif found.word.startswith(_PAIRS):
        wanted = [p for p in found.word[len(_PAIRS) :].split(";") if p]
        by_pair = {f"{g.get('exposure_column')}|{g.get('outcome_column')}": g["id"] for g in ranked}
        if not wanted or any(p not in by_pair for p in wanted):
            return None
        picked = [by_pair[p] for p in wanted]
    else:
        return None
    said = _CHOICE_WORDS.get(found.word) or "the gaps on " + ", ".join(
        p.replace("|", " -> ") for p in found.word[len(_PAIRS) :].split(";")
    )
    earlier.note_carried(ctx, ws, earlier.GAPS_TOPIC, found, said)
    return picked


def _keep_choice(ctx: RunContext, ws: Workspace | None, word: str | None) -> None:
    """Tell the Platform the researcher's choice, so a later run on this file can use it."""
    if ws is not None and word:
        earlier.keep(ctx, ws, earlier.GAPS_TOPIC, word)


async def _decide(
    ctx: RunContext,
    found: dict[str, Any],
    own: dict[str, list[str]] | None = None,
    asked: list[str] | None = None,
    ws: Workspace | None = None,
) -> tuple[list[str], bool, str]:
    """The ids picked, whether the researcher confirmed them, and who decided. When the question
    names column pairs that are gaps (``asked``), the recommended choice is all of them: the
    question is the researcher's, and the top gap alone would leave the rest of it unanswered.
    Otherwise it is the top gap."""
    ranked = found["ranked"]
    top = ranked[0]["id"]
    options = [*_OPTIONS, _ASKED] if asked else list(_OPTIONS)
    recommended = QUESTION if asked else TOP
    default = list(asked) if asked else [top]
    if policy_for(ctx.request).presence is Presence.away:
        ctx.assume(
            "Which gaps does the researcher choose?",
            [o.label for o in options],
            next(o.label for o in options if o.id == recommended),
            "the researcher is away",
        )
        return default, False, "code"
    refusal = ""
    for _ in range(MAX_REFUSALS + 1):
        answer = await ctx.ask_async(
            question(found, refusal, own, asked), options, recommended, _WHY, counted=False
        )
        if answer.by != "researcher":
            return default, False, "code"  # an auto run applies the recommended option
        if answer.option_id == TOP:
            _keep_choice(ctx, ws, TOP)
            return [top], True, "researcher"
        if answer.option_id == QUESTION and asked:
            _keep_choice(ctx, ws, QUESTION)
            return list(asked), True, "researcher"
        if answer.option_id != CHOOSE:
            refusal = f"choose one of the {len(options)} options"
            continue
        picked = answer.params.get("ids", [])
        if isinstance(picked, str):
            picked = [p.strip() for p in picked.split(",") if p.strip()]
        if (refusal := gaps.pick_refusal(picked, ranked) or "") == "":
            _keep_choice(ctx, ws, _pairs_word(ranked, list(picked)))
            return list(picked), True, "researcher"
    return default, False, "code"


# -- the six sentences --------------------------------------------------------------------------


def _task(ws: Workspace, gap: dict[str, Any], nonce: str) -> dict[str, Any]:
    protocol = Protocol.model_validate(ws.get("protocol"))
    titles = {r["record_id"]: r["title"] for r in ws.get("records") or []}
    members = [c for c in ws.get("cards") or [] if c["card_id"] in gap["card_ids"]]
    concepts = [
        *(c for c in protocol.exposures if c.key == gap["exposure"]),
        *(c for c in protocol.outcomes if c.key == gap["outcome"]),
    ]
    dictionary = snapshot_view.dictionary(ws.get("snapshot") or {})
    timeline = Timeline.of_snapshot(ws.get("snapshot") or {})
    of_gap = {gap[k] for k in _COLUMN_KEYS if k in gap}
    return {
        "gap": {
            "label": gap["label"],
            "meaning": gaps.kind_words(gap),
            "studies": gap["studies"],
            "certainty_ceiling": gap["certainty"],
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
                        if col in dictionary and (not of_gap or col in of_gap)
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
    """The six sentences of one gap and the findings of their checks: four from code, two from one
    model call. A check that still fails after one retry stays as a finding."""
    card_ids = list(gap["card_ids"])
    built = gaps.built_sentences(gap)

    def sentence_problems(answer: _Anatomy) -> list[str]:
        return gaps.anatomy_problems(answer.evidence_needed, answer.assumption)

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
        "sentences": built,
        "findings": [],
        "tags": [],
    }
    if result.output is None:
        record["findings"] = [f"the model gave no explanation: {result.reason}"]
        return record
    answer = result.output
    record["sentences"] = gaps.six_sentences(built, answer.evidence_needed, answer.assumption)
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
    return record


def anatomy_findings(ws: Workspace) -> list[str]:
    """The failed checks of the explanations, as gaps of the stage."""
    return [f"gap {a['label']}: {f}" for a in ws.get(gaps.ANATOMY) or [] for f in a["findings"]]


# -- the call -----------------------------------------------------------------------------------


async def _choose(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    found = gaps.candidates(ws, _student_cell(ws), _student_columns(ws))
    ws.put(gaps.CANDIDATES, found, Actor.code)
    ranked = found["ranked"]
    visible = ranked[:_SHOWN]
    ctx.content(
        SynthesisRanked(
            key="ranking",
            scope="stage-07",
            ranking=[
                RankedGap(gap_id=g["id"], priority=index, text=g["label"])
                for index, g in enumerate(visible, 1)
            ],
            gaps=[
                Gap(
                    id=g["id"],
                    text=gaps.line(g).removeprefix(f"- {g['id']}: "),
                    from_=g["card_ids"],
                )
                for g in visible
            ],
        )
    )
    chosen = ws.get(gaps.SELECTED)
    on_map = {(c["exposure"], c["outcome"]) for c in found["ranked"]}
    if chosen is None or any((c["exposure"], c["outcome"]) not in on_map for c in chosen["cells"]):
        if ranked:
            own = _outcome_gaps(ws, ranked)
            asked = _question_gaps(ws, ranked)
            carried = carried_choice(ctx, ws, ranked, asked)
            if carried is not None:
                picked, confirmed, by = carried, True, "researcher"
            else:
                picked, confirmed, by = await _decide(ctx, found, own, asked, ws)
            chosen = _selection(ranked, picked, confirmed, by, own)
        else:
            chosen = {"ids": [], "cells": [], "confirmed": False, "by": "code"}
        ws.put(gaps.SELECTED, chosen, Actor.user if chosen["confirmed"] else Actor.code)
        ledger.record_gaps(ws, chosen)
    for gap in ranked:
        explained = {a["gap_id"] for a in ws.get(gaps.ANATOMY) or []}
        if gap["id"] in chosen["ids"] and gap["id"] not in explained:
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
