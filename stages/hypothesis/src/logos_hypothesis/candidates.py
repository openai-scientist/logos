"""The candidate pool: what the run holds that could become a hypothesis, served as facts.

Code lists four kinds of candidate from records it already keeps: the pairs of the exploration
scans that cleared the false discovery rate (rank and direction, never a size), the rivals of the
hypotheses with their own predictions and the check on the exploration rows, the cells of the
evidence map with their direct and indirect studies (a chosen gap stays when it holds none, with
the bases a proposal on it can use), and the dictionary columns that may modify an effect. It
judges none. The agent records one disposition for each candidate it considered: propose it under
a hypothesis, merge it with another, leave it with a reason, or name the data it would need.

Readiness is kept per origin of hypothesis, literature and data. A row is green when a hypothesis
of that origin stands on a record that traces back; otherwise it is red and says what was looked
at. A red row is a limit the hand-off states: it blocks nothing and asks for no count."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff import CandidateDisposition
from logos_contract.words import DIRECTION_WORDS
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from logos_engine.harness.contract import current_unit
from pydantic import BaseModel, Field, ValidationError

from logos_hypothesis import exploration, gaps, snapshot_view
from logos_hypothesis.evidence import rivals
from logos_hypothesis.hypotheses import (
    DATA,
    EXPLORATION_SCANS,
    PROPOSE,
    SELECT_SET,
    _hypotheses,
    question_columns,
    researcher_claim,
    trace_problems,
)

POOL = "candidate_pool"
DISPOSITIONS = "candidate_dispositions"
RECORD_DISPOSITIONS = ActionType(
    name="hypothesis.record_dispositions", group=ActionGroup.read_compute
)
TOOL = "record_dispositions"

LITERATURE = "literature"
#: The origins that readiness reports on, in the order it lists them.
KINDS = (LITERATURE, DATA)
#: The most modifier columns the pool lists.
_MODIFIERS = 12
#: The most effects the pool shows for one card of a cell.
_CARD_EFFECTS = 3
#: The most characters of the quote of one effect the pool shows.
_QUOTE_CHARS = 160

Action = Literal["propose", "merge", "leave", "need_data"]


def _scans(ws: Workspace) -> list[dict[str, Any]]:
    return exploration.agent_view(ws, ws.get(EXPLORATION_SCANS) or [])


def _data_candidates(ws: Workspace) -> list[dict[str, Any]]:
    return [
        {
            "id": f"data:{scan['scan_id']}:{c['rank']}",
            "kind": "data",
            "scan_id": scan["scan_id"],
            "rank": c["rank"],
            "exposure": c["exposure"],
            "outcome": c["outcome"],
            "direction": c["direction"],
            "says": DIRECTION_WORDS[c["direction"]],
            "scan_rows": scan.get("rows"),
            "pairs_tested": scan.get("pairs_tested"),
        }
        for scan in _scans(ws)
        if scan.get("status") == "answered"
        for c in scan["candidates"]
    ]


def _rival_candidates(ws: Workspace) -> list[dict[str, Any]]:
    found = []
    for hid, record in (ws.get(rivals.RIVALS) or {}).items():
        for n, rival in enumerate(record.get("rivals") or [], start=1):
            found.append(
                {
                    "id": f"rival:{hid}#{n}",
                    "kind": "rival",
                    "of": hid,
                    "rival_kind": rival.get("kind"),
                    "statement": rival.get("statement"),
                    "columns": rival.get("columns") or [],
                    "prediction": rival.get("prediction") or "",
                    "distinguishable": bool(rival.get("distinguishable")),
                    "check": rival.get("distinguishing_note") or "",
                    **({"scan_id": rival["scan_id"]} if rival.get("scan_id") else {}),
                }
            )
    return found


def _card_line(card: dict[str, Any], appraisal: dict[str, Any], indirect: bool) -> dict[str, Any]:
    """One card of a cell in a few words: who was studied, how, which way each effect went and the
    start of its quote, so a proposal that cites the card needs no read of the object ``cards``."""

    def said(field: str) -> str:
        return (card.get(field) or {}).get("value") or ""

    return {
        "card_id": card["card_id"],
        "indirect": indirect,
        "population": said("population"),
        "setting": said("setting"),
        "design": said("design"),
        "population_match": appraisal.get("population_match"),
        "effects": [
            {
                **{
                    k: e.get(k)
                    for k in (
                        "exposure_column",
                        "outcome",
                        "direction",
                        "measure",
                        "result_population",
                    )
                },
                "quote": (e.get("quote") or "")[:_QUOTE_CHARS],
            }
            for e in (card.get("effects") or [])[:_CARD_EFFECTS]
        ],
    }


def _literature_candidates(ws: Workspace) -> list[dict[str, Any]]:
    protocol = ws.get("protocol") or {}
    cards = {c["card_id"]: c for c in ws.get("cards") or []}
    appraised = {a["card_id"]: a for a in ws.get("appraisals") or []}
    label = {
        c["key"]: c.get("label", c["key"])
        for c in [*protocol.get("exposures", []), *protocol.get("outcomes", [])]
    }
    chosen: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for pick in (ws.get(gaps.SELECTED) or {}).get("cells") or []:
        chosen.setdefault((pick["exposure"], pick["outcome"]), []).append(pick)
    found = []
    for cell in (ws.get("evidence_map") or {}).get("cells") or []:
        indirect_ids = set(cell.get("indirect_card_ids") or [])
        indirect = len(indirect_ids)
        related = len(cell.get("related_card_ids") or [])
        picks = chosen.get((cell["exposure"], cell["outcome"]), [])
        if not (cell["study_count"] or related or picks):
            continue
        lines = [
            _card_line(cards[i], appraised.get(i) or {}, i in indirect_ids)
            for i in dict.fromkeys(
                [*(cell.get("card_ids") or []), *(cell.get("related_card_ids") or [])]
            )
            if i in cards
        ]
        found.append(
            {
                "id": f"literature:{cell['exposure']}x{cell['outcome']}",
                "kind": "literature",
                "exposure": cell["exposure"],
                "outcome": cell["outcome"],
                "label": f"{label.get(cell['exposure'])} x {label.get(cell['outcome'])}",
                "direct_studies": cell["study_count"] - indirect,
                "indirect_studies": indirect,
                "related_studies": related,
                "directions": cell.get("directions") or {},
                "certainty": cell.get("certainty"),
                "testable": cell.get("testable"),
                "gaps": cell.get("gaps") or [],
                "cards": lines,
                **(
                    {
                        "chosen_gap": [
                            {k: p[k] for k in ("exposure_column", "outcome_column") if k in p}
                            for p in picks
                        ],
                        "bases": _bases(ws, picks, bool(lines)),
                    }
                    if picks
                    else {}
                ),
            }
        )
    shown = {c["card_id"] for candidate in found for c in candidate["cards"]}
    titles = {r["record_id"]: r["title"] for r in ws.get("records") or []}
    for card_id, card in cards.items():
        if card_id in shown or not (purpose := card.get("extraction_reason")):
            continue
        found.append(
            {
                "id": f"literature:{card_id}",
                "kind": "literature",
                "label": titles.get(card["record_id"], card_id),
                "reading_purpose": purpose,
                "direct_studies": 0,
                "indirect_studies": 0,
                "related_studies": 0,
                "cards": [_card_line(card, appraised.get(card_id) or {}, False)],
            }
        )
    return found


def _bases(ws: Workspace, picks: list[dict[str, Any]], has_cards: bool) -> dict[str, str]:
    """The bases a proposal on a chosen gap can use, each with what it asks: a gap rests on a card
    of the cell, a question on a column the question names, a theory on a mechanism."""
    named = question_columns(ws)
    found = {}
    if has_cards:
        found["gap"] = "cite a card of this cell"
    if any(
        p.get("exposure_column") in named["exposure"] or p.get("outcome_column") in named["outcome"]
        for p in picks
    ):
        found["question"] = "a column of this gap is one the question names"
    found["theory"] = "write the mechanism in one sentence"
    return found


def _modifier_candidates(ws: Workspace) -> list[dict[str, Any]]:
    snapshot = ws.get("snapshot") or {}
    named = {c for h in _hypotheses(ws) for side in h["variables"].values() for c in side}
    rows = [
        row
        for column, row in snapshot_view.dictionary(snapshot).items()
        if (row.get("role") or "other") in ("covariate", "other") and column not in named
    ]
    return [
        {
            "id": f"modifier:{row['column']}",
            "kind": "modifier",
            "column": row["column"],
            "meaning": row.get("meaning") or row.get("description") or "",
        }
        for row in rows[:_MODIFIERS]
    ]


def build_pool(ws: Workspace) -> list[dict[str, Any]]:
    """Every candidate with its current disposition: the agent's, or the hypothesis that already
    stands on it."""
    pool = [
        *_data_candidates(ws),
        *_rival_candidates(ws),
        *_literature_candidates(ws),
        *_modifier_candidates(ws),
    ]
    given = {d.candidate_id: d.model_dump(mode="json") for d in dispositions(ws)}
    by_rank = {
        (h["exploration"]["scan_id"], h["exploration"]["rank"]): h["id"]
        for h in _hypotheses(ws)
        if h.get("exploration")
    }
    for c in pool:
        if c["id"] in given:
            c["disposition"] = given[c["id"]]
        elif c["kind"] == "data" and (c["scan_id"], c["rank"]) in by_rank:
            c["disposition"] = {
                "action": "propose",
                "hypothesis_id": by_rank[c["scan_id"], c["rank"]],
            }
    return pool


def pool_view(ws: Workspace, _stored: Any) -> list[dict[str, Any]]:
    """The pool as the agent reads it. It is built from the records at each read, so a rival the
    agent has just written or a hypothesis it has just proposed shows."""
    return build_pool(ws)


def pool_pairs(shown: Any) -> list[tuple[str, str]]:
    """The pairs of the exploration scans the served pool shows (rank and direction only)."""
    return [(str(c["exposure"]), str(c["outcome"])) for c in shown or [] if c["kind"] == "data"]


def open_pool(ctx: RunContext, ws: Workspace, keys: list[str]) -> None:
    """Make the pool readable when the task of the hypotheses starts."""
    if "hypotheses" in keys and ws.get(POOL) is None:
        ws.put(POOL, {"built_for": "hypotheses"}, Actor.code)


# -- the disposition of each candidate ------------------------------------------------------------


class Disposition(BaseModel):
    candidate_id: str = Field(description="An id of the object candidate_pool.")
    action: Action = Field(
        description="propose: a hypothesis stands on it (give hypothesis_id, proposed with "
        "propose_hypothesis). merge: it repeats another candidate or hypothesis (give "
        "merged_with). leave: you judge it not worth testing now (give the reason). need_data: "
        "the table cannot test it (say in needs what data it would take)."
    )
    hypothesis_id: str = ""
    merged_with: str = Field(
        "", description="A candidate id of the pool or a hypothesis id this one repeats."
    )
    reason: str = Field(min_length=1, description="Why, in one plain sentence.")
    needs: str = ""


class DispositionsArgs(BaseModel):
    dispositions: list[Disposition] = Field(
        min_length=1,
        description="One per candidate you considered. A call replaces your earlier word on the "
        "same candidate.",
    )


def _link_problem(c: dict[str, Any], d: Disposition, held: dict[str, dict[str, Any]]) -> str:
    """Why a proposed candidate does not stand under the hypothesis named, or an empty string."""
    h = held.get(d.hypothesis_id)
    if h is None:
        return f"{d.hypothesis_id or 'no hypothesis'} is not a hypothesis; propose it first"
    if c["kind"] == "data":
        trace = h.get("exploration") or {}
        if (trace.get("scan_id"), trace.get("rank")) != (c["scan_id"], c["rank"]):
            return (
                f"{h['id']} does not carry the scan trace of rank {c['rank']}: propose it with "
                "scan_rank"
            )
    if c["kind"] == "literature":
        cited = {i for step in h["evidence_trail"] for i in step.get("card_ids") or []}
        same_pair = (h["exposure"], h["outcome"]) == (c.get("exposure"), c.get("outcome"))
        if not same_pair and cited.isdisjoint(card["card_id"] for card in c["cards"]):
            return f"{h['id']} has a different pair and cites no card from {c['id']}"
    if c["kind"] == "rival":
        original = held.get(c["of"])
        if original is not None and (
            h["id"] == original["id"] or h["claim_key"] == original["claim_key"]
        ):
            return "link the rival to a distinct hypothesis with its own prediction"
        difference = h.get("difference") or {}
        changed_columns = {
            col
            for role, names in h["variables"].items()
            for col in names
            if col not in ((original or {}).get("variables") or {}).get(role, [])
        }
        if difference.get("from_id") != original["id"] and not changed_columns.intersection(
            c["columns"]
        ):
            return "link a hypothesis that contrasts with the original or tests the rival's columns"
    return ""


def dispositions(ws: Workspace) -> list[CandidateDisposition]:
    """Read stored dispositions, leaving malformed earlier rows open for the agent to revisit."""
    found = []
    for row in ws.get(DISPOSITIONS) or []:
        try:
            found.append(CandidateDisposition.model_validate(row))
        except ValidationError:
            continue
    return found


def _record(ctx: RunContext, args: DispositionsArgs) -> dict[str, Any]:
    ws = current_workspace()
    pool = {c["id"]: c for c in build_pool(ws)}
    held = {h["id"]: h for h in _hypotheses(ws)}
    stored = {d.candidate_id: d.model_dump(mode="json") for d in dispositions(ws)}
    errors: list[str] = []
    for d in args.dispositions:
        c = pool.get(d.candidate_id)
        if c is None:
            errors.append(f"{d.candidate_id} is no candidate of the pool")
        elif not (reason := d.reason.strip()):
            errors.append(f"{d.candidate_id}: give a reason")
        elif d.action == "propose" and (why := _link_problem(c, d, held)):
            errors.append(f"{d.candidate_id}: {why}")
        elif d.action == "merge" and (
            not d.merged_with
            or d.merged_with == d.candidate_id
            or (d.merged_with not in pool and d.merged_with not in held)
        ):
            errors.append(f"{d.candidate_id}: merged_with names no other candidate or hypothesis")
        elif d.action == "need_data" and not d.needs.strip():
            errors.append(f"{d.candidate_id}: say in needs what data it would take")
        else:
            record = CandidateDisposition.model_validate({**d.model_dump(), "reason": reason})
            stored[d.candidate_id] = record.model_dump(mode="json")
    ws.put(DISPOSITIONS, list(stored.values()), Actor.agent)
    open_ids = [c["id"] for c in build_pool(ws) if "disposition" not in c]
    return {
        "recorded": len(args.dispositions) - len(errors),
        **({"errors": errors} if errors else {}),
        "candidates_without_disposition": open_ids,
    }


def tools() -> list[HarnessTool]:
    tool = Tool(
        TOOL,
        "Record what you did with each candidate of the object candidate_pool that you "
        "considered: propose it under a hypothesis you proposed, merge it with a repeat, leave it "
        "with a reason, or name the data it would need. A data candidate you proposed with "
        "scan_rank is recorded by code.",
        DispositionsArgs,
        _record,
        mutates=True,
    )
    return [HarnessTool(tool, RECORD_DISPOSITIONS.name)]


# -- the end of the review ------------------------------------------------------------------------


def claims_only(*claims_keys: str):
    """A guard that lets the hypotheses and the set be written only where they belong: in the task
    of the outcome (or, without outcome tasks, of an item) in ``claims_keys``, in a question put
    to the researcher, and in a call made by code. Any other task, the literature review and the
    single-item repairs included, ends at its own items, so the hypotheses wait for the task that
    follows with its own budget."""
    allowed = (*(f"repair-{key}-" for key in claims_keys), "question:", "by_code:")

    def guard(action: Any, args: dict[str, Any]) -> str | None:
        if action.name not in (PROPOSE.name, SELECT_SET):
            return None
        unit = current_unit.get()
        if unit is None or unit.startswith(allowed):
            return None
        return (
            "this task is not the task of the hypotheses; propose them and select the set in the "
            "task that follows the literature review, which has its own budget"
        )

    return guard


# -- readiness per origin -------------------------------------------------------------------------


def _origin(h: dict[str, Any]) -> str | None:
    if h.get("origin") == DATA:
        return DATA
    if h.get("origin") == LITERATURE:
        support = h.get("evidence_support") or {}
        verdicts = support.get("verdicts") or []
        if not verdicts or any(v["verdict"] == "supports" for v in verdicts):
            return LITERATURE
        return None
    if researcher_claim(h) and any(
        card.get("role") == "support" and card.get("points_the_claims_way") is True
        for step in h.get("evidence_trail") or []
        for card in step.get("cards") or []
    ):
        return LITERATURE
    return None


def _answered(ws: Workspace) -> bool:
    return any(s.get("status") == "answered" for s in ws.get(EXPLORATION_SCANS) or [])


def _tried(ws: Workspace, kind: str, pool: list[dict[str, Any]]) -> str:
    """What was looked at for one origin, in facts the run holds."""
    if kind == DATA:
        answered = [
            s
            for s in ws.get(EXPLORATION_SCANS) or []
            if s.get("purpose") is None and s.get("status") == "answered"
        ]
        tested = sum(s.get("pairs_tested") or 0 for s in answered)
        found = [c for c in pool if c["kind"] == "data"]
        return f"{len(answered)} scan(s) tested {tested} pairs and {len(found)} cleared the rate"
    log = ws.get("search_log") or []
    cells = [
        c
        for c in pool
        if c["kind"] == "literature"
        and (c["direct_studies"] or c["indirect_studies"] or c["related_studies"])
    ]
    return (
        f"{len(log)} searches, {len(ws.get('cards') or [])} cards, {len(cells)} cells with a "
        f"study ({sum(c['indirect_studies'] for c in cells)} indirect studies)"
    )


def readiness(ws: Workspace, selected: list[str] | None = None) -> list[dict[str, Any]]:
    """One row per origin: green with the hypotheses that stand on it, or red with what was
    looked at and the agent's own reasons for each candidate it left. The data row of a run that
    answered no scan is not applicable: the scan's own gap says why."""
    pool = build_pool(ws)
    held = [h for h in _hypotheses(ws) if selected is None or h["id"] in selected]
    rows = []
    for kind in KINDS:
        ids = [h["id"] for h in held if _origin(h) == kind and not trace_problems(h, ws)]
        mine = [c for c in pool if c["kind"] == kind]
        if ids:
            rows.append({"kind": kind, "state": "green", "hypotheses": ids, "reason": ""})
            continue
        if kind == DATA and not _answered(ws):
            rows.append(
                {
                    "kind": kind,
                    "state": "not_applicable",
                    "hypotheses": [],
                    "reason": ws.get(exploration.EXPLORATION_GAP)
                    or "no exploration scan was answered, so no pair was explored",
                }
            )
            continue
        said = [c for c in mine if "disposition" in c]
        why = [
            f"{c['id']}: {c['disposition']['action']}, {c['disposition'].get('reason', '')}"
            for c in said
        ]
        rows.append(
            {
                "kind": kind,
                "state": "red",
                "hypotheses": [],
                "candidates": len(mine),
                "with_disposition": len(said),
                "reason": "; ".join(
                    [_tried(ws, kind, pool), *(why or ["no candidate was considered"])]
                ),
            }
        )
    return rows


def check_kind(kind: str):
    """The check of one readiness row. A row with every candidate considered, or with none to
    consider, states its limit and asks for nothing further."""

    def check(ws: Workspace) -> CheckResult:
        row = next(r for r in readiness(ws) if r["kind"] == kind)
        if row["state"] == "green":
            return CheckResult(True)
        if row["state"] == "not_applicable":
            return CheckResult(False, row["reason"], not_applicable=True)
        settled = row["candidates"] == row["with_disposition"]
        return CheckResult(
            False, f"no {kind}-origin hypothesis: {row['reason']}", not_applicable=settled
        )

    return check


def readiness_gaps(ws: Workspace, selected: list[str] | None = None) -> list[str]:
    """The red rows as limits of the hand-off, over the hypotheses it hands over."""
    return [
        f"no hypothesis of {r['kind']} origin: {r['reason']}"
        for r in readiness(ws, selected)
        if r["state"] == "red"
    ]


PINNED_QUESTION = "pinned_question"


def question_row(ws: Workspace) -> dict[str, Any] | None:
    """The row for the research question of an open case: green when a question is pinned, red
    with the goal the run answers otherwise. A run whose researcher stated a problem or a claim
    has no such row. It blocks nothing."""
    entry = ws.get("entry") or {}
    stated = entry.get("problem") and entry.get("problem_by", "researcher") == "researcher"
    reading = (ws.get("snapshot") or {}).get("question_reading") or {}
    goal_only = reading.get("input_kind") == "goal"
    if not goal_only and (entry.get("kind") != "explore_dataset" or stated):
        return None
    if ws.get(PINNED_QUESTION):
        return {"kind": "question", "state": "green", "hypotheses": [], "reason": ""}
    goal = entry.get("intent") or (ws.get("question") or {}).get("topic") or ""
    return {
        "kind": "question",
        "state": "red",
        "hypotheses": [],
        "reason": f"not pinned; the run answers the goal: {goal}",
    }
