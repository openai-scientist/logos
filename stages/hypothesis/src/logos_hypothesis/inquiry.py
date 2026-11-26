"""The inquiry of each hypothesis: the explanations that compete with it.

The agent writes the rivals of each hypothesis with ``write_rivals``, from the closed list of
``evidence.rivals``, as many as it finds and no fixed count; with no entries the tool has one model
call name them. A hypothesis without rivals is feedback to the agent and a gap of the stage, never
a block. Code finds what is surprising in each hypothesis (a pair from the exploration rows that
no stored study reports, a prediction against most studies of its cell, a cell whose studies
disagree), checks the entries, decides whether the table can tell each rival from its hypothesis
and, for a rival whose columns code can adjust for, runs that check on the exploration rows; the
check is logged as a scan, so the project record counts it. A model answer that still fails its
checks after one retry gives way, for that hypothesis, to the two rivals code writes itself, and
the failure is kept as a gap. The rivals name third columns and give them no role: the role of
each column of a confounder rival is read in its parts (``roles``). No step says which rival is
right."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff import Inquiry, Rival, RivalKind
from logos_contract.handoff_dataset import Timeline
from logos_contract.handoff_decisions import COLUMN_TIME, COVARIATE_ROLE, in_force, role_subject
from logos_contract.words import RIVAL_WORDS
from logos_engine import Finish, Tool
from logos_engine.agent import Trace, run_call_blocking
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import describe
from pydantic import BaseModel, Field

from logos_hypothesis import (
    exploration,
    ledger,
    refutation,
    roles,
    snapshot_view,
    study_intent,
    time_order,
)
from logos_hypothesis.evidence import brief, findings, rivals
from logos_hypothesis.evidence.evidence_map import cell_for_columns, prediction_is_shared
from logos_hypothesis.evidence.models import Card, GapType, Protocol, Record
from logos_hypothesis.framing import frame, nonce_for
from logos_hypothesis.hypotheses import DATA, _cell, _hypotheses, known_gaps

WRITE_RIVALS = ActionType(name="hypothesis.write_rivals", group=ActionGroup.object_drafting)

#: The most dictionary columns and cards the model reads.
_COLUMNS, _CARDS = 200, 40
_DIRECTED = {"> 0": False, "< 0": True}  # whether the prediction is a negative sign


def surprises(ws: Workspace, h: dict[str, Any]) -> list[str]:
    """What is surprising in a hypothesis, found by code from its basis and its cell."""
    found: list[str] = []
    cell = _cell(ws, h["exposure"], h["outcome"])
    cell = cell_for_columns(cell, h.get("variables")) if cell is not None else None
    if h.get("origin") == DATA and (cell is None or not cell.study_count):
        found.append("the exploration rows show this pair and no stored study reports it")
    if cell is not None and cell.study_count:
        if not prediction_is_shared(cell, h.get("prediction")):
            found.append("the prediction runs against most studies of its cell")
        if GapType.conflicting in cell.gaps:
            found.append("the studies of its cell disagree")
    return found


def _offered(row: dict[str, Any], timeline: Timeline) -> dict[str, Any]:
    """A dictionary row as the rivals call reads it: its meaning and its order, in words, with
    "no order known" for a column the timeline does not place."""
    fields = time_order.column_fields(row, timeline)
    tier, status = fields.pop("time_tier"), fields.pop("time_status")
    fields["order"] = "no order known" if tier is None else f"fixed {tier} ({status})"
    return fields


def _found_by_card(ws: Workspace) -> dict[str, list[str]]:
    """What each stored paper found, as the claims whose quote is in its abstract: a rival that
    a paper names is read from these, so it cites a card whose line code has checked."""
    raw = ws.get("protocol")
    protocol = Protocol.model_validate(raw) if raw else None
    records = {r["record_id"]: Record.model_validate(r) for r in ws.get("records") or []}
    checked, _ = findings.of_cards(
        [Card.model_validate(c) for c in ws.get("cards") or []],
        records,
        [*protocol.exposures, *protocol.outcomes] if protocol else [],
        ws.get("fulltext"),
    )
    by_card: dict[str, list[str]] = {}
    for f in checked:
        by_card.setdefault(f.card_id, []).append(f.claim)
    return by_card


def _third_cards(ws: Workspace, h: dict[str, Any]) -> dict[str, list[str]]:
    """The cards the brief of the cell of ``h`` names for each third variable that a column
    measures, by column."""
    entry = next(
        (
            e
            for e in ws.get(brief.OBJECT) or []
            if (e["exposure"], e["outcome"]) == (h["exposure"], h["outcome"])
        ),
        None,
    )
    return {
        v["column"]: list(v["card_ids"])
        for v in (entry or {}).get("third_variables") or []
        if v.get("column")
    }


def _task(ws: Workspace, todo: list[dict[str, Any]], nonce: str) -> dict[str, Any]:
    snapshot = ws.get("snapshot") or {}
    timeline = snapshot_view.current_timeline(ws, snapshot)
    dictionary = snapshot_view.dictionary(snapshot)
    held = ledger.held(ws)
    titles = {r["record_id"]: r["title"] for r in ws.get("records") or []}
    found = _found_by_card(ws)
    return {
        "hypotheses": [
            {
                "id": h["id"],
                "statement": h["statement"],
                "exposure_columns": h["variables"]["exposure"],
                "outcome_columns": h["variables"]["outcome"],
                "prediction": h["prediction"],
                "confounders": [c.get("name") for c in h.get("confounders") or []],
                "cards": list(h.get("card_ids") or []),
                "surprise": surprises(ws, h),
                "third_columns": rivals.third_columns(h, dictionary),
                "fixed_after_exposure": [
                    c
                    for c in rivals.third_columns(h, dictionary)
                    if rivals.after_exposure(held, h["variables"]["exposure"], c)
                ],
            }
            for h in todo
        ],
        "columns": [_offered(row, timeline) for row in list(dictionary.values())[:_COLUMNS]],
        # what the dataset stage found, by id: a rival may cite one as its ground
        **{
            k: v
            for k, v in snapshot_view.agent_view(ws, snapshot).items()
            if k in ("findings", "leads")
        },
        "cards": [
            {
                "card_id": c["card_id"],
                "title": frame(titles.get(c["record_id"], ""), nonce),
                "found": [frame(claim, nonce) for claim in found.get(c["card_id"], [])],
                "effects": [
                    {k: e.get(k) for k in ("exposure", "outcome", "direction", "measure")}
                    for e in c.get("effects") or []
                ],
            }
            for c in (ws.get("cards") or [])[:_CARDS]
        ],
    }


def _scan_note(scan: dict[str, Any] | None, prediction: str) -> tuple[str, str | None]:
    """The words a check on the exploration rows adds to a rival, and the scan it logged. Only
    the direction of the adjusted pair is read, never its size."""
    if scan is None:
        return "; the run has no exploration rows to check it on", None
    if scan.get("status") != "answered" or not scan.get("tests"):
        return rivals.UNREAD, scan["scan_id"]
    estimate = scan["tests"][0].get("estimate")
    if prediction not in _DIRECTED or estimate is None:  # a test of levels has no direction
        return "; the check ran on the exploration rows", scan["scan_id"]
    negative = estimate["negative"]
    held = "held" if negative == _DIRECTED[prediction] else "turned"
    return f"; on the exploration rows the predicted direction {held} after adjusting", scan[
        "scan_id"
    ]


def _told(
    ctx: RunContext, ws: Workspace, h: dict[str, Any], rival: dict[str, Any], timeline: Timeline
) -> dict[str, Any]:
    """``rival`` with code's word on whether the table tells it apart, after the check on the
    exploration rows when one applies."""
    dictionary = snapshot_view.dictionary(ws.get("snapshot") or {})
    told, note = rivals.distinguish(rival, h, timeline, dictionary)
    found = {**rival, "distinguishable": told, "distinguishing_note": note}
    exposure, outcome = h["variables"]["exposure"], h["variables"]["outcome"]
    adjust = rivals.adjusted_columns(rival, h, dictionary)
    if not told or rival["kind"] not in rivals.ADJUSTED:
        return found
    if len(exposure) == len(outcome) == 1:
        scan = exploration.adjusted_scan(ctx, ws, exposure[0], outcome[0], adjust)
        words, scan_id = _scan_note(scan, h["prediction"])
        found["distinguishing_note"] += words
        if scan_id:
            found["scan_id"] = scan_id
        if scan is not None and scan.get("status") == "answered" and scan.get("tests"):
            # the rival's words now show the agent what the exploration rows said of the pair
            exploration.log_reads(ws, "rival_check", [(exposure[0], outcome[0])])
    else:
        found["distinguishing_note"] += (
            "; not checked on the table: the hypothesis names more than one exposure or outcome "
            "column, and the check adjusts one pair"
        )
    return found


def researcher_records(
    ws: Workspace, h: dict[str, Any], rivals_of: list[dict[str, Any]]
) -> list[str]:
    """The ids of the records in force that the researcher wrote on the columns ``h`` and its
    rivals rest on: the order of a column (``column_time``) and what a third column is to the pair
    (``covariate_role``). An entry written when these were other records is stale."""
    dictionary = snapshot_view.dictionary(ws.get("snapshot") or {})
    held = ledger.held(ws)
    columns = dict.fromkeys(
        [
            *h["variables"]["exposure"],
            *h["variables"]["outcome"],
            *rivals.third_columns(h, dictionary),
            *(c for r in rivals_of for c in r.get("columns") or []),
        ]
    )
    found = []
    for column in columns:
        subjects = [(COLUMN_TIME, column)] + [
            (COVARIATE_ROLE, role_subject(e, o, column)) for e, o in ledger.pairs(h)
        ]
        for kind, subject in subjects:
            record = in_force(held, kind, subject)
            if record is not None and record.by == "researcher":
                found.append(record.id)
    return sorted(set(found))


def pending(ws: Workspace) -> list[dict[str, Any]]:
    """The hypotheses that have no rivals, or whose entry stands on researcher records that have
    changed since."""
    records = ws.get(rivals.RIVALS) or {}
    return [
        h
        for h in _hypotheses(ws)
        if h["id"] not in records
        or researcher_records(ws, h, records[h["id"]]["rivals"])
        != (records[h["id"]].get("records") or [])
    ]


def _checked(ws: Workspace) -> tuple[set[str], set[str]]:
    """The dictionary columns and the stored cards a rival may name."""
    columns = set(snapshot_view.dictionary(ws.get("snapshot") or {}))
    return columns, {c["card_id"] for c in ws.get("cards") or []}


def _grounds(ws: Workspace) -> set[str]:
    """The ids of the dataset findings and leads a rival may cite as its ground."""
    snapshot = ws.get("snapshot") or {}
    return {
        str(x["id"])
        for key in ("findings", "leads")
        for x in snapshot.get(key) or []
        if isinstance(x, dict) and x.get("id")
    }


def _no_rival_limit(ws: Workspace) -> str:
    """The limit of an entry with no rival: the agent named none. The counts of what the dataset
    stage recorded (leads, covariate columns) are said when there are any; the limit is advice
    and blocks nothing."""
    snapshot = ws.get("snapshot") or {}
    leads = len(snapshot.get("leads") or [])
    covariates = sum(
        1 for row in snapshot_view.dictionary(snapshot).values() if row.get("role") == "covariate"
    )
    if not leads and not covariates:
        return "the agent named no rival"
    return (
        f"the agent named no rival, though the dataset recorded leads: {leads}, "
        f"covariate columns: {covariates}"
    )


def _store(
    ctx: RunContext,
    ws: Workspace,
    todo: list[dict[str, Any]],
    given: dict[str, rivals.EntryAnswer],
    missing: str,
) -> list[str]:
    """Check, tell apart and store the rivals ``given`` for each hypothesis of ``todo``; a
    hypothesis with no entry, or whose entry fails the checks, gets the rivals code writes and the
    failure (``missing`` for no entry) is kept as a gap. Returns the ids written."""
    records = dict(ws.get(rivals.RIVALS) or {})
    columns, cards = _checked(ws)
    grounds = _grounds(ws)
    ids = [h["id"] for h in todo]
    rewritten = [i for i in ids if i in records]
    timeline = Timeline.of_snapshot(ws.get("snapshot") or {})
    held = ledger.held(ws)
    for h in todo:
        entry = given.get(h["id"])
        failed = (
            rivals.entry_problems(entry, columns, cards, held, h["variables"]["exposure"], grounds)
            if entry is not None
            else [missing]
        )
        if entry is not None and not entry.rivals and not failed:
            # an empty list is the agent's answer: code writes its own rival and the limit shows
            failed = [_no_rival_limit(ws)]
        kept = [r.model_dump() for r in entry.rivals] if entry is not None and not failed else []
        kept = rivals.with_brief_cards(kept, _third_cards(ws, h))
        written = rivals.with_line(kept) if kept else rivals.by_code(h)
        told = [_told(ctx, ws, h, r, timeline) for r in written]
        records[h["id"]] = {
            "rivals": told,
            "surprise": surprises(ws, h),
            "by": "model" if kept else "code",
            "findings": failed,
            "records": researcher_records(ws, h, told),
        }
        ws.put(rivals.RIVALS, records, Actor.agent)
    confounders_from_rivals(ws, records, ids, rewritten)
    return ids


def write_rivals(ctx: RunContext, ws: Workspace) -> list[str]:
    """Name, check and tell apart the rivals of every hypothesis that has none, or whose entry
    stands on researcher records that have changed since, with one model call; returns the ids
    written. It changes nothing when every hypothesis has its rivals as the records stand. The
    agent asks for it through ``write_rivals`` with no entries."""
    todo = pending(ws)
    if not todo:
        return []
    columns, cards = _checked(ws)
    ids = [h["id"] for h in todo]
    exposure_of = {h["id"]: h["variables"]["exposure"] for h in todo}

    def problems(answer: rivals.RivalsAnswer) -> list[str]:
        mine = [e for e in answer.entries if e.hypothesis_id in ids]
        held = ledger.held(ws)
        return [
            *rivals.answer_problems(answer, ids),
            *(
                p
                for e in mine
                for p in rivals.entry_problems(
                    e, columns, cards, held, exposure_of[e.hypothesis_id], _grounds(ws)
                )
            ),
        ]

    def check(answer: rivals.RivalsAnswer, trace: Trace) -> list[str]:
        return [] if trace.final else problems(answer)

    name = f"rivals-{'-'.join(ids)}"
    result = run_call_blocking(
        ctx,
        name,
        role="stage",
        system=rivals.SYSTEM,
        task=json.dumps(_task(ws, todo, nonce_for(ctx, name)), ensure_ascii=False),
        finish=Finish(rivals.RivalsAnswer, check),
        repairs=1,
    )
    given = {e.hypothesis_id: e for e in result.output.entries} if result.output else {}
    missing = f"the model gave no rivals for it: {result.reason or 'no entry'}"
    return _store(ctx, ws, todo, given, missing)


class WriteRivalsArgs(BaseModel):
    entries: list[rivals.EntryAnswer] = Field(
        default_factory=list,
        description="The rivals of each hypothesis you write them for, one entry per hypothesis "
        "id. Leave empty to have one model call name them for every hypothesis that has none.",
    )


def _write_rivals(ctx: RunContext, args: WriteRivalsArgs) -> dict[str, Any]:
    ws = current_workspace()
    if not args.entries:
        written = write_rivals(ctx, ws)
    else:
        ids = [e.hypothesis_id for e in args.entries]
        known = {h["id"]: h for h in _hypotheses(ws)}
        columns, cards = _checked(ws)
        held = ledger.held(ws)
        problems = [
            *rivals.answer_problems(rivals.RivalsAnswer(entries=args.entries), ids),
            *(
                f"{i} is not a hypothesis; the hypotheses are {sorted(known)}"
                for i in ids
                if i not in known
            ),
        ]
        if not problems:
            problems = [
                p
                for e in args.entries
                for p in rivals.entry_problems(
                    e,
                    columns,
                    cards,
                    held,
                    known[e.hypothesis_id]["variables"]["exposure"],
                    _grounds(ws),
                )
            ]
        if problems:
            return {"error": "; ".join(problems)}
        written = _store(
            ctx, ws, [known[i] for i in ids], {e.hypothesis_id: e for e in args.entries}, ""
        )
    return {
        "written": written,
        "without_rivals": [h["id"] for h in pending(ws)],
    }


def tools() -> list[HarnessTool]:
    rules = describe(
        "The rivals of a hypothesis: what else would produce the same pattern in the table. Code "
        "checks every rival, decides whether the table can tell it from the hypothesis and never "
        "says which one is right; you do not judge that either. A rival is a kind, one plain "
        "sentence, the dictionary columns it names and the cards it rests on. The kinds: "
        + "; ".join(f"{k}: {w}" for k, w in RIVAL_WORDS.items())
        + ". Name a third column only when you can say from what it means how it would produce "
        "the pattern (dictionary_columns gives its meaning and its order); you need not name "
        "any. A column the exposure could set is a mediator, and a column that decides who is in "
        "the table, or that the exposure and the outcome both set, is a selection; neither is a "
        "cause of both. Cite a card when a study names the explanation.",
        (*rivals.ANSWER_RULES, *rivals.ENTRY_RULES),
    )
    return [
        HarnessTool(
            Tool(
                "write_rivals",
                f"{rules}\n\nCall it once the hypotheses stand, before confirm_covariate_roles: "
                "the roles question lists the third columns the rivals name. A researcher's "
                "typed order of a column rewrites the rivals that rest on it: call it again.",
                WriteRivalsArgs,
                _write_rivals,
                mutates=True,
            ),
            WRITE_RIVALS.name,
        )
    ]


def feedback(ws: Workspace) -> list[str]:
    """What the agent still owes on the rivals, as advice and never a block: the hypotheses with
    none (or whose rivals rest on a researcher's record that has changed)."""
    ids = [h["id"] for h in pending(ws)]
    return [f"{', '.join(ids)}: rivals missing or out of date; call write_rivals"] if ids else []


def confounders_from_rivals(
    ws: Workspace, records: dict[str, Any], ids: list[str], rewritten: Sequence[str] = ()
) -> None:
    """A hypothesis from the scan that names no confounder of its own, or whose rivals were
    written again: it takes the columns of its confounder rivals that the rule of a named
    confounder admits (a dictionary column outside the claim whose role is covariate or other)
    and that no record places after its exposure, so the hypothesis and its rivals agree."""
    dictionary = snapshot_view.dictionary(ws.get("snapshot") or {})
    held = ledger.held(ws)
    found = _hypotheses(ws)
    updated = []
    for h in found:
        if (
            h["id"] in ids
            and h.get("origin") == DATA
            and (not h.get("confounders") or h["id"] in rewritten)
        ):
            exposure = h["variables"]["exposure"]
            own = [
                e
                for e in h.get("confounders") or []
                if e.get("source") != "dictionary"
                and not (e.get("column") and rivals.after_exposure(held, exposure, e["column"]))
            ]
            taken = {e.get("column") for e in own}
            columns = dict.fromkeys(
                c
                for r in records[h["id"]]["rivals"]
                if r.get("kind") == RivalKind.confounder
                for c in r.get("columns") or []
                if c not in taken
                and rivals.adjustable(c, h, dictionary)
                and not rivals.after_exposure(held, exposure, c)
            )
            named = [
                {"name": c, "card_ids": [], "column": c, "source": "dictionary"} for c in columns
            ]
            h = {**h, "confounders": [*own, *named]} if named or h["id"] in rewritten else h
        updated.append(h)
    if updated != found:
        ws.put("hypotheses", updated, Actor.code)
        known_gaps(ws)


def before_item(ctx: RunContext, ws: Workspace, keys: Sequence[str]) -> None:
    """Read the roles of the third columns independently and test what each implies, when the
    selection is about to be made: the question that puts the set to the researcher then shows
    the rivals the agent wrote."""
    if "selected_set" in keys:
        # the intent the student stated is code's reading of their own words: it is said in the
        # question that offers the set, where they can reverse it
        study_intent.note(ws)
        roles.challenge(ctx, ws)
        refutation.check(ctx, ws)


def before_handoff(ctx: RunContext, ws: Workspace) -> None:
    """Read the roles of the third columns independently and test what each implies on the
    exploration rows, before the Skeptic reads the set and the hand-off carries it."""
    roles.challenge(ctx, ws)
    refutation.check(ctx, ws)
    study_intent.note(ws)
    ledger.record_after_roles(ws)


def rival_findings(ws: Workspace) -> list[str]:
    """The failed checks of the rivals, and the hypotheses nobody wrote rivals for, as gaps of the
    stage."""
    return [
        *(
            f"rivals of {hid} were written by code: {finding}"
            if record.get("by") == "code"
            else f"rivals of {hid}: {finding}"
            for hid, record in (ws.get(rivals.RIVALS) or {}).items()
            for finding in record.get("findings") or []
        ),
        *(
            f"rivals of {h['id']} were not written, so the hand-off carries the two code writes"
            for h in _hypotheses(ws)
            if h["id"] not in (ws.get(rivals.RIVALS) or {})
        ),
    ]


def inquiry_of(ws: Workspace, h: dict[str, Any]) -> Inquiry:
    """The inquiry the hand-off carries for ``h``. A hypothesis
    whose rivals were never written gets the rivals code writes, told apart without a check on
    the rows."""
    record = (ws.get(rivals.RIVALS) or {}).get(h["id"])
    if record is None:
        timeline = Timeline.of_snapshot(ws.get("snapshot") or {})
        dictionary = snapshot_view.dictionary(ws.get("snapshot") or {})
        found = []
        for rival in rivals.by_code(h):
            told, note = rivals.distinguish(rival, h, timeline, dictionary)
            found.append({**rival, "distinguishable": told, "distinguishing_note": note})
        record = {"rivals": found}
    # told apart as the records stand at the hand-off, not as they stood when written
    record = rivals.as_records_stand(record, h, ledger.held(ws)) or record
    return Inquiry(rivals=[Rival.model_validate(r) for r in record["rivals"]])
