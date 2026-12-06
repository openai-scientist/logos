"""An independent reading of what each third column is to the pair of a hypothesis.

The agent states the role of a third column in its parts (``Confounder.parts``) and code derives
the role. A second call, made with the stage's reviewer model, states the same parts for the same
columns of one pair from the dictionary, the passages the dataset stage found and the question
only: it never sees the agent's parts, its cards or a statistic of the rows. One call per pair
covers every column the agent or the rivals named for it, and a pair is read once.

What the reading does (``settle``):

- it agrees with the agent's proposal, or one of the two leaves the role open (``cannot_tell``):
  the proposal stands;
- the two give two roles: a ``contested`` record replaces the proposal and carries both readings.
  No order is then expected for the column, and the finding names the two readings and asks its
  order question first;
- no agent proposed a role (a column only the rivals named): the reading is recorded as a
  one-shot proposal."""

from __future__ import annotations

import json
from typing import Any

from logos_contract.handoff import RivalKind
from logos_contract.handoff_dataset import Timeline
from logos_contract.handoff_decisions import (
    COVARIATE_ROLE,
    ROLE_PARTS,
    Challenge,
    RoleParts,
    RoleReading,
    differing_parts,
    role_of,
    role_subject,
)
from logos_engine import Finish, decisions
from logos_engine.agent import Trace, run_call_blocking
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel

from logos_hypothesis import ledger, snapshot_view, time_order
from logos_hypothesis.evidence import rivals
from logos_hypothesis.framing import RULE
from logos_hypothesis.hypotheses import _hypotheses

#: The workspace object of the readings: ``{subject: {"role", "parts"}}`` per pair and column.
READINGS = "role_readings"

SYSTEM = f"""You read what each third column is to one pair of columns of a table: an exposure \
and an outcome. You see the research question, the dictionary rows of the pair and of the third \
columns, and the passages of the table's documentation that speak of them. Nothing else.

For each third column, answer each part with yes, no or cannot_tell, one sentence on why, and \
the source you read it from (a passage ref listed in the task), or an empty source when you \
assume it:
- exposure_changes_it: can the exposure change this column?
- outcome_changes_it: can the outcome change this column?
- it_changes_exposure: can this column change the exposure?
- it_changes_outcome: can this column change the outcome?
- fixed: when is this column fixed relative to the exposure: before, same_time, after or \
cannot_tell?

Think of how the column is made and when it is recorded in the setting the question describes. \
Say cannot_tell when the task does not let you judge a part; never guess a direction you cannot \
argue. Answer every listed column once.

{RULE}"""


class ColumnReading(BaseModel):
    column: str
    parts: RoleParts


class ReadingAnswer(BaseModel):
    columns: list[ColumnReading]


def _passages(snapshot: dict[str, Any], columns: list[str]) -> list[dict[str, str]]:
    """The passages the dataset stage found about ``columns``: the ref and what it says."""
    found = []
    for r in snapshot.get("decisions") or []:
        refs = [ref for ref in r.get("evidence_refs") or [] if ref.startswith("passage:")]
        if refs and r.get("subject") in columns:
            found += [
                {"ref": ref, "column": r["subject"], "says": r.get("reason", "")} for ref in refs
            ]
    timeline = Timeline.of_snapshot(snapshot)
    for column in columns:
        claim = timeline.columns.get(column)
        if claim is not None and claim.evidence is not None:
            found.append(
                {
                    "ref": f"passage:{claim.source}:{claim.evidence.locator}",
                    "column": column,
                    "says": claim.evidence.quote,
                }
            )
    return found


def _question(snapshot: dict[str, Any]) -> str:
    return next(
        (str(r["question"]) for r in snapshot.get("question_map") or [] if r.get("question")), ""
    )


def columns_by_pair(ws: Workspace) -> dict[tuple[str, str], list[str]]:
    """The third columns of each column pair of the stored hypotheses: the columns the agent named
    as confounders and the columns of their confounder rivals, when the dictionary holds them."""
    dictionary = snapshot_view.dictionary(ws.get("snapshot") or {})
    told = ws.get(rivals.RIVALS) or {}
    found: dict[tuple[str, str], list[str]] = {}
    for h in _hypotheses(ws):
        named = [c["column"] for c in h.get("confounders") or [] if c.get("column")]
        named += [
            c
            for r in (told.get(h["id"]) or {}).get("rivals") or []
            if r.get("kind") == RivalKind.confounder
            for c in r.get("columns") or []
        ]
        for e in h["variables"]["exposure"]:
            for o in h["variables"]["outcome"]:
                ends = {e, o}
                kept = [c for c in named if c in dictionary and c not in ends]
                found[(e, o)] = list(dict.fromkeys([*found.get((e, o), []), *kept]))
    # every role the agent argued for a column pair, the brief's among them
    for r in ledger.held(ws):
        if (r.kind, r.by, r.stage) != (COVARIATE_ROLE, "agent", ledger.STAGE):
            continue
        pair, _, column = r.subject.rpartition(":")
        e, _, o = pair.partition("->")
        if column in dictionary and e in dictionary and o in dictionary and column not in (e, o):
            found[(e, o)] = list(dict.fromkeys([*found.get((e, o), []), column]))
    return {pair: columns for pair, columns in found.items() if columns}


def _task(snapshot: dict[str, Any], exposure: str, outcome: str, columns: list[str]) -> str:
    dictionary = snapshot_view.dictionary(snapshot)
    timeline = Timeline.of_snapshot(snapshot)

    def row(column: str) -> dict[str, Any]:
        return time_order.column_fields(dictionary[column], timeline)

    return json.dumps(
        {
            "question": _question(snapshot),
            "exposure": row(exposure),
            "outcome": row(outcome),
            "third_columns": [row(c) for c in columns],
            "passages": _passages(snapshot, [exposure, outcome, *columns]),
        },
        ensure_ascii=False,
    )


def _problems(answer: ReadingAnswer, columns: list[str], refs: set[str]) -> list[str]:
    said = [c.column for c in answer.columns]
    problems = []
    if missing := [c for c in columns if c not in said]:
        problems.append(f"answer every listed column; missing: {', '.join(missing)}")
    if extra := sorted(
        {c for c in said if c not in columns} | {c for c in said if said.count(c) > 1}
    ):
        problems.append(f"answer each listed column once and no other: {', '.join(extra)}")
    for c in answer.columns:
        problems += _item_problems(c, refs)
    return problems


def _item_problems(c: ColumnReading, refs: set[str]) -> list[str]:
    problems = []
    for key in ROLE_PARTS:
        source = getattr(c.parts, key).source
        if source and source not in refs:
            problems.append(
                f"{c.column}.{key} cites {source!r}, which is no passage of the task; leave "
                "the source empty when you assume it"
            )
    return problems


def _standing(answer: ReadingAnswer, columns: list[str], refs: set[str]) -> list[ColumnReading]:
    """The columns that stand on their own: listed, answered once, each source a passage of the
    task. A column that fails is read again at the next step; the others are kept."""
    said = [c.column for c in answer.columns]
    return [
        c
        for c in answer.columns
        if c.column in columns and said.count(c.column) == 1 and not _item_problems(c, refs)
    ]


def read(ctx: RunContext, ws: Workspace) -> list[str]:
    """Read every pair that has a third column not read yet, one call per pair; the subjects
    read. A call whose answer fails its checks after one retry reads nothing, and its pair is
    read again at the next step that calls this."""
    snapshot = ws.get("snapshot") or {}
    readings = dict(ws.get(READINGS) or {})
    written: list[str] = []
    for (exposure, outcome), columns in columns_by_pair(ws).items():
        todo = [c for c in columns if role_subject(exposure, outcome, c) not in readings]
        if not todo:
            continue
        refs = {p["ref"] for p in _passages(snapshot, [exposure, outcome, *todo])}

        def check(answer: ReadingAnswer, trace: Trace, todo=todo, refs=refs) -> list[str]:
            return [] if trace.final else _problems(answer, todo, refs)

        result = run_call_blocking(
            ctx,
            f"roles-{exposure}-{outcome}",
            role="review",
            system=SYSTEM,
            task=_task(snapshot, exposure, outcome, todo),
            finish=Finish(ReadingAnswer, check),
            repairs=1,
        )
        if result.output is None:
            continue
        for c in _standing(result.output, todo, refs):
            subject = role_subject(exposure, outcome, c.column)
            readings[subject] = {
                "role": role_of(c.parts),
                "parts": c.parts.model_dump(mode="json"),
            }
            written.append(subject)
    if written:
        ws.put(READINGS, readings, Actor.agent)
    return written


def settle(ws: Workspace) -> None:
    """Weigh each reading against the record in force for its column (see the module)."""
    for subject, reading in (ws.get(READINGS) or {}).items():
        parts = RoleParts.model_validate(reading["parts"])
        challenge = RoleReading(by="challenge", role=role_of(parts), parts=parts)
        current = ledger.in_force(ledger.held(ws), COVARIATE_ROLE, subject)
        if current is None or (
            current.by == "agent" and current.parts is None and not current.readings
        ):
            # nobody argued the column's role in parts: the reading is a one-shot proposal
            ledger.note(
                ws,
                kind=COVARIATE_ROLE,
                subject=subject,
                by="agent",
                guess=True,
                **ledger.role_fields(parts),
            )
            continue
        if current.by != "agent" or current.parts is None:
            continue  # the researcher's word, or a record already contested
        proposal = RoleReading(
            by="proposal", role=str(current.value), parts=current.parts, record_id=current.id
        )
        if "cannot_tell" in (proposal.role, challenge.role) or proposal.role == challenge.role:
            continue
        differ = ", ".join(differing_parts(current.parts, parts)) or "no single part"
        reason = (
            f"two readings of the parts disagree on {differ}: the proposal reads a "
            f"{proposal.role.replace('_', ' ')}, the independent reading a "
            f"{challenge.role.replace('_', ' ')}"
        )
        ledger.note(
            ws,
            kind=COVARIATE_ROLE,
            subject=subject,
            value="contested",
            by="agent",
            reason=reason,
            evidence_refs=current.evidence_refs,
            readings=[proposal, challenge],
        )
        # the disagreement is also a challenge the deciding agent answers before the selection
        _challenge(ws, subject, f"{ledger.STAGE}-reading-{subject}", f"An independent {reason}.")


def _challenge(ws: Workspace, subject: str, cid: str, issue: str) -> None:
    """Attach an open challenge to the role in force on ``subject``, once; not to the
    researcher's, which only the researcher changes."""
    with ws.exclusive():
        held = ledger.held(ws)
        target = ledger.in_force(held, COVARIATE_ROLE, subject)
        if target is None or target.by == "researcher":
            return
        found = Challenge(id=cid, stage=ledger.STAGE, severity="major", issue=issue)
        changed = decisions.challenge(held, target.id, found)
        if any(c.id == cid for r in held for c in r.challenges) or changed == held:
            return
        ws.put(decisions.OBJECT, [r.model_dump(mode="json") for r in changed], Actor.code)


def challenge_by_rivals(ws: Workspace, rivals_of: dict[str, Any]) -> None:
    """A rival explanation that names a column as a common cause of a pair challenges the role
    in force of that column for the pair when that role is not a common cause."""
    for h in _hypotheses(ws):
        for rival in (rivals_of.get(h["id"]) or {}).get("rivals") or []:
            if rival.get("kind") != RivalKind.confounder:
                continue
            for column in rival.get("columns") or []:
                for e, o in ledger.pairs(h):
                    subject = role_subject(e, o, column)
                    role = ledger.in_force(ledger.held(ws), COVARIATE_ROLE, subject)
                    if role is None or role.value == "common_cause":
                        continue
                    _challenge(
                        ws,
                        subject,
                        f"{ledger.STAGE}-rival-{h['id']}-{subject}",
                        f"A rival explanation of {h['id']} names {column} as a common cause of "
                        f"the pair: {rival.get('statement') or ''}".rstrip(": "),
                    )


def challenge(ctx: RunContext, ws: Workspace) -> None:
    """Read the pairs not read yet and weigh every reading against the proposals; a rival that
    names a column as a common cause challenges a role that says otherwise."""
    read(ctx, ws)
    settle(ws)
    challenge_by_rivals(ws, ws.get(rivals.RIVALS) or {})
