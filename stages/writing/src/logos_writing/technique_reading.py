"""Which of the Writing Bank's techniques for the steps a section takes apply to this paper, read
against its plan and its record.

The bank ties techniques (how a writer does one step of a section well) to the steps of the
paper. A technique is knowledge of how such a step is done, not a finding about this paper:
whether it applies is read from what the paragraph is to say and from the record. A reader goes
through each technique of each step the plan took and says whether it applies (``yes``, ``no``,
``unclear``), on a ground it names by id (a paragraph of the plan, a ledger key, a field of the
study), and for a draft entry whether the entry's own reasoning stands for a paper of this kind.

Code keeps only what it can check: a ``yes`` or ``no`` that cites nothing the plan or the record
holds is ``unclear``. A second reader, who did not write the reading, checks every ``yes`` of a
draft entry; one it does not bear out is ``unclear``.

What each answer does, by the entry's status:

- applies: the section's writer is given it, with its ground; a draft one as the paper's own
  way of doing the step, never as a rule; an approved one as a rule the paper meets, or the
  researcher says why not;
- does not apply: not given, with the ground;
- unclear: an item of the checklist the paper ships with, as a suggestion.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from logos_writing.threat_reading import LEDGER, STUDY, held_refs

#: Where the reading is kept, in the step that reads it.
TECHNIQUE_TABLE = "TechniqueTable.json"

TECHNIQUE_READ = """\
You read the writing techniques a Writing Bank ties to the steps a paper's sections take, against
the paper's plan and its record, as an experienced author of such papers would.

For each technique (by its "key": the technique at one step of one section), say whether it
applies to this paper at that step:
- "yes" when what the paragraphs of that section are to say ("plan": their jobs and moves) and
  the record give the technique something to work on;
- "no" when they rule it out (the step carries nothing the technique is about);
- "unclear" when they do not say.
"ground": what of the plan or the record the answer rests on, in their own words. "refs": the ids
it cites, each one the plan or the record holds: a paragraph id of "plan", a ledger key, or a
field of "study" by its dotted path. A "yes" or "no" that cites nothing they hold is read as
"unclear".

Every technique whose status is "draft" is a suggestion of how the step may be done: read it as
any other; it never applies because it is listed. For a draft entry say also in "entry_holds"
whether its own reasoning stands for a paper of this kind, and why in "entry_note"."""

SECOND_READ = """\
You check another reader's reading of writing techniques against the same plan and record, as a
second author who did not write it. For each technique the reader says applies (by its "key"),
say "agree": true when the plan and the record its refs cite give the technique something to work
on at that step, and the entry's reasoning stands for a paper of this kind; false when they do
not. Say why, from them."""

Applies = Literal["yes", "no", "unclear"]


class TechniqueReading(BaseModel):
    key: str = Field(description="The technique's key, as given")
    applies: Applies
    ground: str = Field(default="", max_length=400)
    refs: list[str] = Field(default_factory=list)
    entry_holds: bool = True
    entry_note: str = Field(default="", max_length=300)


class TechniqueRead(BaseModel):
    readings: list[TechniqueReading]


class TechniqueVerdict(BaseModel):
    key: str
    agree: bool
    why: str = Field(default="", max_length=400)


class SecondTechniqueRead(BaseModel):
    verdicts: list[TechniqueVerdict]


def key_of(section: str, step: str, technique: str) -> str:
    return f"{section}/{step}/{technique}"


def read_problems(
    out: TechniqueRead, keys: list[str], record: dict[str, Any], ledger: Any, ids: set[str]
) -> list[str]:
    """What code checks of a reading: each technique read once, with a ground and refs the plan
    or the record holds for every answer that is not "unclear"."""
    said = [r.key for r in out.readings]
    problems = [f"read {k}" for k in keys if k not in said]
    problems += [f"{k} is not one of the techniques given" for k in said if k not in keys]
    problems += [f"{k} is read twice" for k in dict.fromkeys(said) if said.count(k) > 1]
    for r in out.readings:
        if r.applies == "unclear":
            continue
        if not r.ground.strip():
            problems.append(f"{r.key}: give the ground for '{r.applies}'")
        gone = [x for x in r.refs if not held_refs([x], record, ledger, ids)]
        if not r.refs:
            problems.append(f"{r.key}: name in refs what the ground cites, or answer 'unclear'")
        elif gone:
            problems.append(
                f"{r.key}: neither the plan nor the record holds {', '.join(gone)}; cite a "
                "paragraph id, a ledger key or a field of the study by its dotted path"
            )
    return problems


def read_techniques(
    ask,
    ctx,
    items: list[dict[str, Any]],
    plan: list[dict[str, Any]],
    study: dict[str, Any],
    ledger: Any,
    ledger_lines: list[str] = (),
) -> list[dict[str, Any]]:
    """The table of the techniques: each technique at each step a section took, whether it
    applies and on what ground, whether a second reader bore a draft "yes" out, and the bank's
    status of the entry. ``items``: the techniques, each with its section and step; ``plan``:
    the paragraphs of the plan. Empty with no technique to read."""
    if not items:
        return []
    for t in items:
        t["key"] = key_of(t["section"], t["step"], t["id"])
    keys = [t["key"] for t in items]
    ids = {p["paragraph_id"] for p in plan}
    record = dict(study)
    task = {
        "kind": "technique_read",
        "techniques": items,
        "plan": plan,
        STUDY: study,
        LEDGER: list(ledger_lines),
    }
    first, _ = ask(
        ctx,
        "technique-read",
        role="stage",
        system=TECHNIQUE_READ,
        task=task,
        schema=TechniqueRead,
        check=lambda o, final: read_problems(o, keys, record, ledger, ids),
    )
    readings = {r.key: r for r in first.readings if r.key in keys}
    by_key = {t["key"]: t for t in items}
    checked = [
        r.model_dump(mode="json")
        for r in readings.values()
        if r.applies == "yes" and by_key[r.key].get("status") != "approved"
    ]
    verdicts: dict[str, TechniqueVerdict] = {}
    if checked:
        second, _ = ask(
            ctx,
            "technique-read-check",
            role=ctx.settings.verify_model_role,
            system=SECOND_READ,
            task={**task, "kind": "technique_read_check", "readings": checked},
            schema=SecondTechniqueRead,
            check=lambda o, final: [
                f"give a verdict on {r['key']}"
                for r in checked
                if r["key"] not in {v.key for v in o.verdicts}
            ],
        )
        verdicts = {v.key: v for v in second.verdicts}
    table = []
    for t in items:
        r = readings.get(t["key"])
        refs = held_refs(r.refs, record, ledger, ids) if r is not None else []
        draft = t.get("status") != "approved"
        applies, why = "unclear", ""
        if r is None:
            why = "not read"
        elif r.applies != "unclear" and not refs:
            why = "the ground cites nothing the plan or the record holds"
        elif (
            r.applies == "yes"
            and draft
            and not (verdicts.get(t["key"]) and verdicts[t["key"]].agree)
        ):
            v = verdicts.get(t["key"])
            why = (v.why if v else "") or "no second reader bore the reading out"
        else:
            applies = r.applies
        if r is not None and draft and applies == "yes" and not r.entry_holds:
            applies, why = "no", r.entry_note or "the entry's reasoning does not stand here"
        table.append(
            {
                "key": t["key"],
                "technique": t["id"],
                "name": t.get("name"),
                "section": t["section"],
                "step": t["step"],
                "status": t.get("status"),
                "applies": applies,
                "ground": r.ground if r is not None else "",
                "refs": refs,
                "why": why,
            }
        )
    return table


def applying(table: list[dict[str, Any]], section: str, step: str) -> dict[str, dict[str, Any]]:
    """The techniques that apply at one step of one section, by technique id, with their rows."""
    return {
        r["technique"]: r
        for r in table
        if r["section"] == section and r["step"] == step and r["applies"] == "yes"
    }


def checklist_items(table: list[dict[str, Any]]) -> list[str]:
    """The techniques the plan and the record cannot settle, for the checklist, as suggestions."""
    return [
        f"technique '{r['name'] or r['technique']}' at {r['section']} ({r['step']}): whether it "
        f"applies is unclear ({r['why'] or 'the plan and the record do not say'}); a suggestion"
        for r in table
        if r["applies"] == "unclear"
    ]


def bank_feedback(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The draft techniques read as applying on a ground code checked, for the bank's queue of
    entries to review: those a run bears out come first."""
    return [
        {
            "technique": r["technique"],
            "name": r["name"],
            "kind": "applies_on_checked_ground",
            "ground": r["ground"],
        }
        for r in table
        if r["applies"] == "yes" and r["status"] != "approved"
    ]
