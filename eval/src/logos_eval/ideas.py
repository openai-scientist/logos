"""How far a study widened the person's ideas before its question was chosen, counted from the
records of a kept run: described, never graded, because more ideas are not better ones.

A *direction* is what a question or a draft compares: its columns without the outcome and what is
held equal. ``named``: the columns of the directions the person of the case knows, from
``ideas.json`` beside the case's key; without it, whose a direction is stays unsaid. A draft on a
direction the person named still adds an explanation, so drafts are counted apart. ``planted``, in
the same file: columns that only together tell what was built into the case's rows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logos_eval.tables import CACHE

Json = dict[str, Any]
#: the roles that say what is explained or held equal, not what is asked about
ASIDE = frozenset({"y", "outcome", "measure", "target", "covariates", "adjust", "unit", "id"})
#: the ids of what was computed or read in the question Workspace
FOUND = ("run-", "sourcecard-", "evidencefinding-", "survey-")
CHOOSE, HAND = "question_request_choose", "question_request_handoff"


def key_of(desk: str | None) -> Json:
    """What the key of a desk says of ideas: nothing when no one wrote it."""
    held = CACHE / "keys" / (desk or "") / "ideas.json"
    if not desk or not held.is_file():
        return {}
    return json.loads(held.read_text(encoding="utf-8"))


def direction(columns: Json) -> frozenset[str]:
    asked = frozenset(c for role, held in columns.items() if role not in ASIDE for c in held)
    # a question that only describes its outcome is a direction too
    return asked or frozenset(c for held in columns.values() for c in held)


def _lines(path: Path) -> list[Json]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def of_run(folder: Path, key: Json | None = None) -> Json:
    """The counts of one run. What came after the first card of the choice is not counted: the
    person could no longer choose it there."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    key = key_of(run.get("desk")) if key is None else key
    named, planted = key.get("named"), set(key.get("planted") or [])
    spaces = {w["id"]: w["kind"] for w in run["workspaces"]}
    records = _lines(folder / "records.jsonl")
    mine = [r for r in records if spaces.get(r["workspace_id"]) == "question"]
    card = next((r for r in mine if _asks(r, CHOOSE)), None)
    upto = card["seq"] if card else float("inf")

    def made(kind: str, before: float = float("inf")) -> list[Json]:
        latest = {r["payload"]["data"]["id"]: r["payload"]["data"] for r in mine
                  if r["kind"] == "object.committed" and r.get("object_kind") == kind
                  and r["seq"] < before}  # fmt: skip
        return list(latest.values())

    questions, drafts = made("question.question", upto), made("question.hypothesiscandidate", upto)
    brief = _brief(card)
    shown = {brief.get("question"), *(w["question"] for w in brief.get("weighed") or [])}
    on_card = {direction(q["targets"]) for q in questions if q["text"] in shown}
    opened = {direction(x) for x in [*(q["targets"] for q in questions),
                                     *(d["columns"] for d in drafts)]} - {frozenset()}  # fmt: skip
    studies = brief.get("closest_studies")
    hand = next((r for r in reversed(mine) if _asks(r, HAND)), None)
    out: Json = {
        "asked_openly": _asked_openly(folder),
        "directions_opened": len(opened),
        "directions_on_the_card": len(on_card - {frozenset()}),
        "drafts": len(drafts),
        # a run or a paper opened it, not only the table's description or the person's words
        "drafts_from_a_run_or_a_paper": sum(
            any(str(ref).startswith(FOUND) for ref in d.get("based_on") or []) for d in drafts
        ),
        "talked_over_before_the_card": sum(
            r["kind"] == "approval.decided"
            and r["payload"].get("tool") == "ask_researcher"
            and r["seq"] < upto
            for r in mine
        ),
        "drafts_on_the_card": (brief.get("ideas_so_far") or {}).get("count", 0),
        "studies_on_the_card": len(studies) if isinstance(studies, list) else 0,
        "left_out_said": _brief(hand).get("left_out"),
    }
    if planted:
        # in any role: a question of for whom it differs writes the kind of person as held equal
        held = [
            {c for columns in x.values() for c in columns}
            for x in [*(q["targets"] for q in questions), *(d["columns"] for d in drafts)]
        ]
        out["planted_reached"] = any(planted <= h for h in held)
    if named is not None:
        known = set(named)
        reached = known & set().union(*on_card) if on_card else set()
        out |= {
            "named_on_the_card": f"{len(reached)} of {len(known)}",
            "named_lost": sorted(known - reached),
            "own_directions": sorted(", ".join(sorted(d)) for d in opened if d - known),
            "own_on_the_card": sum(bool(d - known) for d in on_card),
        }
    return out


def _asks(record: Json, tool: str) -> bool:
    return record["kind"] == "approval.requested" and record["payload"].get("tool") == tool


def _brief(card: Json | None) -> Json:
    return ((card or {}).get("payload") or {}).get("preview", {}).get("brief") or {}


def _asked_openly(folder: Path) -> int:
    """The open questions the person answered in their own words before the choice."""
    held = folder / "answers.jsonl"
    n = 0
    for line in _lines(held) if held.is_file() else []:
        asked, got = line["question"], line["answer"]
        if asked["workspace"] == "question" and asked["about"] == "approval":
            break
        shown = asked.get("shown") or {}
        n += asked["about"] == "question" and not shown.get("options") and got["do"] == "answer"
    return n


def text_of(runs: list[tuple[str, Json]]) -> str:
    """One line a count, one column a run."""
    keys = list(dict.fromkeys(k for _, counted in runs for k in counted))
    rows = [["", *(name for name, _ in runs)], ["---"] * (len(runs) + 1)]
    for key in keys:
        cells = [counted.get(key, "not said") for _, counted in runs]
        said = ["; ".join(c) or "none" if isinstance(c, list) else str(c) for c in cells]
        rows.append([key.replace("_", " "), *said])
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)
