"""The gaps the researcher can work on, ranked by code, and the checks of the six sentences that
explain a chosen gap.

A gap is one exposure x outcome cell of the evidence map. Code ranks the cells; the researcher
picks one to three before any hypothesis is proposed, and a hypothesis of the agent with basis gap
must sit on a chosen cell; one with basis question or theory may sit elsewhere. The sentences are
written by a model and every rule that this module checks is stated in their prompt
(``gap_choice.py``)."""

from __future__ import annotations

import re
from typing import Any

from logos_engine.harness import CheckResult, Workspace

from logos_hypothesis.evidence.evidence_map import contribution_type
from logos_hypothesis.evidence.models import GapType, MapCell

#: The object that holds the ranked gaps and the cells that were left out.
CANDIDATES = "gap_candidates"
#: The object that holds the choice: ids, cells, who confirmed it.
SELECTED = "selected_gaps"
#: The object that holds the six sentences of each chosen gap.
ANATOMY = "gap_anatomy"

MAX_PICKS = 3
SENTENCES = 6
#: The index of the sentences that cite a source, name columns and say what each result means.
CITING = (0, 1)
COLUMNS = 3
RESULTS = 4
BRANCHES = ("positive", "negative", "null")
#: The gap kinds a model may tag on the gap it explains; each needs a stored card of the cell.
TAG_KINDS = (GapType.measurement, GapType.heterogeneity, GapType.theory)

#: What each contribution type means for a gap, in plain words.
KIND_WORDS = {
    "true_gap": "no study was found, and the search was wide enough to trust that",
    "search_limited": "no study was found, but the search was too narrow to be sure it is a gap",
    "conflict_resolution": "studies disagree about the direction of the effect",
    "extension": "studies exist but are weak or are about other populations",
    "replication": "studies exist and a new study would repeat them",
    "user_defined": "the claim you stated",
}

_CITED_ID = re.compile(r"\b(?:card-)?p-[0-9a-f]{12}\b")
_BACKTICKED = re.compile(r"`([^`]+)`")


def _label(protocol: dict[str, Any] | None, side: str, key: str) -> str:
    concepts = (protocol or {}).get(side) or []
    return next((c["label"] for c in concepts if c["key"] == key), key)


def candidates(ws: Workspace, student_cell: tuple[str, str] | None = None) -> dict[str, Any]:
    """The gaps of the evidence map, best first, and the cells left out. A cell the dataset cannot
    test is left out; the cell of a claim the student stated is always a gap and comes first. The
    rest are ordered by these criteria, each after the one before: a real gap rather than a search
    that was too narrow, a literature that conflicts, a gap that is new rather than a repeat of
    studies that exist. Power is not known at this stage, so testability is the only check of what
    the table can answer."""
    protocol = ws.get("protocol")
    cells = [MapCell.model_validate(c) for c in (ws.get("evidence_map") or {}).get("cells") or []]
    found: list[dict[str, Any]] = []
    left_out: list[dict[str, str]] = []
    for cell in cells:
        pair = (cell.exposure, cell.outcome)
        label = (
            f"{_label(protocol, 'exposures', cell.exposure)} x "
            f"{_label(protocol, 'outcomes', cell.outcome)}"
        )
        student = pair == student_cell
        if cell.testable is False and not student:
            left_out.append({"label": label, "reason": "the dataset cannot test it"})
            continue
        found.append(
            {
                "exposure": cell.exposure,
                "outcome": cell.outcome,
                "label": label,
                "kind": contribution_type(cell).value,
                "studies": cell.study_count,
                "certainty": cell.certainty,
                "conflicting": GapType.conflicting in cell.gaps,
                "magnitude_shape": GapType.magnitude_shape in cell.gaps,
                "student": student,
                "card_ids": list(cell.card_ids),
            }
        )
    found.sort(
        key=lambda g: (
            not g["student"],
            g["kind"] == "search_limited",
            not g["conflicting"],
            g["kind"] == "replication",
        )
    )
    ranked = [{"id": f"G{n}", **g} for n, g in enumerate(found, start=1)]
    return {"ranked": ranked, "left_out": left_out}


def line(gap: dict[str, Any]) -> str:
    """One gap for the question, from its stored fields."""
    studies = f"{gap['studies']} stud{'y' if gap['studies'] == 1 else 'ies'}"
    text = f"- {gap['id']}: {gap['label']}; {studies}; {KIND_WORDS[gap['kind']]}."
    if gap.get("magnitude_shape"):
        text += " No study gives a usable effect size, so the size and shape are not known."
    if gap["student"]:
        text += " This is your own claim, so it is always included."
    return text


def pick_refusal(picked: Any, ranked: list[dict[str, Any]]) -> str | None:
    """Why the ids a researcher sent are not a choice, or None. One to three gaps, each of them in
    the list; the gap of the student's claim is added by code, so a researcher who has one may
    send none."""
    if isinstance(picked, str):
        picked = [p.strip() for p in picked.split(",") if p.strip()]
    if not isinstance(picked, list) or not all(isinstance(p, str) for p in picked):
        return "send the ids of the gaps as a list, for example G1 and G2"
    known = {g["id"] for g in ranked if not g["student"]}
    if unknown := [p for p in picked if p not in known]:
        return f"{', '.join(unknown)} is not one of the gaps you can pick"
    if len(set(picked)) != len(picked):
        return "a gap is named twice"
    own = any(g["student"] for g in ranked)
    if not own and not picked:
        return "name at least one gap"
    if len(picked) > MAX_PICKS:
        return f"name at most {MAX_PICKS} gaps"
    return None


def chosen_cells(ws: Workspace) -> set[tuple[str, str]] | None:
    """The cells the researcher chose, or None when no gap restricts the hypotheses (no choice yet,
    or no gap the table can answer)."""
    chosen = ws.get(SELECTED)
    if not chosen or not chosen.get("cells"):
        return None
    return {(c["exposure"], c["outcome"]) for c in chosen["cells"]}


def outside_refusal(ws: Workspace, exposure: str, outcome: str) -> str | None:
    """Why a hypothesis with basis gap on this cell is refused: the researcher chose other gaps.
    The choice binds only that basis."""
    cells = chosen_cells(ws)
    if cells is None or (exposure, outcome) in cells:
        return None
    allowed = ", ".join(f"{e} x {o}" for e, o in sorted(cells))
    return (
        f"the cell {exposure} x {outcome} is not a gap the researcher chose; propose on one of: "
        f"{allowed}; or give basis question when the hypothesis reads an exposure or outcome "
        "column the question names, or basis theory with a mechanism and a falsification that "
        "names its exposure and outcome columns"
    )


def anatomy_of(ws: Workspace, exposure: str, outcome: str) -> dict[str, Any] | None:
    return next(
        (a for a in ws.get(ANATOMY) or [] if (a["exposure"], a["outcome"]) == (exposure, outcome)),
        None,
    )


def check_selected_gaps(ws: Workspace) -> CheckResult:
    """The gaps are chosen, every chosen cell is still on the map and each has its six sentences
    (a sentence that fails its check is a finding, not a reason to stay red)."""
    cells = {
        (c["exposure"], c["outcome"]) for c in (ws.get("evidence_map") or {}).get("cells") or []
    }
    chosen = ws.get(SELECTED)
    if chosen is None:
        return CheckResult(False, "no gaps are chosen yet")
    picked = {(c["exposure"], c["outcome"]) for c in chosen["cells"]}
    if gone := sorted(picked - cells):
        return CheckResult(False, f"chosen cells are not on the map any more: {gone}")
    if missing := [c for c in sorted(picked) if anatomy_of(ws, *c) is None]:
        return CheckResult(False, f"these chosen gaps have no explanation yet: {missing}")
    return CheckResult(True)


def known_ids(ws: Workspace) -> set[str]:
    """The ids of every stored card and of every record the search found."""
    return {
        *(c["card_id"] for c in ws.get("cards") or []),
        *(r["record_id"] for r in ws.get("records") or []),
    }


def dictionary_columns(ws: Workspace) -> set[str] | None:
    """The columns of the data card (the dictionary of the snapshot); None without a dataset."""
    snapshot = ws.get("snapshot")
    if snapshot is None:
        return None
    return {str(row["column"]) for row in snapshot.get("dictionary") or [] if "column" in row}


def tag_problems(tags: list[tuple[str, str]], cell_card_ids: list[str]) -> list[str]:
    """What is wrong with the kinds a model tagged on a gap, as (kind, card id) pairs: a kind that
    is not one a model may tag, or a card that is not one of the cards of the cell."""
    allowed = [k.value for k in TAG_KINDS]
    problems: list[str] = []
    for kind, card_id in tags:
        if kind not in allowed:
            problems.append(f"the gap kind {kind} is not one you may tag; use one of {allowed}")
        elif card_id not in cell_card_ids:
            problems.append(f"the {kind} tag must cite the id of a stored card of this gap")
    return problems


def anatomy_problems(sentences: list[str], known: set[str], columns: set[str] | None) -> list[str]:
    """What is wrong with the six sentences, in the words the model reads when it is sent back."""
    if len(sentences) != SENTENCES or not all(s.strip() for s in sentences):
        return [f"write exactly {SENTENCES} sentences, none of them empty"]
    problems: list[str] = []
    for index in CITING:
        text = sentences[index]
        if not any(i in text for i in known):
            problems.append(
                f"sentence {index + 1} must cite the id of a stored card or search record"
            )
        if stray := sorted(i for i in _CITED_ID.findall(text) if i not in known):
            problems.append(f"sentence {index + 1} cites ids that are not stored: {stray}")
    if columns is not None:
        named = _BACKTICKED.findall(sentences[COLUMNS])
        if unknown := sorted({n for n in named if n not in columns}):
            problems.append(
                f"sentence {COLUMNS + 1} names columns that are not in the data card: {unknown}"
            )
    said = sentences[RESULTS].lower()
    if absent := [b for b in BRANCHES if b not in said]:
        problems.append(
            f"sentence {RESULTS + 1} must say what a positive, a negative and a null result "
            f"would mean; it lacks: {absent}"
        )
    return problems
