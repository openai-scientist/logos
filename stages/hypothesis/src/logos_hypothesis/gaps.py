"""The gaps the researcher can work on, ranked by code, and the six sentences that explain a chosen
gap.

A gap is one exposure and outcome column pair of a cell of the evidence map. Code ranks the gaps;
the researcher picks the gaps to work on before any hypothesis is proposed, and a hypothesis of
the agent with basis gap must sit on a chosen cell; one with basis question or theory may sit
elsewhere. Code
writes four of the sentences. A model writes two, and every rule that this module checks is stated
in their prompt (``gap_choice.py``)."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.words import CONTRIBUTION_WORDS
from logos_engine.harness import CheckResult, Workspace

from logos_hypothesis import snapshot_view
from logos_hypothesis.evidence.evidence_map import (
    GAP_REASON_WORDS,
    contribution_type,
    gap_reasons,
    not_read,
    pair_view,
)
from logos_hypothesis.evidence.models import ColumnPair, GapType, MapCell

#: The object that holds the ranked gaps and the cells that were left out.
CANDIDATES = "gap_candidates"
#: The object that holds the choice: ids, cells, who confirmed it.
SELECTED = "selected_gaps"
#: The object that holds the six sentences of each chosen gap.
ANATOMY = "gap_anatomy"

#: The most card ids the sentence on what is known names.
_CITED_CARDS = 5
#: The gap kinds a model may tag on the gap it explains; each needs a stored card of the cell.
TAG_KINDS = (GapType.measurement, GapType.heterogeneity, GapType.theory)


def kind_words(gap: dict[str, Any]) -> str:
    """The meaning of a gap's contribution type, with why the search did not read an empty cell
    when it did not."""
    words = CONTRIBUTION_WORDS[gap["kind"]]
    return f"{words} ({gap['not_read']})" if gap.get("not_read") else words


_DIGIT = re.compile(r"\d")


def _label(protocol: dict[str, Any] | None, side: str, key: str) -> str:
    concepts = (protocol or {}).get(side) or []
    return next((c["label"] for c in concepts if c["key"] == key), key)


def _columns(protocol: dict[str, Any] | None, side: str, key: str) -> list[str]:
    concepts = (protocol or {}).get(side) or []
    return next((list(c.get("columns") or []) for c in concepts if c["key"] == key), [])


def _cell_feasibility(ws: Workspace, cell: MapCell) -> tuple[str, str]:
    """What the table can answer for the cell: the best of its column pairs."""
    protocol, snapshot = ws.get("protocol"), ws.get("snapshot") or {}
    found = [
        snapshot_view.feasibility(snapshot, exposure, outcome)
        for exposure in _columns(protocol, "exposures", cell.exposure)
        for outcome in _columns(protocol, "outcomes", cell.outcome)
    ]
    return min(
        found or [(snapshot_view.UNKNOWN, "")],
        key=lambda f: snapshot_view.FEASIBILITY_ORDER.index(f[0]),
    )


def candidates(
    ws: Workspace,
    student_cell: tuple[str, str] | None = None,
    student_columns: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """The gaps of the evidence map, best first, and the ones left out. A gap is a column pair of a
    cell (a cell whose concepts list no columns stands for itself). A pair the table cannot answer
    is left out; the pair of a claim the student stated is always a gap and comes first. The rest
    are ordered by these criteria, each after the one before: what the table can answer, a real gap
    rather than a search that was too narrow, a literature that conflicts, a gap that is new rather
    than a repeat of studies that exist. The stage computes no power, so what the table can answer
    comes only from what the dataset stage wrote of each pair."""
    protocol = ws.get("protocol")
    snapshot = ws.get("snapshot") or {}
    cells = [MapCell.model_validate(c) for c in (ws.get("evidence_map") or {}).get("cells") or []]
    found: list[dict[str, Any]] = []
    left_out: list[dict[str, str]] = []
    for cell in cells:
        concepts = (
            f"{_label(protocol, 'exposures', cell.exposure)} x "
            f"{_label(protocol, 'outcomes', cell.outcome)}"
        )
        of_student = (cell.exposure, cell.outcome) == student_cell
        if cell.testable is False and not of_student:
            left_out.append({"label": concepts, "reason": "the dataset cannot test it"})
            continue
        pairs: list[ColumnPair | None] = list(cell.pairs) or [None]
        for pair in pairs:
            columns = (pair.exposure_column, pair.outcome_column) if pair else None
            view = pair_view(cell, pair) if pair else cell
            pair_cards = set(view.card_ids)
            concept_only = [card_id for card_id in cell.card_ids if card_id not in pair_cards]
            student = of_student and (
                student_columns is None or columns is None or columns == student_columns
            )
            label = f"{concepts} ({columns[0]} x {columns[1]})" if len(pairs) > 1 else concepts
            fit, why = (
                snapshot_view.feasibility(snapshot, *columns)
                if columns
                else _cell_feasibility(ws, cell)
            )
            if fit == snapshot_view.NOT_ANSWERABLE and not student:
                left_out.append({"label": label, "reason": why})
                continue
            found.append(
                {
                    "exposure": cell.exposure,
                    "outcome": cell.outcome,
                    **(
                        {"exposure_column": columns[0], "outcome_column": columns[1]}
                        if columns
                        else {}
                    ),
                    "label": label,
                    "feasibility": fit,
                    "feasibility_why": why,
                    "reasons": gap_reasons(view),
                    "kind": contribution_type(view).value,
                    **(
                        {"not_read": why}
                        if not view.study_count and not concept_only and (why := not_read(view))
                        else {}
                    ),
                    "studies": view.study_count,
                    "directions": dict(view.directions),
                    "certainty": cell.certainty,
                    "conflicting": GapType.conflicting in view.gaps,
                    "magnitude_shape": GapType.magnitude_shape in view.gaps,
                    "student": student,
                    "card_ids": list(view.card_ids),
                    **({"concept_only_card_ids": concept_only} if concept_only else {}),
                }
            )
    found.sort(
        key=lambda g: (
            not g["student"],
            snapshot_view.FEASIBILITY_ORDER.index(g["feasibility"]),
            g["kind"] == "search_limited",
            not g["conflicting"],
            g["kind"] == "replication",
        )
    )
    return {"ranked": _with_ids(ws, found), "left_out": left_out}


def _gap_key(gap: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        gap.get(k, "") for k in ("exposure", "outcome", "exposure_column", "outcome_column")
    )


def _with_ids(ws: Workspace, found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The gaps with their ids. A gap keeps the id it had when the list was last built, so the
    choice and the sentences stored under an id stay with their cell when the map is built again
    and the order changes; a new gap takes a number no earlier gap used."""
    before = (ws.get(CANDIDATES) or {}).get("ranked") or []
    kept = {_gap_key(g): g["id"] for g in before}
    used = {int(i[1:]) for i in kept.values() if i[1:].isdigit()}
    free = iter(n for n in range(1, len(used) + len(found) + 1) if n not in used)
    return [{"id": kept.get(_gap_key(g)) or f"G{next(free)}", **g} for g in found]


def _feasibility_words(gap: dict[str, Any]) -> str:
    """What the table can answer for a gap, in plain words."""
    fit, why = gap.get("feasibility"), gap.get("feasibility_why", "")
    return {
        snapshot_view.ANSWERABLE: "On this table: the table can test this pair.",
        snapshot_view.PARTIAL: f"On this table: the table can test this pair only in part ({why}).",
        snapshot_view.UNKNOWN: "On this table: not known, the dataset stage did not assess it.",
        snapshot_view.DESCRIBABLE: "On this table: the pair can be described and estimated with "
        f"its interval, not tested for an association ({why}).",
        snapshot_view.NOT_ANSWERABLE: f"On this table: it cannot be answered ({why}).",
    }.get(fit, "")


def line(gap: dict[str, Any]) -> str:
    """One gap for the question, from its stored fields."""
    studies = f"{gap['studies']} stud{'y' if gap['studies'] == 1 else 'ies'}"
    text = f"- {gap['id']}: {gap['label']}; {studies}; {kind_words(gap)}."
    if concept_only := gap.get("concept_only_card_ids"):
        text += f" The broader concept pair has {len(concept_only)} additional study card(s)."
    if words := _feasibility_words(gap):
        text += f" {words}"
    if reasons := gap.get("reasons"):
        text += f" Open because: {'; '.join(GAP_REASON_WORDS[r] for r in reasons)}."
    if gap.get("magnitude_shape"):
        text += " No study gives a usable effect size, so the size and shape are not known."
    if gap["student"]:
        text += " This is your own claim, so it is always included."
    return text


def pick_refusal(picked: Any, ranked: list[dict[str, Any]]) -> str | None:
    """Why the ids a researcher sent are not a choice, or None. Each id is a gap of the list; the
    gap of the student's claim is kept by code whatever is sent, so naming it is never refused and
    a researcher who has one may send none. No count is asked: a gap the table can answer is a
    gap worth taking, and the researcher knows how many they can work on."""
    picked = picked_ids(picked, ranked)
    if picked is None:
        return f"send the ids of the gaps as a list, for example {example_ids(ranked)}"
    known = {g["id"] for g in ranked if not g["student"]}
    if unknown := [p for p in picked if p not in known]:
        return f"{', '.join(unknown)} is not one of the gaps you can pick"
    if len(set(picked)) != len(picked):
        return "a gap is named twice"
    own = any(g["student"] for g in ranked)
    if not own and not picked:
        return "name at least one gap"
    return None


def picked_ids(picked: Any, ranked: list[dict[str, Any]]) -> list[str] | None:
    """The ids sent, without the gap of the student's claim (code keeps it whatever is sent);
    None when they are not a list of ids. A comma-separated string is a list."""
    if isinstance(picked, str):
        picked = [p.strip() for p in picked.split(",") if p.strip()]
    if not isinstance(picked, list) or not all(isinstance(p, str) for p in picked):
        return None
    student = {g["id"] for g in ranked if g["student"]}
    return [p for p in picked if p not in student]


def example_ids(ranked: list[dict[str, Any]]) -> str:
    """Two ids the researcher can pick, for the example of the question."""
    ids = [g["id"] for g in ranked if not g["student"]][:2]
    return " and ".join(ids) if ids else "the ids of the list"


def chosen_cells(ws: Workspace) -> set[tuple[str, str]] | None:
    """The cells the researcher chose, or None when no gap restricts the hypotheses (no choice yet,
    or no gap the table can answer)."""
    chosen = ws.get(SELECTED)
    if not chosen or not chosen.get("cells"):
        return None
    return {(c["exposure"], c["outcome"]) for c in chosen["cells"]}


def outside_refusal(ws: Workspace, exposure: str, outcome: str) -> str | None:
    """A confirmed gap choice is a source a gap-based hypothesis may claim."""
    if not (ws.get(SELECTED) or {}).get("confirmed"):
        return None
    cells = chosen_cells(ws)
    if cells is None or (exposure, outcome) in cells:
        return None
    allowed = ", ".join(f"{e} x {o}" for e, o in sorted(cells))
    return (
        f"the cell {exposure} x {outcome} is not a gap the researcher chose; propose on one of: "
        f"{allowed}; or use basis question or theory to give the source of this proposal"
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


def _known(gap: dict[str, Any]) -> str:
    studies = gap["studies"]
    if not studies:
        if concept_only := gap.get("concept_only_card_ids"):
            cards = ", ".join(concept_only[:_CITED_CARDS])
            return (
                f"The broader concept pair has placed cards ({cards}); the exact column "
                "pair has no matched study."
            )
        return f"No included study reports {gap['label']}."
    counts = gap.get("directions") or {}
    return (
        f"{studies} included stud{'y' if studies == 1 else 'ies'} report {gap['label']} "
        f"({', '.join(gap['card_ids'][:_CITED_CARDS])}): {counts.get('positive', 0)} point to a "
        f"better outcome, {counts.get('negative', 0)} to a worse one, {counts.get('null', 0)} to "
        f"no change and {counts.get('mixed', 0)} are mixed."
    )


def _why(gap: dict[str, Any]) -> str:
    parts = [kind_words(gap), *(GAP_REASON_WORDS[r] for r in gap.get("reasons") or [])]
    return f"The gap is open because {'; '.join(parts)}."


def _table(gap: dict[str, Any]) -> str:
    if "exposure_column" not in gap:
        return "The table lists no column pair for this gap, so all of it becomes a limitation."
    return (
        f"The table holds `{gap['exposure_column']}` and `{gap['outcome_column']}`. "
        f"{_feasibility_words(gap)} What it cannot settle becomes a limitation."
    )


def _results(gap: dict[str, Any]) -> str:
    exposure = f"`{gap['exposure_column']}`" if "exposure_column" in gap else "the exposure"
    outcome = f"`{gap['outcome_column']}`" if "outcome_column" in gap else "the outcome"
    return (
        f"A positive result would say that more of {exposure} goes with more of {outcome}, a "
        "negative result the reverse, and a null result that the table shows no relation "
        "between them."
    )


def built_sentences(gap: dict[str, Any]) -> list[str]:
    """What is known, why the gap exists, what the table can give and what each result would mean,
    written by code from the stored fields of the gap."""
    return [_known(gap), _why(gap), _table(gap), _results(gap)]


def six_sentences(built: list[str], evidence_needed: str, assumption: str) -> list[str]:
    """The four sentences of code with the two of the model in their places."""
    return [built[0], built[1], evidence_needed, built[2], built[3], assumption]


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


def anatomy_problems(evidence_needed: str, assumption: str) -> list[str]:
    """What is wrong with the two sentences of the model, in the words it reads when sent back."""
    problems: list[str] = []
    for name, text in (("evidence_needed", evidence_needed), ("assumption", assumption)):
        if not text.strip():
            problems.append(f"{name} is empty; write the sentence")
        elif _DIGIT.search(text):
            problems.append(f"{name} holds a number; write it without one")
    return problems
