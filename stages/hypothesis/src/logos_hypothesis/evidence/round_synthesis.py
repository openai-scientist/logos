"""What a round of the review added, said per cell and per hypothesis, so the agent reads the
change and not the raw screening. Code counts and groups; whether the change moves a direction, a
mechanism, a rival or a strength is the agent's judgement. The raw records stay readable."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_hypothesis.evidence.concept import CONCEPT_MATCH
from logos_hypothesis.evidence.evidence_map import refuted_effects
from logos_hypothesis.evidence.models import Effect, kept_for

_TITLE_CHARS = 110
_QUOTE_CHARS = 140


def _clip(text: str | None, limit: int) -> str:
    said = " ".join((text or "").split())
    return said if len(said) <= limit else said[: limit - 1] + "…"


def _directions(card: dict[str, Any], exposure: str, outcome: str) -> list[str]:
    """The direction of each effect of the card on the cell, read on the good side of the outcome
    when the card says which side is good."""
    from logos_hypothesis.evidence.models import direction_std

    found = []
    for raw in card.get("effects") or []:
        if raw.get("exposure") != exposure or raw.get("outcome") != outcome:
            continue
        effect = Effect.model_validate(raw)
        found.append(direction_std(effect) or "descriptive")
    return found


def _card_line(card: dict[str, Any], directions: list[str]) -> dict[str, Any]:
    return {
        "card_id": card["card_id"],
        "record_id": card["record_id"],
        "population": _clip((card.get("population") or {}).get("value"), _QUOTE_CHARS),
        "design": _clip((card.get("design") or {}).get("value"), _QUOTE_CHARS),
        "directions": directions,
        **(
            {"mechanism": _clip((card.get("theory") or {}).get("value"), _QUOTE_CHARS)}
            if (card.get("theory") or {}).get("value")
            else {}
        ),
        **(
            {"read_for": _clip(card["extraction_reason"], _QUOTE_CHARS)}
            if card.get("extraction_reason")
            else {}
        ),
    }


def _hypothesis_rows(
    ws: Workspace, new: list[dict[str, Any]], serves: list[str]
) -> list[dict[str, Any]]:
    from logos_hypothesis.evidence import rivals as rival_module

    held = ws.get(rival_module.RIVALS) or {}
    rows = []
    for h in ws.get("hypotheses") or []:
        columns = set(h["variables"]["exposure"])
        on_cell = [
            (card, _directions(card, h["exposure"], h["outcome"]))
            for card in new
            if _directions(card, h["exposure"], h["outcome"])
        ]
        on_columns = [
            card["card_id"]
            for card, _ in on_cell
            if any(
                e.get("exposure_column") in columns
                for e in card.get("effects") or []
                if e.get("exposure") == h["exposure"] and e.get("outcome") == h["outcome"]
            )
        ]
        counts: dict[str, int] = {}
        for _, directions in on_cell:
            for direction in dict.fromkeys(directions):
                counts[direction] = counts.get(direction, 0) + 1
        rows.append(
            {
                "id": h["id"],
                "cell": f"{h['exposure']} x {h['outcome']}",
                "prediction": h["prediction"],
                "named_by_this_round": h["id"] in serves,
                "new_cards_on_its_cell": [card["card_id"] for card, _ in on_cell],
                "new_cards_on_its_columns": on_columns,
                "new_directions": counts,
                "cards_it_cites": len(h.get("card_ids") or []),
                "rivals": [
                    {"kind": r["kind"], "statement": _clip(r.get("statement"), _QUOTE_CHARS)}
                    for r in ((held.get(h["id"]) or {}).get("rivals") or [])
                ],
            }
        )
    return rows


def round_synthesis(
    ws: Workspace,
    kept_before: dict[str, set[str]],
    cards_before: set[str],
    serves: list[str],
) -> dict[str, Any]:
    """The change this call made, per cell and per hypothesis. ``kept_before`` maps each record
    kept before the call to the cells it was kept for; ``cards_before`` holds the cards then."""
    protocol = ws.get("protocol") or {}
    titles = {r["record_id"]: r.get("title", "") for r in ws.get("records") or []}
    excluded = refuted_effects(ws.get("quote_support"), ws.get(CONCEPT_MATCH))
    cards = [
        {
            **card,
            "effects": [
                effect
                for n, effect in enumerate(card.get("effects") or [], start=1)
                if (card["card_id"], n) not in excluded
            ],
        }
        for card in ws.get("cards") or []
    ]
    new = [c for c in cards if c["card_id"] not in cards_before]
    have_card = {c["record_id"] for c in cards}
    cells: dict[str, dict[str, Any]] = {}
    unplaced: dict[str, list[dict[str, str]]] = {}
    for screened in ws.get("screening") or []:
        if not screened["include"] or screened["record_id"] in kept_before:
            continue
        record_cells, purpose = kept_for(screened)
        line = {
            "record_id": screened["record_id"],
            "title": _clip(
                screened.get("title") or titles.get(screened["record_id"]), _TITLE_CHARS
            ),
            **({} if screened["record_id"] not in have_card else {"has_card": True}),
        }
        for cell in record_cells:
            cells.setdefault(cell, {}).setdefault("kept_new", []).append(line)
        if not record_cells:
            unplaced.setdefault(_clip(purpose, _QUOTE_CHARS) or "no purpose stated", []).append(
                line
            )
    map_cells = {
        f"{c['exposure']} x {c['outcome']}": c
        for c in (ws.get("evidence_map") or {}).get("cells") or []
    }
    rows = []
    for exposure in protocol.get("exposures") or []:
        for outcome in protocol.get("outcomes") or []:
            name = f"{exposure['key']} x {outcome['key']}"
            on_cell = [
                (c, d) for c in new if (d := _directions(c, exposure["key"], outcome["key"]))
            ]
            held = cells.get(name, {})
            placed = map_cells.get(name)
            if not (on_cell or held or placed):
                continue
            row: dict[str, Any] = {"cell": name}
            if placed:
                row["map_now"] = {
                    "studies": placed["study_count"],
                    "directions": placed.get("directions") or {},
                    "certainty": placed.get("certainty"),
                    "gaps": [str(g) for g in placed.get("gaps") or []],
                }
            if on_cell:
                row["new_cards"] = [_card_line(c, d) for c, d in on_cell]
            if held:
                row["kept_new_records"] = held["kept_new"]
            mechanisms = list(
                dict.fromkeys(
                    _clip((c.get("theory") or {}).get("value"), _QUOTE_CHARS)
                    for c in cards
                    if (c.get("theory") or {}).get("value")
                    and _directions(c, exposure["key"], outcome["key"])
                )
            )
            if mechanisms:
                row["mechanisms_on_cards"] = mechanisms
            rows.append(row)
    return {
        "cells": rows,
        "kept_for_a_purpose": [
            {"purpose": purpose, "records": lines} for purpose, lines in unplaced.items()
        ],
        "hypotheses": _hypothesis_rows(ws, new, serves),
        "new_cards": len(new),
        "new_cards_without_placed_effect": [_card_line(c, []) for c in new if not c["effects"]],
        "read_on_demand": "read_object name cards or records with keys for the full text; the "
        "screening object holds every decision",
    }
