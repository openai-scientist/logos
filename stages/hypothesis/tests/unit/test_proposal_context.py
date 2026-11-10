"""What a proposal reads of the chosen gaps: the columns of each cell and what its cards report."""

from __future__ import annotations

from types import SimpleNamespace

from logos_hypothesis.hypotheses import selected_gaps_view


def _effect(exposure: str) -> dict[str, str]:
    return {
        "exposure": exposure,
        "outcome": "pay",
        "direction": "positive",
        "measure": "r",
        "quote": "a sentence of the abstract",
    }


STORED = {
    "protocol": {
        "exposures": [
            {"key": "work", "columns": ["RemoteWork"]},
            {"key": "size", "columns": ["OrgSize"]},
        ],
        "outcomes": [{"key": "pay", "columns": ["Pay"]}],
    },
    "evidence_map": {
        "cells": [
            {"exposure": "work", "outcome": "pay", "card_ids": ["c1"]},
            {"exposure": "size", "outcome": "pay", "card_ids": ["c2"]},
        ]
    },
    "cards": [
        {"card_id": "c1", "effects": [_effect("work"), _effect("size")]},
        {"card_id": "c2", "effects": [_effect("size")]},
    ],
}


def test_a_chosen_cell_shows_its_columns_and_only_the_effects_its_cards_report_for_the_pair():
    chosen = {"ids": ["G1"], "cells": [{"exposure": "work", "outcome": "pay"}]}
    shown = selected_gaps_view(SimpleNamespace(get=STORED.get), chosen)  # type: ignore[arg-type]
    assert shown["ids"] == ["G1"]
    cell = shown["cells"][0]
    assert (cell["exposure_columns"], cell["outcome_columns"]) == (["RemoteWork"], ["Pay"])
    # c2 is the card of a cell that was not chosen, and is the control of the filter
    assert [c["card_id"] for c in cell["cards"]] == ["c1"]
    assert cell["cards"][0]["effects"] == [{"direction": "positive", "measure": "r"}]


def test_a_quote_is_not_part_of_what_a_proposal_reads():
    chosen = {"cells": [{"exposure": "size", "outcome": "pay"}]}
    shown = selected_gaps_view(SimpleNamespace(get=STORED.get), chosen)  # type: ignore[arg-type]
    assert "a sentence of the abstract" not in str(shown)
    assert "a sentence of the abstract" in str(STORED["cards"])  # control: the matcher finds it
