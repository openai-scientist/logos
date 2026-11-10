"""An outcome the researcher approved always has its own gap at the gap choice: code adds the
best-ranked gap on it when no kept gap reads it, on every path of the choice, and records why."""

from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.actions import PermissionPolicy, Presence
from logos_contract.base import InteractionMode
from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import gap_choice, gaps
from logos_hypothesis.evidence.models import Concept, GapType, MapCell, Peco, Protocol
from logos_hypothesis.gap_choice import CHOOSE, TOP, _NoArgs

PROTOCOL = Protocol(
    version=1,
    question="Do services and habits relate to readmission and recovery?",
    peco=Peco(population="patients", exposure="care", comparator="none", outcome="outcome"),
    exposures=[
        Concept(key="services", label="Rehab services", columns=["rehab_sessions"]),
        Concept(key="habits", label="Health habits", columns=["exercise"]),
    ],
    outcomes=[
        Concept(key="readmission", label="Readmission", columns=["readmitted"]),
        Concept(key="recovery", label="Recovery score", columns=["recovery_score"]),
    ],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["rehab readmission"],
    locked=True,
)


def cell(exposure: str, outcome: str, studies: int, kind: list[GapType]) -> dict[str, Any]:
    return MapCell(
        exposure=exposure, outcome=outcome, study_count=studies, testable=True, gaps=kind
    ).model_dump(mode="json")


# Ranked by code as G1 services x readmission, G2 habits x readmission (both conflicting),
# G3 habits x recovery (a true gap), G4 services x recovery (a search too narrow).
CELLS = [
    cell("services", "readmission", 2, [GapType.conflicting]),
    cell("habits", "readmission", 2, [GapType.conflicting]),
    cell("habits", "recovery", 0, [GapType.no_studies]),
    cell("services", "recovery", 0, []),
]


def approved(column: str) -> dict[str, Any]:
    return {"column": column, "kind": "outcome", "requirement": column, "defined_outcome": True}


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


def workspace(*outcomes: str) -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put("snapshot", {"question_map": [approved(c) for c in outcomes]}, Actor.code)
    ws.put("evidence_map", {"cells": CELLS}, Actor.code)
    return ws


class _Ctx:
    def __init__(self, answers: list[Answer], presence: Presence = Presence.present) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []
        self.request = SimpleNamespace(
            permission_policy=PermissionPolicy(presence=presence),
            interaction_mode=InteractionMode.light,
        )

    async def ask_async(self, text, options, recommended, why, *, counted=True):
        self.asked.append(text)
        return self.answers.pop(0)

    def assume(self, text, options, default, reason):
        return default


def researcher(option: str, **params: Any) -> Answer:
    return Answer(option_id=option, label=option, text="", by="researcher", params=params)


async def choose(ws: Workspace, ctx: _Ctx, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    async def explained(ctx: Any, ws: Workspace, gap: dict[str, Any]) -> dict[str, Any]:
        return {"gap_id": gap["id"], "exposure": gap["exposure"], "outcome": gap["outcome"]}

    monkeypatch.setattr(gap_choice, "_explain", explained)
    with bound_workspace(ws):
        await gap_choice._choose(ctx, _NoArgs())  # type: ignore[arg-type]
    return ws.get(gaps.SELECTED)


async def test_the_top_gap_and_the_away_path_add_the_best_gap_on_the_second_outcome(monkeypatch):
    ctx = _Ctx([researcher(TOP)])
    top = await choose(workspace("readmitted", "recovery_score"), ctx, monkeypatch)
    assert top["ids"] == ["G1", "G3"]
    assert {"exposure": "habits", "outcome": "recovery"} in top["cells"]
    assert top["for_outcome"] == {"G3": "recovery_score"}
    assert (top["confirmed"], top["by"]) == (True, "researcher")
    text = ctx.asked[0]
    own = "An outcome you approved always has its own gap: readmitted -> G1, recovery_score -> G3."
    assert own in text
    # four gaps are fewer than the question lists, so no count of more gaps is printed
    assert "more, lower in the ranking" not in text

    away = _Ctx([], Presence.away)
    left = await choose(workspace("readmitted", "recovery_score"), away, monkeypatch)
    assert away.asked == []
    assert (left["ids"], left["for_outcome"]) == (["G1", "G3"], {"G3": "recovery_score"})
    assert (left["confirmed"], left["by"]) == (False, "code")


async def test_a_named_gap_on_one_outcome_still_gets_a_gap_on_the_other(monkeypatch):
    ctx = _Ctx([researcher(CHOOSE, ids=["G4"])])
    chosen = await choose(workspace("readmitted", "recovery_score"), ctx, monkeypatch)
    assert chosen["ids"] == ["G1", "G4"]
    assert chosen["for_outcome"] == {"G1": "readmitted"}


async def test_an_outcome_with_no_gap_on_it_adds_nothing(monkeypatch):
    ctx = _Ctx([researcher(TOP)])
    chosen = await choose(workspace("readmitted", "length_of_stay"), ctx, monkeypatch)
    assert chosen["ids"] == ["G1"]
    assert chosen["for_outcome"] == {}
    assert "length_of_stay" not in ctx.asked[0]
