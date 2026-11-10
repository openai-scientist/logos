"""The stage story is built by code from the review workspace."""

from logos_contract.actions import Level
from logos_contract.artifacts import StageStory, marks_of
from logos_engine.harness import Actor, DecisionEntry, Workspace
from logos_engine.harness.journal import HarnessState, Journal

from logos_hypothesis import gaps
from logos_hypothesis.story import build_story
from tests.unit.test_handoff import _Ctx, workspace


def _logged(ws: Workspace, *actions: str) -> Workspace:
    entries = [
        DecisionEntry(
            action=a,
            level=Level.must_ask,
            policy_version="v",
            actor=Actor.agent,
            presence="present",
            args_digest="d",
            outcome="done",
            chosen="approve",
            answered_by="researcher",
        )
        for a in actions
    ]
    state = HarnessState(versions={n: ws.versions(n) for n in ws.names()}, entries=entries)
    return Workspace(_Ctx(), Journal(_Ctx(), state, persist=False))  # type: ignore[arg-type]


def _with_gap_choice(ws: Workspace, by: str) -> Workspace:
    chosen = {
        "ids": ["G1"],
        "cells": [{"exposure": "remote", "outcome": "satisfaction"}],
        "confirmed": by == "researcher",
        "by": by,
    }
    ws.put(gaps.SELECTED, chosen, Actor.code)
    anatomy = {
        "gap_id": "G1",
        "exposure": "remote",
        "outcome": "satisfaction",
        "label": "Remote work x Job satisfaction",
        "sentences": ["one", "two", "three", "four", "five", "six"],
        "findings": [],
    }
    ws.put(gaps.ANATOMY, [anatomy], Actor.agent)
    return ws


def test_the_story_holds_prisma_counts_map_cells_and_limits():
    story = build_story(workspace())
    facts = {f.key: f for f in story.facts}
    assert facts["prisma.identified"].value == 4 and facts["prisma.included"].value == 2
    assert facts["prisma.source.openalex"].value == 4
    assert facts["cell.c0.studies"].unit == "studies"
    assert {f.kind for f in story.figures} == {"prisma_flow", "evidence_map"}
    abstract = [lim for lim in story.limitations if "abstract" in lim.text]
    assert abstract and all(k in facts for k in marks_of(abstract[0].text))


def test_every_journal_line_is_one_decision_and_a_code_choice_of_gaps_is_added():
    ws = _with_gap_choice(workspace(), by="code")
    story = build_story(_logged(ws, "hypothesis.a", "hypothesis.b"))
    assert [d.action for d in story.decisions] == [
        "hypothesis.a",
        "hypothesis.b",
        "hypothesis.select_gaps",
    ]
    assert [d.confirmed for d in story.decisions] == [True, True, False]
    assert story.decisions[-1].actor == "code" and story.decisions[-1].chosen == "G1"
    anatomy = next(f for f in story.figures if f.kind == "gap_anatomy")
    assert anatomy.data["gap_id"] == "G1" and len(anatomy.data["sentences"]) == 6


def test_a_gap_the_researcher_chose_adds_no_code_decision():
    ws = _with_gap_choice(workspace(), by="researcher")
    assert build_story(ws).decisions == []


def test_the_story_is_the_same_bytes_when_built_twice():
    ws = _with_gap_choice(workspace(), by="code")
    first, second = build_story(ws), build_story(ws)
    assert first.model_dump_json() == second.model_dump_json()
    StageStory.model_validate_json(first.model_dump_json())
