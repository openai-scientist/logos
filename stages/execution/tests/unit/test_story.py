"""The stage story is built by code from the objects the judging steps saved."""

import pytest
from logos_contract.actions import Level
from logos_contract.artifacts import StageStory, Validity, marks_of
from logos_contract.artifacts.evidence import CERTAINTY_OF_GRADE
from logos_engine.harness import Actor, DecisionEntry, Workspace
from logos_engine.harness.journal import HarnessState, Journal

from logos_execution.report.grade import OBSERVATIONAL_NOTE
from logos_execution.story import build_story
from tests.support import world


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("story")))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    return ctx, ws


def _logged(ctx, ws: Workspace, *actions: str) -> Workspace:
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
    return Workspace(ctx, Journal(ctx, state, persist=False))  # type: ignore[arg-type]


def test_the_story_holds_verdicts_grades_certainty_table_one_and_candidates(done):
    ctx, ws = done
    story = build_story(_logged(ctx, ws, "execution.request_unseal"))
    facts = {f.key: f for f in story.facts}

    assert {facts["v.H1.verdict"].value, facts["v.H2.verdict"].value} <= {
        "supported",
        "inconclusive",
        "refuted",
        "not_computed",
    }
    assert facts["v.H1.grade"].value in {"A", "B", "C", "D"}
    assert facts["v.H1.certainty"].value == CERTAINTY_OF_GRADE[facts["v.H1.grade"].value]
    assert facts["v.H1.value"].source == "verdict:H1-main"
    # one reason for every point lost, and the notes that cost no point beside them: the
    # observational nature of the data is said, though it no longer costs a point
    lost = [k for k in facts if k.startswith("v.H1.grade_reason.")]
    assert len(lost) == 4 - facts["v.H1.points"].value
    notes = [f.value for k, f in facts.items() if k.startswith("v.H1.grade_note.")]
    assert OBSERVATIONAL_NOTE in notes
    free = [x for x in story.limitations if "costs no point" in x.text]
    assert any(x.kind == Validity.internal and x.source == "verdict:H1-main" for x in free)
    assert any(k.startswith("table_one.H1.g") for k in facts)
    tier = [f for k, f in facts.items() if k.startswith("candidate.") and k.endswith(".tier")]
    assert tier and tier[0].value == "replicated"
    assert {"table_one", "candidates"} <= {f.kind for f in story.figures}
    assert [d.action for d in story.decisions] == ["execution.request_unseal"]
    assert story.decisions[0].confirmed


def test_every_mark_resolves_and_the_bytes_repeat(done):
    ctx, ws = done
    first, second = build_story(ws), build_story(ws)
    assert first.model_dump_json() == second.model_dump_json()
    keys = {f.key for f in first.facts}
    texts = [lim.text for lim in first.limitations] + [f.caption for f in first.figures]
    assert texts and all(m in keys for text in texts for m in marks_of(text))
    StageStory.model_validate_json(first.model_dump_json())


def test_before_the_unseal_the_story_holds_no_estimate(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    story = build_story(ws)
    assert not [f for f in story.facts if f.key.startswith("v.")]
    assert not story.figures
