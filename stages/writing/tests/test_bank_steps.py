"""The bank step of a sentence: filled in by code where its paragraph leaves no choice, asked of
the writer only where there is one."""

from logos_writing.paper import DraftParagraph, ParagraphContract, SectionDraft, Sentence
from logos_writing.steps.bank_writing import settle_steps, step_problems

BRIEF = {
    "moves": [
        {"move": "scope", "steps": [{"step": "discussion.m4.s4"}]},
        {"move": "answer", "steps": [{"step": "discussion.m1.s1"}, {"step": "discussion.m1.s2"}]},
        {"move": "aside", "steps": []},
    ]
}


def _contract(pid: str, move: str) -> ParagraphContract:
    return ParagraphContract(
        paragraph_id=pid, job="Says one thing.", moves=[move], sentences=[{"role": "topic"}]
    )


def _paragraph(pid: str, *steps: str) -> DraftParagraph:
    return DraftParagraph(
        paragraph_id=pid,
        sentences=[Sentence(text=f"Sentence {n}.", step=s) for n, s in enumerate(steps)],
    )


CONTRACTS = [_contract("x-1", "scope"), _contract("x-2", "answer"), _contract("x-3", "aside")]


def test_code_names_the_step_where_the_paragraph_has_one_and_clears_it_where_it_has_none():
    draft = SectionDraft(
        paragraphs=[
            _paragraph("x-1", "", "discussion.m1.s1"),
            _paragraph("x-2", "discussion.m1.s2", "discussion.m1.s1"),
            _paragraph("x-3", "discussion.m4.s4"),
        ]
    )
    # As the writer left it, three sentences name a step their paragraph does not have.
    assert len(step_problems(BRIEF, draft, CONTRACTS)) == 3
    settle_steps(BRIEF, draft, CONTRACTS)
    assert [s.step for s in draft.paragraphs[0].sentences] == ["discussion.m4.s4"] * 2
    assert [s.step for s in draft.paragraphs[2].sentences] == [""]
    # A step chosen among several is the writer's and stays as written.
    assert [s.step for s in draft.paragraphs[1].sentences] == [
        "discussion.m1.s2",
        "discussion.m1.s1",
    ]
    assert step_problems(BRIEF, draft, CONTRACTS) == []


def test_a_sentence_that_names_none_of_several_steps_is_still_asked_for_one():
    draft = SectionDraft(paragraphs=[_paragraph("x-2", "discussion.m4.s4", "")])
    settle_steps(BRIEF, draft, CONTRACTS)
    assert [s.step for s in draft.paragraphs[0].sentences] == ["discussion.m4.s4", ""]
    problems = step_problems(BRIEF, draft, CONTRACTS)
    assert len(problems) == 2 and all("one of" in p for p in problems)


def test_without_a_bank_brief_nothing_is_changed_or_asked():
    draft = SectionDraft(paragraphs=[_paragraph("x-1", "anything")])
    settle_steps(None, draft, CONTRACTS)
    assert draft.paragraphs[0].sentences[0].step == "anything"
    assert step_problems(None, draft, CONTRACTS) == []


def test_the_planner_is_told_where_the_main_point_may_be_carried_as_code_checks_it():
    from types import SimpleNamespace

    from logos_writing.paper import main_point_homes, main_point_places

    frame = SimpleNamespace(story=SimpleNamespace(message="C1"))
    assert main_point_places("introduction", frame) == {
        "statement": "C1",
        "sentences_in_the_section": 1,
    }
    for section in ("discussion", "limitations", "results"):
        told = main_point_places(section, frame)
        assert told["statement"] == "C1"
        assert told["sentences_in_the_first_paragraph"] == main_point_homes(section, True, False)
        assert told["sentences_in_the_last_paragraph"] == main_point_homes(section, False, True)
        assert told["sentences_in_any_other_paragraph"] == 0
    assert main_point_places("results", frame)["sentences_in_the_first_paragraph"] == 0
    # Before the story names a main point there is nothing to tell.
    assert main_point_places("discussion", SimpleNamespace(story=None)) is None
