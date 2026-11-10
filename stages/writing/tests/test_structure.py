from logos_writing.argument import Statement
from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
from logos_writing.structure import (
    definition_issues,
    definition_problems,
    point_problems,
    structure_issues,
    structure_problems,
)
from logos_writing.tree import build_tree

from .test_paper import _frame


def _s(text, role="evidence", statements=()):
    return Sentence(text=text, role=role, statements=list(statements))


def _paper(**sections: list[list[Sentence]]) -> Paper:
    return Paper(
        title="T",
        abstract="A.",
        keywords=[],
        sections=[
            WrittenSection(
                section_id=sid,
                heading=sid,
                paragraphs=[
                    DraftParagraph(paragraph_id=f"{sid}-{n}", sentences=ss)
                    for n, ss in enumerate(paragraphs, start=1)
                ],
            )
            for sid, paragraphs in sections.items()
        ],
    )


def _story_frame():
    frame = _frame()
    frame.key_terms = ["early warning", "first-semester records", "tutoring team"]
    frame.statements["Q1"] = Statement(statement_id="Q1", type="question", status="approved")
    frame.statements["O1"] = Statement(statement_id="O1", type="objective", status="approved")
    frame.statements["LIM1"] = Statement(statement_id="LIM1", type="limitation", status="proposed")
    return frame


OPENING = _s("Tutoring teams act on an early warning list each January.", "topic")


def _why(issues) -> str:
    return " | ".join(i.why for i in issues)


def test_the_paper_closes_on_the_problem_it_opens_with():
    frame = _story_frame()
    narrow = _paper(
        introduction=[
            [OPENING, _s("Whether first-semester records help is open.", "topic", ["Q1"])]
        ],
        conclusion=[[_s("The ranking held across seeds.", "point", ["C1"])]],
    )
    assert any("shares no key term" in p for p in structure_problems(narrow, frame))
    wide = _paper(
        introduction=[
            [OPENING, _s("Whether first-semester records help is open.", "topic", ["Q1"])]
        ],
        conclusion=[
            [
                _s(
                    "First-semester records improved the early warning list for tutoring teams.",
                    "point",
                    ["C1"],
                )
            ]
        ],
    )
    assert not any("shares no key term" in p for p in structure_problems(wide, frame))


def test_an_end_narrower_than_its_opening_promises_too_much():
    frame = _story_frame()
    paper = _paper(
        introduction=[[_s("The tutoring team needs an early warning list.", "topic")]],
        conclusion=[[_s("The early warning list improved with grades.", "point", ["C1"])]],
    )
    assert "promises more than it delivers" in _why(structure_issues(paper, frame))


def test_the_discussion_ends_on_what_was_learned():
    frame = _story_frame()
    paper = _paper(
        discussion=[
            [
                _s("First-semester records add to early warning.", "topic", ["C1"]),
                _s("The data came from one institution.", "qualification", ["LIM1"]),
            ]
        ]
    )
    assert any("Discussion ends on what was learned" in p for p in structure_problems(paper, frame))


def test_the_introduction_asks_before_it_aims_and_poses_the_problem_before_the_method():
    frame = _story_frame()
    paper = _paper(
        introduction=[
            [
                OPENING,
                _s("We trained gradient boosting on enrolment data.", "method"),
                _s("The study aims to give the team a list.", "topic", ["O1"]),
                _s("Do first-semester records add to it?", "topic", ["Q1"]),
            ]
        ]
    )
    assert any("objective before it asks" in p for p in structure_problems(paper, frame))
    assert "how the study answers before it says what is asked" in _why(
        structure_issues(paper, frame)
    )


def test_the_end_raises_nothing_new_and_answers_the_question():
    frame = _story_frame()
    paper = _paper(
        introduction=[
            [OPENING, _s("Whether first-semester records help is open.", "topic", ["Q1"])]
        ],
        conclusion=[
            [_s("Counsellors should redesign scholarships nationwide.", "point", ["LIM1"])]
        ],
    )
    why = _why(structure_issues(paper, frame))
    assert "has not said before (LIM1" in why and "answer the question" in why


def test_a_term_readers_must_be_told_is_not_first_met_as_if_known():
    frame = _story_frame()
    known = _paper(
        introduction=[[_s("Recall at 20% flagged rose for the early warning list.", "topic")]]
    )
    assert definition_problems(known, frame, ["recall at 20% flagged"])
    defined = _paper(
        introduction=[
            [_s("The list is judged by the share of dropouts it flags, its recall at 20% flagged.")]
        ]
    )
    assert definition_problems(defined, frame, ["recall at 20% flagged"]) == []
    assert definition_issues(defined, frame, ["recall at 20% flagged"]) == []


def _contract(pid, roles, statements):
    return {
        "section_id": pid.rsplit("-", 1)[0],
        "paragraph_id": pid,
        "job": "j",
        "moves": ["answer"],
        "sentences": [
            {"role": r, "statements": s, "keys": [], "cites": []}
            for r, s in zip(roles, statements, strict=True)
        ],
        "slot": None,
    }


def test_a_point_moved_from_where_its_shape_puts_it_and_a_stray_statement_are_found():
    planned = {
        "discussion": [
            _contract("discussion-1", ["topic", "evidence"], [["C1"], ["F1"]]),
            _contract("discussion-2", ["topic", "summary"], [["F1"], ["C1"]]),
        ]
    }
    sections = [{"section_id": "discussion", "statements": ["C1", "F1"], "exhibits": []}]
    tree = build_tree("ERP v1", 1, 1, sections, planned, {}, ())
    moved = _paper(
        discussion=[
            [_s("The gain held.", "evidence", ["F1"]), _s("Records add.", "topic", ["C1"])],
            [_s("The gain held.", "topic", ["F1"]), _s("Records add.", "summary", ["C1"])],
        ]
    )
    assert point_problems(moved, tree) == [
        "discussion-1.s2: the paragraph's point (C1) belongs in its first sentence"
    ]


def test_with_cards_the_introduction_says_what_is_known_not_who_found_it():
    frame = _story_frame()
    frame.cards = True
    paper = _paper(
        introduction=[
            [
                _s("Smith et al. (2003) found that grades predict dropout."),
                _s("Although [@a] reported a gain, [@b] found none."),
                _s("Grades predict dropout [@smith03]."),
            ]
        ]
    )
    flagged = [i.sentence_id for i in structure_issues(paper, frame) if "subject" in i.why]
    assert flagged == ["introduction-1.s1"]
