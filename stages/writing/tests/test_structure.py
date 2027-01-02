from logos_writing.argument import Statement
from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
from logos_writing.structure import (
    definition_issues,
    definition_problems,
    point_problems,
    structure_issues,
    structure_problems,
    undeveloped_problems,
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
    # an opening that names no key term holds the end to none (C01 v4: no Conclusion could pass)
    plain = _s("Classifiers have been compared on many datasets.", "topic")
    bare = _paper(
        introduction=[[plain, _s("Whether first-semester records help is open.", "topic", ["Q1"])]],
        conclusion=[[_s("The ranking held across seeds.", "point", ["C1"])]],
    )
    assert not any("shares no key term" in p for p in structure_problems(bare, frame))


def test_an_end_narrower_than_its_opening_promises_too_much():
    frame = _story_frame()
    paper = _paper(
        introduction=[[_s("The tutoring team needs an early warning list.", "topic")]],
        conclusion=[[_s("The early warning list improved with grades.", "point", ["C1"])]],
    )
    assert "promises more than it delivers" in _why(structure_issues(paper, frame))


def test_the_conclusion_ends_on_its_significance_never_on_a_question_left_open():
    frame = _story_frame()
    # v88's last sentence: the research left open, which comes before the last word.
    opened = _paper(
        conclusion=[
            [
                _s("First-semester records add to early warning.", "point", ["C1"]),
                _s(
                    "Whether the gain holds for a later cohort remains open; a temporal validation "
                    "would answer this question.",
                    "evidence",
                ),
            ]
        ]
    )
    assert any(
        "Conclusion ends on what was learned" in p for p in structure_problems(opened, frame)
    )
    closed = _paper(
        conclusion=[
            [
                _s("First-semester records add to early warning.", "point", ["C1"]),
                _s("Whether the gain holds for a later cohort remains open.", "further_research"),
                _s("Tutoring teams can act a semester earlier.", "significance"),
            ]
        ]
    )
    assert not any("Conclusion ends" in p for p in structure_problems(closed, frame))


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


def test_a_paragraph_planned_to_develop_its_point_and_left_with_one_sentence_is_found():
    planned = {
        "discussion": [
            _contract("discussion-1", ["topic", "evidence"], [["C1"], ["F1"]]),
            _contract("discussion-2", ["topic", "summary"], [["ACK-1"], ["ACK-1"]]),
        ]
    }
    sections = [{"section_id": "discussion", "statements": ["C1", "F1", "ACK-1"], "exhibits": []}]
    tree = build_tree("ERP v1", 1, 1, sections, planned, {}, ())
    whole = _paper(
        discussion=[
            [_s("Records add.", "topic", ["C1"]), _s("The gain held.", "evidence", ["F1"])],
            [_s("A reader may doubt it.", "topic", ["ACK-1"]), _s("But it held.", "summary")],
        ]
    )
    assert undeveloped_problems(whole, tree) == []
    # A sentence dropped after the paragraph was written leaves its point undeveloped.
    dropped = whole.replace_paragraph(
        DraftParagraph(
            paragraph_id="discussion-2",
            sentences=[_s("A reader may doubt it.", "topic", ["ACK-1"])],
        )
    )
    (told,) = undeveloped_problems(dropped, tree)
    assert told.startswith("discussion-2: one sentence does not develop a point")
    assert told in structure_problems(dropped, _story_frame(), tree)


def test_a_paragraph_that_no_longer_states_its_point_is_found():
    planned = {
        "discussion": [
            _contract("discussion-1", ["topic", "evidence"], [["C1"], ["F1"]]),
            _contract("discussion-2", ["topic", "evidence"], [[], []]),
        ]
    }
    sections = [{"section_id": "discussion", "statements": ["C1", "F1"], "exhibits": []}]
    tree = build_tree("ERP v1", 1, 1, sections, planned, {}, ())
    cut = _paper(
        discussion=[
            [_s("The gain held.", "evidence", ["F1"])],
            [_s("Models differ.", "topic", []), _s("They vary.", "evidence", [])],
        ]
    )
    found = point_problems(cut, tree)
    assert any(p.startswith("discussion-1:") and "no longer states its point" in p for p in found)
    assert any(p.startswith("discussion-2:") and "makes no point" in p for p in found)
    # A paragraph on prior work that opens on what they report makes its point.
    cited = _paper(
        discussion=[
            [_s("Records add.", "topic", ["C1"]), _s("The gain held.", "evidence", ["F1"])],
            [_s("Prior models agree [@a; @b].", "topic", []), _s("They vary.", "evidence", [])],
        ]
    )
    assert point_problems(cited, tree) == []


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


def test_a_term_is_defined_where_the_plan_puts_it_and_never_opened_on_before():
    from logos_writing.structure import planned_definition_problems
    from logos_writing.tree import TermUse

    planned = {
        "introduction": [
            _contract("introduction-1", ["topic", "evidence"], [["BG1"], ["GAP1"]]),
            _contract("introduction-2", ["topic", "evidence"], [["Q1"], ["O1"]]),
        ]
    }
    sections = [{"section_id": "introduction", "statements": [], "exhibits": []}]
    tree = build_tree("ERP v1", 1, 1, sections, planned, {}, ())
    term = "recall at 20% flagged"
    tree.sections[0].paragraphs[1].sentences[0].terms.append(TermUse(term=term, placement="define"))
    frame = _frame()

    def intro(*paragraphs):
        return _paper(introduction=[[_s(t) for t in p] for p in paragraphs]).sections[0]

    # v88: the term opens a sentence before the one the plan has define it, which never does.
    bad = intro(
        ["Recall at 20% flagged is a useful point of comparison.", "Little is known."],
        ["We asked which records help.", "We compared four models."],
    )
    found = planned_definition_problems(bad, tree, frame)
    assert any(p.startswith("introduction-1.s1: opens on") for p in found), found
    assert any(p.startswith("introduction-2.s1: the plan has this sentence define") for p in found)
    good = intro(
        ["Tutors can see few students each term.", "Little is known."],
        [
            "We judged the models by recall at 20% flagged, the share of leavers among the "
            "students flagged.",
            "We compared four models.",
        ],
    )
    assert planned_definition_problems(good, tree, frame) == []


def test_an_implication_that_carries_its_own_bound_still_ends_on_what_was_learned():
    frame = _story_frame()
    frame.statements["IMP1"] = Statement(statement_id="IMP1", type="implication", status="proposed")
    # v113: the Conclusion's rewritten implication rested on the limit it carries ("while
    # treating its weather input as forecast-dependent"), took the limit's statement on, and was
    # dropped for ending on a limit, though it says what the reader can do.
    bounded = _paper(
        conclusion=[
            [
                _s("First-semester records add to early warning.", "point", ["C1"]),
                _s(
                    "The results suggest using the model for early warning, while treating its "
                    "inputs as term-dependent.",
                    "significance",
                    ["IMP1", "LIM1"],
                ),
            ]
        ]
    )
    assert not any("Conclusion ends" in p for p in structure_problems(bounded, frame))
    # A limit alone is still no end.
    bare = _paper(
        conclusion=[
            [
                _s("First-semester records add to early warning.", "point", ["C1"]),
                _s("The data came from one institution.", "evidence", ["LIM1"]),
            ]
        ]
    )
    assert any("Conclusion ends" in p for p in structure_problems(bare, frame))


def test_what_only_the_whole_paper_shows_is_a_fault_of_the_paper():
    # v128 kept each of these in a paper every section of which had passed its own checks.
    from logos_writing.paper import StoryNeeds
    from logos_writing.structure import paper_wide_problems

    frame = _story_frame()
    frame.story = StoryNeeds(message="C1")
    frame.statements["LIM2"] = Statement(statement_id="LIM2", type="limitation", status="bounded")
    point = "The findings suggest that first-semester records add to the early warning list."
    paper = _paper(
        introduction=[[OPENING, _s(point, "point", ["C1"])]],
        results=[[_s("The gain was {{A1}}.", "topic", ["F1"])]],
        discussion=[
            [_s(point, "topic", ["C1"]), _s("It held across splits.", "evidence", ["F1"])],
            [_s("This again says the main point.", "summary", ["C1"])],
        ],
        limitations=[
            [_s("One site bounds the claim.", "topic", ["LIM1"])],
            [
                _s("Splits are not by time.", "topic", ["LIM2", "LIM1"]),
                _s("What still stands is the gain within these splits.", "qualification", ["C1"]),
            ],
        ],
    )
    found = paper_wide_problems(paper, frame)
    # A sentence twice word for word, in two sections.
    assert any(
        p.startswith("discussion-1.s1: says word for word what introduction-1.s2") for p in found
    )
    # The main point beyond its places: not in a later Discussion paragraph; once in the
    # Limitations, in its last paragraph.
    assert [p.split(":")[0] for p in found if "says the main point" in p] == ["discussion-2.s1"]
    # A limit in two paragraphs.
    assert any(p.startswith("limitations-2.s1: states the limit LIM1") for p in found)


def test_a_limit_s_home_is_its_paragraph_in_the_limitations_not_the_section_read_first():
    # C01 v2 and v4: the Discussion, read first, stated a limit the plan gives the Limitations;
    # the Limitations paragraph that carried it failed the rule, and no rewriting cleared it.
    from logos_writing.structure import paper_wide_problems

    frame = _story_frame()
    frame.statements["LIM2"] = Statement(statement_id="LIM2", type="limitation", status="bounded")
    paper = _paper(
        introduction=[[OPENING]],
        results=[[_s("The gain was {{A1}}.", "topic", ["F1"])]],
        discussion=[[_s("Power was low, so a small gain may be missed.", "topic", ["LIM2"])]],
        limitations=[
            [_s("One site bounds the claim.", "topic", ["LIM1"])],
            [_s("Planned power was low.", "topic", ["LIM2"])],
        ],
    )
    found = [p for p in paper_wide_problems(paper, frame) if "states the limit" in p]
    assert found == [
        "discussion-1.s1: states the limit LIM2, which limitations-2 states: a limit is said "
        "once, in the paragraph of its threat"
    ]


def test_two_sentences_of_a_section_that_share_a_run_of_words_say_one_thing_twice():
    from logos_writing.structure import paper_wide_problems

    frame = _story_frame()
    retold = _paper(
        introduction=[
            [
                OPENING,
                _s(
                    "Andika Putra et al. (2025) reported improved performance after adding "
                    "first-semester results; this study adds recall at a fixed capacity."
                ),
            ],
            [
                _s(
                    "Among the studies reviewed, Andika Putra et al. (2025) reported improved "
                    "performance after adding first-semester results, but recall is unknown.",
                    "topic",
                ),
            ],
        ]
    )
    found = paper_wide_problems(retold, frame)
    assert any(p.startswith("introduction-2.s1: says again what introduction-1.s2") for p in found)
    # Two values reported in one frame are two results, each value a word of its own.
    parallel = _paper(
        results=[
            [
                _s("Below the median admission grade, the gain was {{A2-below}}.", "topic", ["F1"]),
                _s("Above the median admission grade, the gain was {{A2-above}}.", "evidence"),
            ]
        ]
    )
    assert paper_wide_problems(parallel, frame) == []
    # A name of the study (a treatment's, a metric's definition) is said as often as the thing
    # is named: the treatment named here has eight words.
    name = frame.evidence.pkg.protocol.specification.treatments[2].name
    assert len(name.split()) >= 8
    named = _paper(
        results=[
            [
                _s(f"{name} came first in the table.", "topic", ["F1"]),
                _s(f"Its runs, for {name.lower()}, were five.", "evidence"),
            ]
        ]
    )
    assert not [p for p in paper_wide_problems(named, frame) if "says again" in p]


def test_a_terms_first_use_is_judged_once_the_sections_before_it_stand():
    """COIL run 52a0fa62: Related work, written beside the Introduction, was sent back twice for
    a term the Introduction defines."""

    def paper(first: list[DraftParagraph]) -> Paper:
        opening = Sentence(text="Recall at 20% flagged was the measure of two studies.")
        related = DraftParagraph(paragraph_id="related_work-1", sentences=[opening])
        return Paper(
            title="",
            abstract="",
            keywords=[],
            sections=[
                WrittenSection(section_id="introduction", heading="Introduction", paragraphs=first),
                WrittenSection(section_id="related_work", heading="R", paragraphs=[related]),
            ],
        )

    frame, term = _frame(), ["recall at 20% flagged"]
    assert definition_problems(paper([]), frame, term) == []
    other = Sentence(text="Dropout is costly to schools.")
    stands = [DraftParagraph(paragraph_id="introduction-1", sentences=[other])]
    assert definition_problems(paper(stands), frame, term)
