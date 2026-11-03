from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import Statement
from logos_writing.blueprint import (
    skeleton,
    skeleton_problems,
    warrant_order_problems,
    written_skeleton_problems,
)
from logos_writing.evidence import build_evidence
from logos_writing.journal import GENERIC
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Outline,
    OutlineSection,
    ParagraphContract,
    SectionContracts,
    Sentence,
    SentencePlan,
    StoryNeeds,
    WrittenSection,
)
from logos_writing.steps.outline import edit_sections, without_related_work

from .support.data import erp_bytes


def _st(sid: str, type_: str, **kw) -> Statement:
    status = kw.pop("status", "supported")
    return Statement(statement_id=sid, type=type_, status=status, text=sid, **kw)


def _frame() -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    statements = {
        s.statement_id: s
        for s in [
            _st("N-models", "note"),
            _st("F1", "finding", hypothesis_id="H1"),
            _st("F2", "finding", hypothesis_id="H2"),
            _st("N-A5", "note", analysis_ids=["A5"], status="exploratory"),
            _st("C1", "conclusion"),
            _st("BG1", "background"),
            _st("GAP1", "gap"),
            _st("Q1", "question"),
        ]
    }
    frame = Frame(evidence, GENERIC, [], set(), set(), statements, cards=True)
    frame.story = StoryNeeds(message="C1")
    return frame


def _para(pid: str, moves: list[str], *statements: str) -> ParagraphContract:
    return ParagraphContract(
        paragraph_id=pid,
        job="j",
        moves=moves,
        sentences=[SentencePlan(role="evidence", statements=[x]) for x in statements]
        or [SentencePlan(role="topic")],
    )


def _results() -> OutlineSection:
    return OutlineSection(
        section_id="results",
        purpose="p",
        moves=["overview", "hypotheses", "exploratory"],
        statements=["N-models", "F1", "F2", "N-A5"],
    )


def test_results_give_each_hypothesis_its_own_paragraph_after_the_overview():
    sk = skeleton(_results(), _frame())
    assert [s.name for s in sk.slots] == [
        "overview",
        "hypothesis H1",
        "hypothesis H2",
        "exploratory",
    ]
    good = SectionContracts(
        paragraphs=[
            _para("results-1", ["overview"], "N-models"),
            _para("results-2", ["hypotheses"], "F1"),
            _para("results-3", ["hypotheses"], "F2"),
            _para("results-4", ["robustness"]),
            _para("results-5", ["exploratory"], "N-A5"),
        ]
    )
    assert skeleton_problems(good, sk) == []


def test_two_hypotheses_in_one_paragraph_or_exploratory_first_break_the_skeleton():
    sk = skeleton(_results(), _frame())
    merged = SectionContracts(
        paragraphs=[
            _para("results-1", ["exploratory"], "N-A5"),
            _para("results-2", ["overview"], "N-models"),
            _para("results-3", ["hypotheses"], "F1", "F2"),
        ]
    )
    told = skeleton_problems(merged, sk)
    assert any("give each its own paragraph" in p for p in told)
    assert any("keep the skeleton's order" in p for p in told)


def test_the_discussion_opens_on_the_answer_and_the_conclusion_is_one_paragraph():
    frame = _frame()
    discussion = OutlineSection(
        section_id="discussion", purpose="p", moves=["answer"], statements=["C1"]
    )
    late = SectionContracts(
        paragraphs=[_para("discussion-1", ["comparison"]), _para("discussion-2", ["answer"], "C1")]
    )
    assert any("opens on it" in p for p in skeleton_problems(late, skeleton(discussion, frame)))
    conclusion = OutlineSection(section_id="conclusion", purpose="p", moves=[], statements=[])
    two = SectionContracts(
        paragraphs=[_para("conclusion-1", ["summary"]), _para("conclusion-2", ["next_step"])]
    )
    assert any("one paragraph" in p for p in skeleton_problems(two, skeleton(conclusion, frame)))


def test_the_introduction_moves_from_context_to_the_gap_to_the_response():
    frame = _frame()
    intro = OutlineSection(
        section_id="introduction", purpose="p", moves=[], statements=["BG1", "GAP1", "Q1", "C1"]
    )
    sk = skeleton(intro, frame)
    assert [s.name for s in sk.slots] == ["context", "condition", "response"]
    backwards = SectionContracts(
        paragraphs=[
            _para("introduction-1", ["niche"], "GAP1"),
            _para("introduction-2", ["territory"], "BG1"),
            _para("introduction-3", ["occupy"], "Q1", "C1"),
        ]
    )
    assert any("order" in p for p in skeleton_problems(backwards, sk))


def test_with_cards_the_introduction_says_what_prior_studies_report_before_its_gap():
    from logos_writing.blueprint import LITERATURE_SHAPE
    from logos_writing.sources import Source

    frame = _frame()
    frame.sources = [
        Source(
            key="kemper2020",
            citation="c",
            note="n",
            status="verified",
            card_id="card-k",
            quotes=["q"],
        )
    ]
    intro = OutlineSection(
        section_id="introduction", purpose="p", moves=[], statements=["BG1", "GAP1", "Q1", "C1"]
    )
    sk = skeleton(intro, frame)
    assert [s.name for s in sk.slots] == ["context", "literature", "condition", "response"]
    literature = sk.slots[1]
    assert literature.pattern is None  # PP02 by its slot, not the Discussion's comparison
    assert literature.as_json()["sentences"] == LITERATURE_SHAPE
    cited = ParagraphContract(
        paragraph_id="introduction-2",
        job="j",
        moves=["niche"],
        sentences=[
            SentencePlan(role="topic", cites=["kemper2020"]),
            SentencePlan(role="evidence", cites=["kemper2020"]),
            SentencePlan(role="qualification"),
        ],
    )
    planned = SectionContracts(
        paragraphs=[
            _para("introduction-1", ["territory"], "BG1"),
            cited,
            _para("introduction-3", ["niche"], "GAP1"),
            _para("introduction-4", ["occupy"], "Q1", "C1"),
        ]
    )
    assert skeleton_problems(planned, sk) == []
    # A context that cites the cards' papers while it carries the background is not it.
    context_cites = _para("introduction-1", ["territory"], "BG1")
    context_cites.sentences[0].cites = ["kemper2020"]
    without = SectionContracts(
        paragraphs=[
            context_cites,
            _para("introduction-2", ["niche"], "GAP1"),
            _para("introduction-3", ["occupy"], "Q1", "C1"),
        ]
    )
    assert any(
        "slot literature: plan one paragraph of its own" in p
        for p in skeleton_problems(without, sk)
    )


def test_a_written_section_that_lost_a_slot_is_caught():
    sk = skeleton(_results(), _frame())
    section = WrittenSection(
        section_id="results",
        heading="Results",
        paragraphs=[
            DraftParagraph(
                paragraph_id="results-1",
                sentences=[Sentence(text="Means.", statements=["N-models"])],
            ),
            DraftParagraph(
                paragraph_id="results-2",
                sentences=[Sentence(text="Both.", statements=["F1", "F2"])],
            ),
        ],
    )
    told = written_skeleton_problems(section, sk)
    assert any("its own paragraph" in p for p in told)
    assert any("exploratory" in p for p in told)


def test_the_frame_comes_from_the_profile_not_from_code():
    frame = _frame()
    bare = GENERIC.model_copy(
        update={"sections": [s.model_copy(update={"slots": []}) for s in GENERIC.sections]}
    )
    frame.profile = bare
    assert skeleton(_results(), frame).slots == []
    # Every slot of the generic frame says where its convention comes from.
    assert all(t.source for s in GENERIC.sections for t in s.slots)


def test_a_statement_recalled_in_a_later_paragraph_does_not_move_its_slot():
    frame = _frame()
    intro = OutlineSection(
        section_id="introduction", purpose="p", moves=[], statements=["BG1", "GAP1", "Q1"]
    )
    recalled = SectionContracts(
        paragraphs=[
            _para("introduction-1", ["territory"], "BG1"),
            _para("introduction-2", ["niche"], "GAP1", "BG1"),
            _para("introduction-3", ["occupy"], "Q1", "GAP1"),
        ]
    )
    assert skeleton_problems(recalled, skeleton(intro, frame)) == []


def test_without_cards_the_authors_write_what_prior_studies_report():
    frame = _frame()
    frame.cards = False
    frame.statements.pop("GAP1")
    intro = OutlineSection(
        section_id="introduction", purpose="p", moves=[], statements=["BG1", "Q1", "C1"]
    )
    sk = skeleton(intro, frame)
    # The niche opens on the research question; the authors add what prior studies report.
    assert [s.name for s in sk.slots] == ["context", "prior studies"]
    told = sk.slots[1].as_json()
    assert told["statements"] == ["Q1"]
    assert told["sentences"] == ["topic", "placeholder", "consequence"]
    assert told["placeholder"] == (
        "[[To be completed by the authors: what prior studies report on early warning of "
        "student dropout, with citations]]"
    )
    missing = SectionContracts(
        paragraphs=[
            _para("introduction-1", ["territory"], "BG1"),
            _para("introduction-2", ["occupy"], "C1"),
        ]
    )
    assert any(
        "placeholder" in p and "carrying ['Q1']" in p for p in skeleton_problems(missing, sk)
    )
    held = ParagraphContract(
        paragraph_id="introduction-2",
        job="j",
        moves=["niche"],
        sentences=[
            SentencePlan(role="topic", statements=["Q1"]),
            SentencePlan(role="placeholder"),
            SentencePlan(role="consequence"),
        ],
    )
    planned = SectionContracts(
        paragraphs=[
            _para("introduction-1", ["territory"], "BG1"),
            held,
            _para("introduction-3", ["occupy"], "C1"),
        ]
    )
    assert skeleton_problems(planned, sk) == []
    discussion = OutlineSection(section_id="discussion", purpose="p", moves=[], statements=["C1"])
    [answer, prior] = skeleton(discussion, frame).slots
    assert prior.placeholder.endswith("comparison with prior studies on H1, H2 and H4]]")


def test_the_discussion_gives_each_reason_and_each_objection_a_paragraph_of_its_own():
    frame = _frame()
    frame.cards = False
    frame.statements["W-C1"] = _st("W-C1", "warrant")
    frame.statements["ACK-F1.split"] = _st("ACK-F1.split", "acknowledgment")
    frame.statements["C2"] = _st("C2", "conclusion")
    discussion = OutlineSection(
        section_id="discussion",
        purpose="p",
        moves=[],
        statements=["C1", "W-C1", "F1", "F2", "C2", "ACK-F1.split"],
    )
    sk = skeleton(discussion, frame)
    # The answer states the point and its warrant; each reason and each other claim follows,
    # then the authors' comparison.
    assert [(s.name, s.statements) for s in sk.slots] == [
        ("answer", ["C1", "W-C1"]),
        ("reason H1", ["F1"]),
        ("reason H2", ["F2"]),
        ("conclusion C2", ["C2"]),
        ("prior studies", ["⟦placeholder⟧"]),
        ("acknowledgment ACK-F1.split", ["ACK-F1.split"]),
    ]
    merged = SectionContracts(
        paragraphs=[
            _para("discussion-1", ["answer"], "C1", "W-C1"),
            _para("discussion-2", ["answer"], "F1", "F2"),
        ]
    )
    problems = skeleton_problems(merged, sk)
    assert any("reason H1" in p and "give each its own paragraph" in p for p in problems)
    assert any("acknowledgment ACK-F1.split: no paragraph carries" in p for p in problems)


def test_without_cards_related_work_is_left_out_and_its_statements_go_to_the_introduction():
    outline = Outline(
        working_title="First-semester results and dropout",
        storyline=["BG1", "C1"],
        contributions=["c"],
        sections=[
            OutlineSection(section_id="introduction", purpose="p", moves=[], statements=["Q1"]),
            OutlineSection(section_id="related_work", purpose="p", moves=[], statements=["BG1"]),
        ],
    )
    out = without_related_work(outline)
    assert [s.section_id for s in out.sections] == ["introduction"]
    assert out.sections[0].statements == ["Q1", "BG1"]


def test_a_warrant_opens_the_paragraph_of_the_first_reason_and_its_claim_closes_it():
    frame = _frame()
    frame.cards = False
    frame.statements["W-C1"] = _st("W-C1", "warrant", links_from=["C1"])
    discussion = OutlineSection(
        section_id="discussion", purpose="p", moves=[], statements=["C1", "W-C1", "F1", "F2"]
    )
    sk = skeleton(discussion, frame)
    assert [(s.name, s.statements) for s in sk.slots][:3] == [
        ("answer", ["C1"]),
        ("reason H1", ["W-C1", "F1"]),
        ("reason H2", ["F2"]),
    ]
    told = sk.slots[1].as_json()
    assert told["pattern"] == "PP12-W" and told["closes_with"] == "C1"
    assert told["sentences"] == ["topic", "evidence", "summary"]
    late = [("discussion-2", [["F1"], ["W-C1"], ["C1"]])]
    assert any(
        "open paragraph discussion-2 with the warrant" in p
        for p in warrant_order_problems(late, sk)
    )
    open_ = [("discussion-2", [["W-C1"], ["F1"]])]
    assert any(
        "close paragraph discussion-2 with the claim C1" in p
        for p in warrant_order_problems(open_, sk)
    )
    assert warrant_order_problems([("discussion-2", [["W-C1"], ["F1"], ["C1"]])], sk) == []


def test_a_reader_who_knows_the_problem_gets_no_context_paragraph():
    frame = _frame()
    frame.story.known = True
    intro = OutlineSection(
        section_id="introduction", purpose="p", moves=[], statements=["BG1", "GAP1", "Q1"]
    )
    assert [s.name for s in skeleton(intro, frame).slots] == ["condition", "response"]


def test_the_researcher_edits_the_sections_and_only_the_plan_changes():
    outline = Outline(
        working_title="First-semester results and dropout",
        storyline=["Q1", "C1"],
        contributions=["c"],
        sections=[
            OutlineSection(section_id="introduction", purpose="p", moves=[], statements=["Q1"]),
            OutlineSection(section_id="results", purpose="p", moves=[], statements=["F1", "F2"]),
            OutlineSection(section_id="discussion", purpose="p", moves=[], statements=["C1"]),
        ],
    )
    edited, refused = edit_sections(
        outline,
        {
            "edits": [
                {"op": "move", "section": "discussion", "after": "introduction"},
                {"op": "unbind", "section": "results", "statements": ["F2"]},
                {
                    "op": "bind",
                    "section": "discussion",
                    "statements": ["F2"],
                    "exhibits": ["tab:main"],
                },
                {"op": "remove", "section": "methods"},
            ]
        },
    )
    assert [s.section_id for s in edited.sections] == ["introduction", "discussion", "results"]
    assert edited.section("results").statements == ["F1"]
    assert edited.section("discussion").statements == ["C1", "F2"]
    assert edited.section("discussion").exhibits == ["tab:main"]
    assert refused == ["remove: no section methods"]
    assert outline.section("results").statements == ["F1", "F2"]  # the plan shown is unchanged


def test_a_robustness_check_has_its_own_paragraph_between_the_hypotheses_and_the_exploratory():
    frame = _frame()
    frame.statements["R-A1"] = _st("R-A1", "note", analysis_ids=["A1"], status="established")
    plan = _results()
    plan.statements.append("R-A1")
    sk = skeleton(plan, frame)
    names = [s.name for s in sk.slots]
    assert names.index("hypothesis H2") < names.index("robustness") < names.index("exploratory")
    assert next(s for s in sk.slots if s.name == "robustness").statements == ["R-A1"]
    assert next(s for s in sk.slots if s.name == "exploratory").statements == ["N-A5"]


def test_the_record_seeds_a_note_for_the_robustness_checks_of_each_planned_analysis():
    from logos_writing.steps.axis import seed

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    notes = {s.statement_id: s for s in seed(evidence, []) if s.statement_id.startswith("R-")}
    assert set(notes) == {"R-A1", "R-A3"}
    assert notes["R-A1"].keys == ["A1-course"] and notes["R-A1"].status == "established"
    assert notes["R-A1"].obligations == ["check-independence"]
