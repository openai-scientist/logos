from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import Statement
from logos_writing.blueprint import (
    Skeleton,
    Slot,
    gather_discussion,
    same_limit,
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


def _ample_frame() -> Frame:
    """A record that gives each part of the Introduction enough for a paragraph of its own: three
    background statements, two gaps and the consequence the story names."""
    frame = _frame()
    for sid, kind in (("BG2", "background"), ("BG3", "background"), ("GAP2", "gap")):
        frame.statements[sid] = _st(sid, kind)
    frame.story = StoryNeeds(message="C1", consequence="the team cannot rely on the list")
    return frame


INTRO = ["BG1", "BG2", "BG3", "GAP1", "GAP2", "Q1", "C1"]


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
    frame = _ample_frame()
    intro = OutlineSection(section_id="introduction", purpose="p", moves=[], statements=INTRO)
    sk = skeleton(intro, frame)
    assert [s.name for s in sk.slots] == ["context", "condition", "response"]
    backwards = SectionContracts(
        paragraphs=[
            _para("introduction-1", ["niche"], "GAP1", "GAP2"),
            _para("introduction-2", ["territory"], "BG1", "BG2", "BG3"),
            _para("introduction-3", ["occupy"], "Q1", "C1"),
        ]
    )
    assert any("order" in p for p in skeleton_problems(backwards, sk))


def test_with_cards_the_introduction_says_what_prior_studies_report_before_its_gap():
    from logos_writing.blueprint import LITERATURE_SHAPE
    from logos_writing.sources import Source

    frame = _ample_frame()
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
    intro = OutlineSection(section_id="introduction", purpose="p", moves=[], statements=INTRO)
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
            _para("introduction-1", ["territory"], "BG1", "BG2", "BG3"),
            cited,
            _para("introduction-3", ["niche"], "GAP1", "GAP2"),
            _para("introduction-4", ["occupy"], "Q1", "C1"),
        ]
    )
    assert skeleton_problems(planned, sk) == []
    # A context that cites the cards' papers while it carries the background is not it.
    context_cites = _para("introduction-1", ["territory"], "BG1", "BG2", "BG3")
    context_cites.sentences[0].cites = ["kemper2020"]
    without = SectionContracts(
        paragraphs=[
            context_cites,
            _para("introduction-2", ["niche"], "GAP1", "GAP2"),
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
    frame = _ample_frame()
    intro = OutlineSection(section_id="introduction", purpose="p", moves=[], statements=INTRO[:-1])
    recalled = SectionContracts(
        paragraphs=[
            _para("introduction-1", ["territory"], "BG1", "BG2", "BG3"),
            _para("introduction-2", ["niche"], "GAP1", "GAP2", "BG1"),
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


def test_with_cards_but_no_study_to_compare_the_comparison_is_the_authors_stated_limit():
    frame = _frame()
    frame.sources = []
    discussion = OutlineSection(
        section_id="discussion", purpose="p", moves=[], statements=["C1", "F1", "F2"]
    )
    [prior] = [s for s in skeleton(discussion, frame).slots if s.name == "prior studies"]
    # No paragraph can cite a study the paper does not hold: the slot is the authors' to
    # complete, and says why, never a hard rule no plan can pass.
    assert prior.cites == [] and prior.statements == ["⟦placeholder⟧"]
    assert "no study this paper may compare with" in prior.placeholder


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


def test_the_main_points_warranted_reason_is_the_answers_paragraph_else_the_warrant_leads():
    frame = _frame()
    frame.cards = False
    frame.statements["W-C1"] = _st("W-C1", "warrant", links_from=["C1"])
    discussion = OutlineSection(
        section_id="discussion", purpose="p", moves=[], statements=["C1", "W-C1", "F1", "F2"]
    )
    sk = skeleton(discussion, frame)
    # The main point's reason, led by its warrant, is the answer's own paragraph: the Discussion
    # opens on the main point, then the warrant and the finding, and does not close on the main
    # point again (v128 said it at both ends of the first two paragraphs).
    assert [(s.name, s.statements) for s in sk.slots][:2] == [
        ("answer", ["C1", "W-C1", "F1"]),
        ("reason H2", ["F2"]),
    ]
    assert all(s.opens is None for s in sk.slots)
    # Where the Discussion has no answer paragraph of its own, the warrant leads the reason's
    # paragraph and its claim closes it.
    discussion = OutlineSection(
        section_id="discussion", purpose="p", moves=[], statements=["W-C1", "F1", "F2"]
    )
    sk = skeleton(discussion, frame)
    assert [(s.name, s.statements) for s in sk.slots][:2] == [
        ("reason H1", ["W-C1", "F1"]),
        ("reason H2", ["F2"]),
    ]
    told = sk.slots[0].as_json()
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
    frame = _ample_frame()
    frame.story.known = True
    intro = OutlineSection(section_id="introduction", purpose="p", moves=[], statements=INTRO[:-1])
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


def test_a_hypothesis_paragraph_carries_its_robustness_check_and_the_values_that_develop_it():
    # v118: results-2 to results-5 were planned with two sentences each, the course-level checks
    # in a paragraph of their own and the gains below and above the median left to a table
    # pointer; the slot of each hypothesis now carries its check and its values.
    frame = _frame()
    frame.statements["F1"] = _st("F1", "finding", hypothesis_id="H1", analysis_ids=["A1"])
    frame.statements["F2"] = _st("F2", "finding", hypothesis_id="H2", analysis_ids=["A2"])
    frame.statements["R-A1"] = _st("R-A1", "note", analysis_ids=["A1"], status="established")
    # A check of an analysis no hypothesis of the section stands for keeps a paragraph.
    frame.statements["R-A9"] = _st("R-A9", "note", analysis_ids=["A9"], status="established")
    plan = _results()
    plan.statements += ["R-A1", "R-A9"]
    sk = skeleton(plan, frame)
    slots = {s.name: s for s in sk.slots}
    assert slots["hypothesis H1"].statements == ["F1", "R-A1"]
    assert slots["hypothesis H1"].values == ["A1.cases"]
    assert slots["hypothesis H2"].values == ["A2-below", "A2-above"]
    assert slots["robustness"].statements == ["R-A9"]
    assert slots["hypothesis H2"].as_json()["values"] == ["A2-below", "A2-above"]
    # The paragraph plans each value, or it is told which it left out.
    from logos_writing.blueprint import values_problems

    planned = [("results-2", {"F1", "R-A1"}, {"A1", "A1.ci", "A1.cases", "A1-course"})]
    assert values_problems(planned, sk) == []
    pointer = [("results-3", {"F2"}, {"A2", "A2.ci", "tab:main"})]
    (told,) = values_problems(pointer, sk)
    assert "does not plan ['A2-below', 'A2-above']" in told


def test_the_record_seeds_a_note_for_the_robustness_checks_of_each_planned_analysis():
    from logos_writing.steps.axis import seed

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    notes = {s.statement_id: s for s in seed(evidence, []) if s.statement_id.startswith("R-")}
    assert set(notes) == {"R-A1", "R-A3"}
    assert notes["R-A1"].keys == ["A1-course"] and notes["R-A1"].status == "established"
    assert notes["R-A1"].obligations == ["check-independence"]
    # a record that holds no reading of the locked rule has none made up for it
    assert notes["R-A1"].text == ""


def _read_as(readings: dict[str, str]):
    """The rechecks of A1 with what the locked rule read each as."""
    from logos_writing.steps.axis import rechecks_read

    def one(cid: str, read: str):
        role = "robustness" if "-" in cid else "primary"
        return SimpleNamespace(
            comparison_id=cid, analysis_id="A1", role=role, model_extra={"read_as": read}
        )

    held = [one(cid, read) for cid, read in readings.items()]
    return rechecks_read(SimpleNamespace(results=SimpleNamespace(comparisons=held)), "A1")


def test_the_note_of_the_rechecks_says_what_the_locked_rule_read_of_them():
    """COIL run 8e6e2995: the note was empty, so "the checked contrasts remained within the
    margin" was planned, written, refused by the verifier and written again."""
    same, other = "the two practically equivalent", "inconclusive"
    assert _read_as({"A1": same, "A1-R1": same, "A1-R2": same}) == (
        "The locked rule reads every recheck of A1 as it reads A1: the two practically equivalent."
    )
    # one that reads otherwise is named, never folded into "every"
    assert _read_as({"A1": same, "A1-R1": same, "A1-R2": other}) == (
        "The locked rule reads A1 and its rechecks alike (the two practically equivalent), "
        "except A1-R2 (inconclusive)."
    )
    assert _read_as({"A1": same, "A1-R1": other}) == (
        "The locked rule reads no recheck of A1 as it reads A1 (the two practically "
        "equivalent): A1-R1 (inconclusive)."
    )
    assert _read_as({"A1": same, "A1-R1": ""}) == ""


def test_the_comparison_with_prior_studies_opens_on_the_claim_it_bears_on():
    from logos_writing.blueprint import CITES, Skeleton, Slot, comparison_point_problems

    sk = Skeleton(
        "discussion",
        [
            Slot(
                "prior studies",
                ["comparison"],
                [CITES],
                together=True,
                cites=["martins2023"],
                recalls=["C1"],
            )
        ],
    )
    # v93: the paragraph listed four studies and never said what in this study they bear on.
    listed = [("discussion-4", [([], ["martins2023"]), ([], ["martins2023"])])]
    found = comparison_point_problems(listed, sk)
    assert found and "no claim of this study" in found[0]
    opened = [("discussion-4", [(["C1"], []), ([], ["martins2023"])])]
    assert comparison_point_problems(opened, sk) == []


def test_groups_the_study_did_not_compare_bound_its_scope_not_a_paragraph_of_their_own():
    from logos_writing.blueprint import limitation_slots

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    lims = [
        Statement(statement_id="LIM-time-split", type="limitation", status="approved"),
        Statement(
            statement_id="LIB-fair-1", type="limitation", status="approved", origin="library"
        ),
    ]
    frame = Frame(evidence, GENERIC, [], set(), set(), {s.statement_id: s for s in lims})
    slots = limitation_slots(lims, frame, ["scope", "conditions"])
    # v94: LIB-fair-1 stood alone, and its paragraph made up "fairness conclusions".
    assert [(s.name, s.statements) for s in slots] == [
        ("limit scope", ["LIM-time-split", "LIB-fair-1"])
    ]


def _gathering_frame():
    from types import SimpleNamespace as NS

    def statement(*links):
        return NS(links_from=list(links))

    return NS(
        limits=NS(paragraph_sentences=(3, 7)),
        evidence=NS(
            pkg=NS(families=[]),
            judgements=[
                NS(hypothesis_id="H1", verdict="supported"),
                NS(hypothesis_id="H2", verdict="not_shown"),
                NS(hypothesis_id="H3", verdict="not_shown"),
            ],
        ),
        statements={
            "C1": statement("F1"),
            "C2": statement("F2", "F3"),
            "F1": statement(),
        },
    )


def _discussion() -> Skeleton:
    return Skeleton(
        "discussion",
        slots=[
            Slot("answer", ["answer"], ["C1"], first=True),
            Slot("reason H1", ["answer"], ["F1"], together=True),
            Slot("reason H2", ["answer"], ["F2"], together=True),
            Slot("reason H3", ["answer"], ["F3"], together=True),
            Slot("conclusion C2", ["answer"], ["C2"], together=True),
            Slot("acknowledgment ACK-C1.scope", ["strengths"], ["ACK-C1.scope"], together=True),
            Slot("acknowledgment ACK-F1.scope", ["strengths"], ["ACK-F1.scope"], together=True),
            Slot("acknowledgment ACK-F1.leak", ["strengths"], ["ACK-F1.leak"], together=True),
        ],
    )


def test_a_discussion_argues_its_conclusion_rather_than_going_through_the_findings():
    out = _discussion()
    gather_discussion(out, _gathering_frame(), "C1")
    held = {s.name: s.statements for s in out.slots}
    # The only finding the main point rests on stands with the answer.
    assert held["answer"][:2] == ["C1", "F1"]
    # The hypotheses the study could not settle, with what is concluded from them, are one point.
    assert held["reason open"] == ["F2", "F3", "C2"]
    # One doubt raised about two claims is answered once, in a paragraph of its own.
    assert held["acknowledgment scope"] == ["ACK-C1.scope", "ACK-F1.scope"]
    # One objection to a claim the answer argues is raised and answered there: apart it is a
    # paragraph of an objection and its answer that develops no point of its own.
    assert held["answer"] == ["C1", "F1", "ACK-F1.leak"]
    assert [s.name for s in out.slots] == ["answer", "reason open", "acknowledgment scope"]


def test_a_conclusion_of_its_own_is_argued_from_the_finding_it_is_drawn_from():
    from types import SimpleNamespace as NS

    frame = NS(
        limits=NS(paragraph_sentences=(3, 7)),
        evidence=NS(
            pkg=NS(families=[]),
            judgements=[
                NS(hypothesis_id="H1", verdict="supported"),
                NS(hypothesis_id="H3", verdict="supported"),
            ],
        ),
        statements={
            "C1": NS(links_from=["F1"], type="conclusion"),
            "C2": NS(links_from=["F3"], type="conclusion"),
            "F1": NS(links_from=[], type="finding"),
            "F3": NS(links_from=[], type="finding"),
        },
    )
    out = Skeleton(
        "discussion",
        slots=[
            Slot("answer", ["answer"], ["C1"], first=True),
            Slot("conclusion C2", ["answer"], ["C2"], together=True),
        ],
    )
    gather_discussion(out, frame, "C1")
    # The answer argues from its finding as well.
    assert {s.name: s.statements for s in out.slots}["answer"] == ["C1", "F1"]
    # The outline left the finding in Results; the conclusion's paragraph argues from it, so
    # the sentence after the claim has its evidence to say rather than the claim again.
    assert {s.name: s.statements for s in out.slots}["conclusion C2"] == ["C2", "F3"]


def test_a_doubt_about_an_unsettled_result_is_answered_where_the_result_is_read():
    from types import SimpleNamespace as NS

    from logos_writing.blueprint import answer_problems

    frame = NS(
        limits=NS(paragraph_sentences=(3, 7)),
        evidence=NS(
            pkg=NS(families=[]),
            judgements=[
                NS(hypothesis_id="H1", verdict="supported"),
                NS(hypothesis_id="H2", verdict="not_shown"),
            ],
        ),
        statements={
            "C1": NS(links_from=["F1"], type="conclusion"),
            "F1": NS(links_from=[], type="finding", hypothesis_id="H1"),
            "F2": NS(links_from=[], type="finding", hypothesis_id="H2"),
            "ACK-F2.framing": NS(links_from=[], type="acknowledgment"),
            "ACK-F1.split": NS(links_from=[], type="acknowledgment"),
        },
    )
    out = Skeleton(
        "discussion",
        slots=[
            Slot("answer", ["answer"], ["C1", "F1"], first=True),
            Slot("reason H2", ["answer"], ["F2"], together=True),
            Slot("acknowledgment ACK-F1.split", ["strengths"], ["ACK-F1.split"], together=True),
            Slot(
                "acknowledgment ACK-F2.framing",
                ["strengths", "open_questions"],
                ["ACK-F2.framing"],
                together=True,
            ),
        ],
    )
    gather_discussion(out, frame, "C1")
    held = {s.name: (s.statements, s.moves) for s in out.slots}
    # The doubt about the open result joins the paragraph that reads it; the one objection to
    # the claim the answer argues is raised and answered in the answer's paragraph.
    assert held["reason H2"] == (
        ["F2", "ACK-F2.framing"],
        ["answer", "strengths", "open_questions"],
    )
    assert "acknowledgment ACK-F2.framing" not in held
    assert "acknowledgment ACK-F1.split" not in held
    assert held["answer"][0] == ["C1", "F1", "ACK-F1.split"]
    # Joined, the objection still needs the paper's answer beside it.
    told = answer_problems([("discussion-2", [["F2"], ["ACK-F2.framing"]])], out)
    assert told and "ACK-F2.framing" in told[0]
    assert (
        answer_problems([("discussion-2", [["F2"], ["ACK-F2.framing"], ["ACK-F2.framing"]])], out)
        == []
    )


def test_results_the_study_could_not_settle_are_read_with_the_conclusion_drawn_from_them():
    from types import SimpleNamespace as NS

    # One conclusion drawn from two open results: the outline left both findings in Results,
    # and each is read in the conclusion's paragraph, not added to the answer.
    frame = NS(
        limits=NS(paragraph_sentences=(3, 7)),
        evidence=NS(
            pkg=NS(families=[]),
            judgements=[
                NS(hypothesis_id="H1", verdict="supported"),
                NS(hypothesis_id="H2", verdict="not_shown"),
                NS(hypothesis_id="H3", verdict="not_shown"),
            ],
        ),
        statements={
            "C1": NS(links_from=["F1"], type="conclusion"),
            "C2": NS(links_from=["F2", "F3"], type="conclusion"),
            "F1": NS(links_from=[], type="finding", hypothesis_id="H1"),
            "F2": NS(links_from=[], type="finding", hypothesis_id="H2"),
            "F3": NS(links_from=[], type="finding", hypothesis_id="H3"),
        },
    )
    out = Skeleton(
        "discussion",
        slots=[
            Slot("answer", ["answer"], ["C1", "F1"], first=True),
            Slot("conclusion C2", ["answer"], ["C2"], together=True),
        ],
    )
    gather_discussion(out, frame, "C1")
    held = {s.name: s for s in out.slots}
    assert held["answer"].statements == ["C1", "F1"]
    assert held["conclusion C2"].statements == ["C2", "F2", "F3"]
    assert held["conclusion C2"].unsettled == {"H2": ["F2"], "H3": ["F3"]}


def test_a_paragraph_opened_on_a_warrant_keeps_its_own_slot():
    out = _discussion()
    out.slots[1].opens, out.slots[1].closes = "W1", "F1"
    gather_discussion(out, _gathering_frame(), "C1")
    assert "reason H1" in {s.name for s in out.slots}


def test_the_reader_of_the_plan_sees_each_sentence_and_the_values_printed_twice():
    from types import SimpleNamespace

    from logos_writing.argument import Statement
    from logos_writing.steps.contracts import outline_reading

    frame = SimpleNamespace(
        statements={
            "R-A1": Statement(statement_id="R-A1", type="note", status="supported", text="Held."),
            "LIM-dep": Statement(
                statement_id="LIM-dep", type="limitation", status="established", text="Dep."
            ),
        }
    )

    def para(pid: str, statement: str, keys: list[str]) -> dict:
        return {
            "paragraph_id": pid,
            "job": "Say something new.",
            "adds": "Something new.",
            "sentences": [
                {"function": "topic", "statements": [statement], "keys": keys, "cites": []}
            ],
        }

    out = [
        para("results-5", "R-A1", ["A1-course", "tab:main"]),
        para("limitations-4", "LIM-dep", ["A1-course", "tab:main"]),
    ]
    seen = outline_reading(out, frame)
    assert seen[0]["sentences"][0] == {
        "role": "topic",
        "says": ["Held."],
        "prints": ["A1-course", "tab:main"],
        "cites": [],
    }
    # Its job may claim a new point; what it prints again says otherwise. An exhibit is not a
    # value printed twice.
    assert "prints_again" not in seen[0]
    assert seen[1]["prints_again"] == ["A1-course (printed by results-5)"]


def test_a_later_slots_statement_said_early_is_named_where_it_was_first_said():
    sk = skeleton(_results(), _frame())
    early = SectionContracts(
        paragraphs=[
            _para("results-1", ["overview"], "N-models", "F2"),
            _para("results-2", ["hypotheses"], "F1"),
            _para("results-3", ["hypotheses"], "F2"),
            _para("results-4", ["robustness"]),
            _para("results-5", ["exploratory"], "N-A5"),
        ]
    )
    told = [p for p in skeleton_problems(early, sk) if "keep the skeleton's order" in p]
    # The fix is to say the statement first in its own paragraph, not to move that paragraph.
    assert told and "['F2'] first said in ['results-1']" in told[0]
    assert "even as a qualification" in told[0]


def test_the_discussion_compares_each_hypothesis_and_reads_one_it_could_not_settle():
    from logos_writing.blueprint import Skeleton, Slot, discussion_problems

    sk = Skeleton("discussion")
    sk.slots = [
        Slot("conclusion C2", ["answer"], ["C2", "F2"], True, unsettled={"H2": ["F2", "C2"]}),
        Slot(
            "prior studies",
            ["comparison"],
            ["@cites"],
            True,
            cites=["a2020", "b2021"],
            compared={"H1": ["a2020"], "H3": ["b2021"]},
        ),
    ]
    restated = [
        ("discussion-2", [("topic", ["C2"], []), ("evidence", [], [])]),
        ("discussion-3", [("topic", ["C1"], []), ("comparison", [], ["a2020"])]),
    ]
    told = discussion_problems(restated, sk)
    # The verdict alone is not read, and the second hypothesis is not compared.
    assert any("H2 was not settled" in p and "['F2']" in p for p in told)
    assert any("compares H3 with ['b2021']" in p for p in told)
    read = [
        ("discussion-2", [("topic", ["C2"], []), ("qualification", ["F2"], [])]),
        (
            "discussion-3",
            [
                ("topic", ["C1"], []),
                ("comparison", [], ["a2020"]),
                ("comparison", [], ["b2021"]),
            ],
        ),
    ]
    assert discussion_problems(read, sk) == []


def test_a_question_put_off_for_a_condition_of_the_evidence_is_that_conditions_limit():
    condition = "Observed weather stands for forecast weather."
    deferred = (
        "H4 was {{H4.verdict}} because the data contain no weather forecasts, only weather "
        "observed in each hour."
    )
    assert same_limit(condition, deferred)
    # A condition that says more (what the forecasts are for) is the same limit all the same.
    longer = (
        "Observed hourly weather stands in for weather forecasts, which are the inputs "
        "available for next-day planning."
    )
    put_off = (
        "H4 was {{H4.verdict}} because the data contain observed hourly weather but no weather "
        "forecasts."
    )
    assert same_limit(longer, put_off)
    # A question put off for another reason is its own limit.
    other = "H3 was {{H3.verdict}} because the data contain no entry year."
    assert not same_limit("The test set is not later than the training set.", other)
    assert not same_limit(condition, other)


def test_an_unsettled_hypothesis_no_paragraph_carries_any_more_is_unread():
    from logos_writing.blueprint import Skeleton, Slot, written_skeleton_problems

    sk = Skeleton("discussion")
    sk.slots = [
        Slot("conclusion C2", ["answer"], ["C2", "F3", "F2"], True, unsettled={"H2": ["F2"]})
    ]
    # The only sentence carrying the unsettled finding was dropped: the claim and the other
    # finding stay, and the hypothesis is gone from the section.
    left = WrittenSection(
        section_id="discussion",
        heading="Discussion",
        paragraphs=[
            DraftParagraph(
                paragraph_id="discussion-2",
                sentences=[
                    Sentence(text="B beat A, and the subgroup gap stayed open.", statements=["C2"]),
                    Sentence(text="B had the lower error.", role="evidence", statements=["F3"]),
                ],
            )
        ],
    )
    told = [p for p in written_skeleton_problems(left, sk) if "H2 was not settled" in p]
    assert told and "no paragraph carries ['F2']" in told[0]


def test_the_written_discussion_compares_each_hypothesis_the_synthesis_compares():
    from logos_writing.blueprint import Skeleton, Slot, written_skeleton_problems

    sk = Skeleton("discussion")
    sk.slots = [
        Slot(
            "prior studies",
            ["comparison"],
            ["@cites"],
            True,
            cites=["a2020", "b2021"],
            compared={"H1": ["a2020"], "H3": ["b2021"]},
        )
    ]

    def written(*sentences):
        para = DraftParagraph(paragraph_id="discussion-3", sentences=list(sentences))
        return WrittenSection(section_id="discussion", heading="Discussion", paragraphs=[para])

    topic = Sentence(text="The finding differs from prior work.", role="topic", statements=["C1"])
    h1 = Sentence(text="A found more [@a2020].", role="comparison")
    h3 = Sentence(text="B compared count models [@b2021].", role="comparison")
    # v113: the plan cited the third hypothesis's studies, and the text left them out.
    assert any(
        "compares H3 with ['b2021']" in p for p in written_skeleton_problems(written(topic, h1), sk)
    )
    assert not any("compares H" in p for p in written_skeleton_problems(written(topic, h1, h3), sk))


def test_a_written_discussion_says_which_way_an_unsettled_estimate_went():
    from logos_writing.blueprint import Skeleton, Slot, written_skeleton_problems

    sk = Skeleton("discussion")
    sk.slots = [
        Slot("conclusion C2", ["answer"], ["C2", "F2"], True, unsettled={"H2": ["F2", "C2"]})
    ]

    def written(reading):
        para = DraftParagraph(
            paragraph_id="discussion-1",
            sentences=[
                Sentence(
                    text="The subgroup contrast stayed open.", role="topic", statements=["C2"]
                ),
                Sentence(text=reading, role="qualification", statements=["F2"]),
            ],
        )
        return WrittenSection(section_id="discussion", heading="Discussion", paragraphs=[para])

    # v114: the verdict again, and nothing of which way the estimate went.
    said = written("There was no clear difference in the gain; the interval included zero.")
    assert any("which way" in p for p in written_skeleton_problems(said, sk))
    read = written(
        "The estimate favoured the students above the median, but its interval was wide and "
        "included zero, so it does not settle which group gains more."
    )
    assert not any("which way" in p for p in written_skeleton_problems(read, sk))
    # v115: a paragraph with no sentence after its opening that reads the result is unread too.
    alone = WrittenSection(
        section_id="discussion",
        heading="Discussion",
        paragraphs=[
            DraftParagraph(
                paragraph_id="discussion-1",
                sentences=[
                    Sentence(text="H2 was not shown.", role="topic", statements=["C2", "F2"]),
                    Sentence(text="The models also tied.", role="evidence"),
                ],
            )
        ],
    )
    assert any("which way" in p for p in written_skeleton_problems(alone, sk))


def _limits_frame() -> Frame:
    """The Limitations of v118's argument as the argument branch now leaves it: its limits, and
    the objections the debate conceded that the story sends to the Limitations."""
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))

    def lim(sid, **kw):
        return Statement(statement_id=sid, type="limitation", status="bounded", **kw)

    def ack(sid, target):
        return Statement(
            statement_id=sid,
            type="acknowledgment",
            status="approved",
            text=f"A reader may object: x. The paper's answer: y. What the claim grants: {sid}",
            links_from=[target],
        )

    statements = [
        lim("LIM-condition-1", obligations=["condition-1"]),
        lim("LIM-time-split"),
        lim("LIB-fair-1", origin="library"),
        lim(
            "LIM-independence",
            keys=["A1-course"],
            analysis_ids=["A1"],
            obligations=["check-independence"],
        ),
        lim(
            "LIM-independence-A3",
            keys=["A3-course"],
            analysis_ids=["A3"],
            obligations=["check-independence-A3"],
        ),
        lim("LIM-ceiling", keys=["mean-GB-ES1-recall_at_20.room"], analysis_ids=["SA"]),
        lim("LIM-H3", hypothesis_id="H3", keys=["H3.verdict"]),
        _st("F1", "finding", hypothesis_id="H1", analysis_ids=["A1"], keys=["A1", "A1.ci"]),
        _st("F2", "finding", hypothesis_id="H2", analysis_ids=["A2"], keys=["A2", "A2.ci"]),
        _st("F3", "finding", hypothesis_id="H4", analysis_ids=["A3"], keys=["A3", "A3.ci"]),
        _st("C1", "conclusion", links_from=["F1"]),
        _st("C2", "conclusion", links_from=["F3"]),
        _st("IMP1", "implication", links_from=["C1"]),
        ack("ACK-F1.alternative", "F1"),
        ack("ACK-C2.size", "C2"),
        ack("ACK-F2.power", "F2"),
        ack("ACK-F3.power", "F3"),
        ack("ACK-F1.definition", "F1"),
        ack("ACK-IMP1.alternatives", "IMP1"),
    ]
    frame = Frame(evidence, GENERIC, [], set(), set(), {s.statement_id: s for s in statements})
    frame.story = StoryNeeds(
        message="C1",
        rests_on={
            "ACK-F1.alternative": ["F-early", "A5", "independence", "A1-course", "D1"],
            "ACK-C2.size": ["A3.ci", "A3.hi", "A3-course.ci", "independence-A3"],
            "ACK-F2.power": ["A2.hi"],
            "ACK-F3.power": ["A3.hi"],
            "ACK-F1.definition": ["F1", "mean-GB-ES1-recall_at_20", "A5"],
            "ACK-IMP1.alternatives": ["A3.ci", "mean-GB-E-recall_at_20", "O1"],
        },
    )
    return frame


def test_the_objections_the_limitations_grant_are_grouped_by_threat_doubt_and_claim():
    # Under the argument branch's new rulings v118's Limitations would take ten conceded
    # objections; each its own paragraph would be ten paragraphs of two sentences.
    from logos_writing.blueprint import limitation_slots

    frame = _limits_frame()
    mine = list(frame.statements.values())
    slots = {s.name: s for s in limitation_slots(mine, frame, ["scope", "design", "conditions"])}
    # The objection whose answer rests on a stated threat goes with that threat.
    assert slots["limit independence"].statements == [
        "LIM-independence",
        "LIM-independence-A3",
        "ACK-F1.alternative",
        "ACK-C2.size",
    ]
    # One doubt raised against two claims is one paragraph.
    assert slots["limit power"].statements == ["ACK-F2.power", "ACK-F3.power"]
    # The objections left alone join the others on their claim's line of argument: the main
    # point's finding, its conclusion and the implication drawn from that.
    assert slots["limit F1"].statements == ["ACK-F1.definition", "ACK-IMP1.alternatives"]
    # A value of a finding's own result names no threat: an objection that cites the estimate
    # is not put with a limit that happens to hold it.
    assert "ACK-IMP1.alternatives" not in slots["limit independence"].statements
    # Each slot names the claim it bounds: those of one claim may share a paragraph.
    assert slots["limit scope"].joins == slots["limit independence"].joins == "bounds C1"
    assert slots["limit F1"].joins == "bounds C1"
    assert slots["limit power"].joins == "bounds F2"
    assert all(s.together for s in slots.values())


def test_two_slots_that_bound_one_claim_may_share_a_paragraph_and_no_others_may():
    sk = Skeleton(
        "limitations",
        [
            Slot("limit ceiling", ["data"], ["LIM-ceiling"], together=True, joins="bounds C1"),
            Slot("limit deferred", ["deferred"], ["LIM-H3"], together=True, joins="bounds C1"),
            Slot("limit power", ["conditions"], ["ACK-F2.power"], together=True, joins="bounds F2"),
        ],
    )
    shared = SectionContracts(
        paragraphs=[
            _para("limitations-1", ["data", "deferred"], "LIM-ceiling", "LIM-H3"),
            _para("limitations-2", ["conditions"], "ACK-F2.power"),
        ]
    )
    assert skeleton_problems(shared, sk) == []
    crossed = SectionContracts(
        paragraphs=[
            _para("limitations-1", ["data"], "LIM-ceiling"),
            _para("limitations-2", ["deferred", "conditions"], "LIM-H3", "ACK-F2.power"),
        ]
    )
    assert any("give each its own paragraph" in p for p in skeleton_problems(crossed, sk))
    # The Introduction's gap may share a paragraph with the response to it.
    frame = _ample_frame()
    intro = OutlineSection(section_id="introduction", purpose="p", moves=[], statements=INTRO)
    sk = skeleton(intro, frame)
    assert {s.name: s.joins for s in sk.slots} == {
        "context": None,
        "condition": "problem",
        "response": "problem",
    }
    one = SectionContracts(
        paragraphs=[
            _para("introduction-1", ["territory"], "BG1", "BG2", "BG3"),
            _para("introduction-2", ["niche", "occupy"], "GAP1", "GAP2", "Q1"),
        ]
    )
    assert skeleton_problems(one, sk) == []


def test_the_objections_to_one_claim_are_answered_in_one_paragraph_of_the_discussion():
    # v118's Discussion took three objections to its main point, each a paragraph of two
    # sentences, the objection and its answer.
    frame = _frame()
    for x in ("ACK-C1.subgroups", "ACK-C1.warrant_limited", "ACK-C1.definition"):
        frame.statements[x] = _st(x, "acknowledgment", links_from=["C1"])
    frame.statements["ACK-F1.prespecified"] = _st(
        "ACK-F1.prespecified", "acknowledgment", links_from=["F1"]
    )
    out = Skeleton(
        "discussion",
        [
            Slot("answer", ["answer"], ["C1"], together=True, first=True),
            *(
                Slot(f"acknowledgment {x}", ["strengths"], [x], together=True)
                for x in (
                    "ACK-C1.subgroups",
                    "ACK-C1.warrant_limited",
                    "ACK-F1.prespecified",
                    "ACK-C1.definition",
                )
            ),
        ],
    )
    gather_discussion(out, frame, "C1")
    assert [(s.name, s.statements) for s in out.slots if s.name != "answer"] == [
        (
            "acknowledgment C1",
            ["ACK-C1.subgroups", "ACK-C1.warrant_limited", "ACK-C1.definition"],
        ),
        ("acknowledgment ACK-F1.prespecified", ["ACK-F1.prespecified"]),
    ]


def test_a_slot_the_record_gives_too_little_is_joined_by_code_or_its_shortfall_recorded():
    # v119: the planner was told to join the deviation's two-sentence paragraph with a
    # neighbour, did not, and padded it with the main point twice; the context of two
    # background statements failed the same rule in every fix round.
    from types import SimpleNamespace

    from logos_writing.blueprint import CITES, material, settle_lengths
    from logos_writing.steps.contracts import Planner, paragraphs_card

    frame = _limits_frame()
    frame.statements["LIM-D1"] = Statement(
        statement_id="LIM-D1", type="limitation", status="bounded", obligations=["deviation-D1"]
    )
    sk = Skeleton(
        "limitations",
        [
            Slot(
                "limit scope",
                ["scope"],
                ["LIM-condition-1", "ACK-F2.power"],
                True,
                joins="bounds C1",
            ),
            Slot("limit deviation", ["design"], ["LIM-D1"], True, joins="bounds C1"),
            Slot("limit power", ["conditions"], ["ACK-F3.power"], True, joins="bounds F3"),
        ],
    )
    assert material(sk.slots[1], frame, "limitations") == 2  # the threat, what still stands
    settle_lengths(sk, frame)
    # Joined with the threat before it that bounds the same claim; never with another claim's.
    assert [(s.name, s.statements) for s in sk.slots] == [
        ("limit scope", ["LIM-condition-1", "ACK-F2.power", "LIM-D1"]),
        ("limit power", ["ACK-F3.power"]),
    ]
    assert [s.short for s in sk.slots] == [None, 2]
    assert sk.slots[1].as_json()["record_gives"] == 2
    # The context joins what prior studies report: the common ground the gap unsettles.
    intro = Skeleton(
        "introduction",
        [
            Slot("context", ["territory"], ["BG1"], True, first=True),
            Slot("literature", ["niche"], [CITES], True, cites=["kemper2020"]),
        ],
    )
    settle_lengths(intro, _frame())
    (ground,) = intro.slots
    assert ground.name == "context" and ground.statements == ["BG1", CITES] and ground.first
    assert ground.as_json()["sentences"] == ["topic", "evidence", "evidence", "qualification"]
    # The planner is held to what the record gives such a slot, and the checkpoint records it.
    planner = Planner.__new__(Planner)
    planner.skeletons = {"limitations": sk}
    planner.story = {"reader": {"field": "transport"}}
    planner.ctx = SimpleNamespace(settings=SimpleNamespace(peer_context_sentences=2))
    assert planner.least("limitations", "limit power") == 2
    assert planner.least("limitations", "limit scope") == 3
    assert planner.short() == {("limitations", "limit power"): 2}
    tree = SimpleNamespace(
        paragraphs=lambda: [
            (
                SimpleNamespace(template="limitations"),
                SimpleNamespace(
                    paragraph_id="limitations-2",
                    slot="limit power",
                    argument_role="limitation",
                    sentences=[],
                    state="planned",
                    data=[],
                    pattern="PP13",
                    point=None,
                    group_term=None,
                    link_in=None,
                ),
            )
        ],
        sections=[],
        policies=[],
    )
    rows = paragraphs_card(tree, [], short=planner.short()).rows
    (row,) = [r for r in rows if r.rule == "short-by-record"]
    assert row.kind == "M" and not row.passed and "gives it 2 sentences" in row.note


def test_each_objection_of_a_discussion_paragraph_is_raised_and_answered_three_at_most():
    # v119's discussion-5 held three objections to C1 in four sentences, and one was never
    # answered: the slot now names each objection the plan must raise and answer.
    frame = _frame()
    doubts = [f"ACK-C1.d{n}" for n in range(1, 5)]
    for x in doubts:
        frame.statements[x] = _st(x, "acknowledgment", links_from=["C1"])
    out = Skeleton(
        "discussion",
        [
            Slot("answer", ["answer"], ["C1"], together=True, first=True),
            *(Slot(f"acknowledgment {x}", ["strengths"], [x], together=True) for x in doubts),
        ],
    )
    gather_discussion(out, frame, "C1")
    parts = [s for s in out.slots if s.name.startswith("acknowledgment")]
    # Four objections are two paragraphs of two, never three and one left alone.
    assert [(s.name, s.statements) for s in parts] == [
        ("acknowledgment C1 1", doubts[:2]),
        ("acknowledgment C1 2", doubts[2:]),
    ]
    assert parts[0].as_json()["answer_each"] == doubts[:2]
    assert "answer_each" not in Slot("limit F1", ["conditions"], doubts[:1]).as_json()


def test_what_a_comparison_grants_is_said_in_the_comparison_not_a_paragraph_apart():
    # v120: the comparisons' concessions on population and setting (one source) were a
    # Limitations paragraph and a sentence of another, after the comparison paragraph had
    # already said the comparison is contextual.
    from logos_writing.sources import Source

    frame = _frame()
    frame.sources = [
        Source(key="xin2026", citation="c", note="n", status="verified", card_id="card-x")
    ]
    for n, f in enumerate(("F1", "F2"), start=1):
        frame.statements[f"CMP{n}"] = _st(
            f"CMP{n}", "comparison", links_from=[f], sources=["xin2026"]
        )
    for x in ("CMP1.same_population", "CMP1.same_setting", "C1.subgroups"):
        frame.statements[f"ACK-{x}"] = _st(
            f"ACK-{x}", "acknowledgment", links_from=[x.split(".")[0]]
        )
    plan = OutlineSection(
        section_id="discussion",
        purpose="p",
        moves=[],
        statements=[
            "C1",
            "CMP1",
            "CMP2",
            "ACK-CMP1.same_population",
            "ACK-CMP1.same_setting",
            "ACK-C1.subgroups",
        ],
    )
    sk = skeleton(plan, frame)
    slots = {s.name: s.statements for s in sk.slots}
    assert slots["prior studies"][-2:] == ["ACK-CMP1.same_population", "ACK-CMP1.same_setting"]
    assert not [n for n, st in slots.items() if n.startswith("acknowledgment CMP")]
    # One objection to this study's own claim is raised and answered where the claim is argued.
    assert slots["answer"][-1] == "ACK-C1.subgroups"
    assert not [n for n in slots if n.startswith("acknowledgment ")]
    prior = next(s for s in sk.slots if s.name == "prior studies")
    assert prior.as_json()["answer_each"] == ["ACK-CMP1.same_population", "ACK-CMP1.same_setting"]


def test_a_flag_and_a_question_put_off_for_one_condition_are_one_threat_apart_from_the_scope():
    from logos_writing.blueprint import limitation_slots

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    flag = evidence.pkg.results.flags[0].flag_id
    lims = [
        Statement(
            statement_id="LIM-condition-1",
            type="limitation",
            status="approved",
            text="The study evaluates data from one institution and has no external dataset.",
            obligations=["condition-1"],
        ),
        Statement(
            statement_id="LIM-condition-2",
            type="limitation",
            status="approved",
            text="Observed weather is used as a stand-in for forecast weather.",
            obligations=["condition-2"],
        ),
        Statement(
            statement_id="LIM-H4",
            type="limitation",
            status="approved",
            text="H4 was {{H4.verdict}} because the data contain observed hourly weather but no "
            "weather forecasts.",
            hypothesis_id="H4",
        ),
        Statement(
            statement_id=f"LIM-{flag}",
            type="limitation",
            status="approved",
            text="The model uses observed weather, although a planner knows only a forecast.",
            obligations=[f"flag-{flag}"],
        ),
    ]
    frame = Frame(evidence, GENERIC, [], set(), set(), {s.statement_id: s for s in lims})
    frame.evidence.obligations.append(
        type(frame.evidence.obligations[0])("condition-2", "condition", "c", "limitations")
    )
    slots = [(s.name, s.statements) for s in limitation_slots(lims, frame, ["scope"])]
    # v120: the scope held one system, observed weather, the question put off and the flag,
    # with four objections: one paragraph of eight statements, two threats in it.
    assert ("limit scope", ["LIM-condition-1"]) in slots
    (weather,) = [st for _, st in slots if "LIM-condition-2" in st]
    assert sorted(weather) == sorted(["LIM-condition-2", "LIM-H4", f"LIM-{flag}"])


def test_the_answer_to_an_unsettled_result_s_framing_is_code_s_sentence_after_the_objection():
    from logos_writing.blueprint import Skeleton, Slot, discussion_problems

    slot = Slot(
        "answer",
        ["answer"],
        ["C1", "F1", "F2", "ACK-F2.framing"],
        True,
        unsettled={"H2": ["F2"]},
    )
    assert slot.as_json()["answer_by_code"] == {"ACK-F2.framing": "F2"}
    sk = Skeleton("discussion", [slot])
    # v120: the objection, then an answer that only said the interval includes zero.
    v120 = [
        (
            "discussion-1",
            [
                ("topic", ["C1"], []),
                ("evidence", ["F1"], []),
                ("qualification", ["F2"], []),
                ("topic", ["ACK-F2.framing"], []),
                ("summary", ["ACK-F2.framing"], []),
            ],
        )
    ]
    (told,) = discussion_problems(v120, sk)
    assert "ACK-F2.framing is answered by code's reading of F2" in told
    planned = [
        (
            "discussion-1",
            [
                ("topic", ["C1"], []),
                ("evidence", ["F1"], []),
                ("qualification", ["ACK-F2.framing"], []),
                ("qualification", ["ACK-F2.framing", "F2"], []),
            ],
        )
    ]
    assert discussion_problems(planned, sk) == []


def test_limits_of_one_kind_the_record_gives_share_a_paragraph():
    """v138: each failed run, each missing item and each withheld claim was a threat of its own,
    joined two by two in the order they came, so a failed run sat with a missing date and the
    claim of H1 away from the claim of H2. Limits of one kind are one threat."""
    from logos_writing.blueprint import limitation_slots

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    kinds = {
        "failure-F1": "failure",
        "failure-F2": "failure",
        "missing-1": "missing_item",
        "missing-2": "missing_item",
        "claim-H1": "withheld_claim",
        "claim-H2": "withheld_claim",
    }
    lims = [
        Statement(statement_id=f"LIM-{o}", type="limitation", status="bounded", obligations=[o])
        for o in kinds
    ] + [Statement(statement_id="LIM-threat-fishing", type="limitation", status="bounded")]
    frame = Frame(evidence, GENERIC, [], set(), set(), {s.statement_id: s for s in lims})
    made = type(frame.evidence.obligations[0])
    frame.evidence.obligations.extend(
        made(o, kind, "x", "limitations") for o, kind in kinds.items()
    )
    slots = [s.statements for s in limitation_slots(lims, frame, ["data", "conditions"])]
    assert slots == [
        ["LIM-failure-F1", "LIM-failure-F2"],
        ["LIM-missing-1", "LIM-missing-2"],
        ["LIM-claim-H1", "LIM-claim-H2"],
        ["LIM-threat-fishing"],  # a threat the record gives no kind keeps a paragraph of its own
    ]


def _again_frame(extra: list[tuple[str, str]], notes: list[str]) -> Frame:
    """The record with exploratory analyses added, each given the comparison of the named
    analysis, and an exploratory note for each of ``notes``."""
    import json

    record = json.loads(erp_bytes())
    planned = {a["analysis_id"]: a for a in record["protocol"]["specification"]["analyses"]}
    record["results"]["added_analyses"] = [
        {
            **planned[like],
            "analysis_id": aid,
            "analysis_class": "exploratory",
            "hypothesis_ids": [],
            "decision": None,
            "added_at": "2026-10-28T10:00:00Z",
            "reason": "asked at review",
        }
        for aid, like in extra
    ]
    frame = _frame()
    frame.evidence = build_evidence(ExperimentResultPackage.model_validate(record))
    for aid in notes:
        frame.statements[f"N-{aid}"] = _st(
            f"N-{aid}", "note", analysis_ids=[aid], status="exploratory"
        )
    return frame


def test_exploratory_analyses_that_estimate_a_planned_comparison_again_have_their_paragraph():
    """v139: nine exploratory analyses of two kinds filled one paragraph of six sentences that
    made no point. Those the record gives a planned comparison (another run, another interval)
    are one paragraph, in the order of the planned analyses; those on a question of their own
    follow in another."""
    plan = _results().model_copy(
        update={
            "statements": [
                "N-models", "F1", "F2", "N-A3-split", "N-A4", "N-A1-first", "N-A5", "N-A1-split"
            ]
        }
    )  # fmt: skip
    extra = [("A1-first", "A1"), ("A1-split", "A1"), ("A3-split", "A3")]
    frame = _again_frame(extra, ["A1-first", "A1-split", "A3-split", "A4"])
    sk = skeleton(plan, frame)
    assert [(s.name, s.statements) for s in sk.slots[-2:]] == [
        ("exploratory planned comparisons", ["N-A1-first", "N-A1-split", "N-A3-split"]),
        ("exploratory", ["N-A4", "N-A5"]),
    ]
    assert sk.slots[-2].together and sk.slots[-2].moves == ["exploratory"]
    # One analysis of a kind develops no paragraph of its own: the slot stays whole.
    alone = _again_frame(extra[:1], ["A1-first", "A4"])
    whole = skeleton(
        plan.model_copy(update={"statements": ["N-models", "F1", "N-A1-first", "N-A4", "N-A5"]}),
        alone,
    )
    assert [s.name for s in whole.slots][-1] == "exploratory"
    assert "exploratory planned comparisons" not in [s.name for s in whole.slots]


def test_limits_the_weighing_read_as_threats_to_one_kind_of_validity_share_a_paragraph():
    """v140: the limits of one institution stood in two paragraphs (a condition of the record,
    and the threat read from it), and eight conditions of every kind in one. Limits weighed as
    cases of threats the bank types alike are one threat to the reader; a limit weighed as a
    case of none keeps the place the record gives it."""
    from logos_writing.blueprint import limitation_slots

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    ids = [
        "LIM-condition-1",
        "LIM-threat-unrepresentative-sample",
        "LIM-threat-multiple-comparisons",
        "LIM-threat-fishing",
        "LIM-threat-of-its-own",
    ]
    lims = [Statement(statement_id=x, type="limitation", status="bounded") for x in ids]
    frame = Frame(evidence, GENERIC, [], set(), set(), {s.statement_id: s for s in lims})
    frame.validity = {
        "LIM-condition-1": "external",
        "LIM-threat-unrepresentative-sample": "external",
        "LIM-threat-multiple-comparisons": "statistical_conclusion",
        "LIM-threat-fishing": "statistical_conclusion",
    }
    slots = {s.name: s.statements for s in limitation_slots(lims, frame, ["scope", "conditions"])}
    assert slots == {
        "limit validity external": ["LIM-condition-1", "LIM-threat-unrepresentative-sample"],
        "limit validity statistical_conclusion": [
            "LIM-threat-multiple-comparisons",
            "LIM-threat-fishing",
        ],
        "limit threat-of-its-own": ["LIM-threat-of-its-own"],
    }
    # With no weighing the skeleton is the one the record's kinds give.
    frame.validity = {}
    assert len(limitation_slots(lims, frame, ["scope", "conditions"])) == len(ids)


def _read_record(**readings: str) -> ExperimentResultPackage:
    """The test record with what the locked rule read of its comparisons."""
    pkg = ExperimentResultPackage.model_validate_json(erp_bytes())
    held = [
        c.model_copy(update={"read_as": readings[c.comparison_id.replace("-", "_")]})
        if c.comparison_id.replace("-", "_") in readings
        else c
        for c in pkg.results.comparisons
    ]
    return pkg.model_copy(update={"results": pkg.results.model_copy(update={"comparisons": held})})


BETTER, SAME = "the first of the pair better", "the two practically equivalent"


def _recheck_notes(pkg) -> dict[str, Statement]:
    from logos_writing.steps.axis import seed

    return {
        s.statement_id: s for s in seed(build_evidence(pkg), []) if s.statement_id.startswith("R-")
    }


def test_rechecks_that_all_kept_their_reading_are_one_note():
    """COIL run 7: a note for each of three hypotheses had three sentences say alike that every
    recheck held; each was refused for the words of the last, and cut again by the reader."""
    held = {"A1": BETTER, "A1_course": BETTER, "A3": SAME, "A3_course": SAME}
    notes = _recheck_notes(_read_record(**held))
    assert set(notes) == {"R-planned"}
    note = notes["R-planned"]
    assert note.analysis_ids == ["A1", "A3"] and note.keys == ["A1-course", "A3-course"]
    assert note.text == (
        "The locked rule reads every recheck of A1 and A3 as it reads the analysis itself "
        f"(A1: {BETTER}; A3: {SAME})."
    )
    # One whose recheck read otherwise says so in a note of its own, never folded into "every".
    apart = _recheck_notes(_read_record(**{**held, "A3_course": "inconclusive"}))
    assert set(apart) == {"R-A1", "R-A3"}
    assert "reads no recheck of A3 as it reads A3" in apart["R-A3"].text


def _with_shared_note(*more: str) -> tuple[Frame, OutlineSection]:
    frame = _frame()
    frame.statements["F1"] = _st("F1", "finding", hypothesis_id="H1", analysis_ids=["A1"])
    frame.statements["F2"] = _st("F2", "finding", hypothesis_id="H2", analysis_ids=["A2"])
    shared = _st("R-planned", "note", analysis_ids=["A1", "A2"], status="established")
    frame.statements["R-planned"] = shared
    for sid in more:
        frame.statements[sid] = _st(
            sid, "note", analysis_ids=[sid.removeprefix("R-")], status="established"
        )
    plan = _results()
    plan.statements += ["R-planned", *more]
    return frame, plan


def test_one_note_on_the_rechecks_of_several_hypotheses_is_said_once():
    frame, plan = _with_shared_note()
    slots = {s.name: s for s in skeleton(plan, frame).slots}
    # Nothing planned follows: it closes the last of those hypotheses' paragraphs.
    assert "robustness" not in slots
    assert slots["hypothesis H1"].statements == ["F1"]
    assert slots["hypothesis H2"].statements == ["F2", "R-planned"]
    # A check no hypothesis of the section stands for keeps its paragraph, which the note opens.
    frame, plan = _with_shared_note("R-A9")
    slots = {s.name: s for s in skeleton(plan, frame).slots}
    assert slots["hypothesis H2"].statements == ["F2"]
    assert slots["robustness"].statements == ["R-planned", "R-A9"]


def test_a_hypothesis_paragraph_plans_the_two_means_its_difference_is_taken_between():
    """COIL run 7: the reader of the whole paper asked for the two scores of H1's sentence, which
    its plan did not hold."""
    from logos_writing.evidence import means_compared

    pkg = ExperimentResultPackage.model_validate_json(erp_bytes())
    means = {d.descriptive_id: d.value for d in pkg.results.descriptives}
    pair = ["mean-GB-ES1-recall_at_20", "mean-GB-E-recall_at_20"]
    held = [
        c.model_copy(update={"estimate": means[pair[0]] - means[pair[1]]})
        if c.comparison_id in ("A1", "A2")
        else c
        for c in pkg.results.comparisons
    ]
    results = pkg.results.model_copy(update={"comparisons": held})
    pkg = pkg.model_copy(update={"results": results})
    of = {c.comparison_id: c for c in held}
    assert means_compared(pkg, of["A1"]) == pair
    # A difference no pair of means gives names none.
    assert means_compared(pkg, of["A2-below"]) == []
    frame, plan = _with_shared_note()
    frame.evidence = build_evidence(pkg)
    slots = {s.name: s for s in skeleton(plan, frame).slots}
    assert slots["hypothesis H1"].values[:2] == pair
    # Each mean is said once, where the first hypothesis that compares it is reported.
    assert not set(pair) & set(slots["hypothesis H2"].values)
