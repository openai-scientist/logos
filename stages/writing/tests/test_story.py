import dataclasses
import re

from logos_contract import ResearchCase
from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import (
    WARRANT_QUESTIONS,
    Edge,
    Exchange,
    Graph,
    Node,
    Statement,
    ToulminCard,
    questions_of,
)
from logos_writing.evidence import build_evidence
from logos_writing.journal import GENERIC
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    ParagraphContract,
    Sentence,
    SentencePlan,
    StoryNeeds,
    paragraph_problems,
    role_count_problems,
    story_contract_problems,
    story_sentence_problems,
    typed_numbers,
)
from logos_writing.story import (
    Ack,
    ProblemFrame,
    Reason,
    StoryChoice,
    StoryPlan,
    WarrantUse,
    argued,
    build_story,
    choice_problems,
    claim_candidates,
    claim_kind,
    consequence_premises,
    deferred_gap,
    key_term_problems,
    reader_of,
    soft_reasons,
    term_candidates,
)

from .support.data import case_dict, erp_bytes

CASE = ResearchCase.model_validate(case_dict())


def _st(sid: str, type_: str, text: str = "", **kw) -> Statement:
    return Statement(
        statement_id=sid, type=type_, status=kw.pop("status", "supported"), text=text, **kw
    )


def _frame() -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    statements = {
        "Q1": _st("Q1", "question", "Does the first-semester record add to enrolment information?"),
        "GAP1": _st("GAP1", "gap", "How much first-semester results add remains open."),
        "BG1": _st("BG1", "background", "Dropout has been predicted from early records."),
        "H1": _st("H1", "hypothesis", "GB-ES1 beats GB-E.", hypothesis_id="H1"),
        "H3": _st("H3", "hypothesis", "The gain holds over time.", status="deferred"),
        "F1": _st(
            "F1", "finding", "GB-ES1 improved recall by {{A1}}.", keys=["A1"], hypothesis_id="H1"
        ),
        "F2": _st("F2", "finding", "H2 was not shown.", status="inconclusive", hypothesis_id="H2"),
        "C1": _st(
            "C1",
            "conclusion",
            "Adding the first-semester record improves the ranking.",
            links_from=["F1"],
        ),
        "IMP1": _st("IMP1", "implication", "The team could consider first-semester inputs."),
    }
    return Frame(evidence, GENERIC, [], set(), set(), statements)


def _graph() -> Graph:
    nodes = [Node(node_id=x, kind="I") for x in ("C1", "F1", "D:A1")]
    nodes += [Node(node_id="RA:C1", kind="RA"), Node(node_id="RA:F1", kind="RA")]
    edges = [
        Edge(source="F1", target="RA:C1"),
        Edge(source="RA:C1", target="C1"),
        Edge(source="D:A1", target="RA:F1"),
        Edge(source="RA:F1", target="F1"),
    ]
    return Graph(nodes=nodes, edges=edges, context=[])


def _x(claim: str, cq: str, outcome: str, **kw) -> Exchange:
    return Exchange(
        exchange_id=f"{claim}.{cq}",
        claim_id=claim,
        cq_id=cq,
        critic="scope",
        question="?",
        outcome=outcome,
        **kw,
    )


def _choice(**kw) -> StoryChoice:
    base = dict(
        consequence_source="R:case.intent",
        consequence_span="Decide whether the tutoring team can rely on a first-semester early "
        "warning list",
        key_terms=["Recall at 20% flagged"],
        topic="We studied early warning of dropout,",
        question="to find out whether the first-semester record adds to enrolment information,",
        significance="so that the tutoring team can decide whether to rely on a first-semester "
        "early warning list.",
    )
    return StoryChoice(**{**base, **kw})


def test_a_claim_past_the_record_is_argued_on_its_warrant_and_a_finding_on_its_definition():
    frame = _frame()
    conclusion = [q.cq_id for q in questions_of(frame.statements["C1"])]
    assert set(q.cq_id for q in WARRANT_QUESTIONS) <= set(conclusion)
    assert "definition" in conclusion
    finding = [q.cq_id for q in questions_of(frame.statements["F1"])]
    assert "definition" in finding and "warrant_field" not in finding


def test_the_story_reads_the_main_point_and_its_reasons_off_the_locked_argument():
    frame = _frame()
    story = build_story(frame, CASE, _graph(), [], [], _choice())
    assert story.message == "C1"
    assert [(r.statement_id, r.supports, r.evidence) for r in story.reasons] == [
        ("F1", "C1", ["A1"])
    ]
    assert story.problem.condition == "GAP1" and story.problem.context == ["BG1"]
    assert story.significance == "IMP1" and story.further_research == ["H3"]
    # The intent asks for a decision: the reader expects something to act on.
    assert story.reader.expects == "practical" and story.three_step.kind == "applied"
    assert story.reader.field == "education"


def test_a_consequence_is_copied_from_a_premise_or_left_out_never_invented():
    frame = _frame()
    premises = consequence_premises(frame, CASE)
    candidates = ["Recall at 20% flagged"]
    question = frame.statements["Q1"].text
    assert choice_problems(_choice(), premises, candidates, question) == []
    made_up = _choice(consequence_span="society loses trust in universities")
    assert choice_problems(made_up, premises, candidates, question)
    none = _choice(consequence_source="", consequence_span="", significance="so that readers know")
    # The intent says what the researchers will decide: the consequence is there to be copied.
    assert any("R:case.intent" in p for p in choice_problems(none, premises, candidates, question))
    quiet = {k: v for k, v in premises.items() if k != "R:case.intent"}
    assert choice_problems(none, quiet, candidates, question) == []
    story = build_story(frame, CASE, _graph(), [], [], none)
    assert story.problem.consequence is None
    assert "the paper does not yet say why a reader should care" in story.warnings


def test_key_terms_come_from_the_candidates_code_offers():
    frame = _frame()
    candidates = term_candidates(frame, frame.statements, "C1")
    assert "Recall at 20% flagged" in candidates
    assert not {"students", "model", "prediction"} & {c.lower() for c in candidates}
    told = choice_problems(
        _choice(key_terms=["a great new idea"]),
        consequence_premises(frame, CASE),
        candidates,
        frame.statements["Q1"].text,
    )
    assert any("not among the candidates" in p for p in told)


def test_each_concept_of_the_problem_and_the_main_point_is_offered_under_one_name():
    frame = _frame()
    frame.statements["Q1"] = _st(
        "Q1",
        "question",
        "At the end of a student's first semester, does the first-semester record add to "
        "enrolment information?",
    )
    frame.statements["C1"] = _st(
        "C1",
        "conclusion",
        "First-semester inputs indicate an improvement over enrolment-only inputs in recall among "
        "the 20% flagged, although this does not establish performance on later cohorts.",
    )
    frame.statements["H1"] = _st(
        "H1",
        "hypothesis",
        "GB-ES1 was hypothesised to exceed GB-E in recall among the 20% flagged on later cohorts.",
        hypothesis_id="H1",
    )
    candidates = term_candidates(frame, frame.statements, "C1")
    # The record names the first-semester data and the enrolment data; the parts name each
    # several ways, and each is offered once, as the record names it.
    assert "first-semester results" in candidates and "enrolment data" in candidates
    assert "later cohorts" in candidates
    pieces = ["among the 20% flagged", "recall among the 20%", "gb-e in recall"]
    assert not set(pieces) & set(candidates)
    assert not [c for c in candidates if "record" in c or "inputs" in c]
    # Metrics the problem and the main point do not speak of are reported, not followed.
    assert candidates[0] == "Recall at 20% flagged"
    assert not {"AUROC", "Brier score"} & set(candidates)


def test_a_verdict_or_a_comparison_in_the_main_point_is_never_offered_as_a_key_term():
    frame = _frame()
    frame.statements["C1"] = _st(
        "C1",
        "conclusion",
        "In the evaluated splits, adding first-semester results to enrolment information "
        "indicated an increase in recall at 20% flagged of {{A1}} over GB-E, while the "
        "hypothesized larger gain below the median admission grade was not shown.",
    )
    candidates = term_candidates(frame, frame.statements, "C1")
    assert "first-semester results" in candidates
    assert not [c for c in candidates if {"larger", "shown"} & set(c.lower().split())]


def test_a_piece_of_a_key_metric_s_name_is_never_offered_as_a_key_term():
    frame = _frame()
    frame.statements["C1"] = _st(
        "C1",
        "conclusion",
        "Adding first-semester results to enrolment inputs indicates a recall-at-20%-flagged "
        "gain over GB-E of {{A1}}; H1 was {{H1.verdict}}.",
    )
    frame.statements["F1"] = _st(
        "F1",
        "finding",
        "Recall at 20% flagged for GB-ES1 exceeded GB-E by {{A1}}.",
        keys=["A1"],
        hypothesis_id="H1",
    )
    candidates = term_candidates(frame, frame.statements, "C1")
    assert "Recall at 20% flagged" in candidates and "first-semester results" in candidates
    assert [c for c in candidates if "flagged" in c.lower()] == ["Recall at 20% flagged"]
    # A phrase naming a model by its id is about that model; its concept has its own name.
    assert not [c for c in candidates if re.search(r"\bgb-e", c.lower())]


def test_a_concept_said_with_a_topic_word_is_still_offered_once():
    frame = _frame()
    frame.statements["Q1"] = _st(
        "Q1",
        "question",
        "At the end of a student's first semester, how well can dropout be predicted, and does "
        "the first semester's record add information beyond what is known at enrolment?",
    )
    frame.statements["C1"] = _st(
        "C1",
        "conclusion",
        "On five stratified splits, the first-semester-input model's mean gain over the "
        "enrolment-only boosting model was {{A1}} in recall at 20% flagged.",
    )
    candidates = term_candidates(frame, frame.statements, "C1")
    # "Enrolment" runs through the question, the main point and the treatments; "data" and
    # "inputs" only name what every table has, and the record's name is offered once.
    assert "enrolment data" in candidates
    assert not [c for c in candidates if "enrolment" in c and c != "enrolment data"]


def test_the_key_terms_are_four_to_six_concepts_each_named_once():
    candidates = [
        "Recall at 20% flagged",
        "first-semester results",
        "enrolment data",
        "later cohorts",
    ]
    candidates += ["first-semester record", "AUROC"]
    assert key_term_problems(candidates[:4], candidates) == []
    assert any("at least 4" in p for p in key_term_problems(candidates[:2], candidates))
    assert key_term_problems(candidates[:2], candidates[:2]) == []
    twice = key_term_problems([*candidates[:4], "first-semester record"], candidates)
    assert any("name one concept" in p for p in twice)


def test_every_concession_is_acknowledged_and_the_discussion_takes_three_at_most():
    frame = _frame()
    exchanges = [
        _x("C1", "alternative", "answered", reply_grounds=["A1"]),
        _x("C1", "definition", "answered"),
        _x("C1", "subgroups", "answered"),
        _x("C1", "risks", "answered"),
        _x("F2", "power", "conceded", qualifier="differences up to {{A2.hi}} cannot be ruled out"),
    ]
    story = build_story(frame, CASE, _graph(), [], exchanges, _choice())
    placed = {a.exchange_id: (a.place, a.level) for a in story.acknowledgments}
    assert sum(p == "discussion" for p, _ in placed.values()) <= 3
    assert placed["F2.power"] == ("limitations", 5)  # a concession is granted in full
    assert placed["C1.alternative"][0] == "discussion"
    assert {o.item for o in story.omissions} >= {"C1.risks"}


def test_the_warrant_of_the_main_point_is_stated_for_a_reader_from_another_field():
    frame = _frame()
    card = ToulminCard(
        claim_id="C1",
        claim="",
        data=["F1"],
        warrant="Held-out recall measures the list.",
        qualifier="here",
    )
    story = build_story(frame, CASE, _graph(), [card], [], _choice())
    assert [(w.claim_id, w.why) for w in story.warrants] == [("C1", "outside_field")]


def test_a_claim_is_typed_by_what_it_needs_to_be_granted():
    assert claim_kind(_st("F", "finding", "GB-ES1 improved recall.")) == "fact"
    assert (
        claim_kind(_st("C", "conclusion", "First-semester results improve the ranking."))
        == "evaluation"
    )
    assert claim_kind(_st("I", "implication", "The team should adopt the list.")) == "policy"


def _plan(pid: str, *plans: SentencePlan) -> ParagraphContract:
    return ParagraphContract(paragraph_id=pid, job="j", moves=["m"], sentences=list(plans))


def test_the_introduction_poses_the_problem_and_ends_on_the_main_point():
    story = StoryNeeds(message="C1", consequence="decide whether to rely on the list")
    bad = [_plan("introduction-1", SentencePlan(role="topic", statements=["GAP1"]))]
    told = story_contract_problems("introduction", bad, story)
    assert len(told) == 2
    good = [
        _plan(
            "introduction-1",
            SentencePlan(role="topic", statements=["GAP1"]),
            SentencePlan(role="consequence"),
        ),
        _plan("introduction-2", SentencePlan(role="point", statements=["C1"])),
    ]
    assert story_contract_problems("introduction", good, story) == []


def test_the_role_point_is_the_main_point_alone():
    story = StoryNeeds(message="C1")
    response = [
        _plan(
            "introduction-3",
            SentencePlan(role="topic", statements=["Q1", "O1"]),
            SentencePlan(role="point", statements=["H1"]),
            SentencePlan(role="point", statements=["C1"]),
        )
    ]
    told = story_contract_problems("introduction", response, story)
    assert any("the role point carries the main point C1 alone; H1" in p for p in told)
    response[0].sentences[1] = SentencePlan(role="method", statements=["H1", "H2"])
    assert story_contract_problems("introduction", response, story) == []


def test_the_conclusion_states_the_point_then_its_significance_and_ends_on_the_research_left_open():
    story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    good = [
        _plan(
            "conclusion-1",
            SentencePlan(role="point", statements=["C1"]),
            SentencePlan(role="significance", statements=["IMP1"]),
            SentencePlan(role="further_research", statements=["H3"]),
        )
    ]
    assert story_contract_problems("conclusion", good, story) == []
    backwards = [_plan("conclusion-1", *reversed(good[0].sentences))]
    assert any("then" in p for p in story_contract_problems("conclusion", backwards, story))
    # With research left open, the paper ends on it, never on its significance or a limit.
    early = [
        _plan(
            "conclusion-1",
            SentencePlan(role="point", statements=["C1"]),
            SentencePlan(role="further_research", statements=["H3"]),
            SentencePlan(role="significance", statements=["IMP1"]),
        )
    ]
    assert any(
        "last sentence is the specific research" in p
        for p in story_contract_problems("conclusion", early, story)
    )
    limit = [
        _plan(
            "conclusion-1",
            *good[0].sentences,
            SentencePlan(role="qualification", statements=[]),
        )
    ]
    assert any("never a limit" in p for p in story_contract_problems("conclusion", limit, story))
    # With nothing left open, the significance is the last word.
    closed = StoryNeeds(message="C1", significance="IMP1")
    assert (
        story_contract_problems(
            "conclusion", [_plan("conclusion-1", *good[0].sentences[:2])], closed
        )
        == []
    )


def test_a_consequence_sentence_keeps_its_span_and_names_no_one_else():
    story = StoryNeeds(
        consequence="the tutoring team can rely on a first-semester early warning list"
    )
    ok = Sentence(
        text="Without this answer, the tutoring team cannot tell whether to rely on a "
        "first-semester early warning list.",
        role="consequence",
    )
    assert story_sentence_problems("introduction-1.s3", ok, story) == []
    wide = Sentence(
        text="Without this answer, society cannot rely on a first-semester early warning list.",
        role="consequence",
    )
    assert any("society" in p for p in story_sentence_problems("introduction-1.s3", wide, story))
    own = Sentence(
        text="This study does not establish whether the tutoring team can rely on a "
        "first-semester early warning list.",
        role="consequence",
    )
    assert any("this study" in p for p in story_sentence_problems("introduction-1.s3", own, story))


def test_a_story_sentence_says_the_statement_it_carries_not_something_else():
    story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    statements = {
        "C1": _st(
            "C1",
            "conclusion",
            "In these data and splits, first-semester results were associated with a "
            "substantial predictive improvement over enrolment-only gradient boosting.",
        ),
        "H3": _st(
            "H3",
            "hypothesis",
            "The hypothesis that the gain holds when earlier cohorts train and later cohorts "
            "test was deferred.",
        ),
    }
    point = Sentence(
        text="In these data and splits, first-semester results gave a substantial predictive "
        "improvement of {{A1}} over enrolment-only gradient boosting.",
        role="point",
        statements=["C1"],
    )
    assert story_sentence_problems("conclusion-1.s3", point, story, statements) == []
    # The Conclusion's point is more specific than the Introduction's: it gives the result.
    vague = point.model_copy(update={"text": point.text.replace(" of {{A1}}", "")})
    told = story_sentence_problems("conclusion-1.s3", vague, story, statements)
    assert any("more specific" in p for p in told)
    # The Introduction's point holds two key terms; a vague one does not.
    terms = ["first-semester results", "enrolment-only gradient boosting", "recall"]
    assert story_sentence_problems("introduction-5.s3", vague, story, statements, terms) == []
    told = story_sentence_problems(
        "introduction-5.s3",
        vague.model_copy(update={"text": "In these data, the gain was substantial."}),
        story,
        statements,
        terms,
    )
    assert any("two of the key terms" in p for p in told)
    caveat = point.model_copy(
        update={
            "text": "This finding is limited to the tested splits and does not establish that "
            "performance will hold at another institution."
        }
    )
    assert any("C1" in p for p in story_sentence_problems("c-1.s3", caveat, story, statements))
    announced = point.model_copy(
        update={"text": "Our main point is that " + point.text[:1].lower() + point.text[1:]}
    )
    assert any("never that" in p for p in story_sentence_problems("i-5.s2", announced, story))
    bare = Sentence(text="H3 was {{H3.verdict}}.", role="further_research", statements=["H3"])
    assert any("H3" in p for p in story_sentence_problems("c-1.s5", bare, story, statements))


def test_the_introduction_states_one_problem():
    story = StoryNeeds(message="C1", condition="GAP1")
    second = Sentence(text="It is not known whether later cohorts behave alike.", role="topic")
    told = story_sentence_problems("introduction-2.s2", second, story)
    assert any("one problem, GAP1" in p for p in told)
    carried = second.model_copy(update={"statements": ["GAP1"]})
    assert story_sentence_problems("introduction-2.s2", carried, story) == []
    assert story_sentence_problems("limitations-2.s2", second, story) == []


def test_nothing_is_added_after_the_point_a_paragraph_ends_on():
    frame = _frame()
    frame.story = StoryNeeds(message="C1")
    frame.allowed = typed_numbers(frame.evidence)
    contract = _plan(
        "introduction-3",
        SentencePlan(role="topic", statements=["Q1"]),
        SentencePlan(role="point", statements=["C1"]),
    )
    question = Sentence(text="We asked whether the record adds to enrolment.", statements=["Q1"])
    point = Sentence(text=frame.statements["C1"].text, role="point", statements=["C1"])
    after = Sentence(text="The study tests the value of the first-semester record.", role="summary")
    ends = DraftParagraph(paragraph_id="introduction-3", sentences=[question, point])
    trails = DraftParagraph(paragraph_id="introduction-3", sentences=[question, point, after])
    assert not any("end the paragraph" in p for p in paragraph_problems(ends, contract, frame))
    assert any("end the paragraph" in p for p in paragraph_problems(trails, contract, frame))


def test_step_two_of_the_three_step_sentence_is_an_indirect_question():
    frame = _frame()
    premises = consequence_premises(frame, CASE)
    pasted = _choice(
        question="to find out Does the first-semester record add to enrolment information?"
    )
    told = choice_problems(pasted, premises, ["Recall at 20% flagged"], frame.statements["Q1"].text)
    assert any("indirect question" in p for p in told)


def test_a_concession_the_claim_already_states_needs_no_sentence_of_its_own():
    frame = _frame()
    card = ToulminCard(
        claim_id="C1",
        claim="",
        data=["F1"],
        warrant="w",
        qualifier="on these splits; within one polytechnic",
    )
    exchanges = [
        _x("C1", "representative", "conceded", qualifier="within one polytechnic"),
        _x("C1", "size", "conceded", qualifier="for the larger courses"),
    ]
    story = build_story(frame, CASE, _graph(), [card], exchanges, _choice())
    assert [a.exchange_id for a in story.acknowledgments] == ["C1.size"]
    assert ("C1.representative", "said-elsewhere") in {(o.item, o.reason) for o in story.omissions}


def test_a_consequence_states_a_cost_and_only_the_introduction_has_one():
    story = StoryNeeds(
        consequence="the tutoring team can rely on a first-semester early warning list"
    )
    moved = Sentence(
        text="Distinguishing these properties helps judge whether the tutoring team can rely on "
        "a first-semester early warning list.",
        role="consequence",
    )
    assert any("a cost" in p for p in story_sentence_problems("introduction-2.s6", moved, story))
    frame = _frame()
    frame.story = story
    frame.allowed = typed_numbers(frame.evidence)
    cost = Sentence(
        text="Without this answer, the tutoring team cannot rely on a first-semester early "
        "warning list.",
        role="consequence",
    )
    results = DraftParagraph(paragraph_id="results-4", sentences=[cost])
    assert any("only the Introduction" in p for p in paragraph_problems(results, None, frame))


def test_no_section_but_the_introduction_plans_a_consequence():
    story = StoryNeeds(message="C1")
    conclusion = [
        _plan(
            "conclusion-1",
            SentencePlan(role="point", statements=["C1"]),
            SentencePlan(role="consequence"),
        )
    ]
    told = story_contract_problems("conclusion", conclusion, story)
    assert any("only the Introduction" in p for p in told)


def test_a_story_sentence_carries_the_story_statement_of_its_role():
    story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    objective = Sentence(
        text="Our objective was to give the tutoring team a ranked list.",
        role="point",
        statements=["O1"],
    )
    assert any("carries C1" in p for p in story_sentence_problems("i-3.s2", objective, story))
    open_question = Sentence(text="Calibration by sex remains open.", role="further_research")
    told = story_sentence_problems("c-1.s5", open_question, story)
    assert any("carries H3" in p for p in told)


def test_only_the_conclusion_adds_significance_and_calls_for_more_research():
    story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    discussion = [
        _plan(
            "discussion-2",
            SentencePlan(role="topic", statements=["IMP1"]),
            SentencePlan(role="significance", statements=["IMP1"]),
            SentencePlan(role="further_research", statements=["H3"]),
        )
    ]
    told = story_contract_problems("discussion", discussion, story)
    assert any("only the Conclusion adds" in p for p in told)
    assert any("only the Conclusion calls" in p for p in told)
    frame = _frame()
    frame.story = story
    frame.allowed = typed_numbers(frame.evidence)
    later = Sentence(
        text="Whether the gain holds over time remains open.",
        role="further_research",
        statements=["H3"],
    )
    written = DraftParagraph(paragraph_id="discussion-2", sentences=[later])
    assert any("only the Conclusion" in p for p in paragraph_problems(written, None, frame))


def test_the_introduction_gives_the_approach_in_one_sentence_and_no_summary():
    frame = _frame()
    assert role_count_problems("introduction", ["topic", "method", "point"], frame) == []
    told = role_count_problems("introduction", ["method", "method", "summary", "point"], frame)
    assert any("at most 1" in p and "method" in p for p in told)
    assert any("at most 0" in p and "summary" in p for p in told)
    assert role_count_problems("methods", ["method"] * 9, frame) == []


def test_the_objections_and_warrants_the_paper_argues_with_are_statements_its_sentences_carry():
    story = StoryPlan(
        message="C1",
        message_statements=["C1"],
        problem=ProblemFrame(),
        acknowledgments=[
            Ack(
                exchange_id="F1.independence",
                target="F1",
                kind="method",
                outcome="closed_from_record",
                level=3,
                grounds=["A1-course"],
                place="discussion",
                text="The course-level interval, {{A1-course.ci}}, gives the same verdict.",
                objection="Students share courses, so the interval may be too narrow.",
            )
        ],
        warrants=[
            WarrantUse(
                claim_id="C1", text="Recall at a fixed share measures it.", why="outside_field"
            )
        ],
    )
    told = argued(story, ["A1-course"])
    ack = told["ACK-F1.independence"]
    assert ack.type == "acknowledgment" and ack.keys == ["A1-course"] and ack.links_from == ["F1"]
    assert ack.text == (
        "A reader may object: Students share courses, so the interval may be too narrow. The "
        "paper's answer: The course-level interval, {{A1-course.ci}}, gives the same verdict."
    )
    assert told["W-C1"].type == "warrant" and told["W-C1"].links_from == ["C1"]


def test_a_main_point_drawn_from_the_data_directly_rests_on_the_findings_that_report_them():
    frame = _frame()
    nodes = [Node(node_id=x, kind="I") for x in ("C1", "F1", "D:A1")]
    nodes += [Node(node_id="RA:C1", kind="RA"), Node(node_id="RA:F1", kind="RA")]
    edges = [
        Edge(source="D:A1", target="RA:C1"),
        Edge(source="RA:C1", target="C1"),
        Edge(source="D:A1", target="RA:F1"),
        Edge(source="RA:F1", target="F1"),
    ]
    story = build_story(frame, CASE, Graph(nodes=nodes, edges=edges, context=[]), [], [], None)
    assert [(r.statement_id, r.supports, r.evidence) for r in story.reasons] == [
        ("F1", "C1", ["A1"])
    ]


def test_what_the_journal_says_of_its_readers_overrides_what_the_case_implies():
    journal = GENERIC.model_copy(update={"reader": {"knows_problem": "recognized", "field": ""}})
    reader = reader_of(CASE, journal)
    assert reader.knows_problem == "recognized" and reader.field == ""
    assert reader.expects == "practical"  # still what the case's intent implies
    assert reader_of(CASE).field == "education"


def test_a_reader_who_knows_the_problem_is_given_neither_its_context_nor_its_cost():
    frame = _frame()
    frame.profile = GENERIC.model_copy(update={"reader": {"knows_problem": "recognized"}})
    story = build_story(frame, CASE, _graph(), [], [], _choice())
    assert story.problem.context == [] and story.problem.consequence is None
    assert {(o.item, o.reason) for o in story.omissions} >= {
        ("context", "known-to-reader"),
        ("consequence", "known-to-reader"),
    }
    assert "the paper does not yet say why a reader should care" not in story.warnings


def test_a_point_last_journal_has_the_introduction_launch_the_paper():
    frame = _frame()
    frame.profile = GENERIC.model_copy(update={"point_position": "launch"})
    story = build_story(frame, CASE, _graph(), [], [], _choice())
    assert story.problem.response == "launch"
    needs = StoryNeeds(message="C1", response="launch")
    told = story_contract_problems(
        "introduction",
        [_plan("introduction-1", SentencePlan(role="point", statements=["C1"]))],
        needs,
    )
    assert any("launching point" in p for p in told)
    assert any("leaves C1 to the Conclusion" in p for p in told)
    good = [
        _plan(
            "introduction-1",
            SentencePlan(role="topic", statements=["GAP1"]),
            SentencePlan(role="launch"),
        )
    ]
    assert story_contract_problems("introduction", good, needs) == []
    terms = ["first-semester results", "recall at 20% flagged"]
    weak = Sentence(
        text="This study investigates first-semester results and recall at 20% flagged.",
        role="launch",
    )
    assert any(
        "weakest promise" in p
        for p in story_sentence_problems("introduction-1.s2", weak, needs, key_terms=terms)
    )
    plan = Sentence(
        text="We compare models with and without first-semester results to determine which gives "
        "the higher recall at 20% flagged.",
        role="launch",
    )
    assert story_sentence_problems("introduction-1.s2", plan, needs, key_terms=terms) == []


def test_a_warrant_is_stated_before_a_claim_the_reader_does_not_want_to_be_true():
    frame = _frame()
    frame.statements["F1"] = frame.statements["F1"].model_copy(update={"hypothesis_id": "H2"})
    case = CASE.model_copy(update={"domains": ["machine learning"]})
    card = ToulminCard(
        claim_id="C1",
        claim="",
        data=["F1"],
        warrant="Held-out recall measures the list.",
        warrant_source="Realinho2022",
        reconstructed=False,
        qualifier="here",
    )
    frame.evidence.judgements = [
        dataclasses.replace(j, verdict="contradicted") if j.hypothesis_id == "H2" else j
        for j in frame.evidence.judgements
    ]
    story = build_story(frame, case, _graph(), [card], [], _choice())
    assert story.reader.contradicts_beliefs.startswith("H2: ")
    assert [(w.claim_id, w.why) for w in story.warrants] == [("C1", "resisted")]


def test_the_conclusions_point_is_offered_with_what_it_grants_and_why_it_holds():
    frame = _frame()
    frame.statements["L1"] = _st("L1", "limitation", "The data come from one institution.")
    reasons = [Reason(statement_id="F1", supports="C1", evidence=["A1"])]
    acks = [
        Ack(
            exchange_id="C1.scope",
            target="C1",
            kind="evidence",
            outcome="conceded",
            level=4,
            place="discussion",
        ),
        Ack(
            exchange_id="C1.alt",
            target="C1",
            kind="other_cause",
            outcome="answered",
            level=2,
            place="discussion",
        ),
    ]
    got = [
        (c.although, c.claim, c.because)
        for c in claim_candidates("C1", reasons, acks, frame.statements)
    ]
    assert got == [("ACK-C1.scope", "C1", "F1"), ("L1", "C1", "F1")]
    assert claim_candidates(None, reasons, acks, frame.statements) == []


def test_a_reason_must_reach_the_data_itself_or_through_a_reason_under_it():
    reasons = [
        Reason(statement_id="C2", supports="C1"),
        Reason(statement_id="F1", supports="C2", evidence=["A1"]),
        Reason(statement_id="N1", supports="C1"),
    ]
    assert soft_reasons(reasons) == ["N1"]


def test_an_objection_readers_of_the_field_raise_first_is_acknowledged_first():
    frame = _frame()
    frame.profile = GENERIC.model_copy(update={"reader": {"standard_objections": ["F1.subgroups"]}})
    exchanges = [
        _x("C1", "alternative", "answered", reply="Checked.", reply_grounds=["A1"]),
        _x("F1", "subgroups", "answered", reply="Checked.", reply_grounds=["A1"]),
        _x("F1", "measure", "answered", reply="Checked.", reply_grounds=["A1"]),
    ]
    story = build_story(frame, CASE, _graph(), [], exchanges, _choice())
    ids = [a.exchange_id for a in story.acknowledgments]
    assert ids.index("F1.subgroups") < ids.index("F1.measure")


def test_a_note_of_the_record_under_the_main_point_has_its_own_values_as_evidence():
    from logos_writing.story import reasons_of

    frame = _frame()
    frame.statements["N-models"] = _st(
        "N-models", "note", "Mean recall was {{mean-GB-E}}.", keys=["mean-GB-E"]
    )
    frame.statements["N-bare"] = _st("N-bare", "note", "The models were compared.")
    graph = _graph()
    graph.nodes += [Node(node_id="N-models", kind="I"), Node(node_id="N-bare", kind="I")]
    graph.edges += [
        Edge(source="N-models", target="RA:C1"),
        Edge(source="N-bare", target="RA:C1"),
    ]
    reasons = reasons_of("C1", graph, frame.statements)
    by_id = {r.statement_id: r.evidence for r in reasons}
    assert by_id["N-models"] == ["mean-GB-E"] and by_id["F1"] == ["A1"]
    assert soft_reasons(reasons) == ["N-bare"]


def test_a_gap_worded_from_a_deferred_hypothesis_is_that_hypothesis_s():
    # The run's own question, tested hypotheses and deferred ones, with two gaps the model wrote.
    asked = (
        "At the end of a student's first semester, how well can dropout be predicted, and does "
        "the first semester's record add to what is known at enrolment? Give the tutoring team "
        "a ranked list each January. GB-ES1 has higher recall at 20% flagged than GB-E by at "
        "least 0.05. The gain of H1 is larger below the median admission grade than above it. "
        "GB-E has higher recall at 20% flagged than LR-E on the same inputs."
    )
    deferred = {
        "H3": "The gain of H1 holds when earlier cohorts train and later cohorts test. The data "
        "has no entry year, only the yearly macro values that stand for it",
        "H6": "Second semester results add to GB-ES1. They arrive after the decision point",
    }
    untested = (
        "It is not known whether first-semester information improves dropout detection in this "
        "case under a test on later cohorts, because entry year is unavailable."
    )
    asked_gap = (
        "It is not known whether first-semester academic records improve dropout ranking over "
        "enrolment information when only students still sitting evaluations at the decision "
        "point are considered."
    )
    assert deferred_gap(untested, asked, deferred) == {
        "H3": ["cohort", "entry", "later", "test", "year"]
    }
    assert deferred_gap(asked_gap, asked, deferred) == {}
