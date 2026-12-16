import pytest

from logos_data.objects import PhaseEntered
from logos_data.record import MemoryRecord
from logos_question import data_view, ethics, handoff, phases, proposals, review
from logos_question.literature import screening
from logos_question.objects import (
    Chain,
    Critique,
    Decision,
    FoundPaper,
    Gap,
    Handed,
    Hypothesis,
    Purpose,
    Question,
    SourceCard,
)

MAPPED = {
    "counts": {"provided": 1},
    "items": [{"id": "record:1", "source": "decision", "status": "provided"}],
    "digest": "d",
}


def _map(*statuses):
    """A context map of one decision per status."""
    items = [{"id": f"record:{n}", "source": "decision", "status": s}
             for n, s in enumerate(statuses)]  # fmt: skip
    counts: dict = {}
    for s in statuses:
        counts[s] = counts.get(s, 0) + 1
    return {"counts": counts, "items": items, "digest": "d"}


def _states(record, data=None, context=None):
    return {p["key"]: p["state"] for p in phases.progress(record, data, context)}


def _exit(record, key, data=None, context=None):
    row = next(p for p in phases.progress(record, data, context) if p["key"] == key)
    return {e["key"]: e["met"] for e in row["exit"]}


def _move(record, to, context=MAPPED, **kw):
    """A move as the platform's phase service makes it (``PhasePlan.move``), the context map
    assembled."""
    return phases.PLAN.move(record, phases.progress(record, None, context), to, **kw)


def _context_done(record):
    """The context phase's minimum: the goal said and whether the study is sensitive (no)."""
    record.append(Decision(stop="goal", subject="study", choice="learn", by="person:dat"))
    record.append(Decision(stop="sensitive", subject="study", choice="no", by="person:dat"))
    return record


def _question(family, targets, ceiling, **extra):
    return Question(
        text="What share of students work?",
        source="researcher",
        kind=family,
        family=family,
        targets=targets,
        ceiling=ceiling,
        proposed_by="agent:q",
        **{"why_it_matters": "to plan student support", **extra},
    )


def test_seven_phases_start_at_context_and_end_with_the_handoff():
    out = phases.progress(MemoryRecord(), None)
    assert [p["key"] for p in out] == [
        "context", "question", "literature", "synthesis", "hypothesis", "critique", "handoff"
    ]  # fmt: skip
    assert [p["phase"] for p in out] == list(range(7))
    assert out[0]["current"] and out[0]["state"] == "in_progress"


def test_every_exit_condition_carries_a_plain_hint_of_what_to_do_next():
    for row in phases.progress(MemoryRecord(), None):
        assert all(c["hint"].strip() for c in row["exit"])


def test_each_phase_says_what_it_is_worth_and_names_the_outputs_of_the_brief():
    outputs = {p["key"]: [o["name"] for o in p["outputs"]]
               for p in phases.progress(MemoryRecord(), None)}  # fmt: skip
    assert outputs == {
        "context": ["Problem Statement", "Research Context", "Context Map"],
        "question": ["Research Questions", "Grounds", "Question Type",
                     "Completion Criteria", "Claim Ceiling"],
        "literature": ["Literature Collection", "Screening Records", "Evidence Cards",
                       "Literature Map"],
        "synthesis": ["Main Question", "Evidence Matrix", "Research Gaps", "Theory Candidates",
                      "Conceptual Relationships"],
        "hypothesis": ["Hypothesis Records", "Conceptual Framework", "Falsification Criteria"],
        "critique": ["Independent Critique", "Readiness Assessment", "Research Brief",
                     "ED Handoff Package"],
        "handoff": ["Published handoff"],
    }  # fmt: skip
    assert all(p["value"].strip() for p in phases.progress(MemoryRecord(), None))


def test_a_phase_key_of_another_plan_is_refused():
    record = MemoryRecord()
    with pytest.raises(ValueError, match="no phase 'gaps'"):
        _move(record, "gaps", by="person:dat", summary="on")


def test_the_context_map_waits_for_the_manifest_and_for_stale_sources_to_be_settled():
    record = MemoryRecord()
    assert _exit(record, "context")["mapped"] is False  # never assembled
    assert _exit(record, "context", context=_map("provided", "stale"))["mapped"] is False
    assert _exit(record, "context", context=_map("provided", "restricted"))["mapped"] is True


def test_a_question_owes_its_type_when_it_is_answered_and_a_claim_within_its_ceiling():
    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    assert _exit(record, "question") == {
        "candidates": True, "framed": True, "typed": True, "done_when": False,
        "within_ceiling": True, "grounded": True, "examined": True,
    }  # fmt: skip
    record.append(_question("describe", {}, "causal", done_when="the share is known"))
    met = _exit(record, "question")
    assert met["within_ceiling"] is False  # a describe question cannot claim cause


def test_the_main_question_is_chosen_once_after_the_synthesis():
    record = MemoryRecord()
    record.question_intake = {"mode": "literature_only"}
    draft = record.append(_question("describe", {}, "describe", done_when="A supported rate"))
    # every question stays open through the literature: choosing is not owed in the question phase
    assert set(phases.MINIMUM["question"]) == {"candidates", "typed", "within_ceiling"}
    assert "question_chosen" in phases.MINIMUM["synthesis"]
    assert not _exit(record, "synthesis")["question_chosen"]
    # before the choice, the synthesis shows the work on the questions, the choice comes after
    row = next(p for p in phases.progress(record, None) if p["key"] == "synthesis")
    tools = [w["tool"] for w in row["work"]]
    assert tools.index("question_propose") < tools.index("question_request_choose")
    assert "question_search_literature" in tools  # no kept study bears on the question yet
    proposals.choose(record, None, draft.id, by="person:dat", reason="In scope")
    assert _exit(record, "synthesis")["question_chosen"]


def test_the_agent_reads_its_phase_minimum_and_can_explore_across_phases():
    record = MemoryRecord()
    assert phases.PLAN.current(record) == "context"
    text = phases.PLAN.now_text(phases.progress(record, None))
    assert text.startswith("## Current phase: 1 of 7, Context")
    assert "minimum open: finish it before the next phase" in text
    assert "fail (minimum): the researcher said what the answer is for" in text
    assert "Why it matters: Know what problem the study serves" in text
    assert "- Problem Statement (open)" in text
    assert "search and screen studies" not in text  # the work of later phases is not shown
    assert "Read, look and compute freely in any phase" in text
    assert "your reason for it (open_reasons)" in text
    assert "You end each phase (propose_phase_change)" in text


def test_research_access_is_open_while_formal_hypotheses_and_publication_are_gated():
    research = {
        "question_screen",
        "question_search_literature",
        "question_extract_finding",
        "question_add_gap",
        "question_propose",
        "question_propose_hypothesis_candidates",
    }
    assert not research.intersection(phases.PLAN.tools_refused("context"))
    assert not research.intersection(phases.PLAN.tools_refused("critique"))
    assert "question_propose_hypothesis" in phases.PLAN.tools_refused("question")
    assert "question_request_handoff" in phases.PLAN.tools_refused("context")
    for phase in phases.PLAN.phases:
        keys = {e.key for e in phase.exits}
        assert set(phases.MINIMUM[phase.key]) <= keys, phase.key
        assert any(e.minimum for e in phase.exits), phase.key


def test_context_waits_for_the_goal_and_for_ethics_when_sensitive():
    record = MemoryRecord()
    assert _exit(record, "context", context=MAPPED) == {
        "goal": False, "intake": True, "pinned": True, "extracted": True, "mapped": True,
        "domain": True, "sensitive": False, "ethics": False,
    }  # fmt: skip
    record.append(Decision(stop="goal", subject="study", choice="decide a fund", by="person:dat"))
    record.append(Decision(stop="sensitive", subject="study", choice="yes", by="person:dat"))
    assert _exit(record, "context")["ethics"] is False
    keys = [key for key, _, _ in ethics.ITEMS]
    for key in keys[:-1]:
        record.append(Decision(stop="ethics", subject=key, choice="answered", by="person:dat"))
    assert _exit(record, "context")["ethics"] is False  # all five, not four
    record.append(Decision(stop="ethics", subject=keys[-1], choice="ok", by="person:dat"))
    assert _states(record, context=MAPPED)["context"] == "done"
    shown = phases.progress(record, None)[0]["ethics"]["items"]
    assert [i["answered"] for i in shown] == [True] * 5
    # a researcher who does not know: answered, not known, and a warning the package carries
    record.append(Decision(stop="ethics", subject=keys[0], choice="check the licence first",
                           known=False, by="agent:assistant"))  # fmt: skip
    listed = ethics.checklist(record, [], None)
    assert [i["known"] for i in listed["items"]] == [False, True, True, True, True]
    assert [w for w in listed["warnings"] if w.startswith(f"{keys[0]}: the researcher does not")]


def test_not_knowing_whether_the_study_is_sensitive_asks_the_ethics_checklist():
    record = MemoryRecord()
    record.append(Decision(stop="goal", subject="study", choice="learn", by="person:dat"))
    record.append(
        Decision(stop="sensitive", subject="study", choice="", known=False, by="person:dat")
    )
    assert _exit(record, "context")["ethics"] is False
    record.append(Decision(stop="sensitive", subject="study", choice="no", by="person:dat"))
    assert _states(record, context=MAPPED)["context"] == "done"


@pytest.mark.parametrize(
    ("choice", "sensitive"),
    [("no", False), ("No, it does not", False), ("Không", False),
     ("Không có dữ liệu nhạy cảm", False), ("yes", True), ("Có", True), ("nobody knows", True)],
)  # fmt: skip
def test_a_no_in_the_researchers_own_words_is_read_as_not_sensitive(choice, sensitive):
    record = MemoryRecord()
    record.append(Decision(stop="sensitive", subject="study", choice=choice, by="person:dat"))
    assert phases.sensitive_of(record) is sensitive


def test_a_critique_is_stale_once_a_question_changes():
    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    record.append(Critique(state="not_independent", reason="missing", on=phases.subjects(record)))
    # no independent model: the critique holds, carried to the handoff as a limitation
    assert _exit(record, "critique")["critique"] is True
    record.append(_question("explore", {}, "explore"))
    assert phases.critique_state(record) == "stale"
    assert _exit(record, "critique")["critique"] is False


def test_choosing_the_main_question_after_the_review_leaves_it_current():
    from logos_question import proposals

    record = MemoryRecord()
    asked = record.append(_question("describe", {}, "describe"))
    basis = phases.review_basis(record, include_stop=True)
    record.append(Critique(state="done", model="critic", on=phases.subjects(record),
                           basis_sha256=basis))  # fmt: skip
    proposals.revise_question(record, None, asked.id, main=True, chosen_by="person:dat",
                              source="proposal_kept")  # fmt: skip
    assert phases.critique_state(record) == "done"  # a choice is not what the reviewer read
    proposals.revise_question(record, None, phases.latest(list(record.items(Question)))[0].id,
                              text="What share of students work long hours?")  # fmt: skip
    assert phases.critique_state(record) == "stale"  # a change of meaning is


def test_a_describe_study_needs_a_theory_and_the_hypothesis_phase_like_any_other():
    record = MemoryRecord()
    assert _exit(record, "synthesis")["theory"] is False  # no question yet: not ruled out
    record.append(_question("describe", {}, "describe"))
    assert _states(record)["hypothesis"] != "not_applicable"
    assert _exit(record, "synthesis")["theory"] is False
    assert _exit(record, "hypothesis")["standing"] is False  # it holds 2 to 4 hypotheses


def test_a_failed_critique_does_not_satisfy_the_phase():
    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    record.append(Critique(state="failed", reason="timeout", on=phases.subjects(record)))
    assert phases.critique_state(record) == "failed"
    assert _exit(record, "critique")["critique"] is False


def test_an_effect_question_needs_theory_threats_review_and_a_hypothesis():
    record = MemoryRecord()
    question = record.append(_question("effect", {}, "explore"))
    assert _states(record)["hypothesis"] != "not_applicable"
    assert _exit(record, "synthesis")["theory"] is False
    assert _exit(record, "synthesis")["related"] is False  # its causal graph is not drawn
    met = _exit(record, "hypothesis")
    assert (met["standing"], met["threats"], met["reviewed"], met["falsifiable"]) == (
        False, False, False, True)  # fmt: skip
    record.append(
        Hypothesis(
            question=question.id,
            form="effect",
            statement="More hours, lower GPA.",
            refuted_if="Inside the SESOI.",
            chain=Chain(
                theory="Time allocation",
                theory_grounds=["sourcecard-1"],
                mechanism="Work hours displace study hours",
            ),
            look="before",
            proposed_by="agent:q",
        )
    )
    assert _exit(record, "hypothesis")["standing"] is False  # a main hypothesis needs a rival
    record.append(
        Hypothesis(
            question=question.id,
            form="effect",
            statement="Weaker students work more.",
            refuted_if="No gap in prior grades between those who work and those who do not.",
            chain=Chain(
                theory="Selection",
                theory_grounds=["sourcecard-1"],
                mechanism="Prior grades drive both work and GPA",
            ),
            rival=True,
            rival_prediction="The drop vanishes once prior grades are held fixed",
            look="before",
            proposed_by="agent:q",
        )
    )
    assert _exit(record, "hypothesis")["standing"] is True


def test_only_the_latest_version_of_a_question_counts():
    record = MemoryRecord()
    old = record.append(_question("effect", {}, "causal"))
    assert _exit(record, "question")["within_ceiling"] is False
    record.append(_question("describe", {}, "describe", based_on=[old.id], done_when="known"))
    assert all(_exit(record, "question").values())


def test_a_literature_only_hypothesis_can_name_its_future_test_without_dataset_columns():
    record = MemoryRecord()
    record.question_intake = {"mode": "literature_only"}
    q = record.append(_question("effect", {}, "explore", main=True, chosen_by="person:dat"))
    record.append(Hypothesis(
        question=q.id, form="effect", statement="Access increases weekly visits",
        refuted_if="An assigned-access study estimates a non-positive difference.",
        look="before", proposed_by="agent:q",
    ))  # fmt: skip
    assert _exit(record, "hypothesis")["measured"]


def test_literature_keeps_only_checked_quotes_and_gaps_need_a_person():
    record = MemoryRecord()
    unchecked = record.append(
        SourceCard(title="Work and grades", included=True, reason="on topic", proposed_by="agent:q")
    )
    met = _exit(record, "literature")
    assert (met["protocol"], met["screened"], met["quotes"]) == (False, True, False)
    assert _exit(record, "synthesis")["appraised"] is False
    record.append(
        Gap(
            kind="context",
            text="No study of Vietnamese students",
            proposed_by="agent:q",
            based_on=[unchecked.id],
        )
    )
    assert _exit(record, "synthesis")["grounded"] is False
    checked = record.append(
        SourceCard(
            title="Work in Vietnam",
            quote="x",
            quote_checked=True,
            included=True,
            reason="on topic",
            proposed_by="agent:q",
        )
    )
    record.append(
        Gap(
            kind="context",
            text="No study of Vietnamese students",
            proposed_by="agent:q",
            based_on=[checked.id],
        )
    )
    met = _exit(record, "synthesis")
    assert met["gaps"] is True and met["grounded"] is False  # the first gap still rests on nothing
    assert met["novelty"] is False  # no gap says where it was searched
    assert met["gap_chosen"] is False


@pytest.mark.parametrize("kind,assessed", [("rapid", True), ("systematic", False)])
def test_full_text_is_assessed_at_the_depth_the_review_promised(kind, assessed):
    record = MemoryRecord()
    review.write_protocol(record, include=["Studies of work"], by="agent:q", kind=kind, staged=True)
    papers = [FoundPaper(id=f"p{i}", title=f"Study {i}", abstract="Work outcomes") for i in (1, 2)]
    review.log_search(record, queries=["work"], found=2, records=papers, errors=[], by="agent:q")
    eligible = [
        screening.ScreeningInput(
            paper_id=paper.id, outcome="pass", criterion="include_1", reason="Addresses work"
        )
        for paper in papers
    ]
    for round_name in ("title", "abstract"):
        screening.batch(record, round_name=round_name, items=eligible, by="agent:q")
    review.scope_note(record, reason="The corpus is limited to two reports.", by="agent:q")
    assert _exit(record, "literature")["assessment"] is False
    if kind == "rapid":
        review.screen(
            record,
            SourceCard(
                paper="p1", title=papers[0].title, included=True, quote="Work outcomes",
                quote_checked=True, criterion="Studies of work", reason="Addresses work",
                proposed_by="agent:q",
            ),
        )  # fmt: skip
    unavailable = [
        item.model_copy(update={"outcome": "unavailable", "reason": "No accessible full text"})
        for item in eligible
    ]
    screening.batch(record, round_name="full_text", items=unavailable[:1], by="agent:q")
    assert _exit(record, "literature")["assessment"] is assessed
    screening.batch(record, round_name="full_text", items=unavailable[1:], by="agent:q")
    assert _exit(record, "literature")["assessment"] is True


def _row(record, key):
    return next(p for p in phases.progress(record, None) if p["key"] == key)


def _critique(record):
    return next(p for p in phases.progress(record, None) if p["key"] == "critique")


def test_critique_needs_one_chosen_main_question_and_handing_on_is_its_own_action():
    record = MemoryRecord()
    chosen = record.append(_question("describe", {}, "describe", main=True, chosen_by="person:dat"))
    met = _exit(record, "critique")
    assert met["package"] is False  # a describe question holds its hypotheses too
    record.append(SourceCard(id="sourcecard-1", title="Work and grades", quote="Work hours",
                             quote_checked=True, included=True, reason="cohort",
                             proposed_by="agent:q"))  # fmt: skip
    for statement, rival in (("Most students work.", False), ("Few students work.", True)):
        record.append(Hypothesis(
            question=chosen.id, form="structure", statement=statement,
            refuted_if="The share is on the other side of half.",
            chain=Chain(theory="Cost of study", theory_grounds=["sourcecard-1"],
                        mechanism="Fees push students to work"),
            rival=rival, rival_prediction="Under half work" if rival else "",
            look="before", proposed_by="agent:q",
        ))  # fmt: skip
    met = _exit(record, "critique")
    assert (met["chosen"], met["package"]) == (True, True) and "handed" not in met
    assert met["ethics"] is False  # whether the study is sensitive is not said yet
    assert _critique(record)["handed"] is False
    record.append(Handed(question=chosen.id, document_sha256="a" * 64, by="person:dat"))
    assert _critique(record)["handed"] is True
    record.append(Decision(stop="sensitive", subject="study", choice="yes", by="person:dat"))
    assert _exit(record, "critique")["ethics"] is False  # looked at again before the handoff
    record.append(Decision(stop="ethics_review", subject="study", choice="ok", by="person:dat"))
    assert _exit(record, "critique")["ethics"] is True


def test_an_uncertain_domain_holds_context_until_a_person_decides():
    from tests.test_rules import _record

    record = _record(certainty="uncertain")
    data = data_view.read(record)
    assert _exit(record, "context", data)["domain"] is False
    record.append(Decision(stop="domain", subject="data", choice="student life", by="person:dat"))
    assert _exit(record, "context", data)["domain"] is True


def test_phases_of_the_stage_never_move_the_data_stage():
    record = _context_done(MemoryRecord())
    _move(record, "question", by="person:dat", summary="set the goal")
    assert phases.PLAN.current(record) == "question"
    # every move names the plan it belongs to
    assert [e.plan for e in record.items(PhaseEntered)] == ["question"]
    with pytest.raises(ValueError, match="needs a reason"):
        _move(record, "context", by="person:dat", summary="back")
    with pytest.raises(ValueError, match="needs a summary"):
        _move(record, "synthesis", by="person:dat", summary="  ")
    _move(record, "context", by="person:dat", summary="back", reason="the goal changed")
    assert phases.PLAN.current(record) == "context"


def test_a_phase_is_left_once_its_minimum_holds_and_carries_the_rest():
    record = MemoryRecord()
    with pytest.raises(ValueError, match="in order: Context: understand the problem goes on"):
        phases.PLAN.change(phases.progress(record, None), "literature")
    with pytest.raises(ValueError, match="its minimum is open"):
        phases.PLAN.change(phases.progress(record, None), "question")
    _context_done(record)
    stale = _map("provided", "stale")
    lines = len(record.lines)
    plan = phases.PLAN.change(phases.progress(record, None, stale), "question")
    assert plan["from"] == "context" and plan["back"] is False
    assert len(record.lines) == lines  # a preview writes nothing
    # only conditions past the minimum are carried: here the stale source not settled
    assert len(plan["carried"]) == 1 and "stale or in conflict" in plan["carried"][0]
    done, _ = _move(record, "question", stale, by="person:dat", summary="goal set")
    assert done.carried == plan["carried"]
    _move(record, "context", by="person:dat", summary="b", reason="redo")
    assert phases.PLAN.summaries(record)[-1].carried == []  # going back carries nothing
    assert phases.PLAN.carried(record) == plan["carried"]


def test_the_research_intake_names_the_documents_and_papers_read_first():
    from logos_question.objects import Intake

    record = MemoryRecord()
    doc = {"id": "doc:abc", "source": "project_document", "status": "available_not_read",
           "size": {"pages": 3}, "provenance": {"sha256": "abc"}}  # fmt: skip
    context = {"counts": {"available_not_read": 1}, "items": [doc], "digest": "d"}
    assert _exit(record, "context", context=context)["intake"] is True  # nothing chosen: na
    record.append(Intake(documents=["abc", "zzz"], papers=["Work and grades"], by="person:dat"))
    row = next(p for p in phases.progress(record, None, context) if p["key"] == "context")
    intake = next(c for c in row["exit"] if c["key"] == "intake")
    assert intake["state"] == "fail" and intake["evidence"] == {"documents": ["zzz"]}
    assert _exit(record, "literature")["focal"] is False
    record.append(
        SourceCard(title="Work and Grades", included=True, reason="on topic", proposed_by="p:d")
    )
    assert _exit(record, "literature")["focal"] is True  # matched by its title


def test_until_a_kept_study_goes_against_the_expected_answer_the_agent_is_told_to_look():
    record = MemoryRecord()
    record.append(SourceCard(title="A", included=True, reason="r", stance="supports",
                             doc_type="journal-article", proposed_by="agent:q"))  # fmt: skip
    work = [w["text"] for w in _row(record, "literature")["work"]]
    assert any("found the opposite" in w for w in work)
    record.append(SourceCard(title="B", included=True, reason="r", stance="against",
                             doc_type="preprint", proposed_by="agent:q"))  # fmt: skip
    work = [w["text"] for w in _row(record, "literature")["work"]]
    assert not any("found the opposite" in w for w in work)


def test_every_objection_of_the_critique_needs_the_researchers_answer():
    from logos_question.objects import Objection

    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    record.append(Critique(state="done", model="other", on=phases.subjects(record), objections=[
        Objection(subject="q", check="claim", text="too strong"),
        Objection(subject="q", check="support", text="the card says less"),
    ]))  # fmt: skip
    assert _exit(record, "critique")["resolved"] is False
    with pytest.raises(ValueError, match="numbered from 0"):
        phases.resolve(record, objection=2, outcome="fixed", why="x", by="person:dat")
    phases.resolve(record, objection=0, outcome="fixed", why="lowered", by="person:dat")
    assert _exit(record, "critique")["resolved"] is False
    phases.resolve(record, objection=1, outcome="limitation", why="kept", by="person:dat")
    assert _exit(record, "critique")["resolved"] is True
    shown = _critique(record)["objections"]
    assert [o["answer"]["outcome"] for o in shown] == ["fixed", "limitation"]


def test_a_confirmed_objection_is_repaired_or_says_what_it_waits_for():
    from logos_question.objects import Objection

    record = MemoryRecord()
    asked = record.append(_question("describe", {}, "describe"))
    found = record.append(Critique(state="done", model="other", on=phases.subjects(record),
                          basis_sha256=phases.review_basis(record, include_stop=True), objections=[
        Objection(subject=asked.id, check="measure", text="wrong name"),
        Objection(subject=asked.id, check="feasible", text="one period", blocking=False),
        Objection(subject="protocol", check="missed_study", text="a study", blocking=False),
    ]))  # fmt: skip
    assert phases.review_left(record) == ([0, 1], [])  # the missed study is only noted
    phases.resolve(record, objection=0, outcome="confirmed", why="yes", by="agent:q")
    phases.resolve(record, objection=1, outcome="confirmed", why="yes", by="agent:q",
                   needs="a second later period")  # fmt: skip
    assert phases.review_left(record) == ([], [0])
    assert _exit(record, "critique")["resolved"] is False
    assert phases.made_since(record, found) == set()  # an answer repairs nothing
    run = record.append(Purpose(use="x", if_a="a", if_b="b", by="p"))
    assert phases.made_since(record, found) == {run.id}
    assert _exit(record, "critique")["critique"] is False  # changed, and nothing says why
    phases.resolve(record, objection=0, outcome="fixed", why="renamed", by="agent:q",
                   evidence=[run.id])  # fmt: skip
    exits = _exit(record, "critique")
    assert exits["resolved"] is True and exits["critique"] is True
    assert any("a second later period" in line for line in handoff._left_open(record))


def test_final_review_is_available_when_the_run_reaches_review():
    from logos_question.phases import PLAN

    assert "run_final_review" in PLAN.tools_refused("literature")
    assert "run_final_review" not in PLAN.tools_refused("critique")
    assert "read_review_feedback" not in PLAN.tools_refused("handoff")


def test_every_found_paper_has_a_screening_decision():
    record = MemoryRecord()
    papers = [FoundPaper(id=f"p{i}", title=f"Study {i}", abstract="Work outcomes") for i in (1, 2)]
    review.log_search(record, queries=["work"], found=2, records=papers, errors=[], by="agent:q")
    record.append(SourceCard(title="Study 1", paper="p1", included=True, reason="on topic",
                             proposed_by="agent:q"))  # fmt: skip
    row = next(p for p in phases.progress(record, None) if p["key"] == "literature")
    # one paper found and never screened: not accounted for, and the work names how many
    assert {e["key"]: e["met"] for e in row["exit"]}["screened"] is False
    work = next(w for w in row["work"] if "screen at title the 1 found papers" in w["text"])
    assert work["ids"] == ["p2"]
    record.append(SourceCard(title="Study 2", paper="p2", included=False, reason="off topic",
                             criterion="exclude_1", proposed_by="agent:q"))  # fmt: skip
    row = next(p for p in phases.progress(record, None) if p["key"] == "literature")
    assert {e["key"]: e["met"] for e in row["exit"]}["screened"] is True
