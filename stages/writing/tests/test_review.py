import json

from logos_contract import Severity

from logos_writing import desk as d
from logos_writing import rubrics
from logos_writing.gates import GateResult
from logos_writing.paper import Paper
from logos_writing.steps.review import (
    BlockReview,
    _finding,
    _issue,
    as_it_stands,
    block_problems,
    decision_class,
    filled,
    named,
    part_state,
    recommendation,
    record_holds,
    route_of,
    weighted_kappa,
)
from logos_writing.steps.revision import Response, checked, front_left_out, pending

from .support.data import erp_with
from .test_desk import _frame, _paper, _pkg, _read


def _review(**kw) -> BlockReview:
    return BlockReview.model_validate({"levels": [], **kw})


def _level(criterion: str, level: int, refs=("results-1.s1",)) -> dict:
    return {"criterion": criterion, "level": level, "evidence_refs": list(refs), "reason": "r"}


KNOWN = {"results-1.s1", "results-1.s2", "results-1", "results", "A1", "C02"}


def _problems(
    out: BlockReview,
    *,
    asked=("completeness",),
    items=(),
    previous=None,
    unchanged=lambda loc: False,
    quotes=True,
    home="",
) -> list[str]:
    return block_problems(
        out,
        list(asked),
        list(items),
        previous or {},
        {"results-1", "results-1.s1", "results"},
        KNOWN,
        _read(),
        unchanged,
        quotes=quotes,
        home=home,
    )


# ---------- a reading of one part ----------
def test_every_criterion_gets_one_level_with_known_refs():
    out = _review(levels=[_level("comparison", 3, ["Z9", "A1"])])
    problems = _problems(out, asked=("completeness",))
    assert problems == ["give a level to completeness"]
    # A level no one asked for scores nothing and is dropped: sent back for it, the reviewer
    # could not take it out, as what an answer leaves out stands from the one before it (COIL's
    # cross-section audit was sent back three times over the criterion code scores).
    assert out.levels == []
    # A ref that names nothing the reviewer was given is dropped by code, not asked again.
    out = _review(levels=[_level("completeness", 3, ["Z9", "A1"])])
    assert _problems(out, asked=("completeness",)) == []
    assert out.levels[0].evidence_refs == ["A1"]
    assert not any("unknown refs" in p for p in problems)


def test_a_level_whose_only_ref_names_nothing_is_left_without_one_and_is_asked_for_it():
    out = _review(levels=[_level("completeness", 4, ["Z9"])])
    problems = _problems(out)
    assert out.levels[0].evidence_refs == []
    assert any("a level of 4 needs a ref" in p for p in problems)


def test_a_low_level_needs_an_issue_and_a_top_level_a_ref():
    low = _problems(_review(levels=[_level("completeness", 2)]))
    assert any("a level of 2 needs an issue" in p for p in low)
    top = _problems(_review(levels=[_level("completeness", 4, [])]))
    assert any("a level of 4 needs a ref" in p for p in top)


def test_an_issue_quotes_its_place_and_names_a_sentence_there():
    issue = {
        "locator": "results-1",
        "quote": "chosen on the test folds",
        "severity": "major",
        "problem_kind": "incorrect",
        "problem": "p",
        "criterion": "completeness",
        "evidence_refs": ["A1"],
    }
    # Code finds the sentence the quote stands in: it is a ref, never asked for.
    out = _review(levels=[_level("completeness", 2)], issues=[issue])
    assert _problems(out) == []
    assert out.issues[0].evidence_refs[0] == "A1" and out.issues[0].evidence_refs[1] in KNOWN
    wrong = {**issue, "quote": "chosen on the train folds", "evidence_refs": ["results-1.s1"]}
    problems = _problems(_review(levels=[_level("completeness", 2)], issues=[wrong]))
    assert any("not at results-1 word for word" in p for p in problems)
    # An issue on a missing thing has no words to quote: code sets its quote, never asks.
    missing = {**issue, "problem_kind": "missing", "evidence_refs": ["results-1.s1"]}
    out = _review(levels=[_level("completeness", 2)], issues=[missing])
    assert _problems(out) == [] and out.issues[0].quote == "absent"
    # A ref of an issue that names nothing is dropped, and the sentence it quotes stands there.
    unknown = {**issue, "evidence_refs": ["Z9"]}
    out = _review(levels=[_level("completeness", 2)], issues=[unknown])
    assert _problems(out) == []
    assert len(out.issues[0].evidence_refs) == 1 and out.issues[0].evidence_refs[0] in KNOWN


def test_a_name_is_read_for_the_id_it_means():
    ids = ["C1", "C12", "abstract", "results", "results-2", "tab:main"]
    called = {"Table 2": "tab:main", "Conclusion": "conclusion"}
    assert named("C12 One concept, one name", ids) == "C12"
    assert named("⟨tab:main⟩", ids) == "tab:main"
    assert named("Table 2", ids, called) == "tab:main"
    assert named("Table 2 (row A3)", ids, called) == "tab:main"
    assert named("abstract.s4", ids) == "abstract"
    assert named("results-2.s9", ids) == "results-2"
    # A longer number is another name, and a label whose place is not among them names nothing.
    assert named("C123", ids) is None
    assert named("Conclusion", ids, called) is None
    assert named("venue", ids) is None


def test_an_issue_stands_where_its_quote_does_and_names_a_place_of_the_part():
    issue = {
        "locator": "venue",
        "quote": "chosen on the test folds",
        "severity": "minor",
        "problem_kind": "unclear",
        "problem": "p",
    }
    out = _review(levels=[_level("completeness", 3)], issues=[issue])
    assert _problems(out) == []
    assert out.issues[0].locator == "results-1.s1"
    # What names no place at all is the part's own; what names a place of another part is asked.
    lost = _review(levels=[_level("completeness", 3)], issues=[{**issue, "quote": "absent"}])
    assert _problems(lost, home="results") == [] and lost.issues[0].locator == "results"
    other = _review(
        levels=[_level("completeness", 3)],
        issues=[{**issue, "quote": "absent", "locator": "methods-1"}],
    )
    [asked] = _problems(other, home="results")
    assert asked.startswith("issue 1: methods-1 is not a place in this part")


def test_a_long_or_broken_quote_is_cut_to_words_that_stand():
    text = " ".join(f"w{n}" for n in range(40))
    assert as_it_stands(text, [text]) == " ".join(f"w{n}" for n in range(25))
    assert as_it_stands("w0 w1 … w7 w8 w9", [text]) == "w7 w8 w9"
    assert as_it_stands("never said", [text]) == "never said"


def test_an_answer_that_came_back_gives_only_what_it_changes():
    def issue(problem, **kw):
        return {
            "locator": "results-1",
            "quote": "absent",
            "severity": "minor",
            "problem_kind": "missing",
            "problem": problem,
            **kw,
        }

    before = _review(
        levels=[_level("completeness", 2), _level("clarity", 3)],
        issues=[issue("a"), issue("b", locator="results"), issue("c", criterion="clarity")],
        checklist=[{"item": "C02", "answer": "no"}],
    )
    out = _review(levels=[_level("completeness", 3)], issues=[issue("b2", n=2)], dropped=[3])
    filled(out, before)
    assert [(lv.criterion, lv.level) for lv in out.levels] == [
        ("completeness", 3),
        ("clarity", 3),
    ]
    assert [i.problem for i in out.issues] == ["a", "b2"]
    assert [a.answer for a in out.checklist] == ["no"]
    # An answer that gives no issue changes none; one that repeats an issue does not double it.
    same = _review()
    filled(same, before)
    assert [i.problem for i in same.issues] == ["a", "b", "c"]
    again = _review(issues=[issue("a", severity="major"), issue("d", problem_kind="unclear")])
    filled(again, before)
    assert [i.problem for i in again.issues] == ["a", "b", "c", "d"]
    assert again.issues[0].severity == "major"


def test_every_listed_item_and_earlier_issue_is_answered():
    previous = {"evidence-1-results-1": {"locator": "results-1", "response": {"outcome": "fixed"}}}
    problems = _problems(
        _review(levels=[_level("completeness", 3)]), items=["C02"], previous=previous
    )
    assert "answer checklist item C02" in problems
    assert "mark the previous issue evidence-1-results-1" in problems


def test_an_issue_on_text_that_did_not_change_is_not_resolved_unless_rebutted():
    previous = {"evidence-1-results-1": {"locator": "results-1", "response": {"outcome": "fixed"}}}
    marked = _review(
        levels=[_level("completeness", 3)],
        previous=[{"issue_id": "evidence-1-results-1", "status": "resolved"}],
    )
    # Code knows the text did not change: it marks the issue, and asks nothing.
    assert _problems(marked, previous=previous, unchanged=lambda loc: True) == []
    assert marked.previous[0].status == "not_resolved"
    rebutted = {
        "evidence-1-results-1": {"locator": "results-1", "response": {"outcome": "rebutted"}}
    }
    kept = _review(
        levels=[_level("completeness", 3)],
        previous=[{"issue_id": "evidence-1-results-1", "status": "resolved"}],
    )
    assert _problems(kept, previous=rebutted, unchanged=lambda loc: True) == []
    assert kept.previous[0].status == "resolved"


def test_an_unmarked_issue_is_marked_by_code_only_where_the_text_did_not_change():
    previous = {"evidence-1-results-1": {"locator": "results-1", "response": {"outcome": "fixed"}}}
    same = _review(levels=[_level("completeness", 3)])
    assert _problems(same, previous=previous, unchanged=lambda loc: True) == []
    assert [(p.issue_id, p.status) for p in same.previous] == [
        ("evidence-1-results-1", "not_resolved")
    ]
    # Where the text changed, whether the change resolves the issue is the reviewer's to say.
    moved = _review(levels=[_level("completeness", 3)])
    assert _problems(moved, previous=previous, unchanged=lambda loc: False) == [
        "mark the previous issue evidence-1-results-1"
    ]
    # A mark on what was no issue of this part is dropped, never asked about.
    stray = _review(
        levels=[_level("completeness", 3)],
        previous=[{"issue_id": "method-1-x", "status": "resolved"}],
    )
    assert _problems(stray) == [] and stray.previous == []


# ---------- routing ----------
def _routed(**kw) -> tuple[str, dict]:
    issue = _issue("i-1", "method", "methodology", **kw)
    return route_of(issue, _frame(), _read()), issue


def test_a_fact_the_record_lacks_goes_to_the_authors_and_one_it_holds_to_the_revision():
    assert _routed(needs="record", needs_field="GAP:tuning")[0] == "author"
    route, issue = _routed(
        needs="record",
        needs_field="protocol.specification.tuning",
        locator="results-1",
        quote="absent",
    )
    assert route == "revision" and issue["needs"] == "none"
    assert "the record holds it: protocol.specification.tuning" in issue["notes"]
    assert _routed(needs="analysis")[0] == "experiment"


def test_an_issue_on_a_code_sentence_is_the_record_s_or_the_template_s():
    value, _ = _routed(
        locator="methods-2", quote="held {{split-1.n_test}} students", problem_kind="incorrect"
    )
    assert value in ("author", "system")
    wording, issue = _routed(
        locator="methods-1", quote="Features were standardized", problem_kind="unclear"
    )
    assert wording == "system" and any("template defect" in n for n in issue["notes"])


def test_without_the_cards_a_call_for_literature_is_the_authors():
    issue = _issue(
        "i-1",
        "evidence",
        "discussion",
        problem="Compare with prior studies",
        locator="discussion-1",
        quote="absent",
    )
    frame = _frame(cards=False)
    assert route_of(issue, frame, _read()) == "author"
    scores = rubrics.code_scores([], frame, [], [], {"ai_use": True, "availability": True})
    assert scores[("discussion", "literature")].not_assessable == "cards-missing"


def test_record_holds_reads_dotted_paths():
    pkg = _pkg()
    assert record_holds(pkg, "protocol.specification.tuning")
    assert record_holds(pkg, "protocol.specification.treatments[].grid")
    assert not record_holds(pkg, "protocol.specification.nothing")
    assert not record_holds(_pkg(erp_with(tuning=None)), "protocol.specification.tuning")


def test_what_the_researcher_may_decide_follows_the_kind_of_issue():
    assert decision_class(_issue("a", "code", "code", verified_by="code")) == "correctness"
    assert decision_class(_issue("b", "method", "methodology", severity="major")) == "scientific"
    assert decision_class(_issue("c", "writing", "introduction", severity="major")) == "other"
    assert decision_class(_issue("d", "writing", "introduction", evidence_refs=["C07"])) == (
        "scientific"
    )


# ---------- states and the recommendation ----------
def _part(levels: dict) -> dict:
    return {"part": "results@results", "levels": {k: {"level": v} for k, v in levels.items()}}


def test_a_part_s_state_comes_from_conditions_not_from_its_score():
    good = _part({"completeness": 3})
    assert part_state(good, [], set(), False) == "PASS"
    assert part_state(_part({"completeness": 1}), [], set(), False) == "REVISE"
    fix = _issue("a", "evidence", "results", route="revision", severity="major")
    assert part_state(good, [fix], set(), False) == "REVISE"
    owed = _issue("b", "evidence", "results", route="author", severity="major")
    assert part_state(good, [owed], set(), False) == "BLOCKED"
    assert part_state(good, [], {"values: wrong"}, False) == "CRITICAL_FAIL"
    assert part_state(good, [], set(), True) == "CRITICAL_FAIL"


def test_a_blocked_part_never_leads_to_accept():
    parts = [_part({"completeness": 3})]
    assert recommendation({"results@results": "BLOCKED"}, parts, []) == (
        "pending-author-information"
    )
    assert recommendation({"results@results": "PASS"}, parts, []) == "accept"
    fix = {**_issue("a", "evidence", "results", severity="major"), "route": "revision"}
    assert recommendation({"results@results": "REVISE"}, parts, [fix]) == "major"
    assert recommendation({"results@results": "CRITICAL_FAIL"}, parts, []) == ("reject-and-rewrite")


def test_a_critical_issue_is_blocking_on_the_wire():
    finding = _finding(_issue("a", "code", "code", severity="critical", problem="p"))
    assert finding.severity == Severity.blocking


def test_the_two_readings_agreement_is_measured():
    assert weighted_kappa([(3, 3), (2, 2), (4, 4)]) == 1.0
    assert weighted_kappa([(3, 3)]) is None
    assert weighted_kappa([(0, 4), (4, 0), (2, 2)]) < 0.6


# ---------- what code scores ----------
def _gate(name: str, problems=(), status=None) -> GateResult:
    return GateResult(
        name,
        name,
        "fatal",
        status or ("failed" if problems else "passed"),
        "system",
        None,
        list(problems),
    )


def test_a_partial_check_never_reaches_four():
    gates = [_gate("values"), _gate("said_once"), _gate("exhibits"), _gate("citations")]
    scores = rubrics.code_scores(gates, _frame(), [], [], {"ai_use": True, "availability": True})
    fidelity = scores[("results", "numeric_fidelity")]
    assert fidelity.partially_verified and fidelity.level == 3 and fidelity.gate_passed
    assert fidelity.unchecked == [
        "comparison words between two values match their order and verdict"
    ]
    assert scores[("references", "existence")].level == 4
    broken = rubrics.code_scores(
        [_gate("values", ["results-1.s1: a typed number"]), _gate("said_once"), _gate("exhibits")],
        _frame(),
        [],
        ["ghost2020"],
        {},
    )
    assert broken[("results", "numeric_fidelity")].level == 0
    assert broken[("references", "existence")].level == 0
    assert broken[("declarations", "truthfulness")].level == 0


# ---------- the checklist ----------
def test_items_apply_as_the_record_shows():
    pkg = _pkg()
    assert rubrics.applicability("C34", pkg)[0] == "applicable"  # students nested in courses
    assert rubrics.applicability("C32", pkg)[0] == "not_applicable"  # 39% dropouts
    doc = json.loads(erp_with(task="regression"))
    regression = d.ExperimentResultPackage.model_validate(doc)
    assert rubrics.applicability("C32", regression)[0] == "not_applicable"
    for u in doc["protocol"]["specification"]["units"]:
        u["nested_in"] = None
    flat = d.ExperimentResultPackage.model_validate(doc)
    assert rubrics.applicability("C34", flat)[0] == "unknown"


def test_code_answers_what_it_can_and_names_what_the_record_lacks():
    frame = _frame()
    answers = rubrics.code_answers(_paper(), frame, [], {}, [])
    assert answers["C07"].answer == "yes" and "training part" in answers["C07"].note
    assert answers["C05"].answer == "yes"
    silent = rubrics.code_answers(_paper(), _frame(erp_with(preprocessing=None)), [], {}, [])
    assert silent["C07"].needs_field == "protocol.specification.preprocessing"
    leak = [{"step": "scaling", "fitted_on": "the full dataset"}]
    assert (
        rubrics.code_answers(_paper(), _frame(erp_with(preprocessing=leak)), [], {}, [])[
            "C07"
        ].answer
        == "no"
    )
    without = rubrics.code_answers(_paper(), _frame(cards=False), [], {}, [])
    assert without["C08"].answer == "n/a"


def test_every_part_of_the_paper_has_its_reviewer():
    parts = rubrics.parts_of(_paper())
    blocks = [p.block for p in parts]
    assert {
        "title",
        "abstract",
        "keywords",
        "introduction",
        "research-questions",
        "related-work",
        "methodology",
        "experimental-design",
        "results",
        "discussion",
        "figures-and-tables",
        "references",
        "declarations",
    } <= set(blocks)
    assert next(p for p in parts if p.block == "results").reviewer == "evidence"
    assert next(p for p in parts if p.block == "methodology").reviewer == "method"


# ---------- the revision's answers ----------
def test_fixed_is_believed_only_when_the_text_changed():
    paper = _paper()
    issues = [{"comment_id": "a", "locator": "discussion-1"}]
    out = checked([Response(issue_id="a", outcome="fixed")], issues, paper, paper)
    assert out[0].outcome == "not_fixed" and "did not change" in out[0].note
    changed = Paper.model_validate(
        json.loads(paper.model_dump_json().replace("a large gain", "a gain"))
    )
    assert checked([Response(issue_id="a", outcome="fixed")], issues, paper, changed)[
        0
    ].outcome == ("fixed")


def test_a_finding_of_the_researcher_is_fixed_only_when_the_words_it_gives_are_there():
    paper = _paper()
    changed = Paper.model_validate(
        json.loads(paper.model_dump_json().replace("a large gain", "a gain"))
    )
    issue = {"comment_id": "a", "locator": "discussion-1", "issue": "No mechanism."}
    given = {"suggestion": "Add: “The loss came mainly from the intercept of the model.”"}
    fixed = [Response(issue_id="a", outcome="fixed")]
    (out,) = checked(fixed, [{**issue, **given, "reviewer": "researcher"}], paper, changed)
    assert out.outcome == "not_fixed" and "mainly from the intercept" in out.note
    # A reviewer's suggestion is advice: the paragraph may answer it in other words.
    (out,) = checked(fixed, [{**issue, **given, "reviewer": "style"}], paper, changed)
    assert out.outcome == "fixed"


def test_the_abstract_is_asked_again_for_the_words_the_researcher_gave_it():
    lead = "Prior studies reported that weighting can make probabilities less accurate."
    issue = {"locator": "abstract", "issue": "No reason.", "suggestion": f"Open with: “{lead}”"}
    now = {"title": "T", "abstract": "We asked whether weights help."}
    other = {"title": "T", "abstract": "Prior work raised a concern. We asked whether it holds."}
    mine = [{**issue, "reviewer": "researcher"}]
    assert "does not say it" in front_left_out(mine, now, other)[0]
    given = {"title": "T", "abstract": f"{lead} We asked whether weights help."}
    assert front_left_out(mine, now, given) == []
    assert front_left_out([{**issue, "reviewer": "style"}], now, other) == []


def test_what_the_researcher_sent_back_waits_until_a_round_has_answered_it():
    """A run paused in the middle of the revision came back to the reviewers' old issues: the
    findings were marked as taken when the step began."""
    issue = {"locator": "discussion-1", "issue": "No mechanism."}
    sent = {"issues": [issue], "contests": [], "consumed": False}
    earlier = {"round": 1, "issues": [{"locator": "results-1", "issue": "Other."}]}
    assert not pending(None, [])
    assert pending(sent, [earlier])
    assert pending({**sent, "consumed": True}, [earlier])
    assert not pending({**sent, "consumed": True}, [earlier, {"round": 2, "issues": [issue]}])
    assert not pending({"issues": [], "contests": [{}], "consumed": True}, [earlier])


# ---------- in a whole run ----------
async def test_two_readings_far_apart_go_to_an_adjudicator(tmp_path):
    from .support.author import Script
    from .test_engine import _create, _published, _start

    script = Script(split="results")
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        reports = json.loads(files["ReviewerReports.json"][1])["reports"]
        results = next(r for k, r in reports.items() if k.startswith("results@"))
        first = results["levels"]["completeness"]
        assert first["readings"]["A"]["level"] == 3 and first["readings"]["B"]["level"] == 1
        assert first["adjudicated"]["level"] == 1 and first["level"] == 1
        assert any(t["kind"] == "adjudicate" for t in script.tasks)
        card = json.loads(files["Scorecard.json"][1])
        assert card["adjudicated_share"] > 0 and card["kappa"] is not None
    finally:
        await h.stop()


async def test_each_part_is_read_twice_and_code_scored_criteria_are_never_asked(tmp_path):
    from .support.author import Script
    from .test_engine import _create, _published, _start

    script = Script()
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        rubric = [t for t in script.tasks if t["kind"] == "rubric"]
        results = [t for t in rubric if t["block"] == "results"]
        # The two readings of a part run at once, so they arrive in either order.
        assert sorted(t["pass"] for t in results[:2]) == ["A", "B"]
        assert all(
            "numeric_fidelity" not in {c["criterion"] for c in t["criteria"]} for t in results
        )
        assert "numeric_fidelity" in results[0]["code_scored"]
        assert not any(t["block"] == "declarations" for t in rubric)  # code scores it whole
        card = json.loads(files["Scorecard.json"][1])
        assert card["recommendation"] in (
            "accept",
            "minor",
            "major",
            "pending-author-information",
            "reject-and-rewrite",
        )
        assert {"C01", "C07"} <= set(card["checklist"])
    finally:
        await h.stop()


async def test_a_critical_issue_from_the_writing_reviewer_goes_to_the_specialist(tmp_path):
    from .support.author import Script
    from .test_engine import _create, _published, _start

    script = Script(writing_critical=True)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        issues = json.loads(files["IssueBacklog.json"][1])["issues"]
        raised = next(i for i in issues if i["issue"] == "The opening misstates the outcome.")
        assert raised["escalated_from"] == "writing" and raised["severity"] == "major"
        assert any(t["kind"] == "escalate" for t in script.tasks)
    finally:
        await h.stop()


async def test_a_new_issue_on_unchanged_text_is_checked_before_it_counts(tmp_path):
    from .support.author import Script
    from .test_engine import _create, _published, _start

    script = Script(review_blocking=1, late_major=True)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        issues = json.loads(files["IssueBacklog.json"][1])["issues"]
        late = next(i for i in issues if i["issue"] == "This paragraph overstates the gain.")
        assert late["late"] and late["severity"] == "minor"
        assert "late-unconfirmed" in late["notes"]
        first = next(i for i in issues if i["issue"] == "The paragraph reads as a causal claim.")
        assert first["settled"] and first["status"] == "resolved"
        # A part with nothing changed and nothing open is not read again.
        rounds = [t for t in script.tasks if t["kind"] == "rubric" and t["block"] == "title"]
        assert len(rounds) == 2  # two readings in round 1, none in round 2
    finally:
        await h.stop()


def test_only_a_model_sentence_that_says_again_what_another_says_is_a_repeat():
    from logos_writing.paper import Sentence
    from logos_writing.steps.review import repeat_problems

    paper, frame = _paper(), _frame()
    spec = "{} is boosting on groups E and S1, tuned over learning rate and max leaf nodes."
    methods = paper.sections[1].paragraphs[1]
    methods.sentences = [
        Sentence(text=spec.format("GB-E"), origin="code"),
        Sentence(text=spec.format("GB-ES1"), origin="code"),
    ]
    assert repeat_problems(paper, frame) == []
    said = "The team could weigh a first-semester ranking as decision support for January outreach."
    paper.sections[3].paragraphs[0].sentences.append(Sentence(text=said, origin="model"))
    paper.sections[3].paragraphs[0].sentences.append(Sentence(text=said, origin="model"))
    told = repeat_problems(paper, frame)
    assert told == ["discussion-1.s3: repeats discussion-1.s2; say it once"]


def test_the_reviewer_of_the_exhibits_reads_each_table_whole_with_its_number():
    from logos_writing.steps.review import View

    paper, frame = _paper(), _frame()
    paper.sections[2].paragraphs[0].sentences[0].text += " ({{tab:main}})"
    view = View(paper, frame, _read(paper))
    part = next(p for p in rubrics.parts_of(paper) if "exhibits" in p.sections)
    text = view.text(part)
    assert "⟨tab:main⟩ **Table 1.**" in text and "| Id |" in text


def test_one_comment_set_against_three_of_another_reviewer_is_one_disagreement():
    from logos_writing.steps.review import Conflict, same_disagreement

    by_id = {
        "w1": {"reviewer": "writing"},
        "w2": {"reviewer": "writing"},
        "m1": {"reviewer": "method"},
        "m2": {"reviewer": "method"},
        "m3": {"reviewer": "method"},
        "e1": {"reviewer": "evidence"},
    }
    pairs = [
        Conflict(a="m1", b="w1", point="the primary metric", stricter="a"),
        Conflict(a="m2", b="w1", point="the primary metric, again", stricter="a"),
        Conflict(a="w1", b="m3", point="the primary metric, a third time", stricter="b"),
        # Another reviewer against the same comment, and another comment of the same pair of
        # reviewers on another point, are disagreements of their own.
        Conflict(a="e1", b="w1", point="the sources", stricter="a"),
        Conflict(a="m1", b="w2", point="the tense", stricter="b"),
    ]
    groups = same_disagreement(pairs, by_id)
    assert [[c.point for c in g] for g in groups] == [
        ["the primary metric", "the primary metric, again", "the primary metric, a third time"],
        ["the sources"],
        ["the tense"],
    ]


def test_a_quote_copied_with_a_word_changed_is_the_run_of_its_words_that_stands():
    """COIL run 7: a part of the review was read again for one word of a quote, 27 seconds."""
    text = "The unweighted model had a lower Brier score than the weighted model on sealed rows."
    quote = "unweighted model had a lower Brier score than the balanced model"
    assert as_it_stands(quote, [text]) == "unweighted model had a lower Brier score than the"
    # Too few of its words stand together: the quote is not of this text, and goes back.
    assert as_it_stands("the weighted approach did worse than others", [text]) == (
        "the weighted approach did worse than others"
    )
