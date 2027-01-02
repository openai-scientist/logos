"""The paragraphs code plans from a section's skeleton: one for each slot, one planned sentence
for each thing the record gives the slot to say, held to the rules every plan is held to."""

from dataclasses import replace
from types import SimpleNamespace

from logos_writing import patterns
from logos_writing.blueprint import Slot, framing_problems, skeleton
from logos_writing.paper import OutlineSection, SectionContracts, printable, reading_little
from logos_writing.scaffold import Scaffold
from logos_writing.settings import WritingSettings
from logos_writing.steps import contracts
from logos_writing.steps.contracts import Planner, _authors, recalls, story_recalls

from .test_blueprint import _limits_frame, _st


def _planner(frame, sk) -> Planner:
    """A planner that holds a plan to its rules, with no run behind it."""
    planner = object.__new__(Planner)
    planner.frame, planner.skeletons, planner.story = frame, {sk.section_id: sk}, {}
    planner.ctx = SimpleNamespace(settings=WritingSettings())
    return planner


def _limitations():
    frame = _limits_frame()
    ids = [k for k, s in frame.statements.items() if s.type in ("limitation", "acknowledgment")]
    sec = {
        "section_id": "limitations",
        "purpose": "Bound the claims.",
        "moves": ["scope", "design", "conditions"],
        "statements": ids,
        "exhibits": [],
        "obligations": [
            o for x in ids for o in frame.statements[x].obligations if o in frame.obligations
        ],
    }
    plan = OutlineSection.model_validate(sec)
    sk = skeleton(plan, frame)
    restated = recalls(plan, [sec], frame, [x for s in sk.slots for x in s.statements])
    restated += story_recalls("limitations", frame)
    prints = printable("limitations", ids, sec["obligations"], frame, reading_little(frame))
    return frame, sec, plan, sk, restated, prints


def test_the_limitations_code_plans_break_no_rule_of_the_plan():
    frame, sec, plan, sk, restated, prints = _limitations()
    built = Scaffold(frame, plan, sk, sec["obligations"], prints, restated).paragraphs()
    assert built is not None and len(built) == len(sk.slots)
    c = SectionContracts.model_validate(
        {"paragraphs": [{**p, "job": "x", "adds": "x"} for p in built]}
    )
    problems = _planner(frame, sk).problems(c, plan, sec, restated, sk)
    assert [p for p in problems if not _authors(p)] == []
    # Each paragraph is its slot's: the statements of one slot, and no other's.
    for p, slot in zip(c.paragraphs, sk.slots, strict=True):
        own = {x for x in p.statements if frame.statements[x].type != "conclusion"}
        assert own == set(slot.statements), p.paragraph_id
    # A sentence states two limits at most; only the last paragraph says what of the claim stands.
    types = {k: v.type for k, v in frame.statements.items()}
    for p in c.paragraphs:
        for x in p.sentences:
            assert sum(types[s] == "limitation" for s in x.statements) <= 2
    claimed = [p.paragraph_id for p in c.paragraphs if "C1" in p.statements]
    assert claimed == [c.paragraphs[-1].paragraph_id]
    assert c.paragraphs[-1].sentences[-1].role == "qualification"


def test_a_slot_code_has_no_way_to_plan_leaves_the_section_to_the_model():
    frame, sec, plan, sk, restated, prints = _limitations()
    sk.slots[0].statements.append("F1")  # a finding is no limit and no objection
    made = Scaffold(frame, plan, sk, sec["obligations"], prints, restated)
    assert made.paragraphs() is None and "limit" in made.why


def _discussion(frame, statements: list[str], recalled: list[str] = ()) -> Scaffold:
    plan = OutlineSection(
        section_id="discussion",
        purpose="Argue the answer.",
        moves=["answer"],
        statements=statements,
    )
    return Scaffold(frame, plan, SimpleNamespace(slots=[]), [], None, list(recalled))


def test_an_implication_drawn_from_the_main_point_opens_on_the_findings_it_rests_on():
    frame = _limits_frame()
    frame.statements["LIB-use-1"] = _st("LIB-use-1", "limitation")
    slot = Slot("implications", ["implications"], ["IMP1", "LIB-use-1"], together=True)
    made = _discussion(frame, ["IMP1", "LIB-use-1"]).argued(slot)
    # C1 is the main point, said only where the story places it: its finding stands for it.
    assert [(x["role"], x["statements"]) for x in made] == [
        ("topic", ["F1"]),
        ("qualification", ["LIB-use-1"]),
        ("summary", ["IMP1"]),
    ]
    assert made[0]["keys"] == []


def test_results_the_study_could_not_settle_are_said_together_then_each_is_read_once():
    frame = _limits_frame()
    for sid, target in (("ACK-F2.framing", "F2"), ("ACK-F3.framing", "F3")):
        frame.statements[sid] = _st(sid, "acknowledgment", links_from=[target])
    slot = Slot(
        "reason open",
        ["answer"],
        ["F2", "F3", "C2", "ACK-F2.framing", "ACK-F3.framing"],
        together=True,
        unsettled={"H2": ["F2"], "H4": ["F3"]},
    )
    made = _discussion(frame, slot.statements).argued(slot)
    assert [(x["role"], x["statements"]) for x in made] == [
        ("topic", ["F2", "F3"]),
        ("qualification", ["ACK-F2.framing", "ACK-F3.framing"]),
        ("qualification", ["ACK-F2.framing", "F2"]),
        ("qualification", ["ACK-F3.framing", "F3"]),
        ("summary", ["C2"]),
    ]
    sentences = [(x["role"], x["statements"], x["cites"]) for x in made]
    for ack in ("ACK-F2.framing", "ACK-F3.framing"):
        assert framing_problems("reason open", sentences, ack) == []
    # The objection is raised once for both results.
    assert patterns.same_objection_problems("discussion-2", [x["statements"] for x in made]) == []


def test_an_objection_is_raised_and_then_answered_and_one_doubt_is_raised_once():
    frame = _limits_frame()
    made = _discussion(frame, []).objections(
        ["ACK-F2.power", "ACK-F3.power", "ACK-F1.definition"], answered=True, first="topic"
    )
    assert [(x["role"], x["statements"]) for x in made] == [
        ("topic", ["ACK-F2.power", "ACK-F3.power"]),
        ("qualification", ["ACK-F2.power"]),
        ("qualification", ["ACK-F3.power"]),
        ("qualification", ["ACK-F1.definition"]),
        ("qualification", ["ACK-F1.definition"]),
    ]
    types = {k: v.type for k, v in frame.statements.items()}
    told = [(x["role"], x["statements"], x["keys"], x["cites"]) for x in made]
    assert patterns.restated_problems("discussion-4", told, types) == []


def test_comparisons_that_rest_on_one_source_sentence_report_it_once():
    frame = _limits_frame()
    for sid, span in (("CMP1", "putra2025#states.1"), ("CMP2", "putra2025#states.1")):
        frame.statements[sid] = _st(sid, "comparison", sources=["putra2025"], spans=[span])
    # One agrees and one parts: two sentences, and the second refers back without citing again.
    frame.synthesis = SimpleNamespace(
        comparisons=[
            SimpleNamespace(
                statement_id="CMP1",
                comparable=True,
                direction="same",
                relation="additional_support",
            ),
            SimpleNamespace(
                statement_id="CMP2",
                comparable=True,
                direction="other",
                relation="additional_support",
            ),
        ]
    )
    frame.bounds_of = lambda cites: "how far the two studies are alike"
    slot = Slot(
        "prior studies",
        ["comparison"],
        ["CMP1", "CMP2"],
        together=True,
        cites=["putra2025"],
        recalls=["F1"],
    )
    made = _discussion(frame, ["CMP1", "CMP2"]).comparison(slot)
    assert [(x["role"], x["statements"], x["cites"], x["spans"]) for x in made] == [
        ("topic", ["F1"], [], []),
        ("comparison", ["CMP1"], ["putra2025"], []),
        # Code's sentence on how far the two studies are alike: no statement, the one source.
        ("qualification", [], ["putra2025"], ["putra2025#states.1"]),
        ("qualification", ["CMP2"], [], []),
    ]
    sentences = [(x["role"], x["statements"], x["cites"]) for x in made]
    assert patterns.bounds_plan_problems("discussion-3", sentences, {"putra2025"}) == []


def test_a_comparison_the_authors_are_to_write_is_left_to_the_model():
    frame = _limits_frame()
    slot = Slot("prior studies", ["comparison"], ["x"], together=True, placeholder="[[…]]")
    made = _discussion(frame, [])
    assert made.comparison(slot) is None and "placeholder" in made.why


def test_what_the_record_shows_for_a_limit_stands_where_the_limit_is_said_alone():
    """Two limits stated together, then each alone: the first sentence states the threat in
    words, and each limit's values stand in the sentence that says it alone."""
    frame, sec, plan, sk, restated, prints = _limitations()
    pair = ["LIM-independence", "LIM-independence-A3"]
    slot = replace(sk.slots[0], statements=pair)
    made = Scaffold(frame, plan, sk, sec["obligations"], prints, restated).limitation(slot, False)
    assert [(s["role"], s["statements"], s["keys"]) for s in made] == [
        ("topic", pair, []),
        ("evidence", pair[:1], ["A1-course"]),
        ("evidence", pair[1:], ["A3-course"]),
    ]
    # A verdict is part of stating the limit: it stays in the sentence that states it.
    built = Scaffold(frame, plan, sk, sec["obligations"], prints, restated)
    assert built.shows("LIM-H3", ["H3.verdict"]) == []


def test_a_gap_left_to_the_authors_is_recorded_and_never_sent_back_to_the_planner(monkeypatch):
    """The planner says only what each paragraph of a code-built plan is for: a fact the record
    lacks is not its to fill, so the plan is taken on its first answer with the gap recorded."""
    frame, sec, plan, sk, restated, prints = _limitations()
    built = Scaffold(frame, plan, sk, sec["obligations"], prints, restated).paragraphs()
    gap = "moves ['design'] are made by no paragraph written without facts the record lacks"
    sent_back = []

    def ask(ctx, name, *, role, system, task, schema, check):
        words = schema(
            paragraphs=[
                {"paragraph_id": p["paragraph_id"], "job": "bounds a claim", "adds": "a limit"}
                for p in task["paragraphs"]
            ]
        )
        sent_back.append(check(words, False))
        return words, []

    monkeypatch.setattr(contracts, "ask", ask)
    planner = _planner(frame, sk)
    result, left = planner.worded(
        built, {"section": sec}, "contracts-limitations", lambda c, f: [gap]
    )
    assert sent_back == [[]] and left == [gap]
    assert [p.job for p in result.paragraphs] == ["bounds a claim"] * len(built)


def test_one_note_on_several_rechecks_is_recalled_once_in_the_discussion():
    frame = _limits_frame()
    frame.statements["F1"] = _st("F1", "finding", hypothesis_id="H1", analysis_ids=["A1"])
    frame.statements["F2"] = _st("F2", "finding", hypothesis_id="H2", analysis_ids=["A2"])
    frame.statements["R-planned"] = _st("R-planned", "note", analysis_ids=["A1", "A2"])
    made = _discussion(frame, ["F1", "F2"], ["R-planned"])
    said = [
        x["statements"]
        for sid in ("F1", "F2")
        for x in made.argued(Slot(f"reason {sid}", ["answer"], [sid], together=True))
    ]
    assert said.count(["R-planned"]) == 1
    assert said.index(["R-planned"]) < said.index(["F2"])
