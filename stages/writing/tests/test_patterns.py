from logos_writing import patterns
from logos_writing.patterns import outside_target, paragraph_problems, patchwork_problems


def test_a_paragraph_takes_its_patterns_required_slots_in_order():
    # A hypothesis answered in Results: its finding, then the numbers.
    assert paragraph_problems("results", "results-3", "PP10", ["topic", "evidence"]) == []
    told = paragraph_problems("results", "results-3", "PP10", ["topic", "qualification"])
    assert told == ["paragraph results-3: its pattern PP10 needs an evidence sentence"]
    # A limit opens on the threat; what remains of the claim is said only when there is more to say.
    assert paragraph_problems("limitations", "limitations-1", "PP13", ["evidence", "qualification"])
    assert paragraph_problems("limitations", "limitations-1", "PP13", ["topic", "evidence"]) == []
    # The Introduction closes on the main point, or on a launching point when the paper builds
    # to it; without a main point in the story, no paragraph can state one.
    assert paragraph_problems("introduction", "introduction-3", "PP03", ["topic", "launch"]) == []
    assert paragraph_problems("introduction", "introduction-3", "PP03", ["topic", "method"])
    assert (
        paragraph_problems(
            "introduction", "introduction-3", "PP03", ["topic", "method"], point=False
        )
        == []
    )


def test_one_sentence_is_a_paragraph_only_as_a_declared_exception_code_can_confirm():
    alone = paragraph_problems("discussion", "discussion-1", "PP12", ["topic"])
    assert alone and "one sentence does not develop a point" in alone[0]
    # Declaring an exception the sentence does not bear out changes nothing.
    assert paragraph_problems("discussion", "discussion-1", "PP12", ["topic"], "transition")
    assert paragraph_problems("methods", "methods-4", "PP06", ["method"], "enumeration") == []
    assert paragraph_problems("results", "results-2", "PP01", ["transition"], "transition") == []
    assert paragraph_problems("discussion", "discussion-2", "PP12", ["topic"], "declaration")


def test_a_paper_holds_few_paragraphs_outside_three_to_seven_sentences():
    counts = {f"p{i}": 4 for i in range(10)}
    assert outside_target(counts) == []
    assert outside_target({**counts, "p0": 2}) == []  # one in ten is within the share
    told = outside_target({**counts, "p0": 2, "p1": 8})
    assert told == [
        "p0: 2 sentences; a body paragraph develops its point in 3-7",
        "p1: 8 sentences; a body paragraph develops its point in 3-7",
    ]


def test_a_planned_sentence_says_a_statement_a_value_or_a_source():
    bare = patterns.bare_problems(
        "results-2",
        [
            ("topic", ["F1"], [], []),
            ("evidence", [], ["A1", "A1.ci"], []),
            ("summary", [], ["tab:main"], []),  # a pointer alone: nothing to say
            ("qualification", [], [], []),
        ],
    )
    assert [p.split(":")[0] for p in bare] == ["paragraph results-2.s3", "paragraph results-2.s4"]
    # A transition, a figure with the finding it shows, a cited source and the authors'
    # paragraph pass.
    assert not patterns.bare_problems(
        "results-5",
        [
            ("evidence", ["N-A4"], ["fig:fig3"], []),
            ("transition", [], [], []),
            ("summary", [], [], ["a"]),
        ],
    )
    # An evidence sentence that only points at a table says nothing: v118's "The main comparison
    # shows the interval includes zero (Table 2)", planned as ['tab:main'] alone, after the
    # sentence that had printed the result.
    (told,) = patterns.bare_problems(
        "results-4", [("topic", ["F3"], ["A3", "A3.ci"], []), ("evidence", [], ["tab:main"], [])]
    )
    assert told.startswith("paragraph results-4.s2: the evidence sentence carries no statement")
    assert not patterns.bare_problems(
        "discussion-3", [("topic", [], [], []), ("placeholder", [], [], [])]
    )


def test_a_summary_that_only_points_at_the_table_for_what_was_said_is_flagged():
    # v93: four Results paragraphs ended "… are reported with the other planned comparisons
    # (Table 2)", a sentence that only pointed at the table the core sentence already named.
    sentences = [
        ("topic", ["F1"], [], []),
        ("evidence", ["F1"], ["A1", "A1.ci", "tab:main"], []),
        ("summary", ["F1"], ["tab:main"], []),
    ]
    found = patterns.bare_problems("results-2", sentences)
    assert len(found) == 1 and found[0].startswith("paragraph results-2.s3: the summary only")
    # A summary that carries what the finding adds up to says something.
    adds = [*sentences[:2], ("summary", ["C1"], ["tab:main"], [])]
    assert patterns.bare_problems("results-2", adds) == []


def test_a_paragraph_states_a_claim_once_and_may_close_on_it_only_after_leading_with_it():
    claims = {"C1", "IMP1"}
    # v93: the Discussion's answer was said in the topic, the qualification and a summary.
    twice = [("topic", ["C1"]), ("summary", ["C1"]), ("qualification", ["C1"])]
    found = patterns.claimed_twice_problems("discussion-1", twice, claims)
    assert found and found[0].startswith("paragraph discussion-1.s2: C1 is stated at s1")
    # A qualification carries the claim it bounds; the implication closes the paragraph that
    # led with it, within the bounds it set.
    closes = [("topic", ["IMP1"]), ("qualification", ["IMP1"]), ("summary", ["IMP1"])]
    assert patterns.claimed_twice_problems("discussion-7", closes, claims) == []


def test_a_review_of_prior_studies_groups_them_by_what_they_share():
    alone = patchwork_problems("paragraph i-2", [["a"], ["b"], ["c"], []])
    assert alone and "3 sentences each cite one study" in alone[0]
    assert patchwork_problems("paragraph i-2", [["a", "b"], ["c"], []]) == []
    # Two studies can each have their sentence: there is nothing yet to group.
    assert patchwork_problems("paragraph i-2", [["a"], ["b"]]) == []


def test_a_sentence_that_carries_only_what_came_before_is_said_again():
    types = {"LIM-ceiling": "limitation", "C1": "conclusion", "ACK-1": "acknowledgment"}
    # The same limit in every sentence: the writer can only say it again.
    again = [
        ("topic", ["LIM-ceiling"], ["N-ceiling"], []),
        ("evidence", ["LIM-ceiling"], [], []),
        ("qualification", ["LIM-ceiling"], [], []),
    ]
    found = patterns.restated_problems("limitations-2", again, types)
    assert [p.split(":")[0] for p in found] == [
        "paragraph limitations-2.s2",
        "paragraph limitations-2.s3",
    ]
    # Each sentence brings a value, a claim or a source the paragraph has not given yet.
    grown = [
        ("topic", ["LIM-ceiling"], [], []),
        ("evidence", ["LIM-ceiling"], ["N-ceiling"], []),
        ("qualification", ["C1"], [], []),
        ("evidence", ["LIM-ceiling"], [], ["kemper2020"]),
    ]
    assert patterns.restated_problems("limitations-2", grown, types) == []
    # An exhibit named again is nothing new; a sentence of a bare role is not held to it.
    shown = [("topic", ["C1"], ["tab:main"], []), ("evidence", ["C1"], ["tab:main"], [])]
    assert patterns.restated_problems("discussion-1", shown, types)
    bare = [("topic", ["C1"], [], []), ("transition", ["C1"], [], [])]
    assert patterns.restated_problems("discussion-1", bare, types) == []
    # An objection and the paper's answer both carry the acknowledgment; a third sentence does not.
    ack = [("topic", ["ACK-1"], [], []), ("summary", ["ACK-1"], [], [])]
    assert patterns.restated_problems("discussion-4", ack, types) == []
    thrice = [*ack, ("qualification", ["ACK-1"], [], [])]
    assert patterns.restated_problems("discussion-4", thrice, types)[0].startswith(
        "paragraph discussion-4.s3"
    )
    # The sentence that bounds a comparison cites its one source again, and code writes how far
    # that study is like this one: it says something of its own (v138's discussion-4.s3 was
    # held to say it again, so the paragraph lost its third sentence).
    compared = [
        ("topic", ["F1"], [], []),
        ("evidence", ["CMP1"], [], ["caldwell2015"]),
        ("qualification", [], [], ["caldwell2015"]),
    ]
    assert patterns.restated_problems("discussion-4", compared, {"CMP1": "comparison"})
    assert (
        patterns.restated_problems("discussion-4", compared, {"CMP1": "comparison"}, written={3})
        == []
    )
    # A finding the study could not settle is its result, then what that result means; any
    # other finding said twice is said again.
    read = [("topic", ["F2"], [], []), ("qualification", ["F2"], [], [])]
    assert patterns.restated_problems("discussion-2", read, {"F2": "finding"})
    assert patterns.restated_problems("discussion-2", read, {"F2": "interpreted"}) == []


def test_a_group_stated_together_may_be_taken_up_one_member_at_a_time():
    types = {"LIM-H3": "limitation", "LIM-H5": "limitation", "LIM-H6": "limitation"}
    every = ["LIM-H3", "LIM-H5", "LIM-H6"]
    parts = [
        ("topic", every, [], []),
        ("evidence", ["LIM-H3"], [], []),
        ("evidence", ["LIM-H5"], [], []),
        ("evidence", ["LIM-H6"], [], []),
    ]
    assert patterns.restated_problems("limitations-6", parts, types) == []
    # A member taken up twice, or the group summed up again, says it again.
    twice = [*parts, ("evidence", ["LIM-H3"], [], [])]
    assert patterns.restated_problems("limitations-6", twice, types)[0].startswith(
        "paragraph limitations-6.s5"
    )
    again = [*parts, ("summary", every, [], [])]
    assert patterns.restated_problems("limitations-6", again, types)[0].startswith(
        "paragraph limitations-6.s5"
    )


def test_a_paragraph_plan_says_each_hypothesis_once():
    from logos_writing.steps.contracts import _family

    hypothesis_of = {"F1": "H1", "H4": "H4", "LIM-H4": "H4"}
    # The Conclusion's plan: the claim, then a deferred hypothesis as a limit, then the same
    # hypothesis as research left open, then the significance.
    planned = [["C1"], ["LIM-H4"], ["H4"], ["IMP1"]]
    (told,) = patterns.hypothesis_twice_problems("conclusion-1", planned, hypothesis_of)
    assert told.startswith("paragraph conclusion-1.s3: H4 and LIM-H4 (s2) are both of H4")
    # It is scored at P4 as a hard rule of its own.
    assert _family(told) == "hypothesis-once"
    # Said in one sentence, or once, it is said once; a claim and its own finding are not two
    # statements of one hypothesis.
    joined = [["C1"], ["LIM-H4", "H4"], ["IMP1"]]
    assert patterns.hypothesis_twice_problems("conclusion-1", joined, hypothesis_of) == []
    read = [["C1"], ["F1"], ["F1"]]
    assert patterns.hypothesis_twice_problems("discussion-1", read, hypothesis_of) == []


def test_a_body_paragraph_is_planned_with_three_sentences_or_joined():
    # v117 and v118 planned 12 of 22 and 12 of 21 paragraphs with two sentences, and the writers
    # copied the count.
    short = paragraph_problems("results", "results-4", "PP10", ["topic", "evidence"], least=3)
    assert short and "2 sentences do not develop a point" in short[0]
    assert "never words about the paper" in short[0]
    # A paragraph the record gives two sentences, which code could join with no other, is
    # planned with what it has.
    assert paragraph_problems("results", "results-4", "PP10", ["topic", "evidence"], least=2) == []
    assert (
        paragraph_problems(
            "results", "results-4", "PP10", ["topic", "evidence", "evidence"], least=3
        )
        == []
    )
    # A declared single sentence is its own exception.
    assert (
        paragraph_problems("results", "results-2", "PP01", ["transition"], "transition", least=3)
        == []
    )


def test_a_sentence_of_no_statement_that_prints_only_what_was_printed_says_it_again():
    # v118's results-4.s2 was planned as a pointer at the main table after the sentence that had
    # printed the result: it could only say the result again, and the writer padded it out.
    told = patterns.restated_problems(
        "results-4",
        [("topic", ["F3"], ["A3", "A3.ci"], []), ("evidence", [], ["A3.ci", "tab:main"], [])],
        {"F3": "finding"},
    )
    assert told and told[0].startswith("paragraph results-4.s2: it carries only what")
    # A value not printed yet is something new.
    assert not patterns.restated_problems(
        "results-4",
        [("topic", ["F3"], ["A3", "A3.ci"], []), ("evidence", [], ["A3-course"], [])],
        {"F3": "finding"},
    )
    # The Conclusion closes on its main point said again for its question.
    assert not patterns.restated_problems(
        "conclusion-1",
        [
            ("point", ["C1"], ["A1"], []),
            ("further_research", ["H3"], [], []),
            ("summary", ["C1"], [], []),
        ],
        {"C1": "conclusion", "H3": "hypothesis"},
        closes_on="C1",
    )


def test_a_sentence_that_rests_on_source_sentences_not_used_yet_says_something_new():
    # v119's introduction-2.s3 said how the cited studies differ, citing studies already cited:
    # told it said them again, the planner could not mend it in two rounds. What makes it new is
    # the studies' sentences it rests on.
    sentences = [
        ("topic", [], [], ["ergulaydn2023", "rochas2023", "ergulaydn2023#a.1"]),
        ("evidence", [], [], ["xin2026", "xin2026#a.2"]),
    ]
    again = ("qualification", [], [], ["ergulaydn2023", "xin2026", "ergulaydn2023#a.1"])
    assert patterns.restated_problems("introduction-2", [*sentences, again], {})
    new = ("qualification", [], [], ["ergulaydn2023", "xin2026", "ergulaydn2023#a.3"])
    assert patterns.restated_problems("introduction-2", [*sentences, new], {}) == []


def test_a_comparison_with_a_prior_study_is_planned_in_one_sentence():
    planned = [
        (["CMP1"], ["andika2025"]),  # the source's result beside this study's
        (["CMP1"], ["andika2025"]),  # the same source's finding said again, then "however …"
    ]
    out = patterns.compared_twice_problems("discussion-3", planned, {"CMP1"})
    assert out and out[0].startswith("paragraph discussion-3.s2: CMP1 is planned at s1 already")
    two_sources = [(["CMP1"], ["andika2025"]), (["CMP1"], ["martins2023"])]
    assert patterns.compared_twice_problems("discussion-3", two_sources, {"CMP1"}) == []


def test_the_discussion_prints_no_part_of_a_difference_and_no_deferred_verdict():
    keys = [["A2", "A2.hi"], ["A2-below", "A2-above"], ["A4-171", "H5.verdict"]]
    out = patterns.discussed_values_problems(
        "discussion", "discussion-2", keys, {"A2-below", "A2-above"}, {"H5"}
    )
    assert [x.split(":")[0] for x in out] == [
        "paragraph discussion-2.s2",
        "paragraph discussion-2.s3",
    ]
    assert "are the parts of a difference the Results report" in out[0]
    assert "H5.verdict is the verdict of a hypothesis the study deferred" in out[1]
    # The Results print the parts; the Limitations say what was deferred.
    assert (
        patterns.discussed_values_problems("results", "results-3", keys, {"A2-below"}, {"H5"}) == []
    )


def test_two_limits_of_one_assumption_are_planned_in_one_sentence():
    assumption = {"LIM-a1": "students are independent", "LIM-a3": "students are independent"}
    apart = [["LIM-a1"], ["LIM-a1"], ["LIM-a3"]]  # the limit, its check, the other limit alone
    out = patterns.one_assumption_problems("limitations-1", apart, assumption)
    assert out == [
        "paragraph limitations-1.s3: LIM-a3 limits by the same assumption as LIM-a1 (s1); plan "
        "both in one sentence, the assumption once and each check's result beside it"
    ]
    together = [["LIM-a1", "LIM-a3"], ["LIM-a1"]]
    assert patterns.one_assumption_problems("limitations-1", together, assumption) == []


def test_the_qualification_of_a_comparison_code_bounds_carries_no_statement_and_one_source():
    from logos_writing.patterns import bounds_plan_problems

    good = [("comparison", ["CMP1"], ["andika"]), ("qualification", [], ["andika"])]
    assert bounds_plan_problems("discussion-3", good, {"andika"}) == []
    # As planned in two stored runs: the comparison's statement again, or a second source.
    again = [("comparison", ["CMP1"], ["andika"]), ("qualification", ["CMP1"], ["andika"])]
    two = [("comparison", ["CMP1"], ["andika"]), ("qualification", [], ["andika", "martins"])]
    assert bounds_plan_problems("discussion-3", again, {"andika"})
    assert bounds_plan_problems("discussion-3", two, {"andika"})
    # A source code does not bound is the writer's to qualify.
    assert bounds_plan_problems("discussion-3", again, set()) == []


def test_the_limits_of_the_hypotheses_put_off_are_said_once_together():
    from logos_writing.patterns import deferred_again_problems

    put_off = {"LIM-H3", "LIM-H5", "LIM-H6"}
    once = [["LIM-H3", "LIM-H5", "LIM-H6"], ["C1"]]
    assert deferred_again_problems("limitations-3", once, put_off) == []
    # As stored runs planned it: all three, then each again to give why it was put off, which
    # Methods says.
    parts = [["LIM-H3", "LIM-H5", "LIM-H6"], ["LIM-H5"], ["LIM-H6"], ["C1"]]
    told = deferred_again_problems("limitations-3", parts, put_off)
    assert [x.split(":")[0] for x in told] == [
        "paragraph limitations-3.s2",
        "paragraph limitations-3.s3",
    ]
    # Other limits keep the point-then-parts shape.
    assert deferred_again_problems("limitations-1", [["L1", "L2"], ["L1"]], put_off) == []


def test_one_objection_against_two_results_is_raised_once_then_each_is_answered():
    from logos_writing.patterns import same_objection_problems

    twice = [
        ["ACK-F2.framing"],
        ["ACK-F2.framing", "F2"],
        ["ACK-F3.framing"],
        ["ACK-F3.framing", "F3"],
    ]
    assert same_objection_problems("discussion-2", twice)
    once = [
        ["ACK-F2.framing", "ACK-F3.framing"],
        ["ACK-F2.framing", "F2"],
        ["ACK-F3.framing", "F3"],
    ]
    assert same_objection_problems("discussion-2", once) == []
    # Two different objections are two things to raise.
    other = [["ACK-F2.framing"], ["ACK-F2.framing", "F2"], ["ACK-F3.power"], ["ACK-F3.power", "F3"]]
    assert same_objection_problems("discussion-2", other) == []
