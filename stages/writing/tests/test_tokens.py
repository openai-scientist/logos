import pytest
from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.exhibits import shown
from logos_writing.paper import typed_numbers
from logos_writing.tokens import (
    denominator_problems,
    exhibit_place_problems,
    mend_marks,
    noun_repeat_problems,
    pointer_problems,
    render,
    render_value,
    scale_problems,
    share_form_problems,
    token_problems,
    typed_number_problems,
    value_list_problems,
)

from .support.data import erp_bytes

EVIDENCE = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
LEDGER = EVIDENCE.ledger
TYPED = typed_numbers(EVIDENCE)


def test_render_prints_values_figures_and_citations():
    text = "The gain was {{A1}} {{A1.ci}} ({{fig:fig2}}), {{A5|pct}} of flags [@kapoor2023; @x]."
    out = render(text, LEDGER, {"fig:fig2": "Figure 1"}, lambda keys: "(" + ", ".join(keys) + ")")
    assert out == "The gain was +0.111 [0.092, 0.129] (Figure 1), 22.4% of flags (kapoor2023, x)."


def test_token_problems_name_unknown_keys_formats_and_sources():
    text = "{{A9}} {{A1|bold}} {{H1.verdict|pct}} {{fig:nope}} [@kapoor2023; @ghost]"
    problems = token_problems(text, LEDGER, {}, ["kapoor2023"])
    assert problems == [
        "{{A9}} is not a ledger key",
        "{{A1|bold}} uses an unknown format; use one of ('pct', 'd1', 'd2', 'd3', 'd4', 'int', "
        "'signed')",
        "{{H1.verdict|pct}}: a verdict takes no format",
        "{{fig:nope}} names no figure or table of this paper",
        "cites sources outside the verified reference list: ghost",
    ]


def test_typed_results_are_caught_and_names_years_and_list_sizes_pass():
    text = (
        "Course 171 and the Recall at 20% flagged metric over five splits and three planned "
        "hypotheses with a 95% interval (Table 2, 2022); the gain was 0.111 with 885 students "
        "in four of the five splits, and {{A1}} or 0.111 beside it."
    )
    assert typed_number_problems(text, LEDGER, TYPED) == ["885", "four"]
    assert typed_number_problems("The gain was 0.111.", LEDGER, TYPED) == ["0.111"]


def test_a_small_number_that_counts_no_known_list_is_typed_result():
    assert typed_number_problems("Seven courses failed.", LEDGER, TYPED) == ["Seven"]
    assert typed_number_problems("The eleven courses differ.", LEDGER, TYPED) == []
    assert typed_number_problems("One possible reason is the data.", LEDGER, TYPED) == []


def test_a_count_prints_with_its_noun_and_never_reads_as_an_id():
    # Counted over the runs of the five splits, the count says so: a total over the test sets,
    # never the size of one.
    assert render_value(LEDGER["A4-171.n"], None) == "34 dropouts across the 5 test sets"
    assert render_value(LEDGER["runs.failed"], None) == "no failed runs"
    problems = token_problems("Recall was lowest in course {{A4-171.n}}.", LEDGER, {}, [])
    assert problems == [
        "{{A4-171.n}} prints a count (34 dropouts across the 5 test sets), not the course id; "
        "type the course's own name as the package gives it"
    ]
    assert token_problems("It held {{A4-171.n}} dropouts.", LEDGER, {}, []) == [
        "{{A4-171.n}} already prints its noun (“34 dropouts across the 5 test sets”); do not name "
        "what it counts again "
        "after it (“dropouts”)"
    ]
    for text in (
        "It covered {{UCI-697.courses}} courses.",
        "Of these, {{UCI-697.dropouts}} were dropouts.",
        "The file labels {{UCI-697.classes.Enrolled}} records Enrolled.",
    ):
        assert token_problems(text, LEDGER, {}, []), text
    assert render_value(LEDGER["UCI-697.classes.Graduate"], None) == "2,209 Graduate rows"
    assert render_value(LEDGER["split-1.test_dropouts"], None) == "284 dropouts in the test set"
    assert render_value(LEDGER["split-1.median_admission"], None) == "126.7"
    assert token_problems("{{A4-171.n|pct}} flagged.", LEDGER, {}, []) == [
        "{{A4-171.n|pct}}: only a share prints as a percentage; write {{A4-171.n}}"
    ]


def test_hypotheses_with_the_same_verdict_are_named_together():
    text = "H3, H5 and H6 were {{H3.verdict}}, {{H5.verdict}} and {{H6.verdict}}."
    assert token_problems(text, LEDGER, {}, []) == [
        "H3, H5, H6 are all deferred: name them together once, as in “H3, H5 and H6 were "
        "{{H3.verdict}}”"
    ]
    assert token_problems("H3, H5 and H6 were {{H3.verdict}}.", LEDGER, {}, []) == []


def test_a_value_prints_on_one_scale_in_the_whole_paper():
    texts = [("results-1", "{{A5|pct}} of flags"), ("limits-1", "a share of {{A5}}")]
    assert scale_problems(texts) == [
        "results-1: {{A5}} prints both as a percentage and as a fraction in the paper; print it "
        "one way everywhere"
    ]


def test_a_pointer_next_to_values_points_at_an_exhibit_that_shows_them():
    exhibits = shown(EVIDENCE)
    assert pointer_problems("A5 covered {{A5|pct}} ({{tab:main}}).", exhibits)[0].startswith(
        "{{tab:main}} is named, but it shows none of the values the sentence prints"
    )
    assert pointer_problems("The gain was {{A1}} ({{tab:main}}).", exhibits) == []
    assert pointer_problems("Course recall ranged widely ({{fig:fig3}}).", exhibits) == []


def test_a_difference_prints_on_the_scale_of_the_tables_and_a_verdict_is_said_once():
    text = (
        "GB-ES1 gained {{A1|pct}} percentage points {{A1.lo|pct}}; "
        "H1 was supported ({{H1.verdict}})."
    )
    assert token_problems(text, LEDGER, {}, []) == [
        "{{A1|pct}}: an estimate, its interval and their ends print as in the tables; write "
        "{{A1}} without |pct",
        "{{A1.lo|pct}}: an estimate, its interval and their ends print as in the tables; write "
        "{{A1.lo}} without |pct",
        "{{H1.verdict}} prints “supported”; do not type the verdict word again: let the mark "
        "say it where the word stands (“was {{H1.verdict}}”, never “was supported … "
        "({{H1.verdict}})”)",
        "“percentage points”: values print on the scale of the tables; drop it",
    ]
    assert token_problems("{{A5|pct}} of flags; H1 was {{H1.verdict}}.", LEDGER, {}, []) == []


def test_a_comparison_a_deviation_reran_says_which_run_decides_its_verdict():
    assert LEDGER["A1"].label.startswith("GB-ES1 − GB-E, as run with native categories")
    assert "the rerun as planned with one-hot categories is D1.A1" in LEDGER["A1"].label


def test_the_n_of_a_share_is_what_it_is_taken_over_not_what_has_the_property():
    ledger = LEDGER
    wrong = "{{A5.n}} had no first-semester evaluation; the share was {{A5|pct}}."
    assert denominator_problems(wrong, ledger)
    for right in (
        "{{A5|pct}} of {{A5.n}} had sat no first-semester evaluation.",
        "Among the {{A5.n}}, {{A5|pct}} had no recorded evaluation.",
        "The share was {{A5|pct}} ({{A5.n}}).",
        "Recall was {{A4-171|pct}} in Course 171, based on {{A4-171.n}}.",
    ):
        assert denominator_problems(right, ledger) == [], right


def test_a_count_prints_its_noun_so_the_noun_is_not_written_again_beside_it():
    twice = "Of the flagged dropouts, {{A5|pct}} of {{A5.n}} had sat no evaluation."
    assert noun_repeat_problems(twice, LEDGER)[0].endswith("write “{{A5}} of {{A5.n}} …”")
    once = "{{A5|pct}} of {{A5.n}} sat no evaluation; these dropouts were flagged in January."
    assert noun_repeat_problems(once, LEDGER) == []
    # Run v83: the sentence before names what the next one counts.
    before = (
        "It reports the share of flagged dropouts with no first-semester evaluation. That share "
        "is {{A5}} of {{A5.n}}."
    )
    assert noun_repeat_problems(before, LEDGER) == []
    # a one-word noun recurs for good reasons
    course = "Recall was {{A4-171|pct}} among dropouts in Course 171 ({{A4-171.n}})."
    assert noun_repeat_problems(course, LEDGER) == []


def test_a_sentence_prints_at_most_four_values_and_a_table_holds_the_rest():
    means = " ".join(
        f"{{{{mean-{t}-{m}}}}}" for t in ("LR-E", "GB-E", "GB-ES1") for m in ("auroc", "brier")
    )
    assert value_list_problems(f"Means were {means}.", LEDGER)
    # an estimate and its interval are one value
    pairs = "H2 gave {{A2}} {{A2.ci}}, H4 {{A3}} {{A3.ci}}, H1 {{A1}} {{A1.ci}} ({{A1.lo}})."
    assert value_list_problems(pairs, LEDGER) == []
    # counts and verdicts are not values a reader compares
    counted = "{{A4-171|pct}} of {{A4-171.n}}; H1 was {{H1.verdict}}, H2 {{H2.verdict}}."
    assert value_list_problems(counted, LEDGER) == []


def test_a_figure_or_table_is_pointed_at_never_put_where_a_value_goes():
    assert exhibit_place_problems("Mean recall was {{fig:fig1}}.")
    assert exhibit_place_problems("Recall reached {{tab:models}}.")
    assert exhibit_place_problems("Recall was {{A1}} ({{fig:fig1}}).") == []
    assert exhibit_place_problems("The comparisons are shown in {{fig:fig1}}.") == []
    assert exhibit_place_problems("{{tab:models}} lists the means.") == []


def test_a_broken_mark_is_reported_never_printed_as_braces():
    told = token_problems("Mean recall was {{A1}} ({{tab:models}).", LEDGER, {}, [])
    assert any("broken mark" in p for p in told)
    assert not any("broken mark" in p for p in token_problems("It was {{A1}}.", LEDGER, {}, []))
    assert not any(
        "broken mark" in p
        for p in token_problems(r"With $\frac{a}{b}$ it was {{A1}}.", LEDGER, {}, [])
    )


def test_a_share_right_before_its_n_prints_as_a_percentage_not_a_fraction():
    # v92: "0.224 of 720 flagged dropouts had sat no first-semester evaluation" reads as a count.
    wrong = "In the exploratory count, {{A5}} of {{A5.n}} had sat no first-semester evaluation."
    found = share_form_problems(wrong, LEDGER)
    assert found and "{{A5|pct}} of {{A5.n}}" in found[0]
    for right in (
        "{{A5|pct}} of {{A5.n}} had sat no first-semester evaluation.",
        "Among {{A5.n}}, the share with no evaluation was {{A5}}.",
        "The share was {{A5}} ({{A5.n}}).",
    ):
        assert share_form_problems(right, LEDGER) == [], right


def test_two_counts_of_one_noun_as_a_range_print_the_noun_once():
    lo, hi = LEDGER["A1.cases.lo"], LEDGER["A1.cases.hi"]
    out = render("(range {{A1.cases.lo}}–{{A1.cases.hi}})", LEDGER, {}, lambda keys: "")
    assert out == f"(range {round(lo.value)}–{round(hi.value)} {hi.noun})"
    # Values of other kinds keep their form.
    assert render("{{A1}} to {{A3}}", LEDGER, {}, lambda keys: "") == "+0.111 to +0.004"


def test_two_marks_joined_by_and_that_print_the_same_words_are_said_once():
    from logos_writing.tokens import render_value, twin_word_problems

    # The fixture's H2 and H4 share a verdict; H1 has another.
    same = render_value(LEDGER["H2.verdict"], None)
    assert (
        same == render_value(LEDGER["H4.verdict"], None) != render_value(LEDGER["H1.verdict"], None)
    )
    twice = twin_word_problems("H2 and H4 were {{H2.verdict}} and {{H4.verdict}}.", LEDGER)
    assert len(twice) == 1 and f"“{same} and {same}”" in twice[0]
    assert twin_word_problems("They were {{H2.verdict}}, and {{H4.verdict}}.", LEDGER)
    # Different words, or the marks not joined by "and", read as written.
    assert twin_word_problems("H1 was {{H1.verdict}} and H2 was {{H2.verdict}}.", LEDGER) == []
    assert twin_word_problems("They were {{H1.verdict}} and {{H2.verdict}}.", LEDGER) == []
    assert twin_word_problems("{{H2.verdict}} for one, but {{H4.verdict}} here.", LEDGER) == []
    # Two equal counts are two facts, never one word said twice.
    counts = "Each split tests {{split-1.n_test}} and {{split-2.n_test}}."
    assert render_value(LEDGER["split-1.n_test"], None) == render_value(
        LEDGER["split-2.n_test"], None
    )
    assert twin_word_problems(counts, LEDGER) == []


def test_a_second_counted_noun_right_after_a_count_is_found():
    """v140's abstract: "3,630 records students". The mark prints what it counts; another thing
    the record counts typed right after it reads as two nouns in a row."""
    from logos_writing.evidence import Entry
    from logos_writing.tokens import count_problems

    ledger = {
        "rows": Entry("rows", 3630, "count", "records analysed", "data", noun="records"),
        "people": Entry("people", 726, "count", "students tested", "data", noun="test students"),
    }
    (told,) = count_problems("We analysed {{rows}} students at one site.", ledger)
    assert "“3,630 records”" in told and "“students”" in told
    # After a preposition, or with a word the record does not count, the sentence reads right.
    assert count_problems("We analysed {{rows}} of students at one site.", ledger) == []
    assert count_problems("We analysed {{rows}} from one site.", ledger) == []


def test_a_word_of_a_several_word_noun_typed_again_in_the_clause_is_found():
    """A free Limitations printed "5 runs per condition were evaluated per condition, and 2
    inconclusive tests planned comparisons were inconclusive": the mark prints a noun of several
    words, and one of them typed again later in the same clause says it twice."""
    from logos_writing.evidence import Entry
    from logos_writing.tokens import count_problems

    ledger = {
        "runs": Entry("runs", 5, "count", "runs", "signals", noun="runs per condition"),
        "open": Entry("open", 2, "count", "tests", "signals", noun="inconclusive tests"),
        "rows": Entry("rows", 3630, "count", "records analysed", "data", noun="records"),
    }
    told = count_problems(
        "Only {{runs}} were evaluated per condition, and {{open}} planned comparisons were "
        "inconclusive.",
        ledger,
    )
    assert len(told) == 2
    assert "“5 runs per condition”" in told[0] and "“condition”" in told[0]
    assert "“2 inconclusive tests”" in told[1] and "“inconclusive”" in told[1]
    # Said once, the sentence passes; so does the word in the next clause, and a noun of one
    # word again later in its clause ("records … among the records kept").
    assert count_problems("Only {{runs}} were evaluated, and {{open}} remain.", ledger) == []
    assert count_problems("Only {{runs}} were evaluated, one seed per condition.", ledger) == []
    once = "We analysed {{rows}} drawn at random from the records kept."
    assert count_problems(once, ledger) == []


def test_an_exhibit_label_typed_outside_a_mark_is_found():
    """A free Limitations printed "wider than the original (tab:main)": the label was typed as
    text, where the mark prints "Table 2"."""
    from logos_writing.tokens import token_problems

    labels = {"tab:main": "Table 2", "fig:curve": "Figure 1"}
    (told,) = token_problems("The interval was wider than the original (tab:main).", {}, labels, [])
    assert "“tab:main”" in told and "{{tab:main}}" in told
    marked = "The interval was wider ({{tab:main}}; {{fig:curve}})."
    assert token_problems(marked, {}, labels, []) == []
    # A label of another paper's exhibit is not this paper's to point at.
    assert token_problems("Their code names it tab:other.", {}, labels, []) == []


def test_round_brackets_typed_about_a_citation_mark_are_not_printed_twice():
    """v141: the writer typed "([@feng2026; @putra2025])" and the paper printed "((Feng, 2026;
    Putra, 2025))"."""
    from logos_writing.tokens import render

    said = render(
        "Prior work added later records ([@feng2026; @putra2025]), "
        "and one study did not [@behr2020].",
        {},
        {},
        lambda keys: "(" + "; ".join(keys) + ")",
    )
    assert said == (
        "Prior work added later records (feng2026; putra2025), and one study did not (behr2020)."
    )


def test_a_count_followed_by_another_name_of_the_same_things_is_found():
    """Every free Limitations of v141's record printed "The 3 confirmatory tests planned
    comparisons used separate decision rules": the mark prints its noun, and the writer named
    the same three things again with the words the package uses for them."""
    from logos_writing.evidence import Entry
    from logos_writing.tokens import recount_problems

    ledger = {
        "tests": Entry("tests", 3, "count", "tests", "signals", noun="confirmatory tests"),
        "cmp": Entry("cmp", 17, "count", "comparisons", "results", noun="comparisons"),
        "rows": Entry("rows", 3630, "count", "records", "data", noun="students"),
    }
    lists = {"comparisons": {3, 17}, "planned": {3}, "added": {3}}
    told = recount_problems(
        "The {{tests}} planned comparisons used separate decision rules.", ledger, lists
    )
    assert told and "“3 confirmatory tests”" in told[0] and "planned comparisons" in told[0]
    # Said once, or followed by a verb the package also uses near a three, it passes; so does
    # a noun of the record counted to another size.
    for fine in (
        "The {{tests}} used separate decision rules.",
        "The {{tests}} were added before the lock.",
        "Of {{rows}} comparisons were drawn.",
    ):
        assert recount_problems(fine, ledger, lists) == [], fine


def test_a_fraction_of_one_right_before_of_and_a_noun_is_refused():
    """v142pf9 Limitations: “left only 0.006 of room before reaching the metric's ceiling”."""
    from logos_writing.tokens import fraction_of_problems

    room = next(k for k in LEDGER if k.endswith(".room"))
    (found,) = fraction_of_problems(f"left only {{{{{room}}}}} of room before the ceiling.", LEDGER)
    assert "“of room”" in found
    for right in (
        f"fell {{{{{room}}}}} below the ceiling.",
        "{{A5|pct}} of flagged cases",
        "{{A5}} of {{A5.n}} had none.",
        "{{A1.cases}} of the test set",
        f"within {{{{{room}}}}} of the highest value",
    ):
        assert fraction_of_problems(right, LEDGER) == [], right


MEND_LEDGER_ROWS = {
    "A1": ("A1", 0.523, "number", "error of the target model", "a1"),
    "A2": ("A2", 0.611, "number", "error of the control", "a2"),
    "B1": ("B1", 0.611, "number", "error of the control, second run", "b1"),
}


@pytest.mark.parametrize(
    ("typed", "mended"),
    [
        # a mark short of a brace around this paper's key is made whole
        ("as reported in ({{tab:main}).", "as reported in ({{tab:main}})."),
        ("The error was {A1}}.", "The error was {{A1}}."),
        # a figure or table label typed as text goes into its mark
        ("Table tab:main lists the runs.", "Table {{tab:main}} lists the runs."),
        # a decimal that prints exactly one ledger value goes into that value's mark
        ("The error was 0.523 on the test rows.", "The error was {{A1}} on the test rows."),
        # two ledger values print alike: the writer is asked, code does not guess
        ("The control erred by 0.611.", "The control erred by 0.611."),
        # a sentence that cites a study keeps its numbers for the check to judge
        ("Feng [@feng2026] reported 0.523.", "Feng [@feng2026] reported 0.523."),
        # a key or label this paper does not have is never made into a mark
        ("as shown in {{tab:other}.", "as shown in {{tab:other}."),
        ("an error of 0.42", "an error of 0.42"),
        # whole marks, formats and math braces stay as written
        ("{{A1}} and {{A2|pct}} with {x}.", "{{A1}} and {{A2|pct}} with {x}."),
    ],
)
def test_mend_marks_mends_only_what_is_this_papers_and_unambiguous(typed, mended):
    from logos_writing.evidence import Entry

    ledger = {k: Entry(*v) for k, v in MEND_LEDGER_ROWS.items()}
    assert mend_marks(typed, ledger, {"tab:main", "fig:one"}) == mended
