from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.exhibits import shown
from logos_writing.paper import typed_numbers
from logos_writing.tokens import (
    denominator_problems,
    exhibit_place_problems,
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
