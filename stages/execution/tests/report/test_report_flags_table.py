"""The one table of flags: what each flag costs, whether it is a failed robustness check, the next
step it sets and how the report words it, read by the grade, the judge, the report and the
package."""

from logos_execution.report import flags
from logos_execution.report.flags import FLAGS, plain_of, words_of
from logos_execution.report.grade import grade


def test_each_flag_costs_its_literal_points_and_sets_its_literal_next_step():
    got = {name: (f.points, f.robustness, f.next_step) for name, f in FLAGS.items()}
    assert got == {
        "negative_control_associated": (1, True, "revise_plan"),
        "bad_diagnostic": (1, True, "revise_plan"),
        "scales_disagree": (1, False, "revise_plan"),
        "not_robust": (1, True, "replicate"),
        "permutation_disagrees": (1, False, "replicate"),
        "fallback_used": (0, False, ""),
        "adjustment_dependent": (0, False, ""),
        "adjustment_flips": (1, False, ""),
    }
    assert flags.ROBUSTNESS_FLAGS == ("negative_control_associated", "bad_diagnostic", "not_robust")
    assert [step[:2] for step in flags.NEXT_STEP_FLAGS] == [
        ("negative_control_associated", "revise_plan"),
        ("bad_diagnostic", "revise_plan"),
        ("scales_disagree", "revise_plan"),
        ("not_robust", "replicate"),
        ("permutation_disagrees", "replicate"),
    ]


def test_the_words_of_each_flag_are_the_literal_report_lines():
    assert words_of("not_robust") == "a robustness fork reaches a different verdict"
    assert words_of("fallback_used") == "a declared fallback was used"
    assert words_of("adjustment_flips") == (
        "a comparison set places the effect elsewhere against the margin than the planned set"
    )
    assert plain_of("not_robust") == "another reasonable analysis reaches a different answer"
    assert plain_of("adjustment_dependent") == "the answer changes with the variables adjusted for"
    assert plain_of("bad_diagnostic") == "a model diagnostic is bad"
    assert words_of("unknown_flag") == plain_of("unknown_flag") == "unknown_flag"


def test_the_grade_reads_points_and_reasons_from_the_table():
    base = grade("supported", [], False, False)["points"]
    free = grade("supported", ["fallback_used", "adjustment_dependent"], False, False)
    assert free["points"] == base and free["reasons"] == []
    costly = grade("supported", ["not_robust", "adjustment_flips", "made_up"], False, False)
    assert costly["points"] == base - 3
    assert costly["reasons"] == [
        "not robust: a robustness fork reaches a different verdict",
        "flag raised: adjustment_flips",
        "flag raised: made_up",
    ]
