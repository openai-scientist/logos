from logos_contract.handoff import NextStepKind
from logos_engine.harness.contract import no_unreferenced_digits

from logos_experiment_design.report.interpretation import (
    VERDICTS,
    interpretation,
    interpretation_problems,
)

RULE = {
    "alpha": 0.05,
    "sesoi": 0.5,
    "sesoi_source": "x",
    "direction": "> 0",
    "metric": "difference",
}


def _by_verdict(rows: list[dict]) -> dict[str, dict]:
    return {row["verdict"]: row for row in rows}


def test_every_verdict_is_present_once_and_valid() -> None:
    rows = interpretation("H1", RULE, "confirmatory")
    assert [row["verdict"] for row in rows] == list(VERDICTS)
    assert interpretation_problems(rows, "H1") == []
    for row in rows:
        assert row["next_step"] in {step.value for step in NextStepKind}


def test_statements_carry_no_digit_outside_a_placeholder() -> None:
    for direction in ("> 0", "< 0", "!= 0"):
        for label in ("confirmatory", "exploratory"):
            rows = interpretation("H12", {**RULE, "direction": direction}, label)
            for row in rows:
                assert no_unreferenced_digits(row["statement"], allowed=lambda _: False).ok
    joined = " ".join(row["statement"] for row in interpretation("H1", RULE, "confirmatory"))
    for field in ("estimate", "interval", "sesoi", "p_value"):
        assert "{{ref:H1." + field + "}}" in joined


def test_next_steps_follow_the_mapping() -> None:
    rows = _by_verdict(interpretation("H1", RULE, "confirmatory"))
    assert rows["supported"]["next_step"] == "write_paper"
    assert rows["inconclusive"]["next_step"] == "collect_more_data"
    assert rows["not_computed"]["next_step"] == "revise_plan"


def test_exploratory_label_marks_statements_and_asks_for_replication() -> None:
    rows = _by_verdict(interpretation("H1", RULE, "exploratory"))
    assert rows["supported"]["next_step"] == "replicate"
    assert all("exploratory" in row["statement"] for row in rows.values())
    assert rows["trivial"]["next_step"] == "write_paper"
    plain = interpretation("H1", RULE, "confirmatory")
    assert all("exploratory" not in row["statement"] for row in plain)


def test_contradicted_never_applies_for_a_two_sided_direction() -> None:
    rows = _by_verdict(interpretation("H1", {**RULE, "direction": "!= 0"}, "confirmatory"))
    assert rows["contradicted"]["condition"] == {"never": True}
    assert "does not apply" in rows["contradicted"]["statement"]
    one_sided = _by_verdict(interpretation("H1", {**RULE, "direction": "< 0"}, "confirmatory"))
    assert one_sided["contradicted"]["condition"]["sign"] == "opposite"


def test_problems_name_missing_verdict_digit_and_bad_next_step() -> None:
    rows = interpretation("H1", RULE, "confirmatory")
    broken = [row for row in rows if row["verdict"] != "trivial"]
    broken[0] = {**broken[0], "statement": "The effect is 5 points.", "next_step": "stop"}
    problems = " ".join(interpretation_problems(broken, "H1"))
    assert "verdict trivial appears 0 times" in problems
    assert "number 5" in problems
    assert "not a valid next step" in problems


def test_a_no_effect_prediction_is_supported_by_an_interval_inside_the_margin() -> None:
    rows = _by_verdict(interpretation("H1", {**RULE, "direction": "≈ 0"}, "confirmatory"))
    assert list(rows) == list(VERDICTS)
    assert rows["supported"]["condition"] == {"tost_p_below_adjusted_alpha": True}
    assert "inside the margin" in rows["supported"]["statement"]
    assert "adjusted for the family" in rows["supported"]["statement"]
    assert rows["contradicted"]["condition"] == {"equivalence_interval_outside_sesoi": True}
    for verdict in ("supported", "contradicted", "inconclusive"):
        assert "{{ref:H1.interval90}}" in rows[verdict]["statement"]
        assert "{{ref:H1.interval}}" not in rows[verdict]["statement"]
    assert "outside the margin" in rows["contradicted"]["statement"]
    assert rows["trivial"]["condition"] == rows["equivalent"]["condition"] == {"never": True}
    assert rows["inconclusive"]["condition"] == {"otherwise": True}
    assert interpretation_problems(list(rows.values()), "H1") == []
    for row in rows.values():
        assert no_unreferenced_digits(row["statement"], allowed=lambda _: False).ok


def test_a_p_value_reads_as_a_value_whether_it_is_a_number_or_a_bound() -> None:
    by = _by_verdict(interpretation("H1", RULE, "confirmatory"))
    for word in ("supported", "contradicted"):
        assert (
            "the p value is {{ref:H1.p_value}}, below the adjusted level" in by[word]["statement"]
        )
    assert "the p value is {{ref:H1.p_value}}, not below" in by["equivalent"]["statement"]
    for row in by.values():
        assert "p value {{ref:H1.p_value}} is" not in row["statement"]


def test_an_equivalence_verdict_says_within_the_margin_and_names_a_convention() -> None:
    plan_margin = {**RULE, "sesoi_source_kind": "researcher"}
    convention = {**RULE, "sesoi_source_kind": "convention"}
    for direction in ("> 0", "≈ 0"):
        row = _by_verdict(interpretation("H1", {**plan_margin, "direction": direction}, "x"))
        equivalent = row["equivalent" if direction == "> 0" else "supported"]["statement"]
        assert "within the margin the plan set" in equivalent
        assert "not adjusted for unmeasured causes" in equivalent
        assert "no effect that matters" not in equivalent and "generic convention" not in equivalent
        generic = _by_verdict(interpretation("H1", {**convention, "direction": direction}, "x"))
        said = generic["equivalent" if direction == "> 0" else "supported"]["statement"]
        assert "generic convention" in said and "not a value from the field" in said


def test_a_directional_table_reads_the_equivalence_test_for_trivial_and_equivalent() -> None:
    rows = _by_verdict(interpretation("H1", RULE, "confirmatory"))
    assert rows["supported"]["condition"]["tost_p_below_adjusted_alpha"] is False
    assert rows["trivial"]["condition"] == {
        "p_below_adjusted_alpha": True,
        "tost_p_below_adjusted_alpha": True,
    }
    assert rows["equivalent"]["condition"]["tost_p_below_adjusted_alpha"] is True
    for verdict in ("supported", "trivial", "equivalent"):
        assert "interval_within_sesoi" not in rows[verdict]["condition"]
        assert "equivalence_interval_within_sesoi" not in rows[verdict]["condition"]
