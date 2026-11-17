from logos_experiment_design.report.structure import (
    family_structure,
    structure_problems,
)

HYPOTHESES = [
    {"id": "H1", "role": "secondary"},
    {"id": "H2", "role": "primary"},
    {"id": "H3", "role": "secondary"},
]


def test_primary_comes_first_and_secondaries_keep_set_order() -> None:
    structure = family_structure(HYPOTHESES, 0.05)
    assert structure["primary"] == "H2"
    assert structure["order"] == ["H2", "H1", "H3"]
    assert structure["gatekeeping"] == "none"
    assert structure["secondary_correction"] == "holm"
    assert structure["alpha"] == 0.05
    assert structure["rule"].endswith(".")
    assert structure_problems(structure, HYPOTHESES) == []


def test_two_primaries_are_a_problem() -> None:
    hypotheses = [{"id": "H1", "role": "primary"}, {"id": "H2", "role": "primary"}]
    problems = structure_problems(family_structure(hypotheses, 0.05), hypotheses)
    assert any("exactly one primary" in problem for problem in problems)


def test_order_that_drops_or_repeats_an_id_is_a_problem() -> None:
    structure = family_structure(HYPOTHESES, 0.05)
    structure["order"] = ["H2", "H2", "H1"]
    assert any("exactly once" in problem for problem in structure_problems(structure, HYPOTHESES))


def test_primary_not_first_is_a_problem() -> None:
    structure = family_structure(HYPOTHESES, 0.05)
    structure["order"] = ["H1", "H2", "H3"]
    assert any("come first" in problem for problem in structure_problems(structure, HYPOTHESES))


def test_the_power_level_of_every_hypothesis_is_alpha_divided_by_the_family_size() -> None:
    structure = family_structure(HYPOTHESES, 0.05)
    assert structure["secondary_power_alpha"] == 0.05 / len(HYPOTHESES)
    assert "divided by the number of hypotheses" in structure["rule"]
    assert "Holm" in structure["rule"] and "only when" not in structure["rule"]
    assert family_structure(HYPOTHESES[:1], 0.05)["secondary_power_alpha"] == 0.05


def test_the_rule_puts_the_margin_tests_in_the_one_step_down_and_states_its_level() -> None:
    rule = family_structure(HYPOTHESES, 0.05)["rule"]
    assert "join the tests against no effect in that one Holm step-down" in rule
    assert "stays at alpha" in rule
    # The judge holds one level over every claim, so the plan no longer says it can reach two.
    assert "twice alpha" not in rule and "two families" not in rule


def test_a_structure_that_gates_the_family_is_a_problem() -> None:
    structure = {**family_structure(HYPOTHESES, 0.05), "gatekeeping": "fixed_sequence"}
    assert any("no gatekeeping" in problem for problem in structure_problems(structure, HYPOTHESES))
