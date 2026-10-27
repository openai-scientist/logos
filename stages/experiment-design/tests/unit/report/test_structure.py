from logos_experiment_design.report.structure import (
    adjusted_alphas,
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
    assert structure["gatekeeping"] == "fixed_sequence"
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


def test_adjusted_alphas_describe_each_hypothesis() -> None:
    levels = adjusted_alphas(family_structure(HYPOTHESES, 0.05))
    assert set(levels) == {"H1", "H2", "H3"}
    assert "Holm" not in levels["H2"]
    assert "Holm" in levels["H1"]
    assert "after the primary hypothesis is supported" in levels["H3"]


def test_the_power_level_of_a_secondary_is_alpha_divided_by_the_secondaries() -> None:
    secondaries = [item for item in HYPOTHESES if item.get("role") != "primary"]
    structure = family_structure(HYPOTHESES, 0.05)
    assert structure["secondary_power_alpha"] == 0.05 / len(secondaries)
    assert "divided by the number of secondary" in structure["rule"]
    levels = adjusted_alphas(structure)
    assert all(str(0.05 / len(secondaries)) in levels[item["id"]] for item in secondaries)
