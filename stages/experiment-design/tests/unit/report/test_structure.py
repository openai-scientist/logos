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


def test_adjusted_alphas_describe_each_hypothesis() -> None:
    levels = adjusted_alphas(family_structure(HYPOTHESES, 0.05))
    assert set(levels) == {"H1", "H2", "H3"}
    assert all("Holm correction" in level and "family of 3" in level for level in levels.values())
    assert "reported first" in levels["H2"] and "reported first" not in levels["H1"]
    assert not any("only after" in level for level in levels.values())


def test_the_power_level_of_every_hypothesis_is_alpha_divided_by_the_family_size() -> None:
    structure = family_structure(HYPOTHESES, 0.05)
    assert structure["secondary_power_alpha"] == 0.05 / len(HYPOTHESES)
    assert "divided by the number of hypotheses" in structure["rule"]
    assert "Holm" in structure["rule"] and "only when" not in structure["rule"]
    levels = adjusted_alphas(structure)
    assert all(str(0.05 / len(HYPOTHESES)) in level for level in levels.values())
    assert family_structure(HYPOTHESES[:1], 0.05)["secondary_power_alpha"] == 0.05


def test_a_structure_that_gates_the_family_is_a_problem() -> None:
    structure = {**family_structure(HYPOTHESES, 0.05), "gatekeeping": "fixed_sequence"}
    assert any("no gatekeeping" in problem for problem in structure_problems(structure, HYPOTHESES))
