from logos_question.falsification import pair


def test_the_two_sides_are_read_under_any_family_name_and_its_own_first():
    """Live runs were refused for saying exposure and outcome in a compare question."""
    assert pair("compare", {"exposure": ["media"], "outcome": ["price"]}) == (["media"], ["price"])
    both = {"group": ["a"], "measure": ["b"], "exposure": ["c"], "outcome": ["d"]}
    assert pair("compare", both) == (["a"], ["b"])
    assert pair("compare", {"exposure": ["media"]}) is None
