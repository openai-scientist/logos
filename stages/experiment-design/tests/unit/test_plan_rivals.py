"""The plan carries each rival the hypothesis stage named, with whether the program handles it."""

from logos_experiment_design.plan import rivals_of

H = {
    "inquiry": {
        "rivals": [
            {"statement": "severity drives both", "kind": "confounder", "columns": ["severity"]},
            {"statement": "the outcome came first", "kind": "reverse_order", "columns": ["x"]},
            {"statement": "an unmeasured cause", "kind": "confounder", "columns": []},
        ]
    }
}


def test_a_confounder_is_handled_only_when_the_program_adjusts_for_its_columns():
    handled = [r["handled"] for r in rivals_of(H, {"covariates": ["severity", "x"]})]
    assert handled == [True, False, False]
    # positive control: the same rival is open when the program leaves its column out
    assert [r["handled"] for r in rivals_of(H, {"covariates": []})] == [False, False, False]
    assert [r["handled"] for r in rivals_of(H, None)] == [False, False, False]


def test_a_hypothesis_with_no_rival_adds_nothing_to_the_plan():
    assert rivals_of({}, {"covariates": ["severity"]}) == []
