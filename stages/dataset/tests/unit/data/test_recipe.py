import pandas as pd
import pytest

from logos_dataset.data.checks import DataCheck
from logos_dataset.data.recipe import (
    RecipeStep,
    apply_recipe,
    frame_hash,
    recipe_refusal,
    refusal_requirement,
)


def step(kind, column="x", cites="A1", **kw):
    return RecipeStep(kind=kind, column=column, cites=cites, **kw)


def test_unknown_kind_is_refused_as_plan_requirement():
    s = step("drop_rows")
    reason = recipe_refusal(s, {"A1"}, {})
    assert reason == (
        "selecting rows or cutting values is a plan choice, recorded as a plan requirement"
    )
    requirement = refusal_requirement(s, reason)
    assert (requirement.column, requirement.anomaly_id) == ("x", "A1")


def test_missing_anomaly_is_refused_without_requirement():
    reason = recipe_refusal(step("cast", cites="A9"), {"A1"}, {})
    assert reason == "anomaly A9 does not exist"
    assert refusal_requirement(step("cast", cites="A9"), reason) is None


def test_question_variable_is_never_cut():
    s = step("set_invalid_missing", check_id="c")
    reason = recipe_refusal(s, {"A1"}, {"x": "outcome"})
    assert "never cuts values of a question variable" in reason
    assert refusal_requirement(s, reason) is not None
    assert recipe_refusal(s, {"A1"}, {"x": "covariate"}) is None
    assert recipe_refusal(step("cast", type="float"), {"A1"}, {"x": "outcome"}) is None


def test_apply_recipe_steps_and_replay_hash():
    frame = pd.DataFrame({"x": ["NA", "5", "7"], "t": ["it’s  ok", "a b", "c"]})
    frame["y"] = [10, 5000, 20]
    check = DataCheck(id="c", kind="range", columns=["y"], params={"max": 100})
    steps = [
        step("set_missing_codes", codes=["NA"]),
        step("cast", type="float"),
        step("normalise_text", column="t"),
        step("set_invalid_missing", column="y", check_id="c"),
    ]
    out = apply_recipe(frame, steps, {"c": check})
    assert out["x"].isna().tolist() == [True, False, False]
    assert out["t"].tolist() == ["it's ok", "a b", "c"]
    assert out["y"].isna().tolist() == [False, True, False]
    assert frame["x"].tolist() == ["NA", "5", "7"]  # the input is untouched
    assert frame_hash(apply_recipe(frame, steps, {"c": check})) == frame_hash(out)
    assert frame_hash(out) != frame_hash(frame)


def test_set_invalid_missing_needs_a_matching_check():
    with pytest.raises(ValueError):
        apply_recipe(pd.DataFrame({"x": [1]}), [step("set_invalid_missing", check_id="nope")])
