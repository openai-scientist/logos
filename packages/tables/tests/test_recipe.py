import pandas as pd
import pytest

from logos_tables.checks import DataCheck
from logos_tables.recipe import RecipeStep, apply_recipe, frame_hash


def step(kind, column="x", cites="A1", **kw):
    return RecipeStep(kind=kind, column=column, cites=cites, **kw)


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


def test_a_levels_cut_after_the_text_is_tidied_reads_the_levels_tidied_too():
    frame = pd.DataFrame({"edu": ["Bachelor’s degree", "Other", "Master’s degree"]})
    allowed = ["Bachelor’s degree", "Master’s degree"]
    check = DataCheck(id="c", kind="levels", columns=["edu"], params={"allowed": allowed})
    cut = step("set_invalid_missing", column="edu", check_id="c")
    after = apply_recipe(frame, [step("normalise_text", column="edu"), cut], {"c": check})
    assert after["edu"].isna().tolist() == [False, True, False]
    # positive control: without the tidying the same levels cut the same row
    plain = apply_recipe(frame, [cut], {"c": check})
    assert plain["edu"].isna().tolist() == [False, True, False]


def test_set_invalid_missing_needs_a_matching_check():
    with pytest.raises(ValueError):
        apply_recipe(pd.DataFrame({"x": [1]}), [step("set_invalid_missing", check_id="nope")])


def test_a_missing_code_is_set_missing_in_a_float_column():
    frame = pd.DataFrame({"a": [1.0, 2.0, -99.0, -99.0, 3.0]})
    out = apply_recipe(frame, [step("set_missing_codes", column="a", codes=["-99"])])
    assert out["a"].isna().tolist() == [False, False, True, True, False]


def test_a_missing_code_with_a_decimal_point_matches_a_whole_number_column():
    frame = pd.DataFrame({"a": pd.array([1, -99, 3], dtype="Int64")})
    out = apply_recipe(frame, [step("set_missing_codes", column="a", codes=["-99.0"])])
    assert out["a"].isna().tolist() == [False, True, False]


def test_a_missing_code_matches_every_spelling_of_the_number_in_a_text_column():
    frame = pd.DataFrame({"a": ["1", "-99.0", "-99", " -99 ", "x", None]})
    out = apply_recipe(frame, [step("set_missing_codes", column="a", codes=["-99"])])
    assert out["a"].isna().tolist() == [False, True, True, True, False, True]
    words = apply_recipe(frame, [step("set_missing_codes", column="a", codes=["x"])])
    assert words["a"].isna().tolist() == [False, False, False, False, True, True]


def test_drop_duplicate_rows_drops_only_full_row_repeats():
    frame = pd.DataFrame({"id": [1, 1, 2, 3, 3], "v": [5.0, 5.0, None, 7.0, 8.0]})
    out = apply_recipe(frame, [step("drop_duplicate_rows", column="id")])
    # the second row repeats the first in every column; id 3 repeats with another value and stays
    assert out["id"].tolist() == [1, 2, 3, 3]
    assert out.index.tolist() == [0, 1, 2, 3]


def test_drop_duplicate_rows_keeps_a_key_that_repeats_with_other_values():
    frame = pd.DataFrame({"id": [1, 1, 1, 2], "wave": [1, 2, 3, 1], "v": [4, 4, 4, 9]})
    out = apply_recipe(frame, [step("drop_duplicate_rows", column="id")])
    assert len(out) == 4 and frame_hash(out) == frame_hash(frame)


def test_drop_duplicate_rows_changes_the_hash_and_the_later_row_count():
    frame = pd.DataFrame({"id": [1, 1, 2], "v": ["a", "a", "b"]})
    steps = [step("drop_duplicate_rows", column="id"), step("normalise_text", column="v")]
    out = apply_recipe(frame, steps)
    assert len(out) == 2 and frame_hash(out) != frame_hash(frame)
    assert frame_hash(apply_recipe(frame, steps)) == frame_hash(out)
