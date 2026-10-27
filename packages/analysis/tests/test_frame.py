import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import (
    RowFilter,
    Summary,
    SurveyDesign,
    Transform,
    ValueLabel,
    Variable,
)

from logos_analysis.frame import SplitMismatch, build_analysis, rebuild_split
from logos_analysis.registry import NotComputedError
from tests.helpers import N_ROWS, experiment, make_card, survey


@pytest.fixture
def frame():
    return survey()


@pytest.fixture
def card():
    return make_card("0" * 64)


def keep_all(n=N_ROWS):
    return np.ones(n, dtype=bool)


def test_the_split_digest_is_rebuilt_from_the_card_seed(card):
    split = rebuild_split(N_ROWS, card)
    assert split.digest == card.split.mask_sha256
    assert int(split.exploration.sum()) == card.split.n_exploration
    assert int(split.keep("confirmation").sum()) == card.split.n_confirmation


def test_a_changed_digest_a_changed_row_count_or_a_missing_split_is_a_mismatch(card):
    tampered = card.model_copy(
        update={"split": card.split.model_copy(update={"mask_sha256": "f" * 64})}
    )
    for bad, n_rows in (
        (tampered, N_ROWS),
        (card, N_ROWS - 1),
        (card.model_copy(update={"split": None}), N_ROWS),
    ):
        with pytest.raises(SplitMismatch):
            rebuild_split(n_rows, bad)


def test_a_card_without_a_digest_still_gives_the_split(card):
    bare = card.model_copy(update={"split": card.split.model_copy(update={"mask_sha256": None})})
    assert rebuild_split(N_ROWS, bare).digest == card.split.mask_sha256


def test_missing_codes_are_matched_by_number_and_the_rows_are_complete_cases(frame, card):
    analysis = build_analysis(frame, card, experiment(), keep_all(), seed=1)
    coded = frame["y"].isin(["-99", "-99.0"]).sum()
    assert coded > 0
    assert len(analysis.frame) == N_ROWS - coded
    assert analysis.frame["y"].dtype.kind == "f" and analysis.frame["y"].min() > -50
    assert analysis.levels == {"group": ["a", "b"]}


def test_a_blank_cell_is_missing_and_a_blank_that_means_zero_is_an_answer(frame, card):
    frame.loc[:9, "age"] = ""
    row = experiment(covariates=["age"])
    before = build_analysis(frame, card, row, keep_all(), 1).frame
    assert not before.index.isin(range(10)).any()
    next(v for v in card.variables if v.name == "age").blank_means = "0"
    after = build_analysis(frame, card, row, keep_all(), 1).frame
    answered = [i for i in range(10) if i in after.index]
    assert answered and (after.loc[answered, "age"] == 0).all()


def test_a_variable_the_card_lacks_is_missing(frame, card):
    with pytest.raises(NotComputedError) as caught:
        build_analysis(frame, card, experiment(covariates=["income"]), keep_all(), 1)
    assert caught.value.reason == "missing_variable"


def test_binarize_makes_zero_one_levels_with_defaults(frame, card):
    binarize = Transform(kind="binarize", variables=["age"], levels=["40"], into="old")
    row = experiment(
        family="logistic_regression", outcome=["liked"], event_level="yes",
        exposure=["old"], reference_level=None, transforms=[binarize],
    )  # fmt: skip
    analysis = build_analysis(frame, card, row, keep_all(), 1)
    assert set(analysis.frame["old"]) <= {"0", "1"}
    assert analysis.row.reference_level == "0"
    assert analysis.levels["old"] == ["0", "1"]


def test_reverse_collapse_and_zscore(frame, card):
    reverse = Transform(kind="reverse", variables=["group"], into="flipped")
    collapse = Transform(kind="collapse", variables=["liked"], levels=["no", "yes"], into="all")
    zscore = Transform(kind="zscore", variables=["age"], into="age_z")
    row = experiment(covariates=["flipped", "all", "age_z"], transforms=[reverse, collapse, zscore])
    analysis = build_analysis(frame, card, row, keep_all(), 1)
    out = analysis.frame
    assert (out["flipped"] != out["group"]).all()
    assert set(out["all"]) == {"no+yes"}
    assert abs(out["age_z"].mean()) < 0.05 and abs(out["age_z"].std() - 1) < 0.05


def test_scale_mean_and_log_need_numbers(frame, card):
    mean = Transform(kind="scale_mean", variables=["age", "y"], into="blend")
    log = Transform(kind="log", variables=["age"], into="log_age")
    row = experiment(covariates=["blend", "log_age"], transforms=[mean, log])
    out = build_analysis(frame, card, row, keep_all(), 1).frame
    assert np.allclose(out["log_age"], np.log(frame.loc[out.index, "age"].astype(float)))
    assert isinstance(out, pd.DataFrame)
    bad = experiment(transforms=[Transform(kind="log", variables=["group"], into="g")])
    with pytest.raises(NotComputedError) as caught:
        build_analysis(frame, card, bad, keep_all(), 1)
    assert caught.value.reason == "levels"


def rare_level_card(merged: bool):
    card = make_card("0" * 64)
    group = next(v for v in card.variables if v.name == "group")
    group.values = [ValueLabel(value="a"), ValueLabel(value="b")]
    if merged:
        group.values.append(ValueLabel(value="<2 levels below min_cell>"))
    return card


def test_a_level_the_card_does_not_list_maps_to_its_merged_label(frame, card):
    frame.loc[:4, "group"] = "rare"
    card = rare_level_card(merged=True)
    analysis = build_analysis(frame, card, experiment(), keep_all(), 1)
    merged = analysis.frame["group"] == "<2 levels below min_cell>"
    assert int(merged.sum()) == 5 - int(frame.loc[:4, "y"].isin(["-99", "-99.0"]).sum())


def test_a_level_the_card_does_not_list_is_dropped_when_it_has_no_merged_label(frame):
    frame.loc[:4, "group"] = "rare"
    analysis = build_analysis(frame, rare_level_card(merged=False), experiment(), keep_all(), 1)
    assert set(analysis.frame["group"]) == {"a", "b"}
    assert not analysis.frame.index.isin(range(5)).any()


def design_card(design: SurveyDesign):
    card = make_card("0" * 64)
    extra = [
        Variable(
            name=name,
            position=4 + i,
            type="numeric" if measure == "scale" else "string",
            measure=measure,
            measure_source="code",
            summary=Summary(n_valid=N_ROWS, n_missing=0),
        )
        for i, (name, measure) in enumerate(
            [("wt", "scale"), ("psu", "nominal"), ("stratum", "nominal"), ("label", "nominal")]
        )
    ]
    return card.model_copy(update={"variables": [*card.variables, *extra], "design": design})


def design_frame(frame):
    frame["wt"] = [f"{1 + i % 3}.5" for i in range(N_ROWS)]
    frame["psu"] = [str(i % 8) for i in range(N_ROWS)]
    frame["stratum"] = [str(i % 2) for i in range(N_ROWS)]
    frame["label"] = "x"
    return frame


def test_a_card_without_a_design_gives_an_analysis_without_one(frame, card):
    assert build_analysis(frame, card, experiment(), keep_all(), 1).design is None


def test_the_design_arrays_are_aligned_with_the_frame_rows(frame):
    card = design_card(SurveyDesign(weight="wt", cluster="psu", strata="stratum"))
    analysis = build_analysis(design_frame(frame), card, experiment(), keep_all(), 1)
    rows = analysis.frame.index.to_numpy()
    design = analysis.design
    assert len(design.weight) == len(design.cluster) == len(design.strata) == len(rows)
    assert design.weight.tolist() == [1 + i % 3 + 0.5 for i in rows]
    assert design.cluster.tolist() == [str(i % 8) for i in rows]
    assert design.strata.tolist() == [str(i % 2) for i in rows]


def test_rows_with_an_empty_design_cell_leave_the_analysis(frame):
    card = design_card(SurveyDesign(weight="wt", cluster="psu"))
    frame = design_frame(frame)
    frame.loc[[0, 1], "wt"] = ""
    frame.loc[[2, 3], "psu"] = ""
    plain = build_analysis(frame, make_card("0" * 64), experiment(), keep_all(), 1)
    analysis = build_analysis(frame, card, experiment(), keep_all(), 1)
    dropped = set(plain.frame.index) - set(analysis.frame.index)
    assert dropped == {0, 1, 2, 3} & set(plain.frame.index)
    assert len(analysis.design.weight) == len(analysis.frame) == len(plain.frame) - len(dropped)


def test_parts_the_card_does_not_name_default_to_weight_one_own_cluster_and_one_stratum(frame):
    card = design_card(SurveyDesign(strata="stratum"))
    analysis = build_analysis(design_frame(frame), card, experiment(), keep_all(), 1)
    design = analysis.design
    assert (design.weight == 1).all()
    assert len(set(design.cluster)) == len(analysis.frame)
    assert set(design.strata) == {"0", "1"}


def test_a_design_variable_the_file_lacks_is_a_missing_variable(frame):
    card = design_card(SurveyDesign(weight="wt"))
    with pytest.raises(NotComputedError) as caught:
        build_analysis(frame, card, experiment(), keep_all(), 1)
    assert caught.value.reason == "missing_variable"


def test_a_weight_that_is_not_a_scale_variable_is_design_invalid(frame):
    card = design_card(SurveyDesign(weight="label"))
    with pytest.raises(NotComputedError) as caught:
        build_analysis(design_frame(frame), card, experiment(), keep_all(), 1)
    assert caught.value.reason == "design_invalid"


def _kept(analysis, frame):
    return frame.loc[analysis.frame.index]


def test_a_levels_filter_keeps_the_rows_whose_cell_is_one_of_the_levels(frame, card):
    row = experiment(population=[RowFilter(variable="group", levels=["b"])])
    analysis = build_analysis(frame, card, row, keep_all(), seed=1)
    assert len(analysis.frame) > 0
    assert set(_kept(analysis, frame)["group"]) == {"b"}
    assert set(analysis.frame["group"]) == {"b"}


def test_a_bound_filter_is_inclusive_at_both_edges(frame, card):
    ages = frame["age"].astype(float)
    low, high = ages.min(), ages.median()
    row = experiment(
        exposure=["liked"], reference_level="no",
        population=[RowFilter(variable="age", min=low, max=high)],
    )  # fmt: skip
    analysis = build_analysis(frame, card, row, keep_all(), seed=1)
    kept_ages = _kept(analysis, frame)["age"].astype(float)
    assert kept_ages.min() == low and kept_ages.max() == high
    complete = frame[~frame["y"].isin(["-99", "-99.0"])]
    expected = (
        (complete["age"].astype(float) >= low) & (complete["age"].astype(float) <= high)
    ).sum()
    assert len(analysis.frame) == expected


def test_a_missing_number_fails_a_bound_filter(frame, card):
    frame = frame.copy()
    frame.loc[:99, "age"] = ""
    row = experiment(population=[RowFilter(variable="age", min=0)])
    analysis = build_analysis(frame, card, row, keep_all(), seed=1)
    assert not (set(analysis.frame.index) & set(range(100)))


def test_a_filter_variable_need_not_be_an_analysis_variable(frame, card):
    row = experiment(population=[RowFilter(variable="liked", levels=["yes"])])
    analysis = build_analysis(frame, card, row, keep_all(), seed=1)
    assert "liked" not in analysis.frame.columns
    assert set(_kept(analysis, frame)["liked"]) == {"yes"}


def test_a_filter_on_an_unknown_variable_is_missing(frame, card):
    row = experiment(population=[RowFilter(variable="nope", levels=["x"])])
    with pytest.raises(NotComputedError) as failure:
        build_analysis(frame, card, row, keep_all(), seed=1)
    assert failure.value.reason == "missing_variable"


def test_scale_mean_scores_a_rated_column_whose_labels_are_numbers(frame, card):
    rated = card.model_copy(deep=True)
    rating = next(v for v in rated.variables if v.name == "age")
    rating.measure, rating.type = "ordinal", "string"  # a 0-10 style rating kept as labels
    mean = Transform(kind="scale_mean", variables=["age"], into="age_score")
    out = build_analysis(
        frame, rated, experiment(covariates=["age_score"], transforms=[mean]), keep_all(), 1
    ).frame
    assert np.allclose(out["age_score"], frame.loc[out.index, "age"].astype(float))
    words = experiment(transforms=[Transform(kind="scale_mean", variables=["liked"], into="s")])
    with pytest.raises(NotComputedError) as caught:
        build_analysis(frame, rated, words, keep_all(), 1)
    assert caught.value.reason == "levels"


def test_scale_mean_leaves_the_rows_of_a_merged_rare_levels_label_without_a_score(frame, card):
    rated = card.model_copy(deep=True)
    rating = next(v for v in rated.variables if v.name == "age")
    rating.measure, rating.type = "ordinal", "string"
    rating.values = [ValueLabel(value=v) for v in ("1", "2", "3", "<2 levels below min_cell>")]
    frame["age"] = pd.Series(["1", "2", "3"] * (N_ROWS // 3 + 1))[:N_ROWS].to_numpy()
    frame.loc[:4, "age"] = "9"  # not listed by the card: placed in the merged group
    mean = Transform(kind="scale_mean", variables=["age"], into="age_score")
    out = build_analysis(
        frame, rated, experiment(covariates=["age_score"], transforms=[mean]), keep_all(), 1
    ).frame
    assert not out.index.isin(range(5)).any()
    assert set(out["age_score"]) <= {1.0, 2.0, 3.0}
