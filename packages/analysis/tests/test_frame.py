import numpy as np
import pandas as pd
import pytest
from logos_contract import ProfileOptions
from logos_contract.artifacts import (
    DropRows,
    MissingCodes,
    RowFilter,
    Summary,
    SurveyDesign,
    Transform,
    ValueLabel,
    Variable,
)
from logos_tables.split import exploration_mask, make_split, mask_sha256

from logos_analysis.frame import SplitMismatch, _apply, _Columns, build_analysis, rebuild_split
from logos_analysis.program import estimate_program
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


def _by_unit(card, frame):
    units = frame["school"]
    split = card.split.model_copy(update={"method": "by_unit", "unit_column": "school"})
    mask = exploration_mask(N_ROWS, split, units)
    return card.model_copy(
        update={
            "split": split.model_copy(
                update={
                    "n_exploration": int(mask.sum()),
                    "n_confirmation": int((~mask).sum()),
                    "mask_sha256": mask_sha256(mask),
                }
            )
        }
    ), mask


def test_a_split_by_unit_is_rebuilt_from_the_unit_column_and_keeps_every_unit_whole(frame, card):
    frame = frame.assign(school=np.arange(N_ROWS) // 3)
    by_unit, mask = _by_unit(card, frame)
    rebuilt = rebuild_split(N_ROWS, by_unit, frame)
    assert rebuilt.digest == by_unit.split.mask_sha256
    assert pd.Series(rebuilt.exploration).groupby(frame["school"]).nunique().max() == 1
    assert rebuilt.digest != card.split.mask_sha256  # positive control: the row draw differs
    with pytest.raises(SplitMismatch, match="unit column"):
        rebuild_split(N_ROWS, by_unit)
    with pytest.raises(SplitMismatch, match="unit column"):
        rebuild_split(N_ROWS, by_unit, frame.drop(columns="school"))
    shuffled = frame.assign(school=frame["school"].to_numpy()[::-1])
    with pytest.raises(SplitMismatch, match="differs"):
        rebuild_split(N_ROWS, by_unit, shuffled)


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


def test_a_declared_nan_code_removes_only_the_cells_that_hold_it(frame, card):
    plain = build_analysis(frame, card, experiment(), keep_all(), 1)
    marked = frame.assign(group=["nan", *frame["group"].iloc[1:]])
    coded = card.model_copy(deep=True)
    coded.variables[0].missing_values = ["nan"]
    analysis = build_analysis(marked, coded, experiment(), keep_all(), 1)
    assert set(analysis.frame.index) == set(plain.frame.index) - {0}
    assert set(analysis.frame["group"]) == {"a", "b"}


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


def test_a_derived_column_is_computed_to_its_formula_and_counts_the_rows_it_cannot_define(
    frame, card
):
    zeroed = frame.assign(age=frame["age"].astype(float))
    zeroed.loc[[3, 7], "age"] = 0.0
    rows = {
        "ratio": lambda a, b: a / b,
        "difference": lambda a, b: a - b,
        "product": lambda a, b: a * b,
    }
    for kind, formula in rows.items():
        derive = Transform(kind=kind, variables=["y", "age"], into="derived")
        steps: list[dict] = []
        out = build_analysis(
            zeroed, card, experiment(covariates=["derived"], transforms=[derive]),
            keep_all(), 1, steps,
        ).frame  # fmt: skip
        both = zeroed.loc[out.index]
        assert np.allclose(out["derived"], formula(both["y"].astype(float), both["age"]))
        step = next(s for s in steps if s["step"].startswith("derive derived"))
        assert step["missing"] == {"derived": 2 if kind == "ratio" else 0}
        if kind == "ratio":
            assert not {3, 7} & set(out.index)
    with pytest.raises(ValueError):
        Transform(kind="ratio", variables=["y"], into="derived")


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
    # every row lost only to the unseen level is counted; with a merged label there is none
    seen = frame.copy()
    seen.loc[:4, "group"] = "a"
    whole = build_analysis(seen, rare_level_card(merged=False), experiment(), keep_all(), 1)
    assert analysis.dropped_unseen_level == int(whole.frame.index.isin(range(5)).sum()) > 0
    assert whole.dropped_unseen_level == 0


def test_a_population_keeps_a_named_level_the_release_hid_as_rare(frame):
    frame.loc[:4, "group"] = "rare"
    card = rare_level_card(merged=True)
    row = experiment(population=[RowFilter(variable="group", levels=["a", "rare"])])
    kept = build_analysis(frame, card, row, keep_all(), 1).frame
    assert kept.index.isin(range(5)).any()  # the population names it, so its rows are in
    assert set(kept["group"]) <= {"a", "<2 levels below min_cell>"}  # and it stays merged as data
    # positive control: a population without that level leaves those rows out
    without = experiment(population=[RowFilter(variable="group", levels=["a"])])
    assert not build_analysis(frame, card, without, keep_all(), 1).frame.index.isin(range(5)).any()


def test_a_population_may_still_name_the_merged_label(frame):
    frame.loc[:4, "group"] = "rare"
    card = rare_level_card(merged=True)
    row = experiment(population=[RowFilter(variable="group", levels=["<2 levels below min_cell>"])])
    kept = build_analysis(frame, card, row, keep_all(), 1).frame
    assert len(kept) and kept.index.isin(range(5)).all()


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
    # a number the release's card does not list (it lists the rating from its 1st to its 99th
    # percentile) is a score, not a dropped row
    rating.type = "numeric"
    rating.values = [ValueLabel(value=v) for v in ("1", "2", "3")]
    frame["age"] = pd.Series(["1", "2", "3"] * (N_ROWS // 3 + 1))[:N_ROWS].to_numpy()
    frame.loc[:2, "age"] = "0"
    frame.loc[3:4, "age"] = "4.0"
    out = build_analysis(
        frame, rated, experiment(covariates=["age_score"], transforms=[mean]), keep_all(), 1
    ).frame
    kept = out.index.isin(range(5))
    assert kept.sum() == 5 - int(frame.loc[:4, "y"].isin(["-99", "-99.0"]).sum())
    assert set(out.loc[kept, "age_score"]) <= {0.0, 4.0}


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


def test_steps_record_the_rows_left_after_each_stage(frame, card):
    steps: list[dict] = []
    row = experiment(rows="all", population=[RowFilter(variable="age", min=40.0)])
    analysis = build_analysis(frame, card, row, keep_all(), 1, steps)
    assert [s["step"] for s in steps] == ["part", "filter age", "complete cases"]
    assert steps[0]["rows"] == len(frame)
    assert steps[1]["rows"] < steps[0]["rows"]
    complete = steps[2]
    assert complete["rows"] == len(analysis.frame) < steps[1]["rows"]
    assert set(complete["missing"]) == {"y", "group"}
    assert complete["missing"]["y"] == steps[1]["rows"] - complete["rows"]
    assert complete["missing"]["group"] == 0


def test_without_steps_the_analysis_is_the_same(frame, card):
    row = experiment(rows="all")
    first = build_analysis(frame, card, row, keep_all(), 1)
    second = build_analysis(frame, card, row, keep_all(), 1, [])
    pd.testing.assert_frame_equal(first.frame, second.frame)


def test_an_ordinal_number_covariate_with_a_rare_level_adjusts_a_logistic_fit_as_one_number():
    rng = np.random.default_rng(3)
    n = 3000
    cups = rng.choice(7, n).astype(float)
    cups[:6] = 9.0  # a rare top level whose rows hold no event
    x = rng.normal(0, 1, n)
    event = np.where(rng.random(n) < 1 / (1 + np.exp(1.5 - 0.4 * x)), "Yes", "No")
    event[:6] = "No"
    table = pd.DataFrame({"x": x, "cups": cups, "event": event})
    keep = np.ones(n, dtype=bool)

    def column(name, position, kind, measure, values=()):
        return Variable(
            name=name,
            position=position,
            type=kind,
            measure=measure,
            measure_source="code",
            values=[ValueLabel(value=v) for v in values],
            summary=Summary(n_valid=n, n_missing=0),
        )

    variables = [
        column("x", 0, "numeric", "scale"),
        column("cups", 1, "numeric", "ordinal"),
        column("event", 2, "string", "nominal", ["No", "Yes"]),
    ]
    ordinal = make_card("0" * 64, n_rows=n).model_copy(update={"variables": variables})
    row = experiment(
        family="logistic_regression",
        outcome=["event"],
        exposure=["x"],
        covariates=["cups"],
        reference_level=None,
        event_level="Yes",
        rows="all",
    )
    analysis = build_analysis(table, ordinal, row, keep, seed=1)
    assert analysis.frame["cups"].dtype == float
    assert estimate_program(analysis).n_used == n
    # positive control: the same column read as codes gives the rare level its own dummy, which
    # separates, so the fit leaves out the rows of that level
    nominal = ordinal.model_copy(deep=True)
    next(v for v in nominal.variables if v.name == "cups").measure = "nominal"
    coded = build_analysis(table, nominal, row, keep, seed=1)
    assert estimate_program(coded).n_used == n - 6


def test_a_nominal_numeric_coded_column_is_not_a_rating(frame, card):
    coded = card.model_copy(deep=True)
    column = next(v for v in coded.variables if v.name == "age")
    column.measure, column.type = "nominal", "numeric"
    column.values = [ValueLabel(value=v) for v in ("1", "2", "3")]
    frame["age"] = pd.Series(["1", "2", "3"] * (N_ROWS // 3 + 1))[:N_ROWS].to_numpy()
    frame.loc[:2, "age"] = "7"
    plain = build_analysis(frame, coded, experiment(covariates=["age"]), keep_all(), 1)
    assert "7" not in plain.levels["age"]
    assert "7" not in set(plain.frame["age"])


def test_kruskal_interval_is_the_percentile_of_the_per_resample_scipy_loop():
    from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
    from scipy import stats

    from logos_analysis.registry import Analysis, estimate
    from logos_analysis.registry.means import BOOTSTRAP_RESAMPLES

    generator = np.random.default_rng(5)
    n = 36
    data = pd.DataFrame({"r": generator.normal(size=n).round(1), "g": ["a", "b", "c"] * (n // 3)})
    row = IndexedExperiment(
        experiment_id="A1", type="analysis", hypothesis_ids=["H1"], datasets=["D1"],
        baselines=[], metrics=[], controls=[], plan_section="## A1",
        family=AnalysisFamily.kruskal, outcome=["r"], exposure=["g"], alpha=0.05,
    )  # fmt: skip
    got = estimate(Analysis(row=row, frame=data, levels={"g": ["a", "b", "c"]}, seed=11))

    rng = np.random.default_rng(11)
    outcome, labels = data["r"].to_numpy(), data["g"].to_numpy()
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picked = rng.integers(0, n, n)
        parts = [outcome[picked][labels[picked] == g] for g in ("a", "b", "c")]
        parts = [p for p in parts if len(p)]
        try:
            h = stats.kruskal(*parts).statistic
        except ValueError:
            continue
        if np.isfinite(h) and len(parts) >= 2:
            draws.append(float(h) / (n - 1))
    low, high = np.percentile(draws, [2.5, 97.5])
    assert got.ci_low == pytest.approx(low, abs=1e-9)
    assert got.ci_high == pytest.approx(high, abs=1e-9)


def test_a_part_and_a_filter_leave_the_analysis_but_keep_their_design_rows(frame):
    card = design_card(SurveyDesign(weight="wt", cluster="psu", strata="stratum"))
    frame = design_frame(frame)
    row = experiment(population=[RowFilter(variable="group", levels=["a"])])
    keep = rebuild_split(N_ROWS, card).keep("confirmation")
    analysis = build_analysis(frame, card, row, keep, 1)
    left = N_ROWS - len(analysis.frame)
    assert 0 < len(analysis.frame) < keep.sum()
    assert len(analysis.design.outside_cluster) == len(analysis.design.outside_strata) == left
    outside = frame.loc[~frame.index.isin(analysis.frame.index)]
    assert analysis.design.outside_cluster.tolist() == outside["psu"].tolist()
    assert analysis.design.outside_strata.tolist() == outside["stratum"].tolist()


def test_an_incomplete_row_scores_zero_but_a_row_without_a_cluster_is_not_a_design_row(frame):
    card = design_card(SurveyDesign(weight="wt", cluster="psu"))
    frame = design_frame(frame)
    frame.loc[[0, 1], "y"] = "-99"
    frame.loc[[2, 3], "psu"] = ""
    frame.loc[[4], "wt"] = ""
    analysis = build_analysis(frame, card, experiment(), keep_all(), 1)
    assert {0, 1, 2, 3, 4} & set(analysis.frame.index) == set()
    # every row that left the analysis stays, except rows 2 and 3, which have no cluster
    assert len(analysis.design.outside_cluster) == N_ROWS - len(analysis.frame) - 2


def test_without_a_cluster_each_design_row_is_its_own_cluster_inside_and_outside(frame):
    card = design_card(SurveyDesign(weight="wt"))
    row = experiment(population=[RowFilter(variable="group", levels=["a"])])
    analysis = build_analysis(design_frame(frame), card, row, keep_all(), 1)
    labels = [*analysis.design.cluster.tolist(), *analysis.design.outside_cluster.tolist()]
    assert len(labels) == len(set(labels)) == N_ROWS


def test_a_subset_that_empties_clusters_still_computes_under_the_design(frame):
    # stratum 1 holds the clusters 1, 3, 5 and 7; only cluster 1 keeps outcome values
    card = design_card(SurveyDesign(weight="wt", cluster="psu", strata="stratum"))
    frame = design_frame(frame)
    frame.loc[frame["psu"].isin(["3", "5", "7"]), "y"] = "-99"
    analysis = build_analysis(frame, card, experiment(), keep_all(), 1)
    assert set(analysis.design.strata) == {"0", "1"}
    assert set(analysis.design.cluster[analysis.design.strata == "1"]) == {"1"}
    result = estimate_program(analysis)
    assert result.residual_df is not None and result.residual_df >= 1


def _credits_card(spelled: str):
    """A card whose ordinal numeric column lists its levels as whole numbers written ``spelled``."""
    card = make_card("0" * 64)
    levels = [ValueLabel(value=spelled.format(n)) for n in (12, 15, 18)]
    credits = Variable(
        name="credits",
        position=4,
        type="numeric",
        measure="ordinal",
        measure_source="code",
        values=levels,
        summary=Summary(n_valid=N_ROWS, n_missing=0),
    )
    return card.model_copy(update={"variables": [*card.variables, credits]})


@pytest.mark.parametrize(("cells", "spelled"), [("{}", "{}"), ("{}.0", "{}"), ("{}.0", "{}.0")])
def test_a_plan_names_a_whole_number_level_in_either_spelling(frame, cells, spelled):
    """The twin writes 12 where the real table writes 12.0; a program written from the real
    labels must select the same rows on both."""
    chosen = np.random.default_rng(3).choice([12, 15, 18], N_ROWS)
    frame["credits"] = [cells.format(n) for n in chosen]
    row = experiment(
        family="linear_regression",
        exposure=["credits"],
        reference_level="12.0",
        population=[RowFilter(variable="credits", levels=["12.0", "15.0"])],
    )
    analysis = build_analysis(frame, _credits_card(spelled), row, keep_all(), 1)
    complete = ~frame["y"].isin(["-99", "-99.0"]).to_numpy()
    assert len(analysis.frame) == int((np.isin(chosen, [12, 15]) & complete).sum())
    assert analysis.row.reference_level in set(analysis.frame["credits"])
    assert not isinstance(estimate_program(analysis), str)


def test_a_level_of_a_scale_column_matches_in_the_short_or_the_long_spelling(frame):
    frame["age"] = ["40", "41.0"] * (N_ROWS // 2)
    for named in (["40.0"], ["40"]):
        row = experiment(population=[RowFilter(variable="age", levels=named)])
        kept = build_analysis(frame, make_card("0" * 64), row, keep_all(), 1).frame
        assert len(kept) > 0
    # positive control: a number no row holds keeps nothing
    nothing = experiment(population=[RowFilter(variable="age", levels=["77.0"])])
    assert len(build_analysis(frame, make_card("0" * 64), nothing, keep_all(), 1).frame) == 0


def test_a_split_of_a_table_with_copies_is_rebuilt_from_the_table_and_the_digest_agrees(card):
    rng = np.random.default_rng(5)
    base = pd.DataFrame(
        {
            "row_id": np.arange(5000),
            "age": rng.integers(18, 80, 5000),
            "pay": rng.normal(50, 10, 5000).round(3),
            "hours": rng.normal(40, 5, 5000).round(3),
        }
    )
    again = base.iloc[:45].copy()
    # an exact duplicate: the row id repeats too
    table = pd.concat([base, again], ignore_index=True)
    made = make_split("ab" * 32, len(table), ProfileOptions(), None, table)
    recorded = card.model_copy(update={"n_rows": len(table), "split": made})
    assert rebuild_split(len(table), recorded, table).digest == made.mask_sha256
    # Positive control: without the table the copies are drawn alone and the digest differs.
    with pytest.raises(SplitMismatch, match="differs"):
        rebuild_split(len(table), recorded)


def test_a_zero_read_as_unmeasured_goes_only_where_an_earlier_column_is_above_zero(frame, card):
    frame.loc[:29, "age"] = "0"
    frame.loc[:9, "y"] = "-99"  # a missing code: no earlier value above 0 on these rows
    row = experiment(covariates=["age"])
    kept = build_analysis(frame, card, row, keep_all(), 1).frame
    rule = DropRows(variable="age", value=0, when_above=["y"], source="outcome_floor:age")
    steps: list[dict] = []
    left = build_analysis(
        frame, card, row.model_copy(update={"drop_rows": [rule]}), keep_all(), 1, steps
    ).frame
    zeros = [i for i in kept.index if i < 30]
    # rows 0-9 have no value in y (missing code), so they were never in the frame; of the rest, the
    # zeros of age all have y above 0 and go
    assert zeros and set(kept.index) - set(left.index) == set(zeros)
    assert {s["step"]: s["rows"] for s in steps}["drop age read as missing"] > len(left)


def test_a_code_read_as_missing_leaves_the_cells_of_that_column_and_no_other(frame, card):
    frame.loc[:29, "age"] = "0"
    frame.loc[30:39, "y"] = "0"
    row = experiment(covariates=["age"])
    base = build_analysis(frame, card, row, keep_all(), 1).frame
    steps: list[dict] = []
    read = row.model_copy(
        update={
            "missing_codes": [MissingCodes(variable="age", codes=[0.0], source="suspect_code:age")]
        }
    )
    left = build_analysis(frame, card, read, keep_all(), 1, steps).frame
    zeros = {i for i in base.index if i < 30}
    # the zeros of age go; the zeros of y, which the rule does not name, stay
    assert zeros and set(base.index) - set(left.index) == zeros
    assert {i for i in left.index if 30 <= i < 40} == {i for i in base.index if 30 <= i < 40}
    (counted,) = [s for s in steps if s["step"].startswith("read age")]
    assert counted["missing"] == {"age": len(zeros)}


def test_a_main_program_and_its_fork_read_the_same_complete_cases(frame, card):
    """``complete_on`` takes a row out of a design that does not use the column, so a design with
    no covariate reads the rows of the design that adjusts for one."""
    frame.loc[:49, "age"] = ""
    main, fork = experiment(), experiment(covariates=["age"])
    alone = build_analysis(frame, card, main, keep_all(), 1).frame
    beside = build_analysis(frame, card, fork, keep_all(), 1).frame
    assert len(alone) > len(beside)
    shared = main.model_copy(update={"complete_on": ["age"]})
    assert build_analysis(frame, card, shared, keep_all(), 1).frame.index.equals(beside.index)
    # a column the card does not describe takes no row out
    unknown = main.model_copy(update={"complete_on": ["nowhere"]})
    assert build_analysis(frame, card, unknown, keep_all(), 1).frame.index.equals(alone.index)


def test_reverse_uses_the_declared_scale_the_same_for_every_part(card):
    from logos_contract.artifacts import ValueLabel

    from logos_analysis.frame import card_bounds

    age = next(v for v in card.variables if v.name == "age")
    scale = [ValueLabel(value=str(code)) for code in range(1, 6)]
    declared = age.model_copy(update={"values": scale, "values_source": "codebook"})
    assert card_bounds(declared) == (1.0, 5.0)
    # a declared missing code is no end of the scale
    with_missing = [*scale, ValueLabel(value="-99", missing=True)]
    labelled = age.model_copy(update={"values": with_missing, "values_source": "researcher"})
    assert card_bounds(labelled) == (1.0, 5.0)
    # a file's labels list only the codes the rows hold: no declared scale
    assert card_bounds(labelled.model_copy(update={"values_source": "file"})) is None
    reverse = Transform(kind="reverse", variables=["age"], into="flipped")
    observed = age.model_copy(update={"values_source": None})  # positive control: no declared scale
    assert card_bounds(observed) is None
    for part in ([2.0, 3.0, 3.0], [1.0, 5.0, 3.0]):  # the extremes of the cells differ
        assert _reversed(part, reverse, declared) == [6.0 - x for x in part]
    assert _reversed([2.0, 3.0, 3.0], reverse, observed) == [3.0, 2.0, 2.0]  # 2 + 3 - x


def _reversed(values, step, variable):
    columns = _Columns({"age": pd.Series(values)}, {})
    _apply(step, columns, {"age": variable})
    return list(columns.series["flipped"])
