"""Average precision as the platform's scorer reads it: tied scores in every order on average, so
two models that know nothing expect the same score, a constant one as much as one that ranks at
random."""

from __future__ import annotations

import contextlib
from itertools import permutations

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
metrics = pytest.importorskip("sklearn.metrics")

from logos_design.check import sandbox_files  # noqa: E402


@pytest.fixture
def scorer(tmp_path):
    """The scorer's functions, without running it."""
    (tmp_path / "plan.json").write_text("{}")
    body = sandbox_files()["score.py"].decode().rsplit("\nmain()", 1)[0]
    found: dict = {}
    with contextlib.chdir(tmp_path):
        exec(compile(body, "score.py", "exec"), found)  # noqa: S102 - the platform's own file
    return found


def test_roc_auc_is_the_number_scikit_learn_gives(scorer):
    rng = np.random.default_rng(4)
    for n, digits in ((5, 1), (40, 1), (400, 2), (400, 9)):  # few digits: many ties
        y = np.r_[0, 1, rng.integers(0, 2, n - 2)]
        p = np.round(rng.random(n), digits)
        assert scorer["roc_auc"](y, p) == pytest.approx(metrics.roc_auc_score(y, p), abs=1e-12)
    assert np.isnan(scorer["roc_auc"]([1, 1], [0.2, 0.4]))
    with pytest.raises(ValueError):
        scorer["roc_auc"]([0, 1], [0.2, np.nan])


def test_untied_scores_read_as_scikit_learn_does(scorer):
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.2).astype(float)
    p = rng.random(300)
    assert scorer["average_precision"](y, p) == pytest.approx(metrics.average_precision_score(y, p))


def test_tied_scores_read_as_the_mean_over_their_orders(scorer):
    y = np.array([1, 0, 1, 0, 1, 1, 0, 0, 0], dtype=float)
    p = np.array([3, 3, 3, 2, 2, 2, 2, 1, 1], dtype=float)
    groups = [np.flatnonzero(p == v) for v in (3, 2, 1)]
    orders = [
        metrics.average_precision_score(y[np.r_[a, b, c]], -np.arange(9.0))
        for a in permutations(groups[0])
        for b in permutations(groups[1])
        for c in permutations(groups[2])
    ]
    assert scorer["average_precision"](y, p) == pytest.approx(np.mean(orders))
    assert metrics.average_precision_score(y, p) != pytest.approx(np.mean(orders))


def _write(folder, y, reference, model):
    rows = np.arange(len(y))
    for config, value in (("C1", reference), ("C2", model)):
        pd.DataFrame({"row": rows, "repeat": 0, "fold": 0, "value": value}).to_parquet(
            folder / f"pred_{config}.parquet"
        )
    return pd.DataFrame({"y": y}, index=pd.Index(rows, name="row"))


def test_two_models_that_know_nothing_are_alike_on_few_sealed_rows(scorer, tmp_path):
    """200 sealed rows, about 11% positive, a constant model against one that ranks at random:
    the truth is 0. Read as one threshold the constant scored the share of positives and the
    other more, by 0.0225 on average, and 'better' was said falsely in 56 of 400 studies; with
    ties read on average but the bootstrap alone, 'worse' was said falsely in 32 of 400, as the
    bootstrap is narrow when the ranking was unlucky (the bench's calibration)."""
    rng = np.random.default_rng(3)
    estimates, missed, sides = [], 0, {"better": 0, "worse": 0}
    scorer["PLAN"]["paired"] = {"metric": "average_precision", "draws": 100, "seed": 7}
    with contextlib.chdir(tmp_path):
        for _ in range(100):
            y = (rng.random(200) < 0.113).astype(float)
            truth = _write(tmp_path, y, np.full(200, 0.11), rng.random(200))
            found = scorer["paired"](("C2", "C1"), truth)
            estimates.append(found["estimate"])
            low, high = _ends(np.array(found["draws"]))
            sides["better"] += low > 0
            sides["worse"] += high < 0
            missed += not low <= 0 <= high
    error = np.std(estimates) / np.sqrt(len(estimates))
    assert abs(np.mean(estimates)) < 3 * error < 0.01
    # 2.5% promised on each side, 95% in all, with their Monte Carlo error
    assert max(sides.values()) <= 0.025 * 100 + 3 and missed <= 0.05 * 100 + 4


def _ends(draws):
    ordered = np.sort(draws)
    n = len(ordered)
    return ordered[int(0.025 * n)], ordered[int(np.ceil(0.975 * n)) - 1]


def test_the_exported_notebook_scores_ties_as_the_platform_does(scorer):
    from fixtures import gpa_data, gpa_decisions, gpa_question

    from logos_design import fill
    from logos_design.export import notebook

    protocol = fill(gpa_question(), gpa_data(), gpa_decisions()).protocol
    made = notebook(protocol, "def build(config, seed):\n    pass\n", {"kind": "binary"})
    scoring = next(
        "".join(c["source"]) for c in made["cells"] if "average_precision(" in "".join(c["source"])
    )
    found: dict = {"np": np}
    exec(scoring.split("\n\nif PLAN")[0], found)  # noqa: S102 - the notebook's own cell
    y = np.array([1, 0, 1, 0, 1, 1, 0, 0, 0], dtype=float)
    p = np.array([3, 3, 3, 2, 2, 2, 2, 1, 1], dtype=float)
    assert found["average_precision"](y, p) == scorer["average_precision"](y, p)


def test_a_draw_with_one_class_gives_no_number_of_roc_auc(scorer, tmp_path):
    """3 positives in 100 rows: one draw in twenty has none, and scikit-learn gives it NaN."""
    rng = np.random.default_rng(3)
    y = (np.arange(100) < 3).astype(float)
    pd.DataFrame({"row": np.arange(100), "repeat": 0, "fold": np.arange(100) // 50,
                  "value": rng.random(100)}).to_parquet(tmp_path / "pred_C1.parquet")  # fmt: skip
    truth = pd.DataFrame({"row": np.arange(100), "y": y}).set_index("row")
    constant = pd.DataFrame({"row": np.arange(100), "repeat": 0, "fold": 0, "value": 0.03})
    constant.to_parquet(tmp_path / "pred_C0.parquet")
    scorer["PLAN"] |= {
        "question_type": "predict", "metrics": ["roc_auc"], "kind": "binary",
        "paired": {"metric": "roc_auc", "draws": 60, "seed": 1},
    }  # fmt: skip
    with contextlib.chdir(tmp_path):
        first, second = scorer["score_config"]({"id": "C1"}, truth)
        found = scorer["paired"](("C1", "C0"), truth)
    assert first["roc_auc"] is not None and second["roc_auc"] is None
    assert np.isfinite(found["draws"]).all()
    assert len(found["draws"]) + found["no_metric"] == 60 and found["no_metric"] > 0


def test_forecasts_several_steps_ahead_are_drawn_with_the_rows_that_share_their_errors(
    scorer, tmp_path, monkeypatch
):
    """Seven steps ahead, an error lasts about seven rows: drawn row by row, the interval missed
    the truth in 21% to 38% of simulated studies where 5% is meant."""
    monkeypatch.chdir(tmp_path)
    rows = np.arange(280)
    error = np.repeat(np.random.default_rng(2).normal(size=40), 7)
    for config, value in (("C1", np.ones(280)), ("C2", 1 + 0.1 * error)):
        pd.DataFrame({"row": rows, "value": value}).to_parquet(f"pred_{config}.parquet")
    truth = pd.DataFrame({"y": np.zeros(280)}, index=rows)
    scorer["PLAN"]["paired"] = {"metric": "mae", "draws": 400, "seed": 1}
    one = scorer["paired"](("C2", "C1"), truth)
    scorer["PLAN"]["horizon"] = 7
    seven = scorer["paired"](("C2", "C1"), truth)
    assert seven["estimate"] == one["estimate"] and seven["rows"] == 280
    assert (one["units"], seven["units"]) == (None, 40)  # what the rule on few units counts
    assert np.std(seven["draws"]) == pytest.approx(np.sqrt(7) * np.std(one["draws"]), rel=0.15)


def test_average_precision_of_rows_with_no_positive_is_no_number(scorer, tmp_path):
    """A rolling or a grouped fold may hold none, and so may a draw of few positives: scikit-learn
    says 0 for every model, which pulls the difference of two models towards none."""
    assert np.isnan(scorer["average_precision"](np.zeros(20), np.random.default_rng(1).random(20)))
    y = (np.arange(100) < 3).astype(float)
    truth = _write(tmp_path, y, np.full(100, 0.03), np.where(y == 1, 0.9, 0.1))
    scorer["PLAN"]["paired"] = {"metric": "average_precision", "draws": 200, "seed": 1}
    with contextlib.chdir(tmp_path):
        found = scorer["paired"](("C2", "C1"), truth)
    assert found["no_metric"] > 0 and len(found["draws"]) + found["no_metric"] == 200
    assert min(found["draws"]) > 0  # the better model is better on every draw that has a positive


def test_the_interval_over_few_units_misses_as_often_as_it_says(scorer):
    """The bare percentile interval over 6 units missed the truth in 14% of studies."""
    rng, missed, studies = np.random.default_rng(5), 0, 4000
    for _ in range(studies):
        units = rng.normal(size=6)
        draws = units[rng.integers(0, 6, size=(400, 6))].mean(axis=1)
        low, high = _ends(np.array(scorer["for_few"](units.mean(), draws, 6)))
        missed += not low <= 0 <= high
    assert missed / studies <= 0.07
    assert scorer["for_few"](0.0, [1.0], 5000) == pytest.approx([1.0], abs=1e-3)


@pytest.mark.parametrize("metric", ["rmse", "roc_auc"])
def test_one_unit_that_errs_far_more_than_the_rest_widens_the_interval(scorer, tmp_path, metric):
    """Uneven units, or an outcome each unit has once: the bootstrap alone missed the truth in 7%
    (RMSE) and 10% to 13% (ROC AUC) of simulated studies."""
    rng = np.random.default_rng(4)
    who = np.repeat(np.arange(8), 10)
    y = rng.normal(size=80) * np.where(who == 0, 6.0, 1.0)
    if metric == "roc_auc":
        y = (who < 3).astype(float)
    truth = _write(tmp_path, y, np.zeros(80), 0.3 * y + rng.normal(size=80))
    scorer["PLAN"]["paired"] = {"metric": metric, "draws": 400, "seed": 1}
    with contextlib.chdir(tmp_path):
        alone = scorer["paired"](("C2", "C1"), truth)
        pd.DataFrame({"row": np.arange(80), "u": who}).to_parquet("units.parquet")
        found = scorer["paired"](("C2", "C1"), truth)
    model = 0.0 + pd.read_parquet(tmp_path / "pred_C2.parquet").value.to_numpy()

    def gain(rows):
        return scorer["metric"](metric, y[rows], model[rows]) - scorer["metric"](
            metric, y[rows], np.zeros(len(rows)))  # fmt: skip

    half = scorer["one_out"](gain, who)
    low, high = _ends(np.array(found["draws"]))
    assert found["units"] == 8 and alone["units"] is None
    assert low <= found["estimate"] - half + 1e-9 and high >= found["estimate"] + half - 1e-9


def test_uneven_units_are_not_counted_as_equal_ones(scorer):
    """t on n - 1 missed the truth in 9% to 11% of simulated studies of 12 such units."""
    rng, studies = np.random.default_rng(8), 600
    who, missed = np.repeat(np.arange(12), 20), {"t": 0, "now": 0}
    truth = float(np.sqrt(np.exp(2 * 0.7**2)) * (np.sqrt(1.25) - np.sqrt(1.6)))
    for _ in range(studies):
        each = rng.lognormal(0, 0.7, 12)[who]
        shared = rng.normal(size=240)
        a = (each * (shared + 0.5 * rng.normal(size=240))) ** 2
        b = (each * (shared + np.sqrt(0.6) * rng.normal(size=240))) ** 2

        def gain(rows, a=a, b=b):
            return float(np.sqrt(a[rows].mean()) - np.sqrt(b[rows].mean()))

        at, half = gain(np.arange(240)), scorer["one_out"](gain, who)
        left = np.array([gain(np.flatnonzero(who != i)) for i in range(12)])
        by_t = 2.20099 * np.sqrt(11 / 12 * ((left - left.mean()) ** 2).sum())
        assert by_t * (1 - 1e-5) <= half <= 3.18245 / 2.20099 * by_t * (1 + 1e-5)
        missed["t"] += abs(at - truth) > by_t
        missed["now"] += abs(at - truth) > half
    assert missed["now"] < 0.75 * missed["t"]


def test_a_subgroup_of_a_prediction_is_read_in_each_level_with_one_test(scorer, tmp_path):
    rng = np.random.default_rng(6)
    n, level = 600, np.where(np.arange(600) % 3, "b", "a")
    y = rng.normal(size=n)
    worse = np.where(level == "a", 2.0, 0.6) * rng.normal(size=n)
    truth = _write(tmp_path, y, y + worse, y + 0.5 * rng.normal(size=n))
    scorer["PLAN"]["paired"] = {"metric": "rmse", "draws": 200, "seed": 1}
    held = {"s": level, "row": np.r_[[None] * 5, np.repeat("x", n - 5)],
            "alone": ["one", *["rest"] * (n - 1)], "id": level}
    held["id"] = np.arange(n).astype(str)
    with contextlib.chdir(tmp_path):
        assert scorer["in_levels"](("C2", "C1"), truth) == []  # the plan names none
        pd.DataFrame(held).to_parquet("levels.parquet")
        s, named_row, alone, many = scorer["in_levels"](("C2", "C1"), truth)
        one = scorer["paired"](("C2", "C1"), truth.loc[level == "a"])
        pd.DataFrame({"row": np.arange(n), "u": np.arange(n) // 6}).to_parquet("units.parquet")
        shared, *_ = scorer["in_levels"](("C2", "C1"), truth)
        (tmp_path / "units.parquet").unlink()
        scorer["PLAN"]["horizon"] = 3  # rows that near share what happens between
        near, *_ = scorer["in_levels"](("C2", "C1"), truth)
    assert [(x["level"], x["n"]) for x in s["levels"]] == [("a", 200), ("b", 400)]
    assert s["levels"][0]["estimate"] == one["estimate"] and s["p"] < 0.001
    assert alone["p"] is None and "too few rows" in alone["levels"][0]["why"]
    assert many["levels"] == [] and "600 values" in many["why"]
    for found in (shared, near):
        assert found["p"] is None and "more than one level" in found["why"]
    assert (named_row["column"], named_row["blank"]) == ("row", 5) and "blank" not in s
