"""Average precision as the platform's scorer reads it: tied scores in every order on average, so
two models that know nothing expect the same score, a constant one as much as one that ranks at
random."""

from __future__ import annotations

import contextlib
import json
import runpy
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


def _sealed(folder, y, constant, model, draws=200):
    plan = {
        "mode": "full", "returns": "run_function", "question_type": "predict", "kind": "binary",
        "metrics": ["average_precision"], "configs": [{"id": "C1"}, {"id": "C2"}],
        "paired": {"metric": "average_precision", "pairs": [["C2", "C1"]], "draws": draws,
                   "seed": 7},
    }  # fmt: skip
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps(plan))
    (folder / "score.py").write_bytes(sandbox_files()["score.py"])
    rows = np.arange(len(y))
    pd.DataFrame({"row": rows, "y": y}).to_parquet(folder / "truth.parquet")
    for config, value in (("C1", constant), ("C2", model)):
        pd.DataFrame({"row": rows, "repeat": 0, "fold": 0, "value": value}).to_parquet(
            folder / f"pred_{config}.parquet"
        )
    with contextlib.chdir(folder), contextlib.redirect_stdout(None):
        runpy.run_path("score.py", run_name="__main__")
    return json.loads((folder / "scores.json").read_text())["paired"][0]


def test_two_models_that_know_nothing_are_alike_on_few_sealed_rows(tmp_path):
    """200 sealed rows, about 11% positive, a constant model against one that ranks at random:
    the truth is 0. Read as one threshold the constant scored the share of positives and the
    other more, by 0.0225 on average, and 'better' was said falsely in 56 of 400 studies; with
    ties read on average but the bootstrap alone, 'worse' was said falsely in 32 of 400, as the
    bootstrap is narrow when the ranking was unlucky (the bench's calibration)."""
    rng = np.random.default_rng(3)
    estimates, missed, sides = [], 0, {"better": 0, "worse": 0}
    for i in range(100):
        y = (rng.random(200) < 0.113).astype(float)
        found = _sealed(tmp_path / str(i), y, np.full(200, 0.11), rng.random(200), draws=100)
        estimates.append(found["estimate"])
        ordered = np.sort(found["draws"])
        # the 95% percentile ends as Execution reads them
        low, high = (
            ordered[int(0.025 * len(ordered))],
            ordered[int(np.ceil(0.975 * len(ordered))) - 1],
        )
        sides["better"] += low > 0
        sides["worse"] += high < 0
        missed += not low <= 0 <= high
    error = np.std(estimates) / np.sqrt(len(estimates))
    assert abs(np.mean(estimates)) < 3 * error < 0.01
    # 2.5% promised on each side, 95% in all, with their Monte Carlo error
    assert max(sides.values()) <= 0.025 * 100 + 3 and missed <= 0.05 * 100 + 4


def test_a_missing_score_is_refused_as_scikit_learn_does(scorer):
    y = np.array([1, 0, 1, 0, 0, 1], dtype=float)
    p = np.array([0.9, np.nan, 0.3, 0.2, np.nan, 0.1])
    with pytest.raises(ValueError):
        scorer["average_precision"](y, p)


def _ends(draws):
    ordered = np.sort(draws)
    n = len(ordered)
    return ordered[int(0.025 * n)], ordered[int(np.ceil(0.975 * n)) - 1]


def test_each_end_reaches_the_floor_even_when_the_estimate_is_outside_the_draws(scorer):
    rng = np.random.default_rng(4)
    y = (rng.random(200) < 0.113).astype(float)
    found = scorer["guess_floor"](0.0, list(np.linspace(0.01, 0.1, 100)), y, rng)
    low, high = _ends(np.array(found["draws"]))
    floor = 1.959963984540054 * found["guess_spread"]
    assert found["widened"]
    assert low == pytest.approx(-floor) and high == pytest.approx(np.linspace(0.01, 0.1, 100)[97])
    # only the tail moves: the draws between the ends stay where they were
    assert np.allclose(np.sort(found["draws"])[3:97], np.linspace(0.01, 0.1, 100)[3:97])


def test_a_reference_that_ranks_too_doubles_the_variance_of_the_floor(scorer):
    rng = np.random.default_rng(5)
    y = (rng.random(200) < 0.113).astype(float)
    one = scorer["guess_floor"](0.0, [0.0] * 100, y, rng, guesses=1000)["guess_spread"]
    two = scorer["guess_floor"](0.0, [0.0] * 100, y, rng, ranks=True, guesses=1000)
    assert two["guess_spread"] == pytest.approx(np.sqrt(2) * one, rel=0.1)


def test_two_models_that_rank_at_random_are_alike_on_few_sealed_rows(tmp_path):
    rng = np.random.default_rng(6)
    missed, sides = 0, {"better": 0, "worse": 0}
    for i in range(100):
        y = (rng.random(200) < 0.113).astype(float)
        found = _sealed(tmp_path / str(i), y, rng.random(200), rng.random(200), draws=100)
        low, high = _ends(np.array(found["draws"]))
        sides["better"] += low > 0
        sides["worse"] += high < 0
        missed += not low <= 0 <= high
    assert max(sides.values()) <= 0.025 * 100 + 3 and missed <= 0.05 * 100 + 4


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
        "paired": {"metric": "roc_auc", "draws": 300, "seed": 1},
    }  # fmt: skip
    with contextlib.chdir(tmp_path):
        first, second = scorer["score_config"]({"id": "C1"}, truth)
        found = scorer["paired"](("C1", "C0"), truth)
    assert first["roc_auc"] is not None and second["roc_auc"] is None
    assert np.isfinite(found["draws"]).all()
    assert len(found["draws"]) + found["no_metric"] == 300 and found["no_metric"] > 0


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
    scorer["PLAN"]["paired"] = {"metric": "mae", "draws": 1000, "seed": 1}
    one = scorer["paired"](("C2", "C1"), truth)
    scorer["PLAN"]["horizon"] = 7
    seven = scorer["paired"](("C2", "C1"), truth)
    assert seven["estimate"] == one["estimate"] and seven["rows"] == 280
    assert (one["units"], seven["units"]) == (None, 40)  # what the rule on few units counts
    assert np.std(seven["draws"]) == pytest.approx(np.sqrt(7) * np.std(one["draws"]), rel=0.15)
