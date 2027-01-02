"""Every run is scored beside a constant prediction, and a comparison of two models neither of
which beats it is said to be no finding (live run I08: forward in time both models scored a ROC
AUC near 0.5 and a Brier score worse than the constant's, and the chain still wrote a paper on
their difference)."""

from __future__ import annotations

from test_family_run import _protocols

from logos_execution.family import Member, before_seal, no_skill, read_family
from logos_execution.label import label
from logos_execution.plan import pairs
from logos_execution.results import FLOOR, read


def _scores(p, models: dict[str, list[float]], constant: list[float]) -> dict:
    metric = p.analysis.primary_metric
    return {
        "configs": {
            config: [{"repeat": 0, "fold": i, metric: v} for i, v in enumerate(values)]
            for config, values in models.items()
        },
        "floor": [{"repeat": 0, "fold": i, metric: v} for i, v in enumerate(constant)],
    }


def _run(models: dict[str, list[float]], constant: list[float]):
    p = _protocols()["D-H1"]
    facts = {"rows": 500, "splits": [{"train": 400, "test": 100}] * len(constant), "configs": []}
    result = read(
        p, design="D-H1", member="H1", part="development", facts=facts,
        scores=_scores(p, models, constant),
    )  # fmt: skip
    return p, result


def _two(p) -> tuple[str, str]:
    return pairs(p)[0]


def test_the_constant_prediction_is_scored_beside_the_models_and_is_no_arm_of_the_plan():
    p = _protocols()["D-H1"]
    c, r = _two(p)
    constant = [0.10, 0.12, 0.11, 0.09, 0.10]
    p, result = _run({c: [0.60, 0.62, 0.58, 0.61, 0.63], r: [0.40, 0.42, 0.41, 0.39, 0.43]},
                     constant)  # fmt: skip
    (floor,) = result.floor
    assert floor.config == FLOOR and floor.by_fold == constant
    assert all(a.config != FLOOR for a in result.arms)
    assert {s.config for s in result.skill} == {c, r}
    assert all(s.shown and s.better == 5 for s in result.skill)
    assert no_skill(result) == {} and before_seal(p, result, None) == []


def test_two_models_that_do_not_beat_the_constant_are_said_not_to_predict():
    p = _protocols()["D-H1"]
    c, r = _two(p)
    constant = [0.10, 0.12, 0.11, 0.09, 0.10]
    # around the constant, above it in some folds and below it in others
    p, result = _run({c: [0.11, 0.10, 0.13, 0.08, 0.10], r: [0.09, 0.13, 0.10, 0.10, 0.09]},
                     constant)  # fmt: skip
    assert not any(s.shown for s in result.skill)
    said = no_skill(result)
    assert list(said) == [f"{c}-{r}"]
    assert "Neither model is shown to beat a constant prediction" in said[f"{c}-{r}"]
    assert before_seal(p, result, None) == list(said.values())
    (one,) = read_family(
        [Member(design="D-H1", protocol=p, result=result, label=label(p, "development"))]
    )
    assert one.no_skill and one.notes[0] == said[f"{c}-{r}"]


def test_one_model_that_beats_the_constant_keeps_the_comparison_a_finding():
    p = _protocols()["D-H1"]
    c, r = _two(p)
    constant = [0.10, 0.12, 0.11, 0.09, 0.10]
    p, result = _run({c: [0.60, 0.62, 0.58, 0.61, 0.63], r: [0.09, 0.13, 0.10, 0.10, 0.09]},
                     constant)  # fmt: skip
    assert [s.shown for s in result.skill if s.config == c] == [True]
    assert no_skill(result) == {}


def test_a_metric_where_lower_is_better_counts_a_gain_as_a_lower_score():
    p = _protocols()["D-H1"]
    rule = p.analysis.rule.model_copy(update={"higher_is_better": False})
    low = p.model_copy(update={"analysis": p.analysis.model_copy(update={"rule": rule})})
    c, r = _two(low)
    facts = {"rows": 500, "splits": [{"train": 400, "test": 100}] * 3, "configs": []}
    result = read(
        low, design="D-H1", member="H1", part="development", facts=facts,
        scores=_scores(low, {c: [0.30, 0.31, 0.29], r: [0.02, 0.03, 0.02]}, [0.05, 0.06, 0.05]),
    )  # fmt: skip
    by = {s.config: s for s in result.skill}
    assert by[c].gain < 0 and not by[c].shown  # a score far above the constant's is worse
    assert by[r].gain > 0 and by[r].shown


def test_a_run_scored_before_the_constant_was_written_reads_as_before():
    p = _protocols()["D-H1"]
    c, r = _two(p)
    scores = _scores(p, {c: [0.6, 0.7], r: [0.5, 0.6]}, [])
    del scores["floor"]
    facts = {"rows": 500, "splits": [{"train": 400, "test": 100}] * 2, "configs": []}
    result = read(p, design="D-H1", member="H1", part="development", facts=facts, scores=scores)
    assert result.floor == [] and result.skill == [] and no_skill(result) == {}
    assert "floor" not in result.model_dump(mode="json")


def test_an_interval_over_origins_in_time_order_is_said_to_be_approximate():
    p = _protocols()["D-H1"]
    timed = p.model_copy(
        update={"validation": p.validation.model_copy(update={"scheme": "rolling_origin"})}
    )
    c, r = _two(timed)
    facts = {"rows": 500, "splits": [{"train": 400, "test": 100}] * 3, "configs": []}
    result = read(
        timed, design="D-H1", member="H1", part="development", facts=facts,
        scores=_scores(timed, {c: [0.60, 0.70, 0.65], r: [0.50, 0.52, 0.51]}, [0.1, 0.1, 0.1]),
    )  # fmt: skip
    (one,) = read_family(
        [Member(design="D-H1", protocol=timed, result=result, label=label(timed, "development"))]
    )
    (note,) = [n for n in one.notes if "origins in time order" in n]
    assert "approximate" in note and "0.1000, 0.1800, 0.1400" in note
    # folds drawn at random carry no such note
    (other,) = read_family(
        [Member(design="D-H1", protocol=p, result=result, label=label(p, "development"))]
    )
    assert not [n for n in other.notes if "origins in time order" in n]


def test_a_pair_beside_the_hypothesis_is_read_once_and_kept_out_of_the_family():
    """I05: each design compared logistic regression with and without class weights, and
    gradient boosting beside it; every pair was read twice (once each way), and the family's
    Holm adjustment counted six comparisons for two hypotheses."""
    from logos_design.model import Config

    from logos_execution.plan import pairs

    p = _protocols()["D-H1"]
    matrix = [
        Config(id="C1", model="logistic_regression", arm="imbalance:class_weight",
               role="compared", steps=[]),
        Config(id="C2", model="logistic_regression", arm="imbalance:none", role="baseline",
               steps=[]),
        Config(id="C3", model="gradient_boosting", arm="imbalance:class_weight",
               role="compared", steps=[]),
        Config(id="C4", model="gradient_boosting", arm="imbalance:none", role="reference",
               steps=[]),
    ]  # fmt: skip
    arms = ["imbalance:class_weight", "imbalance:none"]
    decisions = p.decisions.model_copy(update={"arms": arms})
    two = p.model_copy(
        update={"question_type": "compare_methods", "matrix": matrix, "decisions": decisions}
    )
    found = pairs(two)
    assert len(found) == 2 and {frozenset(x) for x in found} == {
        frozenset({"C1", "C2"}), frozenset({"C3", "C4"})
    }  # fmt: skip
