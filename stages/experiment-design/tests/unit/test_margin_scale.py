"""The margin has a unit and a scale: a log odds margin is per standard deviation of a numeric
exposure, a heavy-tailed column gets no generic convention, a typed literature number is refused,
the trivial verdict does not claim more than the margin says, and the plan prints the smallest
effect the design detects beside the margin."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from logos_experiment_design import releases
from logos_experiment_design.plan import _rule, margin_unit
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.report.render import _decision_lines
from logos_experiment_design.science.noncentrality import detectable_effect, scaled_power
from logos_experiment_design.tools import decision
from logos_experiment_design.tools.decision import LOG_ODDS, SMALL_BY_METRIC
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call

SMALL_LOG_ODDS = 0.363  # Cohen's small d of 0.2 times pi over the square root of three


def _logistic_world(monkeypatch, spreads, *, measure="scale", transforms=(), tails=None):
    """H1 is a logistic regression of a binary event on the numeric exposure ``age``."""
    program = {"exposure": ["age"], "outcome": ["event"], "transforms": list(transforms)}
    rows = {
        "age": {"type": "numeric", "measure": measure},
        "event": {"type": "categorical", "measure": "nominal"},
    }
    monkeypatch.setattr(decision, "_metric", lambda _ws, _hid: LOG_ODDS)
    monkeypatch.setattr(
        decision, "hypothesis_of", lambda _ws, _hid: {"exposure": ["age"], "outcome": ["event"]}
    )
    monkeypatch.setattr(decision, "variables_of", lambda _ws: rows)
    monkeypatch.setattr(
        decision, "mapping", lambda _ws, key: {"H1": program} if key == "programs" else {}
    )
    monkeypatch.setattr(decision, "limits_of", lambda _ws: SimpleNamespace(tail_ratio_limit=6.0))
    monkeypatch.setattr(releases, "released_sd", lambda _ws, column: spreads.get(column))
    monkeypatch.setattr(
        releases, "released_tail_ratio", lambda _ws, column: (tails or {}).get(column)
    )


def test_a_log_odds_margin_of_a_numeric_exposure_is_per_standard_deviation(monkeypatch):
    _logistic_world(monkeypatch, {"age": 12.0})
    per_year = decision.convention_value(None, "H1")[0]
    assert per_year == pytest.approx(SMALL_LOG_ODDS / 12, rel=1e-3)
    # by hand: one standard deviation moves the log odds by 0.363, an odds ratio of 1.44
    assert math.exp(per_year * 12) == pytest.approx(1.4378, abs=1e-3)


def test_the_log_odds_margin_scales_with_the_unit_of_the_exposure(monkeypatch):
    _logistic_world(monkeypatch, {"age": 12.0})
    years = decision.convention_value(None, "H1")[0]
    _logistic_world(monkeypatch, {"age": 144.0})  # the same ages in months
    months = decision.convention_value(None, "H1")[0]
    assert months == pytest.approx(years / 12, rel=1e-3)


def test_an_odds_ratio_of_four_per_standard_deviation_is_beyond_the_margin(monkeypatch):
    _logistic_world(monkeypatch, {"age": 12.0})
    margin = decision.convention_value(None, "H1")[0]
    estimate = math.log(4) / 12  # a strong effect: odds ratio 4 per standard deviation
    assert estimate > margin
    # the margin of one unit that ignored the spread swallowed it, as a "trivial" effect
    assert estimate < SMALL_BY_METRIC[LOG_ODDS]


def test_a_log_odds_margin_of_a_contrast_keeps_the_value_of_the_metric(monkeypatch):
    _logistic_world(monkeypatch, {"age": 12.0}, measure="nominal")
    assert decision.convention_value(None, "H1") == (SMALL_BY_METRIC[LOG_ODDS], "")


def test_a_log_odds_margin_is_refused_for_a_transformed_unreleased_or_heavy_exposure(monkeypatch):
    _logistic_world(monkeypatch, {"age": 12.0}, transforms=[{"variables": ["age"]}])
    value, why = decision.convention_value(None, "H1")
    assert value is None and "age is transformed" in why
    _logistic_world(monkeypatch, {})
    value, why = decision.convention_value(None, "H1")
    assert value is None and "no spread of age" in why
    _logistic_world(monkeypatch, {"age": 12.0}, tails={"age": 29.2})
    value, why = decision.convention_value(None, "H1")
    assert value is None and "heavy tails" in why


def test_the_tail_ratio_of_a_lognormal_column_matches_its_closed_form():
    levels = [0.01, 0.25, 0.75, 0.99]
    sigma = 2.0
    values = [math.exp(sigma * stats.norm.ppf(q)) for q in levels]
    column = {"kind": "numeric", "quantiles": {"levels": levels, "values": values}}
    by_hand = (math.exp(sigma * 2.3263) - math.exp(-sigma * 2.3263)) / (
        math.exp(sigma * 0.6745) - math.exp(-sigma * 0.6745)
    )
    assert releases.tail_ratio(column) == pytest.approx(by_hand, rel=1e-3)
    assert by_hand > 6.0  # the default limit
    normal = [stats.norm.ppf(q) for q in levels]
    column["quantiles"]["values"] = normal
    assert releases.tail_ratio(column) == pytest.approx(3.45, abs=0.01)  # a normal variable


def _convention_error(tmp_path, frame):
    ctx, ws = world.world(tmp_path, frame=frame)
    world.fill(ctx, ws, until="decision_rules")
    base = {k: v for k, v in world.RULES[0].items() if k != "sesoi"}
    return call(ctx, ws, "set_decision_rule", **{**base, "sesoi_source_kind": "convention"})


def test_a_convention_is_refused_on_a_heavy_tailed_outcome(tmp_path):
    frame = world.make_frame()
    rng = np.random.default_rng(5)
    heavy = frame.assign(JobSat=np.exp(rng.normal(0.0, 2.0, len(frame))))  # a lognormal, sigma 2
    refused = _convention_error(tmp_path, heavy)["error"]
    assert "heavy tails" in refused and "JobSat" in refused
    assert "literature, instrument or researcher" in refused


def test_a_convention_on_a_light_tailed_outcome_is_still_computed(tmp_path):
    """Positive control: the same refusal does not fire on the table of the other tests."""
    result = _convention_error(tmp_path, world.make_frame())
    assert result["ok"] and result["sesoi"] > 0


def test_a_typed_literature_number_with_no_published_correlation_is_refused(tmp_path):
    hypothesis_set = world.set_dict()
    hypothesis_set["hypotheses"][0]["evidence_trail"] = [
        {"cell": {"exposure": "x", "outcome": "y"}, "card_ids": ["card-7"]}
    ]
    ctx, ws = world.world(tmp_path, hypothesis_set=hypothesis_set)
    world.fill(ctx, ws, until="decision_rules")
    base = {k: v for k, v in world.RULES[0].items() if k != "sesoi"}
    asked = {**base, "sesoi_source_kind": "literature", "sesoi_card_id": "card-7", "sesoi": 0.5}
    refused = call(ctx, ws, "set_decision_rule", **asked)["error"]
    assert "is not in any quote" in refused and "researcher, instrument or convention" in refused
    assert ws.get("decision_rules") is None


def test_the_smallest_detectable_effect_matches_the_noncentrality_by_hand():
    # power 0.5 at the SESOI: the noncentrality is z_(0.975) = 1.95996; power 0.8 needs 2.80159
    assert detectable_effect(0.2, 0.5, 0.05, 0.8, 1000) == pytest.approx(
        0.2 * 2.80159 / 1.95996, rel=1e-4
    )
    assert detectable_effect(0.2, 0.8, 0.05, 0.8, 1000) == pytest.approx(0.2, rel=1e-9)
    # a design with power above the target detects less than the SESOI
    assert detectable_effect(0.2, 0.95, 0.05, 0.8, 1000) < 0.2
    # round trip: the power at the effect it returns is the target
    found = detectable_effect(0.2, 0.3, 0.05, 0.8, 1000)
    assert scaled_power(0.3, 0.05, found / 0.2, 1000) == pytest.approx(0.8, abs=1e-6)
    assert detectable_effect(0.2, 0.0001, 0.05, 0.8, 1_000_000) is None  # below its own alpha


def test_the_plan_prints_the_smallest_detectable_effect_and_the_unit_beside_the_margin(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="design_diagnosis")
    assert "mde" not in _rule(ws, "H1")  # no diagnosis yet: nothing to scale
    assert "error" not in call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    shown = _rule(ws, "H1")
    diagnosis = ws.get("diagnosis")["H1"]
    power = diagnosis["power"]
    edge = 0.5 / power["reps"]  # a power of 1 stands for a power half a replicate below it
    z_alpha = stats.norm.ppf(1 - diagnosis["alpha"] / 2)
    expected = (
        shown["sesoi"]
        * (z_alpha + stats.norm.ppf(ctx.settings.min_power))
        / (z_alpha + stats.norm.ppf(min(max(power["value"], edge), 1 - edge)))
    )
    assert shown["mde"] == pytest.approx(expected, rel=1e-3)
    assert shown["mde_power"] == ctx.settings.min_power
    assert shown["sesoi_unit"] == margin_unit(ws, "H1") == "JobSat units, between the two groups"
    lines = " ".join(_decision_lines({"decision_rule": shown}))
    assert "SESOI unit: JobSat units" in lines
    assert "Smallest effect the design detects with power" in lines


def test_the_equivalence_rule_prints_no_detectable_effect(tmp_path):
    """The power of an equivalence rule is the share of null replicates inside the band, which has
    no noncentrality to scale."""
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="design_diagnosis")
    call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    assert "mde" in _rule(ws, "H1")  # the same plan with a directional rule has one
    put(
        ws,
        "decision_rules",
        {**ws.get("decision_rules"), "H1": {**ws.get("decision_rules")["H1"], "direction": "≈ 0"}},
    )
    put(
        ws,
        "diagnosis",
        {**ws.get("diagnosis"), "H1": {**ws.get("diagnosis")["H1"], "direction": "≈ 0"}},
    )
    shown = _rule(ws, "H1")
    assert shown["direction"] == "≈ 0" and "mde" not in shown


@pytest.mark.parametrize("kind", ["convention", "literature", "instrument", "researcher"])
def test_the_trivial_verdict_does_not_say_too_small_to_matter(kind):
    rule = {"sesoi": 0.5, "direction": "> 0", "sesoi_source_kind": kind}
    rows = {r["verdict"]: r for r in interpretation("H1", rule, "confirmatory")}
    statement = rows["trivial"]["statement"]
    assert "matter" not in statement and "smaller than the margin the plan set" in statement
    assert ("generic convention" in statement) == (kind == "convention")
