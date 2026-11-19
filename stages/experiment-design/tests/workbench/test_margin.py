import pytest


@pytest.mark.parametrize(
    ("option", "typed", "recorded"),
    [
        ("approve", "", 10.0),  # positive control: a yes keeps the proposal
        ("other", "10", 10.0),
        ("other", "11", 11.0),  # S4: a number near the proposal is still the researcher's own
        ("other", "30", 30.0),
    ],
)
def test_the_margin_the_researcher_types_is_the_margin_recorded(tmp_path, option, typed, recorded):
    from logos_engine.context import Answer

    from logos_experiment_design.tools.decision import _judge_margin
    from logos_experiment_design.workspace import mapping
    from tests.support import world

    _, ws = world.world(tmp_path)
    answer = Answer(option_id=option, label=option, text=typed, by="researcher")
    _judge_margin(ws, "H1", 10.0, answer)
    assert mapping(ws, "sesoi_statements")["H1"]["sesoi"] == recorded


def test_percentage_points_convert_to_the_log_odds_ratio_at_the_share():
    import math

    from logos_experiment_design.tools.margin import points_to_log_odds

    # from 20% to 25%: the odds go from 0.25 to one third
    assert math.isclose(points_to_log_odds(0.20, 5), math.log((0.25 / 0.75) / (0.20 / 0.80)))
    # no room upward: the same step is read downward
    assert math.isclose(points_to_log_odds(0.97, 5), math.log((0.97 / 0.03) / (0.92 / 0.08)))
    # positive control: a step with room neither way, and a step of nothing, give no margin
    assert points_to_log_odds(0.5, 60) is None and points_to_log_odds(0.5, 0) is None
