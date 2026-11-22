import pytest

WORDS = "1 điểm (trên thang 0-20). Mình nghĩ vậy."


@pytest.mark.parametrize(
    ("option", "typed", "read", "recorded"),
    [
        ("approve", "", [], 10.0),  # positive control: a yes keeps the proposal
        ("other", "10", [], 10.0),
        ("other", "11", [], 11.0),  # S4: a number near the proposal is still the researcher's own
        ("other", "30", [], 30.0),
        # a margin typed with words is read, shown back and recorded on the researcher's yes
        ("other", WORDS, ["1"], 1.0),
        # positive control: two different numbers give no margin; the reader asks, nothing is kept
        ("other", "1 điểm hoặc 2 điểm", ["1", "2"], None),
    ],
)
def test_the_margin_the_researcher_types_is_the_margin_recorded(
    tmp_path, monkeypatch, option, typed, read, recorded
):
    from types import SimpleNamespace

    from logos_engine import statements
    from logos_engine.context import Answer
    from logos_engine.harness import bound_workspace

    from logos_experiment_design.tools.decision import _judge_margin
    from logos_experiment_design.workspace import mapping
    from tests.support import world

    def reader(ctx, name, **kwargs):
        found = [
            statements._Item(kind="margin", hypothesis="H1", value=v, quote=typed) for v in read
        ]
        return SimpleNamespace(output=statements._Read(items=found))

    monkeypatch.setattr(statements, "run_call_blocking", reader)
    ctx, ws = world.world(tmp_path)
    ctx.reply = ("researcher", "record", "")
    answer = Answer(option_id=option, label=option, text=typed, by="researcher")
    with bound_workspace(ws):
        _judge_margin(ctx, ws, "H1", 10.0, answer)
    held = mapping(ws, "sesoi_statements").get("H1")
    assert (held["sesoi"] if held else None) == recorded


def test_percentage_points_convert_to_the_log_odds_ratio_at_the_share():
    import math

    from logos_experiment_design.tools.margin import points_to_log_odds

    # from 20% to 25%: the odds go from 0.25 to one third
    assert math.isclose(points_to_log_odds(0.20, 5), math.log((0.25 / 0.75) / (0.20 / 0.80)))
    # no room upward: the same step is read downward
    assert math.isclose(points_to_log_odds(0.97, 5), math.log((0.97 / 0.03) / (0.92 / 0.08)))
    # positive control: a step with room neither way, and a step of nothing, give no margin
    assert points_to_log_odds(0.5, 60) is None and points_to_log_odds(0.5, 0) is None
