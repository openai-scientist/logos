import pytest


@pytest.mark.parametrize(
    ("option", "typed", "recorded", "source_kind", "source"),
    [
        ("approve", "", 10.0, "agent_proposal_accepted", "accepted the agent's proposal"),
        ("other", "10", 10.0, "researcher", "supplied the value"),
        ("other", "11", 11.0, "researcher", "supplied the value"),
        ("other", "30", 30.0, "researcher", "supplied the value"),
        ("decline", "", 10.0, "convention", "A generic small effect computed by code"),
    ],
)
def test_margin_records_the_value_and_its_source(
    tmp_path, option, typed, recorded, source_kind, source
):
    from logos_engine.context import Answer

    from logos_experiment_design.handoff import (
        build_analysis_plan,
        build_experiment_index,
        build_preregistration,
        build_sap,
    )
    from logos_experiment_design.plan import _rule
    from logos_experiment_design.review import reviewed
    from logos_experiment_design.tools.decision import _judge_margin, margin_source_words
    from logos_experiment_design.workspace import mapping, put
    from tests.support import world

    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="decision_rules")
    answer = Answer(option_id=option, label=option, text=typed, by="researcher")
    _judge_margin(ws, "H1", 10.0, answer)
    statement = mapping(ws, "sesoi_statements").get("H1")
    assert statement is None if source_kind == "convention" else statement["sesoi"] == recorded
    rule = {
        "sesoi": recorded,
        "sesoi_source_kind": "convention",
        "sesoi_source": "A generic small effect computed by code",
        "direction": "> 0",
        "label": "exploratory",
    }
    put(ws, "decision_rules", {"H1": rule})
    result = world.call(ctx, ws, "set_robustness", **world.ROBUSTNESS[0])
    assert "error" not in result, result
    plan = build_analysis_plan(ws)
    item = next(hypothesis for hypothesis in plan.hypotheses if hypothesis["id"] == "H1")
    shown = item["decision_rule"]
    assert shown["sesoi_source_kind"] == source_kind
    assert source in shown["sesoi_source"]
    assert source in margin_source_words(ws, "H1", rule)

    program = item["program"]
    assert program["sesoi"] == recorded and program["sesoi_source"] == shown["sesoi_source"]
    forks = plan.robustness["H1"]["forks"]
    assert len(forks) > 1  # the agent's fork plus at least one comparison added by code
    assert all(fork["program"]["sesoi_source"] == program["sesoi_source"] for fork in forks)
    assert build_experiment_index(ws)["experiments"][0]["sesoi_source"] == program["sesoi_source"]
    assert reviewed(ws)["hypotheses"][0]["program"] == program
    program_line = f"- SESOI: {recorded:g} ({program['sesoi_source']})"
    assert program_line in build_sap(ws).split("#### Program", 1)[1].split("#### Decision rule")[0]
    analyses = build_preregistration(ws).split("## Analyses")[1].split("## Inference")[0]
    assert program_line in analyses

    # A stored answer for another value must not be attributed to this computation.
    rule["sesoi"] = 12.0
    put(ws, "decision_rules", {"H1": rule})
    shown = _rule(ws, "H1")
    assert shown["sesoi_source_kind"] == "convention"
    assert shown["sesoi_unconfirmed"]
    assert "computed by code" in margin_source_words(ws, "H1", rule)


def test_percentage_points_convert_to_the_log_odds_ratio_at_the_share():
    import math

    from logos_experiment_design.tools.margin import points_to_log_odds

    # from 20% to 25%: the odds go from 0.25 to one third
    assert math.isclose(points_to_log_odds(0.20, 5), math.log((0.25 / 0.75) / (0.20 / 0.80)))
    # no room upward: the same step is read downward
    assert math.isclose(points_to_log_odds(0.97, 5), math.log((0.97 / 0.03) / (0.92 / 0.08)))
    # positive control: a step with room neither way, and a step of nothing, give no margin
    assert points_to_log_odds(0.5, 60) is None and points_to_log_odds(0.5, 0) is None
