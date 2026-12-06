def test_percentage_points_convert_to_the_log_odds_ratio_at_the_share():
    import math

    from logos_experiment_design.tools.margin import points_to_log_odds

    # from 20% to 25%: the odds go from 0.25 to one third
    assert math.isclose(points_to_log_odds(0.20, 5), math.log((0.25 / 0.75) / (0.20 / 0.80)))
    # no room upward: the same step is read downward
    assert math.isclose(points_to_log_odds(0.97, 5), math.log((0.97 / 0.03) / (0.92 / 0.08)))
    # positive control: a step with room neither way, and a step of nothing, give no margin
    assert points_to_log_odds(0.5, 60) is None and points_to_log_odds(0.5, 0) is None


def _slope_on_work_experience(tmp_path):
    """The world with H1 as a slope per year of ``WorkExp``, its spread released."""
    from logos_engine.harness import Actor

    from logos_experiment_design.tools.decision import _release_spread
    from logos_experiment_design.workspace import mapping, put
    from tests.support import world

    ctx, ws = world.world(tmp_path)
    world.build(ctx, ws)
    hypotheses = [
        {**h, "exposure": ["WorkExp"]} if h["id"] == "H1" else h for h in ws.get("hypotheses")
    ]
    put(ws, "hypotheses", hypotheses, Actor.code)
    programs = mapping(ws, "programs")
    programs["H1"] = {**programs["H1"], "exposure": ["WorkExp"]}
    put(ws, "programs", programs, Actor.code)
    estimands = mapping(ws, "estimands")
    estimands["H1"] = {**estimands["H1"], "effect_measure": "linear_coefficient"}
    put(ws, "estimands", estimands, Actor.code)
    _release_spread(ctx, ws, "H1")
    return ws, programs


def test_a_share_of_the_outcome_spread_is_offered_for_a_slope_only_in_the_units_of_its_exposure(
    tmp_path,
):
    from logos_engine.harness import Actor, bound_workspace

    from logos_experiment_design import releases, sesoi_points
    from logos_experiment_design.workspace import put

    ws, programs = _slope_on_work_experience(tmp_path)
    with bound_workspace(ws):

        def shares() -> dict[str, float]:
            points = sesoi_points.sesoi_range(ws, "H1")
            return {p["id"]: p["value"] for p in points if p["kind"] == "outcome_sd_share"}

        # positive control: on the exposure as recorded, k * SD_y / IQR_x per unit of the exposure
        sd_y, iqr_x = releases.released_sd(ws, "JobSat"), releases.released_iqr(ws, "WorkExp")
        assert sd_y and iqr_x
        assert shares()["sd_0.2"] == float(f"{0.2 * sd_y / iqr_x:.4g}")
        assert sesoi_points.share_gap(ws, "H1") is None
        # the program regresses on a transformed exposure: its spread on that scale is not
        # released, so k * SD_y would be read in outcome units per unit of the new exposure
        programs["H1"] = {
            **programs["H1"],
            "transforms": [{"kind": "log", "variables": ["WorkExp"]}],
        }
        put(ws, "programs", programs, Actor.code)
        assert shares() == {}
        assert sesoi_points.share_gap(ws, "H1")


def test_a_literature_point_names_the_card_and_standing_of_the_effect_that_gave_it(tmp_path):
    from logos_engine.harness import Actor, bound_workspace

    from logos_experiment_design import sesoi_points
    from logos_experiment_design.workspace import put

    ws, _ = _slope_on_work_experience(tmp_path)

    def literature(published: dict, *, large: bool = False) -> dict | None:
        found = {"measure": "correlation", "card_ids": ["c1", "c2"], **published}
        hypotheses = [
            {**h, "prior_effect_range": found} if h["id"] == "H1" else h
            for h in ws.get("hypotheses")
        ]
        put(ws, "hypotheses", hypotheses, Actor.code)
        points = sesoi_points.sesoi_range(ws, "H1")
        return next((p for p in points if p["kind"] == "literature"), None)

    with bound_workspace(ws):
        # the smallest effect is quoted by the indirect card c2, not by the first card c1
        point = literature(
            {"low": 0.1, "high": 0.3, "smallest": {"value": 0.1, "card_id": "c2", "indirect": True}}
        )
        assert point and point["card_id"] == "c2" and point["indirect"] is True
        # positive control: the same range with a direct card names it and is not indirect
        point = literature(
            {
                "low": 0.1,
                "high": 0.3,
                "smallest": {"value": 0.1, "card_id": "c2", "indirect": False},
            }
        )
        assert point and point["card_id"] == "c2" and "indirect" not in point
        # a published size above the conventional small one is the convention, not a card's
        assert (
            literature(
                {
                    "low": 0.4,
                    "high": 0.6,
                    "smallest": {"value": 0.4, "card_id": "c1", "indirect": False},
                }
            )
            is None
        )


def test_the_power_curve_is_that_of_the_two_sided_test_even_for_a_signed_claim(tmp_path):
    import pytest
    from logos_engine.harness import Actor, bound_workspace
    from logos_tables.power import slope_power

    from logos_experiment_design import sesoi_points
    from logos_experiment_design.workspace import put

    ws, _ = _slope_on_work_experience(tmp_path)
    signed = [{**h, "prediction": "> 0"} if h["id"] == "H1" else h for h in ws.get("hypotheses")]
    put(ws, "hypotheses", signed, Actor.code)
    with bound_workspace(ws):
        curve = sesoi_points.power_curve(ws, "H1", [{"id": "small", "value": 0.05}])
    assert curve and curve["sided"] == "two"
    shown = curve["assumptions"]
    expected = slope_power(
        0.05,
        curve["n"],
        curve["alpha"],
        curve["n_covariates"],
        shown["sd_y"],
        shown["sd_x"],
        shown["r2_x_covariates"],
        two_sided=True,
    )
    assert curve["points"][0]["power"] == pytest.approx(expected)
    # without the release of the exposure's R squared the power is an upper bound, and says so
    assert shown["r2_x_covariates"] == 0.0 and "upper bound" in shown["r2_x_note"]


def test_the_plan_power_curve_uses_the_exposure_fit_after_refreshing_the_cohort(tmp_path):
    import pytest
    from logos_engine.harness import Actor, bound_workspace
    from scipy.stats import f, ncf

    from logos_experiment_design import sesoi_points
    from logos_experiment_design.plan import assemble
    from logos_experiment_design.tools.aside import record_aside
    from logos_experiment_design.workbench import build
    from logos_experiment_design.workspace import diagnosis_alpha, hypotheses_of, mapping, put

    ws, programs = _slope_on_work_experience(tmp_path)
    with bound_workspace(ws):
        # Age and WorkExp covary in the data host's frame.
        updated = {**programs, "H1": {**programs["H1"], "covariates": ["Age"]}}
        put(ws, "programs", updated, Actor.code)
        reference = sesoi_points.power_curve(ws, "H1", [{"id": "small", "value": 0.2}])
        spread = reference["assumptions"]
        slope = 2 * spread["sd_y"] / (spread["sd_x"] * reference["n"] ** 0.5)
        points = [{"id": "small", "value": slope}]
        before = sesoi_points.power_curve(ws, "H1", points)
        assert before["assumptions"]["r2_x_covariates"] == 0
        rules = mapping(ws, "decision_rules")
        put(
            ws,
            "decision_rules",
            {**rules, "H1": {**rules["H1"], "sesoi_range": points, "power_curve": before}},
            Actor.code,
        )
        build.refresh_cohort_diagnosis(ws.ctx, ws, "H1")
        plan = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")
        curve = plan["decision_rule"]["power_curve"]
        other = next(h["id"] for h in hypotheses_of(ws) if h["id"] != "H1")
        record_aside(ws, other, "the twin could not estimate the effect")
        updated_plan = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")
        updated_curve = updated_plan["decision_rule"]["power_curve"]
        assert updated_curve["alpha"] == diagnosis_alpha(ws, "H1") > curve["alpha"]
    assumptions = curve["assumptions"]
    r2 = assumptions["r2_x_covariates"]
    assert 0 < r2 < 1
    partial = (slope * assumptions["sd_x"] / assumptions["sd_y"]) ** 2 * (1 - r2)
    df = curve["df_den"]
    expected = ncf.sf(f.isf(curve["alpha"], 1, df), 1, df, partial / (1 - partial) * (df + 2))
    assert curve["points"][0]["power"] == pytest.approx(expected)
    assert curve["points"][0]["power"] < before["points"][0]["power"]
    assert updated_curve["points"][0]["power"] > curve["points"][0]["power"]


def test_the_agent_sets_every_margin_in_one_call_as_its_own_and_the_researcher_outranks_it(
    tmp_path,
):
    from logos_engine.harness import Actor, bound_workspace

    from logos_experiment_design import ledger
    from logos_experiment_design.workbench import state
    from logos_experiment_design.workspace import mapping
    from tests.support import world

    ctx, ws = world.world(tmp_path)
    world.build(ctx, ws)
    ids = [h["id"] for h in ws.get("hypotheses")]
    copied = -0.2345
    ws.put(
        state.FIRST_ANSWERS,
        {**(ws.get(state.FIRST_ANSWERS) or {}), "H1": {"estimate": copied}},
        Actor.code,
    )
    # the size of the estimate the exploration rows gave is refused, for that entry only
    out = world.call(
        ctx,
        ws,
        "set_margin",
        proposals=[
            {"hypothesis_id": "H1", "source": "own", "value": abs(copied), "reason": "x" * 25}
        ],
    )
    assert "exploration rows" in out["results"][0]["error"]
    with bound_workspace(ws):
        assert ledger.margin_in_force(ws, "H1") is None
    proposals = [
        {"hypothesis_id": hid, "source": "own", "value": 0.37, "reason": "a reader would act on it"}
        for hid in ids
    ]
    out = world.call(ctx, ws, "set_margin", proposals=proposals)
    assert [r["decided_by"] for r in out["results"]] == ["agent"] * len(ids)
    assert ctx.asked == []  # no question was put to the researcher
    with bound_workspace(ws):
        rules = mapping(ws, "decision_rules")
        for hid in ids:
            held = ledger.margin_in_force(ws, hid)
            assert held is not None and held.by == "agent" and held.reason
            assert rules[hid]["sesoi_source_kind"] == "agent"
            assert rules[hid]["sesoi_state"] == "not_asked"  # no answer of theirs stands
            assert not [g for g in state.gaps_of(ws) if g["kind"] == "sesoi_not_set"]
    # the researcher's answer outranks the proposal and a later proposal leaves it
    world.margin(ctx, ws, "H1", "1")
    again = world.call(ctx, ws, "set_margin", proposals=proposals[:1])
    assert again["results"][0]["kept"] == "the researcher's answer"
    with bound_workspace(ws):
        held = ledger.margin_in_force(ws, "H1")
        assert held is not None and held.by == "researcher" and held.value == 1.0
        assert mapping(ws, "decision_rules")["H1"]["sesoi_source_kind"] == "researcher"
