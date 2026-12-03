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
