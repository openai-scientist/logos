"""Requirements of the published methods that code enforces: the strategy for events after the
exposure, the time zero the Methodologist reads, the emulation limitation and the missing-data
sentence of the plan."""

import copy

import pytest

from logos_experiment_design import rules
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import MISSING_DATA_SENSITIVITY, render_sap
from logos_experiment_design.review import DUTY, reviewed
from logos_experiment_design.tools.estimands import NO_EVENT, STRATEGIES
from tests.support import world
from tests.support.world import call


def with_strategy(strategy, note="no change of setting"):
    body = copy.deepcopy(world.ESTIMANDS)
    for estimand in body["estimands"]:
        estimand["intercurrent"] = {"strategy": strategy, "note": note}
    return body


@pytest.mark.parametrize("strategy", [*STRATEGIES, NO_EVENT])
def test_each_named_strategy_and_the_sixth_value_are_accepted(fresh, strategy):
    ctx, ws = fresh
    call(ctx, ws, "show_levels", **world.LEVELS)
    result = call(ctx, ws, "define_estimands", **with_strategy(strategy))
    assert "error" not in result
    assert ws.get("estimands")["H1"]["intercurrent"]["strategy"] == strategy


@pytest.mark.parametrize(
    "strategy", ["while on treatment", "ignore the events", "", "Hypothetical"]
)
def test_another_strategy_is_refused_and_the_options_are_named(fresh, strategy):
    ctx, ws = fresh
    call(ctx, ws, "show_levels", **world.LEVELS)
    refused = call(ctx, ws, "define_estimands", **with_strategy(strategy))["error"]
    assert "estimand.intercurrent.strategy" in refused
    for option in (*STRATEGIES, NO_EVENT):
        assert option in refused
    assert ws.get("estimands") is None


def test_no_event_recorded_needs_its_reason(fresh):
    ctx, ws = fresh
    call(ctx, ws, "show_levels", **world.LEVELS)
    refused = call(ctx, ws, "define_estimands", **with_strategy(NO_EVENT, note=" "))["error"]
    assert "estimand.intercurrent.note is empty" in refused


def test_the_researcher_sees_the_strategy_when_asked_to_approve():
    from logos_experiment_design.tools.estimands import DefineArgs, describe_estimands

    text = describe_estimands(DefineArgs.model_validate(with_strategy("while_on_treatment")))
    assert "Events after the exposure: while on treatment." in text


def _kinds(ws):
    return [i["kind"] for i in ws.get("dags")["H1"]["limitations"]]


def test_an_emulation_that_holds_has_no_emulation_limitation(fresh):
    ctx, ws = fresh
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]
    assert _kinds(ws) == []


def test_unshown_time_zero_says_the_emulation_does_not_hold(fresh):
    ctx, ws = fresh
    # the timeline puts the exposure on the tier of the outcome: neither comes first
    world.place_tier(ws, "RemoteWork", "after")
    result = call(ctx, ws, "set_dag", **world.DAG)
    assert _kinds(ws) == ["time_zero_not_shown", "emulation_not_held"]
    (text,) = [t for t in result["limitations"] if "emulation does not hold" in t]
    assert "the table does not show time zero" in text
    assert "adjusted association" in text and "confounding by" not in text


def test_a_declared_residual_confounder_says_the_emulation_does_not_hold(fresh):
    ctx, ws = fresh
    dag = {
        **world.DAG,
        "nodes": [*world.DAG["nodes"], {"name": "SocialStatus", "measured": False}],
        "edges": [*world.DAG["edges"], ["SocialStatus", "RemoteWork"], ["SocialStatus", "JobSat"]],
    }
    assert call(ctx, ws, "set_dag", **dag, residual_confounders=["SocialStatus"])["ok"]
    assert _kinds(ws) == ["residual_confounding", "emulation_not_held"]
    emulation = ws.get("dags")["H1"]["limitations"][-1]["text"]
    assert "the confounding by SocialStatus stays open" in emulation
    assert "table does not show time zero" not in emulation


def test_both_reasons_are_named_and_the_claim_type_is_not_changed(fresh):
    ctx, ws = fresh
    world.place_tier(ws, "RemoteWork", "after")
    dag = {
        **world.DAG,
        "nodes": [*world.DAG["nodes"], {"name": "SocialStatus", "measured": False}],
        "edges": [*world.DAG["edges"], ["SocialStatus", "RemoteWork"], ["SocialStatus", "JobSat"]],
    }
    assert call(ctx, ws, "set_dag", **dag, residual_confounders=["SocialStatus"])["ok"]
    emulation = ws.get("dags")["H1"]["limitations"][-1]["text"]
    assert "stays open and the table does not show time zero" in emulation
    assert {h["claim_type"] for h in ws.get("hypotheses")} >= {"causal"}


def test_the_methodologist_reads_the_time_zero_and_the_time_order_of_the_exposure(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="adjustment")
    call(ctx, ws, "set_protocol", **world.PROTOCOLS[0])
    world.place_tier(ws, "RemoteWork", "concurrent", status="proposed")
    shown = reviewed(ws)["time_zero"]
    assert shown == {
        "H1": {
            "stated": world.TARGET_TRIAL["time_zero"],
            "exposure": "RemoteWork",
            "exposure_time_status": "proposed",
        }
    }
    assert list(reviewed(ws))[:2] == ["hypotheses", "time_zero"]
    assert "time zero" in DUTY and "time_zero" in DUTY


def test_a_confirmed_exposure_on_the_tier_of_its_outcome_does_not_read_as_a_shown_time_zero(
    tmp_path,
):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="adjustment")
    call(ctx, ws, "set_protocol", **world.PROTOCOLS[0])
    assert reviewed(ws)["time_zero"]["H1"]["exposure_time_status"] == "confirmed"
    world.place_tier(ws, "JobSat", "concurrent")
    assert reviewed(ws)["time_zero"]["H1"]["exposure_time_status"] == "not_before_outcome"
    world.place_tier(ws, "JobSat", "concurrent", status="proposed")
    assert reviewed(ws)["time_zero"]["H1"]["exposure_time_status"] == "proposed"


def test_the_sap_states_the_missing_data_handling_and_the_sensitivity_analysis(planned):
    _, ws = planned
    text = render_sap(assemble(ws))
    assert MISSING_DATA_SENSITIVITY in text
    assert "Missing data: complete_case." in text
    assert "execution stage's missing-data setting" in MISSING_DATA_SENSITIVITY
    assert not any(c.isdigit() for c in MISSING_DATA_SENSITIVITY)


def test_the_cards_state_the_new_requirements_with_the_right_status():
    found = {r.text: r for card in rules.METHOD_CARDS for r in card.requirements}

    def one(start):
        (req,) = [r for text, r in found.items() if text.startswith(start)]
        return req

    assert one("Name one of the five strategies").status == "check"
    assert one("State a time zero of follow-up").status == "check"
    assert one("Define time zero as the point").status == "guidance"
    assert "Methodologist" in one("Define time zero as the point").text
    assert one("Say that the emulation fails").status == "check"
    assert one("State what the researcher has already seen").status == "check"
    assert one("State in the analysis plan how the missing data").status == "check"
    for start in (
        "Control for each covariate",
        "Exclude from the adjustment set any variable known",
        "Choose the number of repetitions",
    ):
        assert one(start).status == "different" and one(start).detail


def test_the_reviewer_reads_the_findings_and_dictionary_but_never_a_release_answer():
    from types import SimpleNamespace

    from logos_experiment_design.review import readable

    stored = {
        "snapshot": {
            "findings": [{"id": "near_copy:Pay", "check_id": "near_copy"}],
            "dictionary": [{"column": "Pay", "unit": "USD"}],
        },
        "decision_rules": {"H1": {"sesoi": 0.2}},
        "sesoi_statements": {"H1": {"sesoi": 0.2}},
        "release_answers": {"R1": {"columns": {"Pay": {"sd": 0.4172}}}},
    }
    shown = readable(SimpleNamespace(get=lambda name: stored.get(name)))
    assert shown["dictionary"] == {"Pay": {"column": "Pay", "unit": "USD"}}
    assert shown["findings"] == [{"id": "near_copy:Pay", "check_id": "near_copy"}]
    assert "release_answers" not in shown and "0.4172" not in str(shown)
