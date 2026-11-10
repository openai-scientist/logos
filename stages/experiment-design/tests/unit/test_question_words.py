"""The questions the researcher reads say what the plan does: the adjustment set of a claim with no
diagram, an association read as an association, a margin whose source label is true, and reasons
cut at the end of a sentence."""

from logos_engine.harness import bound_workspace

from logos_experiment_design.tools import decision, design_tools
from logos_experiment_design.tools.decision import margin_source_words
from logos_experiment_design.tools.estimands import DefineArgs, describe_estimands
from logos_experiment_design.tools.lock import LOCK_PLAN, _clip, plan_words
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call


def lock_words(ws) -> str:
    held = next(t for t in design_tools() if t.action == LOCK_PLAN)
    with bound_workspace(ws):
        return held.describe(None)


def test_a_claim_without_a_diagram_shows_the_covariates_of_its_program(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    programs = mapping(ws, "programs")
    put(ws, "programs", {**programs, "H2": {**programs["H2"], "covariates": ["WorkExp", "Age"]}})
    text = plan_words(ws)
    assert "no diagram" not in text
    head = "H2: RemoteWork -> ConvertedCompYearly\n"
    assert f"{head}  Adjusts for: WorkExp, Age (code chose, 1 left out)." in text


def test_a_program_with_no_covariates_adjusts_for_nothing(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    assert "H3: AISelect -> JobSat\n  Adjusts for: nothing (code chose, 6 left out)." in plan_words(
        ws
    )


def test_an_association_is_not_worded_as_an_effect(tmp_path):
    _, ws = world.world(tmp_path)
    lines = describe_estimands(DefineArgs.model_validate(world.ESTIMANDS), ws).splitlines()
    assert lines[0].startswith("For every hypothesis: population employed professional developers")
    assert lines[1].startswith("H1: the effect of RemoteWork (Remote compared with In-person) on ")
    assert lines[2].startswith(
        "H2: the association between RemoteWork and log ConvertedCompYearly "
        "(Remote compared with In-person)."
    )
    assert not any("these estimands" in line for line in lines)
    per_unit = DefineArgs.model_validate(
        {
            "estimands": [
                {
                    **world.ESTIMANDS["estimands"][2],
                    "exposure": {"variable": "x", "contrast": "per unit"},
                }
            ]
        }
    )
    text = describe_estimands(per_unit, ws)
    assert "the association between x and JobSat (per one more unit of x)." in text
    assert text.startswith("For this hypothesis: population employed professional developers")


PUBLISHED = {"measure": "correlation", "low": -0.76, "high": -0.76, "card_ids": ["card-7"]}


def _correlation_world(tmp_path, monkeypatch, found):
    """H1 is read as a correlation, so that a published correlation can give its margin."""
    hypothesis_set = world.set_dict()
    hypothesis_set["hypotheses"][0]["prior_effect_range"] = found
    hypothesis_set["hypotheses"][0]["evidence_trail"] = [
        {"cell": {"exposure": "x", "outcome": "y"}, "card_ids": ["card-7"]}
    ]
    ctx, ws = world.world(tmp_path, hypothesis_set=hypothesis_set)
    world.fill(ctx, ws, until="decision_rules")
    monkeypatch.setattr(decision, "_metric", lambda _ws, _hid: "pearson_r")
    return ctx, ws


def _literature(**changes):
    base = {k: v for k, v in world.RULES[0].items() if k != "sesoi"}
    return {**base, "sesoi_source_kind": "literature", "sesoi_card_id": "card-7", **changes}


def test_a_margin_the_convention_caps_is_labelled_a_convention(tmp_path, monkeypatch):
    ctx, ws = _correlation_world(tmp_path, monkeypatch, PUBLISHED)
    result = call(ctx, ws, "set_decision_rule", **_literature())
    assert result["ok"]
    stored = mapping(ws, "decision_rules")["H1"]
    assert stored["sesoi"] == decision.SMALL_R and stored["sesoi_source_kind"] == "convention"
    assert "literature" not in stored["sesoi_source"] and "0.76" in stored["sesoi_source"]
    shown = margin_source_words(ws, "H1", stored)
    assert shown.startswith("convention:") and "literature" not in shown
    assert "a correlation of size 0.76" in shown and "r = 0.76" not in shown
    assert "of size 0.76" in stored["sesoi_source"] and "r = 0.76" not in stored["sesoi_source"]


def test_a_margin_the_convention_caps_is_asked_like_any_convention(tmp_path, monkeypatch):
    ctx, ws = _correlation_world(tmp_path, monkeypatch, PUBLISHED)
    assert call(ctx, ws, "set_decision_rule", **_literature())["ok"]
    assert len(ctx.asked) == 1 and "H1" in ctx.asked[0]
    again = call(ctx, ws, "set_decision_rule", **_literature())
    assert again["ok"] and len(ctx.asked) == 1  # one value of one hypothesis is asked once


def test_a_published_margin_below_the_small_effect_stays_literature_and_shows_the_doubt(
    tmp_path, monkeypatch
):
    ctx, ws = _correlation_world(tmp_path, monkeypatch, {**PUBLISHED, "low": 0.06, "high": 0.2})
    assert call(ctx, ws, "set_decision_rule", **_literature())["ok"]
    stored = mapping(ws, "decision_rules")["H1"]
    assert stored["sesoi"] == 0.06 and stored["sesoi_source_kind"] == "literature"
    shown = margin_source_words(ws, "H1", stored)
    assert shown.startswith("literature:") and "check that it measures this pair" in shown
    assert "has size 0.06" in shown
    assert not ctx.asked


def test_a_literature_margin_the_cards_do_not_give_is_refused(tmp_path, monkeypatch):
    ctx, ws = _correlation_world(tmp_path, monkeypatch, None)
    rule = {**_literature(), "sesoi": 0.5}
    refused = call(ctx, ws, "set_decision_rule", **rule)["error"]
    assert "is not in any quote" in refused and mapping(ws, "decision_rules") == {}


def test_every_hypothesis_is_listed_with_its_margin_and_source(tmp_path, monkeypatch):
    ctx, ws = _correlation_world(tmp_path, monkeypatch, PUBLISHED)
    world.decline_convention(ctx, ws, "H2")
    world.decline_convention(ctx, ws, "H3")
    for body in (_literature(), world.RULES[1], world.RULES[2]):
        assert call(ctx, ws, "set_decision_rule", **body)["ok"], body
    text = lock_words(ws)
    for hid, kind in (("H1", "convention:"), ("H2", "researcher:"), ("H3", "researcher:")):
        block = text.split(f"{hid}")[1].split("Tested at level")[0]
        assert "Smallest effect that matters:" in block and kind in block


def test_a_reason_is_cut_at_the_end_of_a_sentence():
    text = "The first reason is short. The second reason goes on and on and on past the limit."
    assert _clip(text, 40) == "The first reason is short."
    assert _clip("one two three four five six seven", 20) == "one two three fou..."
    assert _clip("short.", 40) == "short."


def test_the_lock_question_of_three_hypotheses_leaves_room_for_a_fourth(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    text = plan_words(ws)
    footer = len(text.split("Level 0.05")[1]) + len("Level 0.05")
    per_hypothesis = (len(text) - footer) / 3
    assert footer + 4 * (per_hypothesis + 80) < 1500


def test_the_lock_question_shows_the_chance_of_each_verdict_from_the_diagnosis(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    text = lock_words(ws)
    assert "Chance of each verdict, from the design diagnosis" in text
    assert "H1: if the effect is the margin, " in text
    assert "; if there is none, " in text
    assert all("outcomes" in entry for entry in mapping(ws, "diagnosis").values())
