import pytest
from logos_contract import CONTRACT_VERSION, RunCreateRequest
from logos_contract.actions import CATALOGUE, ActionType, Level, PermissionPolicy, Presence

from logos_engine.harness import effective_level, floor_note, policy_for


def _request(mode: str, stage: str, policy: dict | None = None) -> RunCreateRequest:
    body = {
        "contract_version": CONTRACT_VERSION,
        "platform_run_id": "pr-1",
        "stage_run_id": "sr-1",
        "stage_key": stage,
        "interaction_mode": mode,
        "models": {
            "stage": {"provider": "openai_compatible", "model": "a"},
            "review": {"provider": "openai_compatible", "model": "b"},
        },
        "token_budget": 1000,
        "callback_url": "http://platform.test/cb",
    }
    if policy is not None:
        body["permission_policy"] = policy
    return RunCreateRequest.model_validate(body)


@pytest.mark.parametrize(
    "mode,preset,presence", [("light", "milestones", "present"), ("auto", "autopilot", "away")]
)
def test_old_modes_map_to_presets(mode, preset, presence):
    p = policy_for(_request(mode=mode, stage="hypothesis"))
    assert p.presets["hypothesis"] == preset and p.presence == presence


def test_request_without_policy_behaves_as_before():
    """light reviews content afterwards and asks about spending, auto never asks."""
    judgment = ActionType(name="hypothesis.judge", group="content_judgment")
    spending = ActionType(name="hypothesis.spend", group="spending")
    light = policy_for(_request("light", "hypothesis"))
    auto = policy_for(_request("auto", "hypothesis"))
    assert effective_level(judgment, light, "hypothesis") is Level.do_then_review
    assert effective_level(spending, light, "hypothesis") is Level.must_ask
    assert light.presence is Presence.present
    assert effective_level(judgment, auto, "hypothesis") is Level.auto
    assert auto.presence is Presence.away


def test_an_explicit_co_work_policy_is_kept_in_light_mode():
    sent = {"presets": {"hypothesis": "co_work"}, "presence": "present"}
    p = policy_for(_request("light", "hypothesis", sent))
    judgment = ActionType(name="hypothesis.judge", group="content_judgment")
    assert effective_level(judgment, p, "hypothesis") is Level.must_ask


def test_request_policy_wins_over_the_mode():
    sent = {"presets": {"hypothesis": "milestones"}, "presence": "away"}
    p = policy_for(_request("light", "hypothesis", sent))
    assert p.presets["hypothesis"] == "milestones" and p.presence == "away"


def test_override_can_lower_to_the_floor_but_not_below():
    drafting = ActionType(name="hypothesis.draft_card", group="object_drafting")
    policy = PermissionPolicy(
        presets={"hypothesis": "co_work"}, overrides={"hypothesis.draft_card": "auto"}
    )
    assert effective_level(drafting, policy, "hypothesis") is Level.do_then_review


def test_pinned_override_to_auto_is_ignored():
    policy = PermissionPolicy(presets={}, overrides={"experiment_design.lock_plan": "auto"})
    lock = CATALOGUE["experiment_design.lock_plan"]
    assert effective_level(lock, policy, "experiment_design") is Level.must_ask


def test_verdict_hint_raises_acceptance_of_not_fit():
    accept = CATALOGUE["dataset.accept_fitness"]
    policy = PermissionPolicy(presets={"dataset": "milestones"}, overrides={})
    assert effective_level(accept, policy, "dataset", hint=Level.must_ask) is Level.must_ask


def test_unlisted_stage_uses_milestones():
    judgment = ActionType(name="x.judge", group="content_judgment")
    assert effective_level(judgment, PermissionPolicy(), "x") is Level.do_then_review


# The table of action groups by preset, written out from the design; "auto under cap" and
# "depends on verdict" are the levels before the cap and the verdict hint apply.
_A, _R, _Q = "auto", "do_then_review", "must_ask"
_TABLE = {
    "read_compute": (_A, _A, _A),
    "technical_fix": (_R, _A, _A),
    "content_judgment": (_Q, _R, _A),
    "object_drafting": (_Q, _R, _R),
    "spending": (_Q, _Q, _A),
    "acceptance": (_Q, _R, _R),
    "pinned": (_Q, _Q, _Q),
    "unseal": (_A, _A, _A),
}


@pytest.mark.parametrize("group", sorted(_TABLE))
def test_each_preset_gives_the_level_of_the_table(group):
    action = ActionType(name=f"x.{group}", group=group)
    levels = tuple(
        effective_level(action, PermissionPolicy(presets={"x": preset}), "x")
        for preset in ("co_work", "milestones", "autopilot")
    )
    assert levels == _TABLE[group]


def test_an_override_below_the_floor_is_refused_with_a_reason():
    drafting = ActionType(name="x.draft", group="object_drafting")
    low = PermissionPolicy(overrides={"x.draft": "auto"})
    assert floor_note(drafting, low) == (
        "the override auto for x.draft is below its floor do_then_review; do_then_review applies"
    )
    assert floor_note(drafting, PermissionPolicy(overrides={"x.draft": "must_ask"})) == ""


def test_the_researcher_may_raise_unseal_to_must_ask():
    unseal = ActionType(name="x.unseal", group="unseal")
    policy = PermissionPolicy(overrides={"x.unseal": "must_ask"})
    assert effective_level(unseal, policy, "x") is Level.must_ask


def test_auto_mode_means_away_even_when_the_policy_says_present():
    present = {"presets": {"hypothesis": "co_work"}, "presence": "present"}
    assert policy_for(_request("auto", "hypothesis", present)).presence is Presence.away
    assert policy_for(_request("light", "hypothesis", present)).presence is Presence.present
