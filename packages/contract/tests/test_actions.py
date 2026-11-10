import pytest
from pydantic import ValidationError

from logos_contract import (
    CATALOGUE,
    CONTRACT_VERSION,
    FLOORS,
    LEVEL_ORDER,
    PRESET_LEVELS,
    ActionGroup,
    Level,
    ModelRole,
    PermissionPolicy,
    Preset,
    RunCreateRequest,
)


def test_preset_table_matches_the_design():
    assert PRESET_LEVELS[Preset.milestones][ActionGroup.content_judgment] is Level.do_then_review
    assert PRESET_LEVELS[Preset.autopilot][ActionGroup.spending] is Level.auto
    assert PRESET_LEVELS[Preset.co_work][ActionGroup.technical_fix] is Level.do_then_review
    assert all(PRESET_LEVELS[p][ActionGroup.pinned] is Level.must_ask for p in Preset)
    assert all(set(PRESET_LEVELS[p]) == set(ActionGroup) for p in Preset)


def test_floors_and_level_order():
    assert FLOORS == {
        ActionGroup.object_drafting: Level.do_then_review,
        ActionGroup.acceptance: Level.do_then_review,
        ActionGroup.pinned: Level.must_ask,
    }
    assert [LEVEL_ORDER[level] for level in Level] == [0, 1, 2]


def test_every_catalogue_entry_is_named_by_its_key():
    assert all(key == action.name for key, action in CATALOGUE.items())
    assert CATALOGUE["execution.unseal"].group is ActionGroup.unseal
    assert CATALOGUE["dataset.accept_fitness"].group is ActionGroup.acceptance
    assert CATALOGUE["paper.export"].group is ActionGroup.pinned


def test_policy_version_ignores_presence_and_key_order():
    a = PermissionPolicy(presets={"dataset": "milestones", "hypothesis": "co_work"}, overrides={})
    b = PermissionPolicy(
        presets={"hypothesis": "co_work", "dataset": "milestones"}, overrides={}, presence="away"
    )
    assert a.version() == b.version() and len(a.version()) == 64
    c = PermissionPolicy(presets={"dataset": "autopilot", "hypothesis": "co_work"}, overrides={})
    assert c.version() != a.version()


def test_policy_rejects_an_unknown_level():
    with pytest.raises(ValidationError):
        PermissionPolicy(overrides={"paper.export": "never"})


def test_request_without_policy_still_parses(request_data):
    req = RunCreateRequest.model_validate(request_data)
    assert req.permission_policy is None and req.models.vision is None
    assert req.to_wire()["models"]["vision"] is None


def test_vision_key_is_revealed_only_on_the_wire(request_data):
    request_data["models"]["vision"] = {
        "provider": "openai_compatible",
        "model": "look",
        "api_key": "sk-vision",
    }
    req = RunCreateRequest.model_validate(request_data)
    assert "sk-vision" not in repr(req)
    assert req.to_wire()["models"]["vision"]["api_key"] == "sk-vision"
    assert ModelRole.vision.value == "vision"
    assert CONTRACT_VERSION == "1.0.0"


def test_the_execution_action_types_have_their_groups():
    expected = {
        "execution.rerun": ActionGroup.technical_fix,
        "execution.explore": ActionGroup.read_compute,
        "execution.propose_candidate": ActionGroup.object_drafting,
        "execution.confirm_candidate": ActionGroup.read_compute,
        "execution.post_hoc": ActionGroup.read_compute,
        "execution.deviate": ActionGroup.pinned,
        "execution.use_validation_source": ActionGroup.pinned,
        "execution.redesign": ActionGroup.pinned,
        "execution.unseal": ActionGroup.unseal,
    }
    assert {name: CATALOGUE[name].group for name in expected} == expected


def test_the_paper_action_types_have_their_groups():
    expected = {
        "paper.write_section": ActionGroup.object_drafting,
        "paper.read_evidence": ActionGroup.read_compute,
        "paper.export": ActionGroup.pinned,
    }
    assert {name: CATALOGUE[name].group for name in expected} == expected
