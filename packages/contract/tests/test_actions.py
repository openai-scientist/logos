from logos_contract import (
    CATALOGUE,
    FLOORS,
    LEVEL_ORDER,
    PRESET_LEVELS,
    ActionGroup,
    Level,
    Preset,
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
