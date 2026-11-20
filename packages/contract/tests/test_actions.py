from logos_contract import (
    CATALOGUE,
    ActionGroup,
)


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
