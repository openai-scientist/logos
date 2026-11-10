"""The PI runs an agent loop only where it owns a choice: a consultation kind that offers one
action and owns no choice of its own answers in one model call."""

from types import SimpleNamespace

from logos_contract import OversightSettings

from management.research.pi.authority import KINDS
from management.research.pi.context import allowed_actions
from management.research.platform_settings import PlatformSettings

MODES = ("light", "auto")
#: Kinds that own a choice besides their one action: the charter writes the charter, the close
#: ranks the next research list (`rank_next_research`).
OWNS_A_CHOICE = {"charter", "close"}


def _actions(kind: str) -> set[str]:
    """Every action the Platform offers at this kind, in any mode."""
    stage_run = SimpleNamespace(config_snapshot={"selection": {"key": "hypothesis_ids"}})
    return {
        a.action
        for mode in MODES
        for a in allowed_actions(SimpleNamespace(interaction_mode=mode), kind, stage_run)
    }


def loops_without_a_choice(steps: dict) -> list[str]:
    """Kinds with one action, no choice of their own and more than one model call."""
    return [
        kind
        for kind in KINDS
        if steps[kind] > 1 and len(_actions(kind)) == 1 and kind not in OWNS_A_CHOICE
    ]


def test_a_kind_with_one_action_and_no_choice_answers_in_one_call():
    assert loops_without_a_choice(PlatformSettings().oversight_pi_steps_by_kind) == []
    assert loops_without_a_choice(OversightSettings().pi_steps_by_kind) == []
    assert _actions("stage_outcome") == {"accept"}


def test_the_check_fails_on_a_stage_outcome_with_the_loop():
    looping = OversightSettings(pi_steps_by_kind={"stage_outcome": 24}).pi_steps_by_kind
    assert loops_without_a_choice(looping) == ["stage_outcome"]
