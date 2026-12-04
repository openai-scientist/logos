"""Permission levels: which actions a run may take alone, which it must ask about."""

from logos_contract import RunCreateRequest
from logos_contract.actions import (
    CATALOGUE,
    FLOORS,
    LEVEL_ORDER,
    PRESET_LEVELS,
    ActionGroup,
    ActionType,
    Level,
    PermissionPolicy,
    Presence,
    Preset,
)
from logos_contract.base import InteractionMode


def policy_for(request: RunCreateRequest) -> PermissionPolicy:
    """The policy the request carries; without one, the policy of its interaction mode: ``light``
    works as ``milestones`` with the researcher present (content and drafting run and go to a
    review item; pinned and spending actions ask), ``auto`` assumes as ``autopilot`` while the
    researcher is away."""
    if request.permission_policy is not None:
        if request.interaction_mode is InteractionMode.auto:
            # Ordinary questions fall back to the agent's choice. Researcher decisions use gates
            # regardless of presence.
            return request.permission_policy.model_copy(update={"presence": Presence.away})
        return request.permission_policy
    if request.interaction_mode is InteractionMode.light:
        preset, presence = Preset.milestones, Presence.present
    else:
        preset, presence = Preset.autopilot, Presence.away
    return PermissionPolicy(presets={request.stage_key: preset}, presence=presence)


def owed_request(request: RunCreateRequest) -> bool:
    """True when the run is light and its stage runs under ``milestones`` with the researcher
    present: only an owed gate is asked (an S4 decision, a fact only the researcher knows, a
    disagreement between the agent's two readings). An explicit ``co_work`` or ``autopilot``
    preset is not owed: it keeps its own behaviour."""
    if request.interaction_mode is not InteractionMode.light:
        return False
    policy = policy_for(request)
    preset = policy.presets.get(request.stage_key, Preset.milestones)
    return policy.presence is Presence.present and preset is Preset.milestones


#: Selection has a collaboration checkpoint outside autopilot.
_SELECTION = "hypothesis.select_set"
#: The pinned decisions retained when only owed gates are asked.
S4_ACTIONS: frozenset[str] = frozenset(
    name
    for name, action in CATALOGUE.items()
    if action.group is ActionGroup.pinned and name != _SELECTION
)


#: Content actions that settle a fact only the researcher knows: their ``must_ask`` floor holds
#: even when only owed gates are asked.
KEPT_ACTIONS: frozenset[str] = frozenset(
    {"dataset.confirm_rule", "dataset.answer_word", "dataset.set_survey_design"}
)


def effective_level(
    action: ActionType,
    policy: PermissionPolicy,
    stage_key: str,
    hint: Level | None = None,
    owed: bool = False,
) -> Level:
    """The strictest of the stage preset's level (or the user's override), the caller's hint, the
    action's floor and the floor of its group. An override can lower a level only to a floor.
    With ``owed``, a ``must_ask`` floor of an action outside ``S4_ACTIONS`` does not apply."""
    preset = policy.presets.get(stage_key, Preset.milestones)
    action = _action_for_preset(action, preset)
    base = policy.overrides.get(action.name) or PRESET_LEVELS[preset][action.group]
    candidates = [base, hint, *_floors(action, owed)]
    return max((level for level in candidates if level is not None), key=LEVEL_ORDER.__getitem__)


def _floors(action: ActionType, owed: bool = False) -> list[Level]:
    own = action.floor
    if owed and own is Level.must_ask and action.name not in S4_ACTIONS | KEPT_ACTIONS:
        own = None
    return [level for level in (own, FLOORS.get(action.group)) if level is not None]


def _action_for_preset(action: ActionType, preset: Preset) -> ActionType:
    if action.name == _SELECTION and preset is Preset.autopilot:
        return action.model_copy(update={"group": ActionGroup.content_judgment})
    return action


def floor_note(
    action: ActionType, policy: PermissionPolicy, stage_key: str, owed: bool = False
) -> str:
    """Why the researcher's override of this action does not apply, when it is below a floor;
    empty otherwise."""
    override = policy.overrides.get(action.name)
    action = _action_for_preset(action, policy.presets.get(stage_key, Preset.milestones))
    floor = max(_floors(action, owed), key=LEVEL_ORDER.__getitem__, default=None)
    if override is None or floor is None or LEVEL_ORDER[override] >= LEVEL_ORDER[floor]:
        return ""
    return (
        f"the override {override.value} for {action.name} is below its floor {floor.value}; "
        f"{floor.value} applies"
    )
