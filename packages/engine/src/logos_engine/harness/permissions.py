"""Permission levels: which actions a run may take alone, which it must ask about."""

from logos_contract import RunCreateRequest
from logos_contract.actions import (
    FLOORS,
    LEVEL_ORDER,
    PRESET_LEVELS,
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
            # auto mode opens no gate, so an ask would apply the agent's own pick as the reply
            return request.permission_policy.model_copy(update={"presence": Presence.away})
        return request.permission_policy
    if request.interaction_mode is InteractionMode.light:
        preset, presence = Preset.milestones, Presence.present
    else:
        preset, presence = Preset.autopilot, Presence.away
    return PermissionPolicy(presets={request.stage_key: preset}, presence=presence)


def effective_level(
    action: ActionType, policy: PermissionPolicy, stage_key: str, hint: Level | None = None
) -> Level:
    """The strictest of the stage preset's level (or the user's override), the caller's hint, the
    action's floor and the floor of its group. An override can lower a level only to a floor."""
    preset = policy.presets.get(stage_key, Preset.milestones)
    base = policy.overrides.get(action.name) or PRESET_LEVELS[preset][action.group]
    candidates = [base, hint, *_floors(action)]
    return max((level for level in candidates if level is not None), key=LEVEL_ORDER.__getitem__)


def _floors(action: ActionType) -> list[Level]:
    return [level for level in (action.floor, FLOORS.get(action.group)) if level is not None]


def floor_note(action: ActionType, policy: PermissionPolicy) -> str:
    """Why the researcher's override of this action does not apply, when it is below a floor;
    empty otherwise."""
    override = policy.overrides.get(action.name)
    floor = max(_floors(action), key=LEVEL_ORDER.__getitem__, default=None)
    if override is None or floor is None or LEVEL_ORDER[override] >= LEVEL_ORDER[floor]:
        return ""
    return (
        f"the override {override.value} for {action.name} is below its floor {floor.value}; "
        f"{floor.value} applies"
    )
