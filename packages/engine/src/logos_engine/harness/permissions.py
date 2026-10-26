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
    asks as ``co_work`` with the researcher present, ``auto`` assumes as ``autopilot`` while the
    researcher is away."""
    if request.permission_policy is not None:
        return request.permission_policy
    if request.interaction_mode is InteractionMode.light:
        preset, presence = Preset.co_work, Presence.present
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
    candidates = [base, hint, action.floor, FLOORS.get(action.group)]
    return max((level for level in candidates if level is not None), key=LEVEL_ORDER.__getitem__)
