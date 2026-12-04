import hashlib
import json
from collections.abc import Mapping
from enum import StrEnum

from pydantic import Field

from .base import ContractModel


class ActionGroup(StrEnum):
    read_compute = "read_compute"
    technical_fix = "technical_fix"
    content_judgment = "content_judgment"
    object_drafting = "object_drafting"
    spending = "spending"
    acceptance = "acceptance"
    pinned = "pinned"
    unseal = "unseal"


class Level(StrEnum):
    auto = "auto"
    do_then_review = "do_then_review"
    must_ask = "must_ask"


LEVEL_ORDER: dict[Level, int] = {Level.auto: 0, Level.do_then_review: 1, Level.must_ask: 2}


class Preset(StrEnum):
    co_work = "co_work"
    milestones = "milestones"
    autopilot = "autopilot"


class Presence(StrEnum):
    present = "present"
    away = "away"


def _row(co_work: Level, milestones: Level, autopilot: Level) -> Mapping[Preset, Level]:
    return {Preset.co_work: co_work, Preset.milestones: milestones, Preset.autopilot: autopilot}


_A, _R, _Q = Level.auto, Level.do_then_review, Level.must_ask
_ROWS: dict[ActionGroup, Mapping[Preset, Level]] = {
    ActionGroup.read_compute: _row(_A, _A, _A),
    ActionGroup.technical_fix: _row(_R, _A, _A),
    ActionGroup.content_judgment: _row(_Q, _R, _A),
    ActionGroup.object_drafting: _row(_Q, _R, _R),
    ActionGroup.spending: _row(_Q, _Q, _A),
    ActionGroup.acceptance: _row(_Q, _R, _R),
    ActionGroup.pinned: _row(_Q, _Q, _Q),
    ActionGroup.unseal: _row(_A, _A, _A),
}

PRESET_LEVELS: Mapping[Preset, Mapping[ActionGroup, Level]] = {
    preset: {group: row[preset] for group, row in _ROWS.items()} for preset in Preset
}

FLOORS: Mapping[ActionGroup, Level] = {
    ActionGroup.object_drafting: Level.do_then_review,
    ActionGroup.acceptance: Level.do_then_review,
    ActionGroup.pinned: Level.must_ask,
}


class ActionType(ContractModel):
    name: str = Field(pattern=r"^[a-z_]+\.[a-z_]+$")
    group: ActionGroup
    #: Overrides the floor of the group for this action type only.
    floor: Level | None = None


def _catalogue(group: ActionGroup, *names: str) -> dict[str, ActionType]:
    return {name: ActionType(name=name, group=group) for name in names}


#: ``experiment_design.define_estimand`` and ``execution.use_validation_source`` have no tool bound
#: to them; they stay so that no value of the catalogue is removed.
CATALOGUE: Mapping[str, ActionType] = {
    **_catalogue(
        ActionGroup.pinned,
        "dataset.define_outcome",
        "dataset.join_public_data",
        "hypothesis.state_claim",
        "experiment_design.define_estimand",
        "experiment_design.lock_plan",
        "execution.deviate",
        "execution.use_validation_source",
        "execution.redesign",
        "paper.export",
    ),
    #: Choosing the hypothesis set is the agent's judgment that the researcher reviews, not an S4
    #: decision: the lock is where the researcher commits.
    **_catalogue(ActionGroup.content_judgment, "hypothesis.select_set"),
    **_catalogue(ActionGroup.technical_fix, "execution.rerun"),
    **_catalogue(
        ActionGroup.read_compute,
        "execution.explore",
        "execution.confirm_candidate",
        "execution.post_hoc",
        "paper.read_evidence",
    ),
    **_catalogue(ActionGroup.object_drafting, "execution.propose_candidate", "paper.write_section"),
    **_catalogue(ActionGroup.unseal, "execution.unseal"),
    **_catalogue(ActionGroup.acceptance, "dataset.accept_fitness", "hypothesis.accept_protocol"),
}


class PermissionPolicy(ContractModel):
    #: The preset of each stage, keyed by stage_key.
    presets: dict[str, Preset] = Field(default_factory=dict)
    #: A level the user set for one action type, keyed by action name.
    overrides: dict[str, Level] = Field(default_factory=dict)
    presence: Presence = Presence.present

    def version(self) -> str:
        """Hash of the presets and overrides; presence is not part of it."""
        canonical = json.dumps(
            {
                "presets": {key: value.value for key, value in self.presets.items()},
                "overrides": {key: value.value for key, value in self.overrides.items()},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode()).hexdigest()
