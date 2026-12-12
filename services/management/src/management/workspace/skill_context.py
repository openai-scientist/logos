"""The Workspace Skill Registry adapter for agents and independent reviewers."""

from __future__ import annotations

import asyncio
import dataclasses
import os
from typing import Any
from uuid import UUID

from logos_agent import Skill
from sqlalchemy import select

from management.core.errors import APIError
from management.skills import service as skills
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_writes

SKILLS_ENV = "LOGOS_AGENT_SKILLS"
SKILL_READ = "skill.read"
SKILL_UPGRADE_OFFERED = "skill.upgrade_offered"
SKILL_UPGRADED = "skill.upgraded"


def skills_off(app_state) -> bool:
    """The ablation of the value bench: ``app.state.workspace_skills`` is False, or
    ``LOGOS_AGENT_SKILLS=off``. The agents then read no Skill."""
    chosen = getattr(app_state, "workspace_skills", None)
    return chosen is False or (chosen is None and os.environ.get(SKILLS_ENV, "").lower() == "off")


async def ensure_seeded(app_state) -> None:
    """The repository's Skills in the Registry, once per process (start-up does it too). Two
    turns starting at once seed once: the second waits for the first, then finds it done."""
    if getattr(app_state, "skills_seeded", False):
        return
    lock = getattr(app_state, "skills_seeding", None)
    if lock is None:
        lock = app_state.skills_seeding = asyncio.Lock()
    async with lock:
        if getattr(app_state, "skills_seeded", False):
            return
        async with study_writes(app_state) as db:
            await skills.seed(db, skills.seed_directories(app_state))
        app_state.skills_seeded = True


async def skill_entries(
    app_state, workspace: Workspace, *, platform_only: bool = False
) -> list[skills.Entry]:
    """The Skills of the Workspace's agents for its stage, at their pinned versions; a newer
    version of a pinned one is offered once in the Study Record (``skill.upgrade_offered``)."""
    await ensure_seeded(app_state)
    async with study_writes(app_state, workspace.id) as db:
        found = await skills.entries(
            db,
            workspace_id=workspace.id,
            project_id=workspace.project_id,
            stage=workspace.kind,
            platform_only=platform_only,
        )
        offers = [e for e in found if e.offer is not None]
        if offers:
            told = {
                (r.payload.get("name"), r.payload.get("version"))
                for r in await db.scalars(
                    select(StudyRecord).where(
                        StudyRecord.workspace_id == workspace.id,
                        StudyRecord.kind == SKILL_UPGRADE_OFFERED,
                    )
                )
            }
            for e in offers:
                assert e.offer is not None
                if (e.skill.name, e.offer.number) in told:
                    continue
                await append_record(
                    db,
                    workspace.id,
                    kind=SKILL_UPGRADE_OFFERED,
                    payload={
                        "name": e.skill.name,
                        "scope": e.skill.scope,
                        "pinned": e.version.number,
                        "version": e.offer.number,
                        "sha256": e.offer.sha256,
                    },
                    actor_kind="agent",
                    actor_user_id=None,
                    actor_label="skill-registry",
                )
    return found


@dataclasses.dataclass
class WorkspaceSkills:
    """The Skills of one Workspace's agent (a ``SkillSource``): the index, fixed when the agent
    is built, and the text of the pinned version. The first read pins the version; every read
    is a ``skill.read`` record with its version and hash."""

    app_state: Any
    workspace: Workspace
    actor: Actor
    entries: list[skills.Entry]
    platform: bool = False

    def index(self) -> list[Skill]:
        return [e.as_skill() for e in self.entries]

    def platform_only(self) -> WorkspaceSkills:
        kept = [e for e in self.entries if e.skill.scope == skills.PLATFORM]
        return dataclasses.replace(self, entries=kept, platform=True)

    async def read(self, name: str, *, turn_id: str | None) -> Skill | None:
        if name not in {e.skill.name for e in self.entries}:
            return None
        async with study_writes(self.app_state, self.workspace.id) as db:
            await db.get(Workspace, self.workspace.id, with_for_update=True)
            found = await skills.entries(
                db,
                workspace_id=self.workspace.id,
                project_id=self.workspace.project_id,
                stage=self.workspace.kind,
                platform_only=self.platform,
            )
            entry = next((e for e in found if e.skill.name == name), None)
            if entry is None:  # left the index since the agent was built
                return None
            pinned = await skills.pin(db, self.workspace.id, entry, self.actor.user_id)
            read = entry.as_skill(text=True)
            await append_record(
                db,
                self.workspace.id,
                kind=SKILL_READ,
                payload={
                    "name": read.name,
                    "scope": read.scope,
                    "version": read.version,
                    "sha256": read.sha256,
                    "turn_id": turn_id,
                    "pinned_now": pinned is not None,
                    "deprecated": read.warning is not None,
                },
                actor_kind=self.actor.kind,
                actor_user_id=self.actor.user_id,
                actor_label=self.actor.label,
            )
        return read


async def skill_source(
    app_state, workspace: Workspace, actor: Actor, *, platform_only: bool = False
) -> WorkspaceSkills | None:
    """The Skills a Workspace's agent reads, from the Registry; None under the ablation."""
    if skills_off(app_state):
        return None
    found = await skill_entries(app_state, workspace, platform_only=platform_only)
    return WorkspaceSkills(app_state, workspace, actor, found, platform=platform_only)


async def list_skills(app_state, workspace: Workspace) -> list[dict[str, Any]]:
    if skills_off(app_state):
        return []
    return [
        {**entry.item(), "phases": list(entry.phases)}
        for entry in await skill_entries(app_state, workspace)
    ]


async def upgrade_skill(
    app_state, workspace: Workspace, name: str, user_id: UUID
) -> dict[str, Any]:
    await skill_entries(app_state, workspace)
    async with study_writes(app_state, workspace.id) as db:
        await db.get(Workspace, workspace.id, with_for_update=True)
        entries = await skills.entries(
            db, workspace_id=workspace.id, project_id=workspace.project_id, stage=workspace.kind
        )
        entry = next((entry for entry in entries if entry.skill.name == name), None)
        if entry is None:
            raise APIError(404, "NOT_FOUND", "Skill was not found in this Workspace")
        after = await skills.upgrade(db, workspace.id, entry, user_id)
        changed = {
            "name": name,
            "from": entry.version.number,
            "version": after.number,
            "sha256": after.sha256,
        }
        await append_record(
            db,
            workspace.id,
            kind=SKILL_UPGRADED,
            payload={**changed, "scope": entry.skill.scope},
            actor_kind="user",
            actor_user_id=user_id,
        )
    return changed
