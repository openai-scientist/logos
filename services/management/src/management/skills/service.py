"""The life of a Skill (draft, published, deprecated), who may write one, what a Workspace's agent
sees, the version a Workspace pinned, and the seed of the repository's Skills.

Publishing is using: a published version is in the index at once. A deprecated version leaves the
index of a Workspace that never read it; a Workspace that pinned it still reads it, with a
warning, so its results can be built again. Whether a Skill helps is measured by an ablation,
which may be written into the version it led to deprecate; nothing here blocks on it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from logos_agent import PROJECT_LABEL, Skill, parse_skill, skill_sha256
from logos_agent.skills import PLATFORM, PROJECT
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import is_platform_admin
from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.sessions import Principal
from management.skills.models import Skill as SkillRow
from management.skills.models import SkillVersion, SkillVersionPhases, WorkspaceSkillPin

DEPRECATED_WARNING = (
    "This version is deprecated; it is read because this Workspace pinned it, to rebuild its "
    "results. Do not start new work on it."
)


def _now() -> datetime:
    return datetime.now(UTC)


def _key(scope: str, project_id: UUID | None) -> str:
    return PLATFORM if scope == PLATFORM else str(project_id)


def body_limit(settings: Any) -> int:
    return int(getattr(settings, "skill_body_max_chars", 20_000))


def _checked(name: str, description: str, body: str, limit: int) -> None:
    if not (name.strip() and description.strip() and body.strip()):
        raise APIError(422, "SKILL_INCOMPLETE", "A Skill needs a name, a description and a body")
    if len(body) > limit:
        raise APIError(
            422, "SKILL_TOO_LONG", f"The body of a Skill holds at most {limit} characters"
        )


# ---- who may write -----------------------------------------------------------------------------


async def ensure_author(db: AsyncSession, principal: Principal, skill: SkillRow) -> None:
    """A platform Skill: a platform maintainer (Platform Admin). A project's: a member who may
    contribute to that project, which must be writable."""
    if skill.scope == PLATFORM:
        if not await is_platform_admin(db, principal.user.id):
            raise APIError(
                403, "PLATFORM_MAINTAINER_REQUIRED", "Only a platform maintainer writes this Skill"
            )
        return
    assert skill.project_id is not None
    project, _ = await require_project_access(db, principal, skill.project_id, contribute=True)
    ensure_writable_project(project)


async def ensure_reader(db: AsyncSession, principal: Principal, skill: SkillRow) -> None:
    if skill.scope == PROJECT:
        assert skill.project_id is not None
        await require_project_access(db, principal, skill.project_id)


# ---- the life of a Skill -----------------------------------------------------------------------


async def versions_of(db: AsyncSession, skill_id: UUID) -> list[SkillVersion]:
    rows = await db.scalars(
        select(SkillVersion).where(SkillVersion.skill_id == skill_id).order_by(SkillVersion.number)
    )
    return list(rows)


async def version_of(db: AsyncSession, skill_id: UUID, number: int) -> SkillVersion:
    row = await db.scalar(
        select(SkillVersion).where(SkillVersion.skill_id == skill_id, SkillVersion.number == number)
    )
    if row is None:
        raise APIError(404, "NOT_FOUND", "Skill version was not found")
    return row


async def create(
    db: AsyncSession,
    *,
    scope: str,
    project_id: UUID | None,
    name: str,
    created_by: UUID | None,
) -> SkillRow:
    key = _key(scope, project_id)
    taken = await db.scalar(
        select(SkillRow.id).where(SkillRow.scope_key == key, SkillRow.name == name)
    )
    if taken is not None:
        raise APIError(409, "SKILL_EXISTS", "A Skill of this name exists in this scope")
    row = SkillRow(
        name=name,
        scope=scope,
        project_id=project_id if scope == PROJECT else None,
        scope_key=key,
        created_by=created_by,
    )
    db.add(row)
    await db.flush()
    return row


async def add_version(
    db: AsyncSession,
    skill: SkillRow,
    *,
    description: str,
    stages: Sequence[str],
    body: str,
    created_by: UUID | None,
    limit: int,
) -> SkillVersion:
    """A new draft, numbered after the last version. One draft at a time: edit it instead."""
    _checked(skill.name, description, body, limit)
    versions = await versions_of(db, skill.id)
    if any(v.status == "draft" for v in versions):
        raise APIError(409, "DRAFT_EXISTS", "This Skill has a draft: edit or publish it")
    stages = sorted(set(stages))
    row = SkillVersion(
        skill_id=skill.id,
        number=(versions[-1].number + 1) if versions else 1,
        description=description,
        stages=stages,
        body=body,
        sha256=skill_sha256(skill.name, description, stages, body),
        status="draft",
        created_by=created_by,
    )
    db.add(row)
    await db.flush()
    return row


def edit_draft(
    skill: SkillRow,
    version: SkillVersion,
    *,
    description: str | None,
    stages: Sequence[str] | None,
    body: str | None,
    limit: int,
) -> SkillVersion:
    """Change a draft. A published or deprecated version never changes: a change is a new
    version."""
    if version.status != "draft":
        raise APIError(
            409, "VERSION_IMMUTABLE", "A published version never changes: add a new version"
        )
    description = version.description if description is None else description
    stages = list(version.stages) if stages is None else sorted(set(stages))
    body = version.body if body is None else body
    _checked(skill.name, description, body, limit)
    version.description, version.stages, version.body = description, stages, body
    version.sha256 = skill_sha256(skill.name, description, stages, body)
    return version


def publish(version: SkillVersion, by: UUID | None) -> SkillVersion:
    if version.status != "draft":
        raise APIError(409, "NOT_A_DRAFT", "Only a draft is published")
    version.status, version.published_by, version.published_at = "published", by, _now()
    return version


def deprecate(
    version: SkillVersion, by: UUID | None, *, reason: str, ablation: dict[str, Any] | None
) -> SkillVersion:
    if version.status != "published":
        raise APIError(409, "NOT_PUBLISHED", "Only a published version is deprecated")
    version.status, version.deprecated_by, version.deprecated_at = "deprecated", by, _now()
    version.deprecation = {"reason": reason, **({"ablation": ablation} if ablation else {})}
    return version


def current(versions: Sequence[SkillVersion]) -> SkillVersion | None:
    """The version a Workspace that has not read the Skill gets: the last one out of draft,
    if it is published (deprecated: the Skill has left the index)."""
    out = [v for v in versions if v.status != "draft"]
    if not out or out[-1].status != "published":
        return None
    return out[-1]


# ---- what a Workspace's agent sees -------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """A Skill as a Workspace sees it: the version it reads (pinned, or the current one when it
    never read it), and the newer version offered when there is one."""

    skill: SkillRow
    version: SkillVersion
    pinned: bool
    offer: SkillVersion | None
    phases: tuple[str, ...] = ()

    def as_skill(self, *, text: bool = False) -> Skill:
        v = self.version
        return Skill(
            name=self.skill.name,
            description=v.description,
            text=v.body if text else "",
            stages=tuple(v.stages),
            phases=self.phases,
            scope=self.skill.scope,
            version=v.number,
            sha256=v.sha256,
            warning=DEPRECATED_WARNING if v.status == "deprecated" else None,
        )

    def item(self) -> dict[str, Any]:
        v = self.version
        return {
            "name": self.skill.name,
            "description": v.description,
            "when": v.description,
            "scope": self.skill.scope,
            "source": PLATFORM if self.skill.scope == PLATFORM else PROJECT_LABEL,
            "version": v.number,
            "sha256": v.sha256,
            "status": v.status,
            "pinned": self.pinned,
            "upgrade": None if self.offer is None else {"version": self.offer.number},
        }


async def entries(
    db: AsyncSession,
    *,
    workspace_id: UUID,
    project_id: UUID,
    stage: str | None,
    platform_only: bool = False,
) -> list[Entry]:
    """The Skills of a Workspace's agents, platform first: those that apply to ``stage``, at the
    version the Workspace pinned or else the current one."""
    scopes = [PLATFORM] if platform_only else [PLATFORM, str(project_id)]
    skills = list(
        await db.scalars(
            select(SkillRow).where(SkillRow.scope_key.in_(scopes)).order_by(SkillRow.name)
        )
    )
    if not skills:
        return []
    versions: dict[UUID, list[SkillVersion]] = {s.id: [] for s in skills}
    for v in await db.scalars(
        select(SkillVersion)
        .where(SkillVersion.skill_id.in_(list(versions)))
        .order_by(SkillVersion.number)
    ):
        versions[v.skill_id].append(v)
    pins = {
        p.skill_id: p.version_id
        for p in await db.scalars(
            select(WorkspaceSkillPin).where(WorkspaceSkillPin.workspace_id == workspace_id)
        )
    }
    phases = {
        p.version_id: tuple(p.phases)
        for p in await db.scalars(
            select(SkillVersionPhases).where(
                SkillVersionPhases.version_id.in_([v.id for vs in versions.values() for v in vs])
            )
        )
    }
    out: list[Entry] = []
    for skill in skills:
        now = current(versions[skill.id])
        pinned = next((v for v in versions[skill.id] if v.id == pins.get(skill.id)), None)
        version = pinned or now
        if version is None or not _applies(version, stage):
            continue
        offer = (
            now if pinned is not None and now is not None and now.number > pinned.number else None
        )
        out.append(Entry(skill, version, pinned is not None, offer, phases.get(version.id, ())))
    return sorted(out, key=lambda e: (e.skill.scope != PLATFORM, e.skill.name))


def _applies(version: SkillVersion, stage: str | None) -> bool:
    return stage is None or not version.stages or stage in version.stages


async def pin(
    db: AsyncSession, workspace_id: UUID, entry: Entry, by: UUID | None
) -> WorkspaceSkillPin | None:
    """Pin the version of ``entry`` for the Workspace, when it has none yet; the new pin."""
    if entry.pinned:
        return None
    row = WorkspaceSkillPin(
        workspace_id=workspace_id,
        skill_id=entry.skill.id,
        version_id=entry.version.id,
        pinned_by=by,
    )
    db.add(row)
    await db.flush()
    return row


async def upgrade(
    db: AsyncSession, workspace_id: UUID, entry: Entry, by: UUID | None
) -> SkillVersion:
    """Pin the offered version. Results built on reads of the old version do not change."""
    if entry.offer is None:
        raise APIError(409, "NO_UPGRADE", "No newer version of this Skill is offered")
    row = await db.scalar(
        select(WorkspaceSkillPin).where(
            WorkspaceSkillPin.workspace_id == workspace_id,
            WorkspaceSkillPin.skill_id == entry.skill.id,
        )
    )
    assert row is not None
    row.version_id, row.pinned_by, row.pinned_at = entry.offer.id, by, _now()
    return entry.offer


# ---- the seed of the repository's Skills -------------------------------------------------------


def seed_files(directories: Iterable[Path]) -> list[Path]:
    return [p for d in directories for p in sorted(Path(d).glob("*.md"))]


async def seed(db: AsyncSession, directories: Iterable[Path]) -> list[SkillVersion]:
    """Load the repository's Skills as platform Skills, published. A content the Registry holds
    already (same ``sha256``) adds nothing; a changed one is a new version. The versions made."""
    made: list[SkillVersion] = []
    for path in seed_files(directories):
        parsed = parse_skill(path.read_text(encoding="utf-8"))
        skill = await db.scalar(
            select(SkillRow).where(SkillRow.scope_key == PLATFORM, SkillRow.name == parsed.name)
        )
        if skill is None:
            skill = await create(
                db, scope=PLATFORM, project_id=None, name=parsed.name, created_by=None
            )
        known = await db.scalar(
            select(func.count())
            .select_from(SkillVersion)
            .where(SkillVersion.skill_id == skill.id, SkillVersion.sha256 == parsed.sha256)
        )
        if known:
            continue
        versions = await versions_of(db, skill.id)
        row = SkillVersion(
            skill_id=skill.id,
            number=(versions[-1].number + 1) if versions else 1,
            description=parsed.description,
            stages=list(parsed.stages),
            body=parsed.text,
            sha256=parsed.sha256,
            status="published",
            published_at=_now(),
        )
        db.add(row)
        await db.flush()
        if parsed.phases:
            db.add(SkillVersionPhases(version_id=row.id, phases=list(parsed.phases)))
            await db.flush()
        made.append(row)
    return made


def seed_directories(app_state: Any = None) -> list[Path]:
    """Where the repository's Skills are: ``app.state.skill_seeds`` when set, else the data
    stage's, the question stage's, the design stage's and the shared platform Skills."""
    chosen = getattr(app_state, "skill_seeds", None)
    if chosen is not None:
        return [Path(d) for d in chosen]
    from logos_agent.platform_skills import SKILLS as PLATFORM_SKILLS
    from logos_dataset.findings import SKILLS
    from logos_design import SKILLS as DESIGN_SKILLS
    from logos_execution import SKILLS as EXECUTION_SKILLS
    from logos_question import SKILLS as QUESTION_SKILLS

    return [SKILLS, QUESTION_SKILLS, DESIGN_SKILLS, EXECUTION_SKILLS, PLATFORM_SKILLS]


async def seed_on_start(session_factory: Any, app_state: Any = None) -> None:
    """The seed at start-up. Two processes starting at once: the loser's unique key fails, and
    the winner's seed stands."""
    async with session_factory() as db:
        try:
            await seed(db, seed_directories(app_state))
            await db.commit()
        except IntegrityError:
            await db.rollback()
    if app_state is not None:
        app_state.skills_seeded = True
