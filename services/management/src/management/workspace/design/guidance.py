"""Read and trace the platform's pinned methodological guidance for a design review."""

from dataclasses import dataclass, field
from uuid import uuid4

from management.workspace.models import Workspace
from management.workspace.record import Actor
from management.workspace.skill_context import skill_source
from management.workspace.turns import WorkspaceContext


@dataclass(frozen=True)
class ReviewGuidance:
    instructions: str
    turn_id: str
    skills: list[dict[str, str | int]] = field(default_factory=list)


async def for_review(
    context: WorkspaceContext, workspace: Workspace, role: str, instructions: str
) -> ReviewGuidance:
    """The guidance and provenance are from the same read, attributed to this review turn."""
    turn_id = str(uuid4())
    actor = Actor("agent", context.user_id, f"{role}:{context.model}")
    source = await skill_source(context.app_state, workspace, actor, platform_only=True)
    skill = await source.read("design-review", turn_id=turn_id) if source is not None else None
    if skill is None:
        return ReviewGuidance(instructions, turn_id)
    return ReviewGuidance(
        f"{instructions}\n\n## Platform design review guidance\n\n{skill.text}",
        turn_id,
        [{"name": skill.name, "version": skill.version, "sha256": skill.sha256}],
    )
