"""What the data Workspace starts when a phase is entered (``WorkspaceKind.entered``)."""

from __future__ import annotations

from uuid import UUID

#: the phase whose entry starts the critique: the recipe is decided in Treat, so the critique
#: runs while the agent explores and is ready (or current) when Verify asks for it
CRITIQUE_FROM = "explore"


async def entered(app_state, workspace_id: UUID, user_id: UUID, phase: str) -> None:
    """Start the critique once the Workspace enters Explore; Verify starts it again only if the
    recipe changed since (``only_if_needed``). In guided mode it is held for the researcher
    (``ready``)."""
    if phase != CRITIQUE_FROM:
        return
    from management.workspace import ready

    if await ready.guided(app_state, workspace_id):
        await ready.hold(
            app_state, workspace_id, "data.critique",
            "the independent critique of the recipe, on its own model.",
        )  # fmt: skip
        return
    await start_critique(app_state, workspace_id, user_id, "")


async def start_critique(app_state, workspace_id: UUID, user_id: UUID, _argument: str) -> None:
    from management.workspace.data.critic import critics_of  # the critic reads the registry

    await critics_of(app_state).start(app_state, workspace_id, user_id, only_if_needed=True)
