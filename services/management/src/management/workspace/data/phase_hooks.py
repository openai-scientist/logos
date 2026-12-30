"""What the data Workspace starts again after the server stopped (``WorkspaceKind.restarted``)."""

from __future__ import annotations

from uuid import UUID


async def restarted(app_state, workspace, rows) -> None:
    """The server stopped under the checks a Run started by itself: they are queued again. What a
    person or the assistant asked for is theirs to ask again."""
    from management.workspace.data.routes import submit_checks
    from management.workspace.record import Actor

    for row in [r for r in rows if r.payload.get("by_run")][-1:]:
        async with app_state.session_factory() as db:
            await submit_checks(
                app_state, db, Actor("platform", row.actor_user_id), workspace,
                UUID(row.payload["by_run"]), by_run=True,
            )  # fmt: skip
