"""Sessions belonging to the selected run."""

from sqlalchemy import select

from management.workspace.models import AgentSession
from management.workspace.run_scope import selected_run_id


async def current_sessions(db, workspace_id, query):
    run_id = await selected_run_id(db, workspace_id)
    return query.where(AgentSession.run_id == run_id)


async def session_is_current(db, workspace_id, session_id):
    query = select(AgentSession.id).where(
        AgentSession.workspace_id == workspace_id, AgentSession.id == session_id
    )
    return await db.scalar(await current_sessions(db, workspace_id, query)) is not None
