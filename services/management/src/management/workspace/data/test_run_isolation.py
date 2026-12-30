from uuid import uuid4

from management.workspace.data.store import Projection, Projections, WorkspaceRecord, data_id
from management.workspace.run_scope import requested_run


def test_run_projection_rollback_does_not_change_sibling():
    workspace_id = uuid4()
    projections = Projections()
    token = requested_run.set((workspace_id, "run-a"))
    try:
        from management.workspace.data.store import projection_key

        first = WorkspaceRecord([], {})
        projections.held[projection_key(workspace_id)] = Projection(first, 0, 0)
        requested_run.set((workspace_id, "run-b"))
        second = WorkspaceRecord([], {})
        projections.held[projection_key(workspace_id)] = Projection(second, 0, 0)
        projections.drop(workspace_id)
        requested_run.set((workspace_id, "run-a"))
        assert projections.held[projection_key(workspace_id)].record is first
    finally:
        requested_run.reset(token)


def test_nonfresh_runs_have_distinct_object_ids():
    workspace_id = uuid4()
    token = requested_run.set((workspace_id, "run-a"))
    try:
        first = data_id("finding", workspace_id)
        requested_run.set((workspace_id, "run-b"))
        assert data_id("finding", workspace_id) != first
    finally:
        requested_run.reset(token)
