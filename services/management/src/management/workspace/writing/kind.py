"""What the Writing Workspace is to the platform (``kinds``)."""

from management.workspace.kinds import WorkspaceKind
from management.workspace.writing import engine, service

KIND = WorkspaceKind(
    "writing",
    restarted=engine.restarted,
    jobs=engine.held,
    stands=engine.stands,
    read_package=service.read_package,
    binds_run=service.run_binding,
)
