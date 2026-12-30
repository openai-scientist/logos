"""Every kind of Workspace, put in the registry the kernel reads (``kinds``). Importing this module
is what fills it: the router of the application does, and so does whatever reads the kinds without
the application. Beside the router, no other shared module imports a Workspace's package."""

from management.workspace import kinds
from management.workspace.data.kind import KIND as DATA
from management.workspace.design.kind import KIND as DESIGN
from management.workspace.execution.kind import KIND as EXECUTION
from management.workspace.explore.kind import KIND as EXPLORE
from management.workspace.question.kind import KIND as QUESTION
from management.workspace.writing.kind import KIND as WRITING

kinds.register((DATA, QUESTION, DESIGN, EXECUTION, EXPLORE, WRITING))
