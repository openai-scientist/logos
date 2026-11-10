"""How each task that could use a model is run: by code, by one model call, or by an agent.

Code or one call is the default. A task runs as an agent only when a bench shows it beats the
cheaper way, and the commit that changes the mode below also names that report in ``AGENT_PROOF``.
An agent that only explains a result decides nothing, so a task at mode ``agent`` still never
changes a value, a filter or a claim: it records what it found and the code checks it.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, get_args

TaskMode = Literal["code", "single", "agent"]

#: Look into a finding with read-only aggregates, and say what is known about its cause.
#: ``code``: code makes no claim about the cause and the snapshot holds no disposition.
#: ``agent``: the agent has the tools ``investigate`` and ``record_disposition``.
TASK_MODE: Mapping[str, TaskMode] = MappingProxyType(
    {
        "investigate_finding": "code",
        "assign_disposition": "code",
    }
)

#: Task to the path of the bench report whose numbers justify mode ``agent``. Empty until a
#: bench has shown one.
AGENT_PROOF: Mapping[str, str] = MappingProxyType({})


#: The tasks that both have to run as an agent for the agent to look into findings: the two tools
#: and the contract item that asks for a disposition come together or not at all.
EXPLAIN_TASKS = ("investigate_finding", "assign_disposition")


def mode_of(
    task: str,
    modes: Mapping[str, TaskMode] = TASK_MODE,
    proof: Mapping[str, str] = AGENT_PROOF,
) -> TaskMode:
    """The mode of ``task``. A task at mode ``agent`` with no proof is an error, not a default."""
    if task not in modes:
        raise KeyError(f"{task} has no mode in TASK_MODE")
    mode = modes[task]
    if mode not in get_args(TaskMode):
        raise ValueError(f"{task}: {mode!r} is not one of {', '.join(get_args(TaskMode))}")
    if mode == "agent" and not proof.get(task):
        raise ValueError(f"{task} is set to agent with no bench report in AGENT_PROOF")
    return mode


def explains_findings(
    modes: Mapping[str, TaskMode] = TASK_MODE, proof: Mapping[str, str] = AGENT_PROOF
) -> bool:
    """Whether the agent looks into findings: every task of ``EXPLAIN_TASKS`` is at mode ``agent``
    and has a proof (``mode_of`` refuses one that has none)."""
    return all(mode_of(task, modes, proof) == "agent" for task in EXPLAIN_TASKS)
