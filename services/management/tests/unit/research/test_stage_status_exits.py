"""No stage status is a dead end: from every status of a stage row, allowed actions lead to
ACCEPTED, so the last stage can be accepted and the run completes.

The edges are the `ALLOWED` table plus the three actions that start a new row: the engine start
(PENDING -> RUNNING), rerun (FAILED or STOPPED -> PENDING) and send-back / redo (COMPLETED or
ACCEPTED -> PENDING, the old row becomes SUPERSEDED). Raising the budget keeps the same row. A
status added to `ALLOWED` without an exit fails here.
"""

import pytest

from management.research.orchestrator import ALLOWED

START = {("PENDING", "start"): "RUNNING"}
RERUN = {("FAILED", "rerun"): "PENDING", ("STOPPED", "rerun"): "PENDING"}
SEND_BACK = {("COMPLETED", "send_back"): "PENDING", ("ACCEPTED", "send_back"): "PENDING"}
EDGES = {**ALLOWED, **START, **RERUN, **SEND_BACK}

#: A row that a newer row replaced. It is history: the stage goes on in the newer row.
HISTORY = {"SUPERSEDED"}


def statuses() -> set[str]:
    return {status for status, _ in EDGES} | set(EDGES.values())


def reachable(start: str) -> set[str]:
    seen, todo = {start}, [start]
    while todo:
        here = todo.pop()
        for (status, _), target in EDGES.items():
            if status == here and target not in seen:
                seen.add(target)
                todo.append(target)
    return seen


@pytest.mark.parametrize("status", sorted(statuses() - HISTORY))
def test_every_status_has_a_way_to_accepted(status):
    assert "ACCEPTED" in reachable(status), (
        f"{status} is a dead end: no allowed action leads to ACCEPTED"
    )
