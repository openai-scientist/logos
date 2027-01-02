"""Several Runs of a Workspace may be open at once: a record is its Run's by what it says, never by
when it was written."""

from types import SimpleNamespace
from uuid import uuid4

from management.workspace.runs import Run


def _row(seq, run_id=None):
    return SimpleNamespace(seq=seq, run_id=run_id)


def test_a_record_written_between_two_open_runs_is_held_by_its_own():
    workspace = uuid4()
    first, second = (Run(x, workspace, n, started=_row(n)) for n, x in ((1, "one"), (2, "two")))
    assert first.holds(_row(5, "one")) and not second.holds(_row(5, "one"))
    assert second.holds(_row(5))  # one from before the records named their Run
