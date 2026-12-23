"""A dry run cut at the sandbox's time limit ran the plan: it counts against the budget of fixes,
so the same plan is not run again and again."""

from management.workspace.design.run import TIMED_OUT, counted


def _failed(message: str, rows: int = 0) -> dict:
    return {"status": "failed", "rows": rows, "problems": [{"message": message}]}


def test_a_timed_out_dry_run_counts_and_a_missing_sandbox_does_not():
    assert counted(_failed("The dry run stopped: " + TIMED_OUT.format(seconds=600) + "."))
    assert not counted(_failed("No sandbox is available: code runs only in the sandbox."))
    assert not counted(_failed("The dry run stopped: the sandbox failed (ExecTransportError)."))
    assert counted(_failed("A configuration failed.", rows=100))
