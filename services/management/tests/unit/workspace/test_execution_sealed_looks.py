"""What was seen of the sealed rows is counted, whatever became of the code that showed it."""

from types import SimpleNamespace

from management.workspace.execution.analyse import SEALED_LOOKS, sealed_looks_left


def test_a_sealed_analysis_that_printed_before_it_crashed_is_a_look():
    def look(**kw):
        return {"design": "D", "part": "sealed", **kw}

    state = SimpleNamespace(analyses=[
        look(failure="KeyError", output="estimate 0.3"),
        look(fork="F1", result={"n": 1}),  # the plan's own
        look(fork="F1", result={"n": 2}),  # the same fork looked at again
        look(failure="SyntaxError", output=""),  # showed nothing
        look(part="development", result={"n": 1}),
    ])  # fmt: skip
    assert sealed_looks_left(state, "D") == SEALED_LOOKS - 2
