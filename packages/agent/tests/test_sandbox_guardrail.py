"""The guardrail on the sandbox's shell: the model gets a run's id, its status and the cells and
statistics of the last JSON line, or why it was withheld; never what the command printed."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_agent import CellDisclosure, shell_guardrail
from logos_agent.sandbox import judge

RAW = "person-0007-zq"


def _text(printed: str, code: int | None = 0) -> str:
    head = ["Chunk ID: abc", "Wall time: 0.1 seconds"]
    if code is not None:
        head.append(f"Process exited with code {code}")
    return "\n".join([*head, "Output:", printed])


def test_cells_pass_rows_and_free_text_are_withheld_and_errors_leave_only_their_name():
    words = frozenset({"age"})
    ok = judge(
        _text('warning\n{"age": {"n": 300, "mean": 53.157}}'),
        "python3 x.py",
        CellDisclosure(),
        words,
    )
    assert ok.status == "ok" and ok.output == {"age": {"n": 300, "mean": 53.157}}
    rows = judge(
        _text(json.dumps({"rows": [{"name": RAW, "age": 3}]})), "c", CellDisclosure(), words
    )
    assert rows.status == "withheld" and rows.output is None and RAW not in (rows.reason or "")
    free = judge(_text(f"{RAW},34\n"), "c", CellDisclosure(), words)
    assert free.status == "withheld" and RAW not in (free.reason or "")
    failed = judge(_text(f"Traceback\nKeyError: '{RAW}'", code=1), "c", CellDisclosure(), words)
    assert failed.status == "failed" and failed.reason == "exit code 1, KeyError"
    late = judge(_text("", code=None), "c", CellDisclosure(), words)
    assert late.status == "timeout"


def test_a_quoted_word_of_the_command_may_come_back():
    shown = judge(
        _text('{"group": {"married": {"n": 10}}}'),
        "python3 -c \"print('married')\"",
        CellDisclosure(),
        frozenset({"group"}),
    )
    assert shown.status == "ok"


async def test_the_guardrail_replaces_the_output_and_records_every_run():
    runs = []

    def on_run(run):
        runs.append(run)
        return f"run-{len(runs)}"

    guard = shell_guardrail(CellDisclosure(), on_run, lambda: {"age"})
    context = SimpleNamespace(tool_arguments=json.dumps({"cmd": "python3 a.py"}))
    data = SimpleNamespace(context=context, agent=None, output=_text(f"{RAW}\n"))
    out = await guard.run(data)
    assert out.behavior["type"] == "reject_content"
    sent = json.loads(out.behavior["message"])
    assert sent == {
        "run_id": "run-1",
        "status": "withheld",
        "exit_code": 0,
        "reason": sent["reason"],
    }
    assert RAW not in out.behavior["message"] and RAW not in json.dumps(out.output_info)
    assert runs[0].command == "python3 a.py" and runs[0].output is None
