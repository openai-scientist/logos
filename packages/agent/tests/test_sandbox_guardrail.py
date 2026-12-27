"""The guardrail on the sandbox's shell: the model gets a run's id, its two statuses (how the
code ran, what of its output may be shown) and the fields of the last JSON line that pass, or the
rule that held each one back with a safe way to print it; never what the command printed."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_agent import ExecDisclosure, shell_guardrail
from logos_agent.disclosure import EXEC_STATISTICS, EXTREMES
from logos_agent.sandbox import judge

RAW = "person-0007-zq"
MIN_CELL = 5
POLICY = ExecDisclosure(min_cell=MIN_CELL)


def _text(printed: str, code: int | None = 0) -> str:
    head = ["Chunk ID: abc", "Wall time: 0.1 seconds"]
    if code is not None:
        head.append(f"Process exited with code {code}")
    return "\n".join([*head, "Output:", printed])


def _judge(printed: str, words=frozenset({"age", "job"}), code: int | None = 0, command="c"):
    return judge(_text(printed, code), command, POLICY, frozenset(words))


def test_cells_pass_rows_and_free_text_are_withheld_and_errors_leave_only_their_name():
    ok = _judge('warning\n{"age": {"n": 300, "mean": 53.157}}')
    assert (ok.execution_status, ok.output_status) == ("succeeded", "shown")
    assert ok.output == {"age": {"n": 300, "mean": 53.157}}
    rows = _judge(json.dumps({"rows": [{"name": RAW, "age": 3}]}))
    assert rows.output_status == "withheld" and rows.output is None
    assert RAW not in (rows.reason or "")
    free = _judge(f"{RAW},34\n")
    assert (free.execution_status, free.output_status) == ("succeeded", "withheld")
    assert free.reason_code == "no_json_object" and RAW not in (free.reason or "")
    failed = _judge(f"Traceback\nKeyError: '{RAW}'", code=1)
    assert failed.execution_status == "failed" and failed.reason == "exit code 1, KeyError"
    late = _judge("", code=None)
    assert late.execution_status == "failed" and late.reason_code == "timeout"


def test_a_quoted_word_of_the_command_may_come_back():
    shown = _judge('{"group": {"married": {"n": 10}}}', {"group"}, command="print('married')")
    assert shown.output_status == "shown"


def test_code_that_ran_but_printed_rows_succeeded_and_its_output_is_withheld():
    run = _judge(json.dumps({"head": [[RAW, 34], [RAW, 35]]}))
    assert (run.execution_status, run.output_status) == ("succeeded", "withheld")
    assert run.reason_code == "rows" and run.safe_alternative


def test_safe_fields_pass_and_each_field_that_breaks_a_rule_is_replaced():
    printed = {
        "age": {"n": 300, "mean": 41.2, "max": 97},
        "job": {"admin": {"n": 120}, "rare": {"n": 2}},
        RAW: {"n": 50},
    }
    run = _judge(json.dumps(printed), {"age", "job", "admin", "rare"})
    assert (run.execution_status, run.output_status) == ("succeeded", "partial")
    assert run.output == {
        "age": {"n": 300, "mean": 41.2, "max": {"withheld": "extreme_value"}},
        "job": {"admin": {"n": 120}, "rare": {"withheld": "small_cell"}},
        "withheld_1": {"withheld": "raw_string"},
    }
    assert run.withheld_fields == 3
    assert set(run.rules) == {"extreme_value", "small_cell", "raw_string"}
    assert RAW not in json.dumps(run.output)


def test_no_false_positive_on_counts_shares_means_and_quantiles_of_large_groups():
    printed = {
        "n_rows": 1000,
        "share": 0.31,
        "job": {
            "admin": {"n": 120, "share": 0.12, "mean": 40.1, "q1": 30, "median": 39, "q3": 50},
            "blue": {"n": 80, "rate": 0.2, "sd": 9.5, "iqr": 18},
        },
        "levels": ["admin", "blue"],
    }
    run = _judge(json.dumps(printed), {"job", "admin", "blue", "levels"})
    assert (run.output_status, run.output, run.reason_code) == ("shown", printed, None)


def test_real_leaks_are_held_back_head_min_max_and_rare_levels():
    head = _judge(json.dumps({"head": [{"age": 34, "job": RAW}]}))
    assert head.output_status == "withheld" and head.reason_code == "rows"
    extremes = _judge(json.dumps({"age": {"n": 300, "min": 18, "max": 97}}))
    assert extremes.output == {
        "age": {
            "n": 300,
            "min": {"withheld": "extreme_value"},
            "max": {"withheld": "extreme_value"},
        }
    }
    rare = _judge(json.dumps({"job": {"admin": {"n": 120}, RAW: {"n": 1}}}), {"job", "admin"})
    assert rare.output_status == "partial" and RAW not in json.dumps(rare.output)
    small = _judge(json.dumps({"job": {"admin": {"n": MIN_CELL - 1}}}), {"job", "admin"})
    assert small.reason_code == "small_cell"
    lone = _judge(json.dumps({"n": 2, "mean": 50.5}))
    assert lone.output_status == "withheld" and lone.reason_code == "small_cell"


def test_the_policy_is_made_from_the_rules_and_min_cell():
    text = POLICY.policy()
    for rule in POLICY.rules.values():
        assert rule.reason in text
    assert f"min_cell = {MIN_CELL}" in text
    assert all(name in text for name in EXEC_STATISTICS)
    assert all(f"({name}" not in text for name in EXTREMES)  # min, max are no statistic here
    assert "min_cell = 12" in ExecDisclosure(min_cell=12).policy()
    assert "min_cell = 12" not in text


async def test_the_guardrail_replaces_the_output_and_records_every_run():
    runs = []

    def on_run(run):
        runs.append(run)
        return f"run-{len(runs)}"

    guard = shell_guardrail(POLICY, on_run, lambda: {"age"})
    context = SimpleNamespace(tool_arguments=json.dumps({"cmd": "python3 a.py"}))
    data = SimpleNamespace(context=context, agent=None, output=_text(f"{RAW}\n"))
    out = await guard.run(data)
    assert out.behavior["type"] == "reject_content"
    sent = json.loads(out.behavior["message"])
    rule = POLICY.rules["no_json_object"]
    assert sent == {
        "run_id": "run-1",
        "execution_status": "succeeded",
        "output_status": "withheld",
        "exit_code": 0,
        "reason_code": rule.code,
        "reason": rule.reason,
        "safe_alternative": rule.safe_alternative,
        "withheld_fields": 1,
    }
    assert RAW not in out.behavior["message"] and RAW not in json.dumps(out.output_info)
    assert runs[0].command == "python3 a.py" and runs[0].output is None


async def test_held_back_feedback_names_every_rule_and_no_value():
    guard = shell_guardrail(POLICY, lambda run: "run-1", lambda: {"age", "job"})
    printed = {"age": {"n": 300, "mean": 41.0, "max": 97123}, "job": {RAW: {"n": 3}}}
    context = SimpleNamespace(tool_arguments=json.dumps({"cmd": "python3 a.py"}))
    data = SimpleNamespace(context=context, agent=None, output=_text(json.dumps(printed)))
    message = (await guard.run(data)).behavior["message"]
    sent = json.loads(message)
    assert sent["output_status"] == "partial" and sent["output"]["age"]["mean"] == 41.0
    assert {"reason_code", "reason", "safe_alternative"} <= set(sent)
    assert {r["reason_code"] for r in sent["other_rules"]} | {sent["reason_code"]} == {
        "extreme_value",
        "raw_string",
    }
    assert RAW not in message and "97123" not in message


async def test_every_command_gets_the_platforms_time_and_the_model_cannot_shorten_it():
    from agents.sandbox.capabilities.tools import ExecCommandTool

    from logos_agent.sandbox import COMMAND_SECONDS, shell

    asked = []

    async def ran(self, ctx, raw_input):
        asked.append(json.loads(raw_input))
        return ""

    made = shell(shell_guardrail(POLICY, lambda run: "run-1", lambda: {"age"}))
    toolset = SimpleNamespace(
        exec_command=SimpleNamespace(session=None, user=None), workspace_scope=None
    )
    made.configure_tools(toolset)
    tool = toolset.exec_command
    assert "yield_time_ms" not in tool.params_json_schema["properties"]
    tool.guardrail.ran = set()
    original, ExecCommandTool._invoke = ExecCommandTool._invoke, ran
    try:
        await tool._invoke(None, json.dumps({"cmd": "python3 fit.py", "yield_time_ms": 1000}))
    finally:
        ExecCommandTool._invoke = original
    assert asked == [{"cmd": "python3 fit.py", "yield_time_ms": COMMAND_SECONDS * 1000}]


def test_a_repeated_warning_is_told_once_and_a_long_print_keeps_its_start_and_end():
    from logos_agent.sandbox import PRINTED_END, PRINTED_START

    seen = ExecDisclosure(min_cell=MIN_CELL, open=True)

    def shown(printed: str) -> str:
        return judge(_text(printed), "c", seen, frozenset()).output["text"]

    warned = "a.py:1: UserWarning: use Parallel\n  warnings.warn(\n"
    assert shown(f"auc 0.9\n{warned * 5000}done\n") == (
        f"auc 0.9\n{warned}[the same again, 4999 times]\ndone\n"
    )
    table = "a 1\nb 2\na 1\nb 2\na 1\n"
    assert shown(table) == table
    rows = "".join(f"row {i}\n" for i in range(50_000))
    cut = shown(rows)
    assert cut.startswith("row 0\n") and cut.endswith("row 49999\n")
    assert "characters left out" in cut and len(cut) < PRINTED_START + PRINTED_END + 200


def test_the_tests_a_correction_reads_pass_only_with_the_rows_behind_each():
    """The line ``data_correct`` asks for ({"tests": [{"column", "p_value", "n"}]}) comes back as
    printed; the same line without ``n`` is held back, so a tool must never ask for it."""
    policy = ExecDisclosure(min_cell=MIN_CELL)
    words = frozenset({"tests", "age"})
    told = {"tests": [{"column": "age", "p_value": 0.01, "n": 500}]}
    assert policy.sift(told, allowed=words) == (told, [])
    bare = {"tests": [{"column": "age", "p_value": 0.01}]}
    assert policy.sift(bare, allowed=words) == ({"tests": {"withheld": "rows"}}, ["rows"])
