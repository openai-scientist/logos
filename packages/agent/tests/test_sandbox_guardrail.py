"""The guardrail on the sandbox's shell: the model gets a run's id, its two statuses (how the
code ran, what of its output may be shown) and the fields of the last JSON line that pass, or the
rule that held each one back with a safe way to print it; never what the command printed."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_agent import ExecDisclosure, shell_guardrail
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
    assert (head.execution_status, head.output_status) == ("succeeded", "withheld")
    assert head.reason_code == "rows" and head.safe_alternative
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
