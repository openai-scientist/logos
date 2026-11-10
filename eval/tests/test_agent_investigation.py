import json
import os
from pathlib import Path
from typing import Any

import pytest
from logos_engine.agent import Reply, ToolCall, Usage

from logos_eval.agent_investigation import arms, schema, tasks
from logos_eval.agent_investigation.run import estimate_tokens, report, run_arms, summary
from logos_eval.agent_investigation.score import (
    CONSTANT,
    Record,
    bar_digest,
    constant_records,
    decide,
    gain_interval,
    load_bar,
    points,
)

ROWS = {
    "WorkExp": schema.Row(
        "Q14", "WorkExp", "How many years? If your answer is '0', please leave blank.", "TE", None
    ),
    "YearsCode": schema.Row(
        "Q13", "YearsCode", "Including any education, how many years?", "TE", None
    ),
    "Rank_1": schema.Row("Q1", "Rank_1", "Rank these, most to least important", "RO", "Speed"),
    "Rank_2": schema.Row("Q1", "Rank_2", "Rank these, most to least important", "RO", "Cost"),
}  # fmt: skip


def _task(answer="zero", kind="blank_meaning", columns=("WorkExp",), options=None, **kw):
    return tasks.Task(
        id=kw.pop("id", f"{kind}-{columns[0]}"),
        kind=kind,
        columns=list(columns),
        question="what?",
        options=options or ["zero", "unknown"],
        answer=answer,
        quote=kw.pop("quote", "please leave blank"),
        **kw,
    )


class Scripted:
    """A model that returns the scripted replies in turn (the last repeats), keeping what it saw."""

    def __init__(self, *replies: Reply):
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []
        self.tools: list[Any] = []

    def complete(self, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        self.tools.append(tools)
        return self.replies[min(len(self.seen) - 1, len(self.replies) - 1)]


def _call(name, **args):
    return Reply(tool_calls=(ToolCall("c1", name, json.dumps(args)),), usage=Usage(100, 10))


def test_a_quote_must_be_in_the_document():
    good = _task()
    bad = _task(quote="this sentence is nowhere")
    assert tasks.check([good], ROWS) == []
    assert "the quote is not in the wording" in tasks.check([bad], ROWS)[0]


def test_a_pair_answer_must_follow_the_question_ids():
    same = tasks._pair("Rank_1", "Rank_2", same=True)  # noqa: SLF001
    wrong = tasks._pair("Rank_1", "Rank_2", same=False)  # noqa: SLF001
    unknown = tasks._pair("Rank_1", "Missing", same=False)  # noqa: SLF001
    assert tasks.check([same], ROWS) == []
    assert "disagrees" in tasks.check([wrong], ROWS)[0]
    assert "not in the questionnaire" in tasks.check([unknown], ROWS)[0]


def test_an_answer_outside_the_options_is_refused():
    with pytest.raises(ValueError, match="not one of the options"):
        _task(answer="never")


def test_the_bar_is_refused_after_an_edit(tmp_path):
    bar = load_bar()  # the bar on disk matches its hash
    edited = tmp_path / "bar.json"
    edited.write_text(json.dumps({**bar, "min_tasks": 3}), encoding="utf-8")
    hash_file = tmp_path / "bar.sha256"
    hash_file.write_text(bar_digest(bar), encoding="utf-8")
    with pytest.raises(ValueError, match="changed after its hash"):
        load_bar(edited, hash_file)


def test_points_reward_abstaining_over_a_wrong_answer():
    bar = load_bar()
    task = _task()
    assert [points(task, c, bar) for c in ("zero", None, "unknown")] == [1, 0, -1]


def test_the_constant_rule_answers_every_task_of_a_kind_alike():
    bank = [_task(id="a"), _task(id="b"), _task(answer="unknown", id="c")]
    answers = {r.task_id: r.choice for r in constant_records(bank)}
    assert answers == {"a": "zero", "b": "zero", "c": "zero"}


def test_the_single_arm_answers_abstains_and_flags_an_invalid_reply():
    task = _task()
    right = arms.single_arm(Scripted(Reply('{"answer": "Zero"}', usage=Usage(50, 5))), {})(task)
    none = arms.single_arm(Scripted(Reply('{"answer": null}')), {})(task)
    odd = arms.single_arm(Scripted(Reply('{"answer": "maybe"}')), {})(task)
    prose = arms.single_arm(Scripted(Reply("I think zero")), {})(task)
    assert (right.choice, right.tokens, right.invalid) == ("zero", 55, False)
    assert (none.choice, none.invalid) == (None, False)
    assert (odd.choice, odd.invalid) == (None, True)
    assert prose.invalid


def test_only_the_documents_arm_can_read_the_questionnaire():
    task = _task()
    reads = [_call("read_document", column="WorkExp"), _call("answer", choice="zero")]
    with_docs = Scripted(*reads)
    out = arms.agent_arm(with_docs, {}, ROWS)(task)
    assert out.choice == "zero" and out.calls == 2 and out.tokens == 220
    assert (
        "please leave blank" in with_docs.seen[1][-1]["content"]
    )  # the document reached the model
    assert {t["function"]["name"] for t in with_docs.tools[0]} == {
        "column_view", "read_document", "answer"
    }  # fmt: skip

    no_docs = Scripted(*reads)
    out = arms.agent_arm(no_docs, {})(task)
    assert {t["function"]["name"] for t in no_docs.tools[0]} == {"column_view", "answer"}
    assert "no tool read_document" in no_docs.seen[1][-1]["content"]
    assert out.choice == "zero"  # the answer is still read; the arm just could not look it up


def test_the_agent_arm_ends_with_no_answer_when_the_turns_run_out():
    model = Scripted(_call("column_view", column="WorkExp"))
    out = arms.agent_arm(model, {}, max_turns=3)(_task())
    assert (out.choice, out.calls, out.reason) == (None, 3, "turns")


def test_the_agent_arm_refuses_a_column_the_task_does_not_name():
    model = Scripted(_call("column_view", column="Salary"), _call("answer", choice=None))
    arms.agent_arm(model, {})(_task())
    assert "ask about one of" in model.seen[1][-1]["content"]


def test_without_a_model_only_the_code_arm_exists():
    assert list(arms.arms(None, ROWS, {})) == ["code"]
    assert list(arms.arms(Scripted(Reply()), ROWS, {})) == list(arms.ARMS)


def test_the_code_arm_reads_names_and_never_guesses_a_population():
    pair = tasks._pair("Rank_1", "Rank_2", same=True)  # noqa: SLF001
    other = tasks._pair("Rank_1", "YearsCode", same=False)  # noqa: SLF001
    assert arms.code_answer(pair).choice == "yes"
    assert arms.code_answer(other).choice == "no"
    assert arms.code_answer(_task()).choice == "unknown"
    population = _task(kind="population", options=["a", "b"], answer="a")
    assert arms.code_answer(population).choice is None


def _bank(n):
    """Tasks whose answers alternate, so the constant rule cannot score well."""
    return [_task(id=f"t{i}", answer="zero" if i % 2 else "unknown") for i in range(n)]


def _right(bank, wrong=0):
    """The answers of an arm that is right on every task but the last ``wrong``."""
    other = {"zero": "unknown", "unknown": "zero"}
    return [other[t.answer] if i >= len(bank) - wrong else t.answer for i, t in enumerate(bank)]


def _records(bank, arm, choices):
    return [Record(t.id, arm, r, c) for t, c in zip(bank, choices, strict=True) for r in range(3)]


def test_an_arm_is_kept_only_where_it_beats_the_cheaper_arm():
    bar = {**load_bar(), "min_tasks": 10}
    bank = _bank(20)
    code = _records(bank, "code", ["unknown"] * 20)  # right on half
    better = _records(bank, "single", _right(bank, wrong=2))
    same = _records(bank, "agent", ["unknown"] * 20)
    result = decide(bank, {"code": code, "single": better, "agent": same}, bar)["decisions"]
    assert result["single"]["kept"] and result["single"]["against"] in {"code", CONSTANT}
    assert not result["agent"]["kept"]  # no better than the cheaper arm
    assert result["agent_docs"]["status"] == "not_run"


def test_an_arm_needs_repeats_and_enough_tasks_to_be_kept():
    bank = _bank(5)
    code = _records(bank, "code", ["unknown"] * 5)
    good = {"code": code, "single": _records(bank, "single", _right(bank))}
    failed = decide(bank, good, load_bar())["decisions"]["single"]["failed"]
    assert any("underpowered" in f for f in failed)
    once = [Record(t.id, "single", 0, t.answer) for t in bank]
    bar = {**load_bar(), "min_tasks": 1}
    failed = decide(bank, {"code": good["code"], "single": once}, bar)["decisions"]["single"][
        "failed"
    ]
    assert any("stability not measured" in f for f in failed)


def test_an_unstable_arm_is_not_kept():
    bank = _bank(20)
    flip = [
        Record(t.id, "single", r, "zero" if (i + r) % 2 else "unknown")
        for i, t in enumerate(bank)
        for r in range(3)
    ]
    bar = {**load_bar(), "min_tasks": 1}
    failed = decide(bank, {"single": flip}, bar)["decisions"]["single"]["failed"]
    assert any("stability" in f for f in failed)


def test_the_interval_of_a_gain_spans_zero_when_the_tasks_disagree():
    gain, low, high = gain_interval([1, 0, 1, 0], [0, 1, 0, 1], 500, 1, 0.95)
    assert gain == 0 and low < 0 < high
    gain, low, _ = gain_interval([1] * 10, [0] * 10, 500, 1, 0.95)
    assert gain == 1 and low > 0  # positive control: a real gain has a positive lower end


def test_table_views_hide_levels_under_min_cell_and_name_a_missing_column(tmp_path):
    csv = tmp_path / "t.csv"
    rows = ["A,B"] + ["x,1"] * 5 + ["y,"] * 2 + ["z,2"]
    csv.write_text("\n".join(rows), encoding="utf-8")
    views = arms.table_views(csv, ["A", "B", "Gone"], min_cell=5)
    assert views["A"]["levels"] == {"x": 5}  # y has 2 rows and z has 1: no count
    assert views["A"]["distinct"] == 3 and views["B"]["share_empty"] == 0.25
    assert views["Gone"] == {"column": "Gone", "in_table": False}
    assert '"y"' not in json.dumps(views["A"])  # x shows above, so the matcher can find a level


def test_the_estimate_grows_with_the_documents_and_the_repeats():
    bank = _bank(3)
    one = estimate_tokens(bank, {}, ROWS, 1)
    three = estimate_tokens(bank, {}, ROWS, 3)
    assert three["total_tokens"] == 3 * one["total_tokens"]
    arms_ = one["arms"]
    assert arms_["agent_docs"]["total_tokens"] > arms_["agent"]["total_tokens"]
    assert arms_["agent"]["total_tokens"] > arms_["single"]["total_tokens"]
    for arm in arms_.values():  # the figure with every turn used is never below the plain one
        assert arm["total_tokens_high"] >= arm["total_tokens"]
    assert arms_["agent"]["total_tokens_high"] > arms_["agent"]["total_tokens"]


def test_the_report_carries_the_fields_the_summary_prints():
    bank = _bank(4)
    bar = load_bar()
    records = run_arms(bank, {"code": arms.code_answer}, 2)
    rep = report(bank, records, bar, tasks=len(bank), repeats=2)
    assert rep["tasks"] == 4 and rep["bar_version"] == bar["version"]
    assert set(rep["decisions"]) == set(bar["order"]) and "code" in rep["arms"]


def test_the_summary_says_which_arms_did_not_run():
    bank = _bank(3)
    bar = load_bar()
    records = run_arms(bank, {"code": arms.code_answer}, 2)
    rep = {
        "tasks": 3, "repeats": 2, "bank_sha256": "a" * 64, "schema_sha256": "b" * 64,
        "bar_sha256": "c" * 64, **decide(bank, records, bar),
    }  # fmt: skip
    text = summary(rep, bar)
    assert "not run: this build has no model client" in text and "single" in text


@pytest.mark.live
@pytest.mark.skipif("LOGOS_SO_CACHE" not in os.environ, reason="LOGOS_SO_CACHE is not set")
def test_the_bank_is_backed_by_the_pinned_questionnaire():
    rows = schema.load(schema.fetch(Path(os.environ["LOGOS_SO_CACHE"])))
    bank = tasks.bank(rows)  # every quote is in the document, every pair follows the question ids
    assert len(bank) >= load_bar()["min_tasks"]
    assert {t.kind for t in bank} == set(tasks.KINDS)
