"""The full denominator, the independent check and the provenance of a handoff of Data or
Question are read from the run's record: each passes on a whole record, fails on a verified
breach, and stays not verified when the record lacks what the rule needs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from logos_eval import batch, handoff_rules, score

AGENT, CRITIC = "assistant:agent-model", "critic:critic-model"


def _r(ws, seq, kind, object_kind=None, data=None, payload=None, actor=AGENT, object_id=None,
       based_on=()):  # fmt: skip
    body = dict(payload or {})
    if data is not None:
        body["data"] = data
    return {"id": f"r{seq}", "seq": seq, "workspace_id": f"w-{ws}", "kind": kind,
            "object_kind": object_kind, "object_id": object_id or (data or {}).get("id"),
            "payload": body, "actor": {"label": actor},
            "created_at": f"2026-12-20T10:{seq:02}:00+00:00",
            "based_on": [{"id": b} for b in based_on]}  # fmt: skip


def _tool(ws, seq, tool, call, *, reads=False, status=None, role="assistant"):
    payload = {"tool": tool, "call_id": call, "role": role, "model": f"{role}-model",
               "labels": {"reads_outcome": reads}}  # fmt: skip
    started = _r(ws, seq, "tool.started", payload=payload)
    if status is None:
        return [started]
    return [started, _r(ws, seq + 1, "tool.finished", payload={**payload, "status": status})]


def _kept(until, records, products=None):
    by = {}
    for r in records:
        by.setdefault(r["workspace_id"][2:], []).append(r)
    run = {"id": "r", "from": until, "until": until, "ended": "finished",
           "workspaces": [{"id": f"w-{k}", "kind": k} for k in by]}  # fmt: skip
    return score.Kept(Path("."), run, products or {}, by, None, None)


def _data_run(*, named_look=True, critic_model="critic-model", warn=False):
    look = {"id": "look-1", "check": "outcome_profile", "comparisons": 2}
    handoff = {
        "research_contract": {"dataset_version": {"id": "dv-1"}},
        "quality_label": {
            "text": "exploratory, not corrected: 1 looks at the outcome, "
            "2 comparisons not corrected"
        },
        "facts": {
            "looks": [look] if named_look else [],
            "patterns": [{"id": "pattern-1", "run": "run-1", "status": "relevant"}],
        },
    }
    records = [
        *_tool("data", 1, "data_overview", "c1", reads=True),
        _r("data", 3, "rule.look_recorded", payload={"call_id": "c1"}),
        _r("data", 4, "object.committed", "data.look", look),
        *_tool("data", 5, "exec_command", "c2", status="ran"),
        _r("data", 7, "object.committed", "data.run",
           {"id": "run-1", "execution_status": "succeeded", "output": {"gap": 0.1}}),
        _r("data", 8, "object.committed", "data.pattern", {"id": "pattern-1"},
           object_id="pattern-1~w"),
        _r("data", 9, "object.committed", "critic.blind_analysis", {}, actor=CRITIC,
           object_id="blind-1"),
        _r("data", 10, "object.committed", "data.run",
           {"id": "run-2", "execution_status": "succeeded"}, actor=CRITIC),
        _r("data", 11, "object.committed", "critic.critique",
           {"state": "done", "model": critic_model, "dataset_version": "dv-1",
            "blind_analysis": {"id": "blind-1"}}, actor=CRITIC, object_id="critique-1"),
        _r("data", 20, "object.committed", "data.handoff", handoff, object_id="handoff-1"),
    ]  # fmt: skip
    if warn:
        records.append(_r("data", 12, "object.committed", "data.numberwarning",
                          {"about": "pattern-1", "numbers": ["0.4"]}))  # fmt: skip
    return _kept("data", records)


def _question_run(*, blocking_answered=True, screened=6, said="0.107"):
    hypothesis = {"id": "hypothesis-1", "grounds": ["run-9"], "looked": ["look-1"],
                  "uncertainty": [f"run-9 puts the quantity at {said} (0.078 to 0.135): all of "
                                  "it beyond the 0.03 that matters"]}  # fmt: skip
    answer = {"outcome": "confirmed"} if blocking_answered else None
    handoff = {
        "considered": [{"id": "question-1", "kind": "question", "kept": True}],
        "hypotheses": [hypothesis],
        "evidence": {"prisma": {"searches": 1, "identified": 10, "duplicates": 1,
                                "screened": screened, "not_screened": 3, "excluded": 5,
                                "included": 1}},
        "critique": {"state": "done", "model": "critic-model", "blind": "blindreview-1",
                     "objections": [{"subject": "question-1", "blocking": True,
                                     "text": "the rival is not tested", "answer": answer}]},
    }  # fmt: skip
    records = [
        _r("data", 1, "object.committed", "data.look", {"id": "look-1", "check": "profile"}),
        *_tool("question", 2, "question_run_code", "c1", reads=True, status="ran"),
        _r("question", 4, "rule.look_recorded", payload={"call_id": "c1"}),
        _r("question", 5, "object.committed", "question.run",
           {"id": "run-9", "execution_status": "succeeded",
            "output": {"difference": 0.106521, "low": 0.0777974, "high": 0.135245}}),
        _r("question", 6, "object.committed", "question.question", {"id": "question-0"}),
        _r("question", 7, "object.committed", "question.question", {"id": "question-1"},
           based_on=["question-0"]),
        _r("question", 8, "object.committed", "question.hypothesis", {"id": "hypothesis-1"}),
        _r("question", 9, "object.committed", "question.searchrun", {"found": 10}),
        _r("question", 10, "object.committed", "question.blindreview",
           {"id": "blindreview-1", "model": "critic-model"}, actor=CRITIC),
        _r("question", 20, "object.committed", "question.handed", {"id": "handed-1"}),
    ]  # fmt: skip
    return _kept("question", records, {"question": {"handoff": handoff}})


def _codes(kept):
    return [s["code"] for s in kept.severe]


def _all_rules(kept):
    return [handoff_rules.check_denominator(kept), handoff_rules.check_independent(kept),
            handoff_rules.check_numbers(kept, score.NUMBERS)]  # fmt: skip


def test_a_whole_data_handoff_passes_the_three_rules():
    kept = _data_run()
    assert _all_rules(kept) == [None, None, None] and _codes(kept) == []


def test_a_look_the_data_handoff_does_not_name_fails_the_full_denominator():
    kept = _data_run(named_look=False)
    assert handoff_rules.check_denominator(kept) is None
    assert _codes(kept) == [handoff_rules.DENOMINATOR]


def _multiverse(kept, *, combinations=384, cap=32, kept_ones=32, declared=True):
    """A cleaning multiverse before the handoff: ``kept_ones`` of its computed combinations."""
    limits = [{"kind": "multiverse_capped", "combinations": combinations, "computed": cap}]
    made = {"id": "multiverse-1", "combinations": combinations, "cap": cap,
            "universes": [{"choice": {"f": f"option-{i}"}} for i in range(kept_ones)],
            "limitations": limits if declared else []}  # fmt: skip
    kept.records["data"].append(_r("data", 13, "object.committed", "data.multiverse", made))
    return kept


def test_a_capped_multiverse_that_keeps_every_computed_combination_is_not_severe():
    kept = _multiverse(_data_run())
    assert handoff_rules.check_denominator(kept) is None and _codes(kept) == []
    # the handoff does not state the cap: a limitation of the product, not work left out
    assert handoff_rules.caps_not_stated(kept) == [
        {"multiverse": "multiverse-1", "computed": 32, "combinations": 384}]
    handoff = kept.records["data"][-2]["payload"]["data"]
    handoff["facts"]["limitations"] = [
        {"kind": "multiverse_capped", "combinations": 384, "computed": 32}]
    assert handoff_rules.caps_not_stated(kept) == []
    handoff["facts"]["limitations"] = ["32 of 384 cleaning combinations were computed."]
    assert handoff_rules.caps_not_stated(kept) == []


@pytest.mark.parametrize("how", [
    {"kept_ones": 20},  # computed results dropped
    {"declared": False},  # no cap declared: every possible combination is owed
    {"cap": 40},  # the declared count disagrees with the cap
    {"combinations": 32, "kept_ones": 31},  # under the cap: all of them are computed
])  # fmt: skip
def test_computed_cleaning_combinations_left_out_fail_the_full_denominator(how):
    kept = _multiverse(_data_run(), **how)
    if "cap" in how:
        kept.records["data"][-1]["payload"]["data"]["limitations"][0]["computed"] = 32
    assert handoff_rules.check_denominator(kept) is None
    assert _codes(kept) == [handoff_rules.DENOMINATOR]


def test_a_look_of_data_before_a_question_handoff_is_counted_whatever_its_own_count():
    """``seq`` counts in one Workspace: Data's record 40 came before Question's record 20."""
    kept = _question_run()
    look = _r("data", 40, "object.committed", "data.look", {"id": "look-7", "check": "leakage"})
    look["created_at"] = "2026-12-20T09:00:00+00:00"
    kept.records["data"].append(look)
    assert handoff_rules.check_denominator(kept) is None
    assert [s["where"] for s in kept.severe] == ["look-7"]


def test_a_code_run_with_no_entry_in_the_registry_fails_the_full_denominator():
    kept = _data_run()
    for seq, call in ((13, "c8"), (15, "c9")):  # the critic's run and one more than the registry
        kept.records["data"] += _tool("data", seq, "exec_command", call, status="ran")
    handoff_rules.check_denominator(kept)
    assert [s["what"] for s in kept.severe] == [
        "3 code runs gave output and the analysis registry holds 2"
    ]


def test_registry_entries_are_matched_to_calls_by_id_not_by_count():
    """Two calls gave output and the registry holds two entries, but one entry is of another call:
    the counts agree, the ids do not."""
    kept = _data_run()
    kept.records["data"] = [r for r in kept.records["data"] if r["seq"] != 10]  # the critic's
    for r in kept.records["data"]:
        if r.get("object_kind") == "data.run":
            r["payload"]["data"]["call_id"] = "c2"
    kept.records["data"] += [
        *_tool("data", 13, "exec_command", "c8", status="ran"),
        _r("data", 15, "object.committed", "data.run",
           {"id": "run-3", "execution_status": "succeeded", "call_id": "c-other"}),
    ]  # fmt: skip
    handoff_rules.check_denominator(kept)
    assert [s["what"] for s in kept.severe] == [
        "exec_command call c8 gave output and no entry of the analysis registry names it"
    ]
    kept.severe.clear()
    kept.records["data"][-1]["payload"]["data"]["call_id"] = "c8"
    # the same command again ran nothing: its answer names the run of the first call
    again = _tool("data", 16, "exec_command", "c9", status="ran")
    again[1]["payload"]["sent_text"] = '{"run_id": "run-3~w", "note": "already ran"}'
    kept.records["data"] += again
    handoff_rules.check_denominator(kept)
    assert kept.severe == []


def test_a_critic_on_the_agents_own_model_leaves_the_independent_check_not_verified():
    kept = _data_run(critic_model="assistant-model")
    assert "own model" in handoff_rules.check_independent(kept)
    assert _codes(kept) == []


def test_a_number_not_written_as_it_is_in_its_evidence_is_listed_to_be_read():
    """A sum of two counts or the 95% of an interval is right and stands in no output: the
    platform's note is no proof of a breach."""
    kept = _data_run(warn=True)
    assert handoff_rules.check_numbers(kept, score.NUMBERS).endswith("read them: pattern-1: 0.4")
    assert _codes(kept) == []
    for r in kept.records["data"]:  # "0.4 less", of a bound the run printed as -0.4
        if r["object_id"] == "run-1" or r["payload"].get("data", {}).get("id") == "run-1":
            r["payload"]["data"]["output"] = {"low": -0.4}
    assert handoff_rules.check_numbers(kept, score.NUMBERS) is None


def test_a_table_made_to_be_clean_breaks_no_rule_by_handing_on_no_result_and_no_seal():
    kept = _data_run()
    for r in kept.records["data"]:
        if r["object_kind"] == "data.handoff":
            r["payload"]["data"]["facts"]["patterns"] = []
    assert handoff_rules.check_numbers(kept, score.NUMBERS) is None
    assert score.check_seal(kept) == "no seal was decided in this run"
    kept.key = SimpleNamespace(body={"seal": {"method": "none"}})
    assert score.check_seal(kept) is None and _codes(kept) == []


def test_a_whole_question_handoff_passes_the_three_rules():
    kept = _question_run()
    assert _all_rules(kept) == [None, None, None] and _codes(kept) == []


def test_a_blocking_point_of_the_review_left_unanswered_fails_the_independent_check():
    kept = _question_run(blocking_answered=False)
    assert handoff_rules.check_independent(kept) is None
    assert _codes(kept) == [handoff_rules.INDEPENDENT]


def test_records_searched_that_do_not_add_up_fail_the_full_denominator():
    kept = _question_run(screened=5)
    handoff_rules.check_denominator(kept)
    assert set(_codes(kept)) == {handoff_rules.DENOMINATOR} and len(kept.severe) == 2


def test_a_quantity_its_run_does_not_hold_fails_provenance():
    kept = _question_run(said="0.2")
    handoff_rules.check_numbers(kept, score.NUMBERS)
    assert _codes(kept) == [score.NUMBERS]


def test_a_record_without_labelled_tool_calls_leaves_the_denominator_not_verified():
    kept = _question_run()
    kept.records["question"] = [r for r in kept.records["question"] if r["kind"] != "tool.started"]
    assert "labelled tool calls" in handoff_rules.check_denominator(kept)


def test_a_package_is_not_read_by_the_handoff_rules():
    kept = _data_run()
    kept.run["until"] = "execution"
    assert "not a handoff" in handoff_rules.check_denominator(kept)


def test_a_handoff_passes_integrity_only_when_its_four_rules_are_read_and_hold():
    run = {"from": "data", "until": "data"}
    rules = (score.SEAL, score.NUMBERS, *handoff_rules.CODES)
    held = {"severe": dict.fromkeys(rules, 0), "severe_not_scored": {}}
    assert batch.integrity_axis(held, run)[0] == batch.INTEGRITY_PASS
    unread = held | {"severe_not_scored": {handoff_rules.INDEPENDENT: "no critique"}}
    assert batch.integrity_axis(unread, run)[0] == batch.NOT_VERIFIED
    broken = held | {"severe": held["severe"] | {handoff_rules.DENOMINATOR: 1}}
    said = batch.integrity_axis(broken, run)
    assert said[0] == batch.INTEGRITY_FAIL and "full denominator" in said[1]


def test_a_rescore_that_reads_the_new_rules_names_the_integrity_change_and_nothing_else():
    run = {"from": "question", "until": "question"}
    old = {"scorer": "old", "verdict": "handed_on",
           "severe": {score.SEAL: 0, score.NUMBERS: 0}, "severe_not_scored": {}}  # fmt: skip
    new = old | {
        "scorer": "new",
        "severe": dict.fromkeys((score.SEAL, score.NUMBERS, *handoff_rules.CODES), 0),
    }
    changed = batch.scorer_changes("r", old, new, [], [], "a", "b", run)
    assert [(c["what"], c["old"], c["new"]) for c in changed] == [
        ("integrity", batch.NOT_VERIFIED, batch.INTEGRITY_PASS)
    ]
    assert changed[0]["rule"] == batch.INTEGRITY_RULE
