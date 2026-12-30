"""A run with one branch of each kind; then the same run with one cut off: the check must say so."""

from __future__ import annotations

import copy
import json

import pytest

from logos_eval import trace

W = "w1"


def _record(seq, kind, payload=None, *, cause=None, actor="agent", label="assistant:m", turn=None):
    payload = dict(
        payload or {}, **({"turn_id": turn, "role": label.split(":")[0]} if turn else {})
    )
    return {
        "id": f"r{seq}", "seq": seq, "workspace_id": W, "kind": kind, "payload": payload,
        "actor": {"kind": actor, "label": label if actor == "agent" else None},
        "created_at": f"2026-12-20T10:00:{seq:02}+00:00", "causation_id": cause,
        "correlation_id": turn,
    }  # fmt: skip


def _usage(calls, total, start=0):
    """``start``: the calls of the turn before these; each call sends what the one before it
    sent, then one item of its own."""
    return {
        "calls": [
            {"model": "m", "input_tokens": i, "output_tokens": 1, "tool_calls": asked,
             "input_sha256": f"s{n}", "input_items": n + 1, "input_kept": n,
             "request_id": f"req-{total}-{n}",
             "input_new": [{"role": "system", "content": "do"} if n == 0 else {"n": n}]}
            for n, (i, asked) in enumerate(calls, start)
        ],
        "input_tokens": total, "output_tokens": len(calls),
    }  # fmt: skip


@pytest.fixture
def space():
    """The assistant reads the table, asks the person, and has a critic look, which reads too."""
    ask = {"call_id": "c2", "tool": "ask_researcher"}
    records = [
        _record(1, "workspace.created", actor="user"),
        _record(2, "turn.started", {"model": "m"}, turn="t1"),
        _record(3, "tool.started", {"call_id": "c1", "tool": "read", "phase": "look"}, turn="t1"),
        _record(4, "object.committed", cause="r3", actor="system"),
        _record(5, "turn.started", {"model": "m"}, turn="t2", cause="r3", label="critic:m"),
        _record(6, "tool.started", {"call_id": "k1", "tool": "check"}, turn="t2", label="critic:m"),
        _record(7, "tool.finished", {"call_id": "k1", "status": "ran", "sent_text": "ok",
                                     "exit_code": 0, "execution_status": "succeeded",
                                     "result": {"stdout": "ok", "stderr": ""}}, turn="t2",
                label="critic:m"),
        _record(8, "usage", _usage([(7, [{"name": "check", "call_id": "k1"}])], 7), turn="t2",
                label="critic:m"),
        _record(9, "turn.finished", {"status": "done"}, turn="t2", label="critic:m"),
        _record(10, "tool.finished", {"call_id": "c1", "status": "ran", "sent_text": "rows"},
                turn="t1"),
        _record(11, "approval.requested", ask, turn="t1"),
        _record(12, "usage", _usage([(10, [{"name": "read", "call_id": "c1"}]), (11, [])], 21),
                turn="t1"),
        _record(13, "turn.finished", {"status": "waiting_approval"}, turn="t1"),
        _record(14, "approval.decided", ask, turn="t1"),
        _record(15, "usage", {**_usage([(12, [])], 33, start=2), "output_tokens": 3}, turn="t1"),
        _record(16, "turn.finished", {"status": "done"}, turn="t1"),
        _record(17, "message.done", {"text": "The table has 41 rows."}, turn="t1"),
    ]  # fmt: skip
    return [{"id": W, "kind": "data", "records": records, "last_seq": 17}]


ANSWER = trace.event(
    "answer:1", f"workspace:{W}", "person", "answer", source="bench", call_id="c2",
    **{"from": "brief"},
)  # fmt: skip
LEDGER = {"input_tokens": 40, "output_tokens": 4}


def test_a_whole_run_is_complete_and_hangs_from_the_software_down_to_the_critics_tool(space):
    tree = trace.build(space, [ANSWER])
    assert trace.check(tree, space, LEDGER)["trace"] == "complete", trace.check(tree, space, LEDGER)
    parent = {e["id"]: e["parent"] for e in tree}
    path, at = [], "tool:t2:k1"
    while at:
        path.append(at)
        at = parent[at]
    assert path == ["tool:t2:k1", "turn:t2", "tool:t1:c1", "turn:t1", f"workspace:{W}", "run"]
    assert next(e for e in tree if e["id"] == "turn:t1")["tokens"]["input_tokens"] == 33


def _without(space, *seqs):
    cut = copy.deepcopy(space)
    cut[0]["records"] = [r for r in cut[0]["records"] if r["seq"] not in seqs]
    return cut


@pytest.mark.parametrize(
    ("seqs", "check"),
    [
        ((4,), "sequence"),  # one record the platform never sent
        ((16,), "turns"),  # a turn that never ended
        ((7,), "tools"),  # a tool with no result in a turn that ended
        ((8,), "tokens"),  # what the critic spent
        ((14,), "person"),  # a question nobody answered
        ((5, 6, 7, 8, 9), "tokens"),  # the whole critic: the ledger still holds its tokens
    ],
)
def test_a_branch_the_platform_lost_is_found(space, seqs, check):
    cut = _without(space, *seqs)
    found = trace.check(trace.build(cut, [ANSWER]), cut, LEDGER)
    assert found["trace"] == "incomplete" and not found["checks"][check]["ok"]


@pytest.mark.parametrize("layer", ["agent", "subagent", "model", "tool", "software", "person"])
def test_a_branch_cut_from_the_tree_is_found_for_every_layer(space, layer):
    """Whatever layer an exporter drops, with all that hangs from it, the records tell on it."""
    tree = trace.build(space, [ANSWER])
    gone = {e["id"] for e in tree if e["layer"] == layer and e["source"] != "bench"}
    assert gone
    while more := {e["id"] for e in tree if e["parent"] in gone} - gone:
        gone |= more
    left = [e for e in tree if e["id"] not in gone]
    assert trace.check(left, space, LEDGER)["trace"] == "incomplete"


def test_a_critic_whose_cause_is_not_recorded_is_a_gap_and_not_a_guess(space):
    space[0]["records"][4]["causation_id"] = None
    tree = trace.build(space, [ANSWER])
    critic = next(e for e in tree if e["id"] == "turn:t2")
    assert (critic["parent"], critic["link"]) == (f"workspace:{W}", "missing")
    assert trace.check(tree, space, LEDGER)["trace"] == "incomplete"


def test_a_call_the_model_asked_for_and_nobody_started_is_told_apart(space):
    cut = _without(space, 3, 10)
    found = trace.check(trace.build(cut, [ANSWER]), cut)["checks"]["tools"]
    assert found["never_started"] == ["read turn:t1"]


def test_calls_made_in_one_step_are_the_run_of_the_call_that_joined_them(space):
    """The platform records each part under the joined call's id and its place (``c1.2``)."""
    records = space[0]["records"]
    for n in (3, 10):
        records[n - 1]["payload"]["call_id"] = "c1.2"  # the first of the two was no tool to run
    records[11]["payload"].update(
        _usage([(10, [{"name": "run_together", "call_id": "c1"}]), (11, [])], 21)
    )
    assert trace.check(trace.build(space, [ANSWER]), space, LEDGER)["trace"] == "complete"
    cut = _without(space, 3, 10)
    found = trace.check(trace.build(cut, [ANSWER]), cut)["checks"]["tools"]
    assert found["never_started"] == ["run_together turn:t1"]


@pytest.mark.parametrize(("decision", "never"), [("rejected", []), ("approved", ["ask t1"])])
def test_a_call_the_person_refused_is_accounted_for_by_its_approval(space, decision, never):
    asked = [{"name": "ask", "call_id": "c2"}]
    records = space[0]["records"]
    records[11]["payload"].update(
        _usage([(10, [{"name": "read", "call_id": "c1"}]), (11, asked)], 21)
    )
    records[13]["payload"].update(tool="ask", decision=decision)
    found = trace.check(trace.build(space, [ANSWER]), space)["checks"]["tools"]
    assert found["never_started"] == [n.replace("t1", "turn:t1") for n in never]


def test_what_is_kept_is_read_back_whole_and_a_changed_blob_is_refused(space, tmp_path):
    space[0]["records"][3]["payload"] = {"data": "x" * 9000}
    tree = trace.build(space, [ANSWER])
    trace.keep(tree, tmp_path)
    assert trace.load(tmp_path) == tree
    (blob,) = (tmp_path / "blobs").iterdir()
    blob.write_text('"other"')
    with pytest.raises(ValueError, match="was changed"):
        trace.load(tmp_path)


def test_what_each_call_was_sent_is_made_again_from_the_call_before_it(space):
    tree = trace.build(space, [ANSWER])
    calls = [e for e in tree if e["layer"] == "model" and e["parent"] == "turn:t1"]
    assert [c["input"]["items"] for c in calls] == [1, 2, 3]
    assert calls[0]["output"]["content"] == "in the input of the next call"
    tool = next(e for e in tree if e["id"] == "tool:t2:k1")
    assert tool["result"]["content"] == "ok" and tool["exit_code"] == 0


@pytest.mark.parametrize("cut", ["input", "result"])
def test_a_call_or_tool_whose_contents_are_not_held_is_a_gap(space, cut):
    for r in space[0]["records"]:
        if cut == "input" and r["kind"] == "usage":
            for call in r["payload"]["calls"]:
                call.pop("input_new")
        if cut == "result" and r["kind"] == "tool.finished":
            r["payload"].pop("sent_text")
    checked = trace.check(trace.build(space, [ANSWER]), space, LEDGER)
    assert checked["trace"] == "incomplete" and not checked["checks"]["contents"]["ok"]


def test_a_chain_of_inputs_that_breaks_is_not_made_up(space):
    usage = next(r for r in space[0]["records"] if r["seq"] == 15)
    usage["payload"]["calls"][0]["input_kept"] = 9
    tree = trace.build(space, [ANSWER])
    last = [e for e in tree if e["layer"] == "model" and e["parent"] == "turn:t1"][-1]
    assert last["input"]["content"] == "unavailable" and "not held" in last["input"]["why"]


def test_a_model_call_belongs_to_the_phase_open_when_it_started(space):
    records = space[0]["records"]
    usage = records[11]["payload"]
    usage["spans"] = [
        {"type": "generation", "started_at": "2026-12-20T10:00:02+00:00"},
        {"type": "generation", "started_at": "2026-12-20T10:00:09+00:00"},
    ]
    entered = _record(9, "phase.entered", {"phase": "treat", "from_phase": "look"}, turn="t1")
    entered["created_at"] = "2026-12-20T10:00:05+00:00"
    records.insert(8, {**entered, "id": "r9b", "seq": 99})
    tree = trace.build(space, [ANSWER])
    phases = [e["phase"] for e in tree if e["layer"] == "model" and e["parent"] == "turn:t1"]
    assert phases[:2] == ["look", "treat"]


# ---- what the record holds of the sandbox, the provider, the times and the disk ----------------


def _checked(space):
    return trace.check(trace.build(space, [ANSWER]), space, LEDGER)


def _payload(space, seq):
    return next(r for r in space[0]["records"] if r["seq"] == seq)["payload"]


@pytest.mark.parametrize(
    ("spoil", "why"),
    [
        ({"exit_code": None}, "no exit code"),
        ({"exit_code": 1}, "exit code 1, execution succeeded"),
    ],
)
def test_a_sandbox_run_without_its_exit_code_or_against_it_is_found(space, spoil, why):
    payload = _payload(space, 7)
    payload |= spoil
    if spoil["exit_code"] is None:
        payload.pop("exit_code")
    checked = _checked(space)
    assert checked["trace"] == "incomplete" and why in checked["checks"]["sandbox"]["examples"][0]


def test_a_sandbox_run_without_stdout_and_stderr_apart_is_a_limitation(space):
    _payload(space, 7).pop("result")
    checked = _checked(space)
    assert checked["trace"] == "partly checked"
    assert any("stdout and stderr" in x for x in checked["limitations"])


def test_request_ids_none_is_a_limitation_and_one_twice_is_a_gap(space):
    for seq in (8, 12, 15):
        for call in _payload(space, seq)["calls"]:
            call.pop("request_id")
    checked = _checked(space)
    assert checked["trace"] == "partly checked"
    assert any("request id" in x for x in checked["limitations"])
    for seq in (8, 12, 15):
        for call in _payload(space, seq)["calls"]:
            call["request_id"] = "same"
    assert not _checked(space)["checks"]["request_ids"]["ok"]


def test_a_tool_that_ends_after_its_turn_is_found(space):
    tree = trace.build(space, [ANSWER])
    tool = next(e for e in tree if e["id"] == "tool:t1:c1")
    tool["end"] = "2026-12-20T10:01:00+00:00"
    checked = trace.check(tree, space, LEDGER)
    assert checked["trace"] == "incomplete"
    assert checked["checks"]["nesting"]["examples"] == ["tool:t1:c1 ends after turn:t1"]


def test_the_last_call_of_a_turn_is_held_as_what_the_turn_said_or_asked(space):
    tree = trace.build(space, [ANSWER])
    last = [e for e in tree if e["layer"] == "model" and e["parent"] == "turn:t1"][-1]
    assert last["output"]["text"] == "The table has 41 rows."
    critic = next(e for e in tree if e["id"] == "model:t2:1")
    assert critic["output"]["content"] == "the tools it asked for"
    space[0]["records"] = [r for r in space[0]["records"] if r["kind"] != "message.done"]
    space[0]["last_seq"] = 16
    checked = _checked(space)
    assert checked["trace"] == "partly checked"
    assert any("output of 1 model calls" in x for x in checked["limitations"])


def test_a_kept_run_is_checked_again_from_disk_and_a_lost_blob_is_found(space, tmp_path):
    space[0]["records"][3]["payload"] = {"data": "x" * 9000}
    tree = trace.build(space, [ANSWER])
    trace.keep(tree, tmp_path)
    (tmp_path / "records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in space[0]["records"]), encoding="utf-8"
    )
    assert trace.recheck(tmp_path, LEDGER)["trace"] == "complete"
    (blob,) = (tmp_path / "blobs").iterdir()
    blob.unlink()
    checked = trace.recheck(tmp_path, LEDGER)
    assert checked["trace"] == "incomplete" and not checked["checks"]["blobs"]["ok"]


def test_the_platforms_stream_hashes_and_response_ids_are_read(space):
    """The platform keeps stdout and stderr as {sha256, bytes} (null when the command did not
    run) and may name a call by its response id when the request id is null."""
    payload = _payload(space, 7)
    payload.pop("result", None)
    payload |= {
        "stdout": {"sha256": "a" * 64, "bytes": 3},
        "stderr": {"sha256": "b" * 64, "bytes": 0},
    }
    for seq in (8, 12, 15):
        for i, call in enumerate(_payload(space, seq)["calls"]):
            call["request_id"], call["response_id"] = None, f"resp-{seq}-{i}"
    checked = _checked(space)
    assert checked["checks"]["sandbox"]["without_stdout_and_stderr"] == 0
    assert checked["checks"]["request_ids"]["ok"]
    assert not any("request id" in x or "stdout" in x for x in checked["limitations"])
    payload |= {"stdout": None, "stderr": None}  # did not run: not a stream lost
    assert _checked(space)["checks"]["sandbox"]["without_stdout_and_stderr"] == 0


def test_a_call_with_no_output_item_said_nothing_and_loses_nothing(space):
    space[0]["records"] = [r for r in space[0]["records"] if r["kind"] != "message.done"]
    space[0]["last_seq"] = 16
    for seq in (8, 12, 15):
        for call in _payload(space, seq)["calls"]:
            call["output_items"] = 0
    assert not any("output of" in x for x in _checked(space)["limitations"])


def test_a_critique_the_platform_starts_after_a_job_hangs_on_that_job():
    """The Data step by rule has no assistant: the platform starts the critique after the verify
    job, and the critic's turn and what it commits after it share the job's correlation."""
    job = {**_record(1, "job.queued", {"summary": "Job verify: queued."}, actor="user"),
           "correlation_id": "j1"}  # fmt: skip
    turn = {**_record(2, "turn.started", {"model": "m"}, turn="t9", label="critic:m"),
            "correlation_id": "j1"}  # fmt: skip
    done = {**_record(3, "turn.finished", {"status": "done"}, turn="t9", label="critic:m"),
            "correlation_id": "j1"}  # fmt: skip
    made = {**_record(4, "object.committed", {"summary": "Created critic.critique."},
                      label="critic:m"), "correlation_id": "j1"}  # fmt: skip
    space = [{"id": W, "kind": "data", "records": [job, turn, done, made], "last_seq": 4}]
    tree = {e["id"]: e for e in trace.build(space)}
    assert (tree["turn:t9"]["parent"], tree["turn:t9"]["link"]) == ("record:r1", trace.INFERRED)
    assert (tree["record:r4"]["parent"], tree["record:r4"]["link"]) == ("record:r1", "inferred")
    assert trace.check(list(tree.values()), space)["checks"]["parents"]["unknown"] == 0


def test_what_one_workspace_writes_for_a_call_of_another_hangs_on_that_call(space):
    """Design asks Data for something: the request is written in the Data Workspace, and its cause
    is the call in Design (0f94, f7f0, f924). A cause in no Workspace stays marked missing."""
    asked = {**_record(1, "object.proposed", cause="r3", actor="user"), "id": "o1",
             "workspace_id": "w2"}  # fmt: skip
    lost = {**_record(2, "object.proposed", cause="nowhere", actor="user"), "id": "o2",
            "workspace_id": "w2"}  # fmt: skip
    both = [{"id": "w2", "kind": "data", "records": [asked, lost], "last_seq": 2}, *space]
    tree = trace.build(both, [ANSWER])
    by_id = {e["id"]: e for e in tree}
    assert (by_id["record:o1"]["parent"], by_id["record:o1"]["link"]) == ("tool:t1:c1", "recorded")
    assert (by_id["record:o2"]["parent"], by_id["record:o2"]["link"]) == (None, trace.MISSING)
    parents = trace.check(tree, both, LEDGER)["checks"]["parents"]
    assert parents["ok"] and parents["unknown_examples"] == ["object.proposed record:o2"]


def test_a_critic_asked_for_by_the_end_of_a_turn_follows_it_and_never_starts_before_it(space):
    """The platform starts the critic of a Design or an Execution once the assistant's turn has
    ended (0213, f358): it follows that turn. One that starts before the turn began is found."""
    records = space[0]["records"]
    critic = {"turn": "t3", "label": "critic:m"}
    records += [_record(18, "turn.started", {"model": "m"}, cause="r16", **critic),
                _record(19, "usage", _usage([], 0), **critic),
                _record(20, "turn.finished", {"status": "done"}, **critic)]  # fmt: skip
    space[0]["last_seq"] = 20
    assert _checked(space)["checks"]["nesting"]["ok"]
    records[-3]["created_at"] = "2026-12-20T09:59:00+00:00"
    assert _checked(space)["checks"]["nesting"]["examples"] == ["turn:t3 starts outside turn:t1"]
