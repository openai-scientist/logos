"""While the outcome is closed, a run that read it says only that it ran, and the checks are
counted from the open findings. One part that cannot be made leaves the rest of the results, and
of the zip, standing, named in ``failed``."""

import io
import zipfile

from management.workspace import result_files, timeline


def _row(seq, kind, **payload):
    return {"seq": seq, "kind": kind, "created_at": None, "actor": {"kind": "agent"}, **payload}


def test_a_run_that_read_the_outcome_says_only_that_it_ran_while_the_gate_is_closed():
    run = {
        "id": "run-1",
        "command": "pd.crosstab(df.duration == 0, df.y)",
        "execution_status": "ok",
        "output": "y  no  yes\nTrue 4 0",
        "reads_outcome": True,
    }
    rows = [
        _row(1, "object.committed", object_kind="data.run", object_id="run-1~ab",
             payload={"data": run, "summary": "ran"}),
        _row(2, "job.finished", payload={"summary": "Checked: 9 findings — outcome relation (4)",
                                         "result": {"by_check": {"outcome_relation": 4},
                                                    "clear": 3, "skipped": 1}}),
    ]  # fmt: skip
    gate = {"by_check": {"missing": 2}, "clear": 1, "skipped": 1}
    stays, _ = timeline.visits(rows, "data", "choose", gate)
    ran = {e["kind"]: e for s in stays for e in s["ran"]}
    assert (
        ran["code"].get("output") is None and ran["code"]["held_back_by"] == timeline.UNTIL_OPENED
    )
    assert ran["checks"]["by_check"] == {"missing": 2} and ran["checks"]["clear"] == 1
    assert "outcome relation" not in ran["checks"]["text"]
    opened, _ = timeline.visits(rows, "data", "choose")
    shown = {e["kind"]: e for s in opened for e in s["ran"]}
    assert shown["code"]["output"] == run["output"]


def test_a_question_keeps_the_mark_of_its_card_once_answered():
    says = {"says": "Sales rose 42%", "ref": "", "source": "s"}
    marked = {"evidence": [{**says, "not_found": ["42%"], "why": "w"}]}
    given = {"question": "Go on?", "context": {"evidence": [says]}}
    asked = {"call_id": "q", "arguments": given, "context": marked}
    for card, shown in ((asked, marked), ({"call_id": "q", "arguments": given}, given["context"])):
        rows = [
            _row(1, "approval.requested", payload=card),
            _row(2, "approval.decided", payload={"call_id": "q", "decision": "approved"}),
        ]
        ((stay,), _) = timeline.visits(rows, "data", "choose")
        assert stay["ran"][0]["context"] == shown


def test_a_file_that_cannot_be_made_is_named_and_the_others_still_come():
    def broken(_):
        raise ValueError("boom")

    made = result_files.package({}, {"good.txt": lambda _: b"ok", "bad.txt": broken}, {})
    with zipfile.ZipFile(io.BytesIO(made)) as z:
        names = set(z.namelist())
        assert {"good.txt", "FAILED.txt", "SHA256SUMS"} <= names and "bad.txt" not in names
        assert b"bad.txt: ValueError: boom" in z.read("FAILED.txt")
