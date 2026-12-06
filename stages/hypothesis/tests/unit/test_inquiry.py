"""The rivals of each hypothesis: a closed list that the prompt and the checks share, columns and
cards checked by code, whether the table can tell each apart decided by code, the check on the
exploration rows logged as a scan, and the inquiry in the hand-off, the selection
question and the Skeptic's view."""

import copy
from types import SimpleNamespace
from typing import Any

import pytest
from logos_engine.answering import OptionSets
from logos_engine.context import Answer
from logos_engine.harness import Workspace

from logos_hypothesis import exploration, inquiry, ledger
from logos_hypothesis.evidence import rivals
from logos_hypothesis.evidence.rivals import EntryAnswer, RivalAnswer, RivalsAnswer
from logos_hypothesis.settings import HypothesisSettings
from tests.unit.test_student_claim import SNAPSHOT, agent_claim, workspace


def _rival(kind: str = "confounder", columns=("Age",), cards=(), statement="Age drives both."):
    return RivalAnswer(kind=kind, statement=statement, columns=list(columns), card_ids=list(cards))


def _unmeasured():
    return _rival("confounder", (), (), "A cause of both that no column measures.")


def _entry_of(*found: RivalAnswer, hid: str = "H1") -> EntryAnswer:
    return EntryAnswer(hypothesis_id=hid, rivals=list(found))


SPLIT_SNAPSHOT = {
    **SNAPSHOT,
    "sources": [{"role": "primary", "sha256": "a" * 64, "filename": "t.csv"}],
    "split": {
        "fractions": {"exploration": 0.3, "confirmation": 0.55, "reserve": 0.15},
        "parts": {"exploration": 300, "confirmation": 800, "reserve": 150},
    },
}


def _ws(snapshot=SPLIT_SNAPSHOT) -> Workspace:
    ws = workspace(copy.deepcopy(snapshot))
    agent_claim(ws)
    return ws


class _Ctx:
    settings = HypothesisSettings()
    run_id = "run-1"


def _answers(monkeypatch, *outputs: RivalsAnswer | None) -> list[dict[str, Any]]:
    """The answers of the model call, in turn; returns the tasks it was given."""
    tasks: list[dict[str, Any]] = []
    queue = list(outputs)

    def call(ctx, name, **kwargs):
        tasks.append(kwargs)
        output = queue.pop(0)
        return SimpleNamespace(output=output, reason="" if output else "no valid answer")

    monkeypatch.setattr(inquiry, "run_call_blocking", call)
    return tasks


def _record(ws: Workspace) -> list[str]:
    return inquiry.write_rivals(_Ctx(), ws)


GOOD = RivalsAnswer(
    entries=[
        _entry_of(
            _rival("confounder", ("Age",), ("c1",), "Older staff sit in larger firms."),
            _rival("reverse_order", ("OrgSize", "JobSat")),
            _unmeasured(),
        )
    ]
)


def test_a_check_that_gave_no_answer_is_not_shown_as_checked(monkeypatch):
    ws = _ws()
    _answers(monkeypatch, GOOD)
    monkeypatch.setattr(
        exploration, "_answer", lambda *_: {"exposure_scan": {"reason": "too few rows"}}
    )
    _record(ws)
    confounder = ws.get(rivals.RIVALS)["H1"]["rivals"][0]
    assert confounder["scan_id"] == "scan-1"  # the check is logged all the same
    assert rivals.UNREAD in confounder["distinguishing_note"]  # but read as not checked


def _said(ws: Workspace, by: str, value: str, column: str = "Age") -> None:
    reason = "stated" if by == "agent" else "said at the selection"
    found = ledger.note(
        ws,
        kind="column_time",
        subject=column,
        value=value,
        by=by,
        reason=reason,
        **(
            {
                "answer": Answer(
                    option_id="pick",
                    label="pick",
                    text="",
                    by="researcher",
                    gate_id="selection",
                    sets=[OptionSets(kind="column_time")],
                )
            }
            if by == "researcher"
            else {}
        ),
    )
    assert found is None


def test_a_confounder_rival_cannot_name_a_column_the_researcher_put_after_the_exposure():
    ws = _ws()
    entry = _entry_of(_rival("confounder", ("Age",)), _unmeasured())
    columns = {"RemoteWork", "OrgSize", "JobSat", "Age"}

    def problems(answer: EntryAnswer) -> list[str]:
        return rivals.entry_problems(answer, columns, {"c1"}, ledger.held(ws), ("OrgSize",))

    assert problems(entry) == []  # positive control: no record places Age after the exposure
    _said(ws, "researcher", "after")
    assert problems(entry) != []
    assert problems(_entry_of(_rival("mediator", ("Age",)), _unmeasured())) == []


@pytest.mark.parametrize(
    ("statement", "refused"),
    [
        ("G3 and Age move together.", False),  # a number inside a column name or an id
        ("Age drives H1 and G3.", False),
        ("Age raises G3 by 12 percent.", True),  # a result written by the agent
        ("Age drives G30.", True),  # G30 is not the column G3
    ],
)
def test_a_rival_statement_holds_no_number_outside_a_column_or_hypothesis_name(statement, refused):
    columns = {"RemoteWork", "OrgSize", "Age", "G3"}
    entry = _entry_of(_rival("confounder", ("Age",), statement=statement), _unmeasured())
    found = rivals.entry_problems(entry, columns, {"c1"}, [], ("OrgSize",))
    assert any("holds a number" in p for p in found) is refused


def test_a_record_the_researcher_writes_after_the_rivals_writes_them_again(monkeypatch):
    ws = _ws()
    tasks = _answers(
        monkeypatch,
        GOOD,
        RivalsAnswer(entries=[_entry_of(_rival("mediator", ("Age",)), _unmeasured())]),
    )
    monkeypatch.setattr(
        exploration, "_answer", lambda *_: {"exposure_scan": {"reason": "too few rows"}}
    )
    assert _record(ws) == ["H1"]
    assert _record(ws) == []
    _said(ws, "agent", "before")  # an agent's own record never rewrites the entry
    assert _record(ws) == []
    _said(ws, "researcher", "after")
    assert _record(ws) == ["H1"]
    assert ws.get(rivals.RIVALS)["H1"]["rivals"][0]["kind"] == "mediator"
    assert _record(ws) == []
    assert len(tasks) == 2


def test_a_rewritten_entry_refills_the_confounders_without_a_column_placed_after_the_exposure(
    monkeypatch,
):
    ws = _ws()
    ws.put(
        "hypotheses",
        [{**h, "origin": "data", "confounders": []} for h in ws.get("hypotheses")],
        "code",
    )
    _answers(
        monkeypatch,
        RivalsAnswer(
            entries=[_entry_of(_rival("confounder", ("Age", "RemoteWork")), _unmeasured())]
        ),
        RivalsAnswer(entries=[_entry_of(_rival("confounder", ("RemoteWork",)), _unmeasured())]),
    )
    monkeypatch.setattr(
        exploration, "_answer", lambda *_: {"exposure_scan": {"reason": "too few rows"}}
    )

    def columns() -> list[str]:
        return [c["column"] for c in ws.get("hypotheses")[0]["confounders"]]

    assert _record(ws) == ["H1"]
    assert columns() == ["Age", "RemoteWork"]
    own = {"name": "tenure", "card_ids": ["c1"], "column": "Tenure"}  # named by the hypothesis
    ws.put(
        "hypotheses",
        [{**h, "confounders": [own, *h["confounders"]]} for h in ws.get("hypotheses")],
        "code",
    )
    _said(ws, "researcher", "after")
    assert _record(ws) == ["H1"]
    # RemoteWork is kept: no record places it after; so is the confounder the hypothesis named
    assert columns() == ["Tenure", "RemoteWork"]


def test_a_rival_added_for_a_request_is_the_researchers_and_closes_it():
    from logos_contract.handoff_decisions import held_rivals
    from logos_engine.harness import bound_workspace, requests

    from logos_hypothesis import add_rival

    ws = _ws()
    said = "add a rival H1: weaker staff select into remote work"
    requests.add(ws, [said], "hypothesis")
    own = "Larger firms pick remote staff."

    def add(statement: str, request_id: str = ""):
        args = add_rival.RivalArgs(
            hypothesis_id="H1", kind="selection", statement=statement, request_id=request_id
        )
        with bound_workspace(ws):
            return add_rival._add(_Ctx(), args)

    # control: the agent's own rival is the agent's and touches no request
    assert add(own)["by"] == "agent"
    assert [r["state"] for r in requests.held(ws)] == ["open"]
    # words that are not the request's are refused; its own words are the researcher's
    assert "error" in add("weaker staff pick remote work", "Q1")
    done = add("weaker staff select into remote work", "Q1")
    assert (done["by"], done["request_closed"]) == ("researcher", True)
    assert [r["state"] for r in requests.held(ws)] == ["done"]
    assert sorted(r.by for r in held_rivals(ledger.held(ws), "H1")) == ["agent", "researcher"]


def _timeline(**tier_of: str):
    from logos_contract.handoff_dataset import Claim, Timeline

    return Timeline(
        tiers=["before", "exposure", "after"],
        columns={
            c: Claim(value=t, source="researcher", status="confirmed") for c, t in tier_of.items()
        },
    )


@pytest.mark.parametrize(
    ("columns", "distinguishable"),
    [
        (("T", "Y"), True),  # control: a reverse order of the outcome itself is told apart by it
        (("Prior",), True),  # an earlier column is told apart by adjusting for it
        (("Later",), False),  # a column after the exposure cannot have led to it
        (("Unplaced",), False),  # no confirmed order: the outcome's order settles nothing
    ],
)
def test_the_outcome_order_closes_only_a_reverse_order_of_the_outcome(columns, distinguishable):
    h = {"variables": {"exposure": ["T"], "outcome": ["Y"]}}
    timeline = _timeline(T="exposure", Y="after", Prior="before", Later="after")
    rival = {"kind": "reverse_order", "columns": list(columns), "card_ids": []}
    assert rivals.distinguish(rival, h, timeline, {})[0] is distinguishable


def test_a_rival_ground_is_a_listed_finding_or_lead_and_an_empty_entry_stays_a_visible_limit(
    monkeypatch,
):
    ws = _ws({**SPLIT_SNAPSHOT, "leads": [{"id": "lead-1"}], "findings": [{"id": "f-1"}]})
    columns = {"RemoteWork", "OrgSize", "JobSat", "Age"}
    grounded = _rival().model_copy(update={"grounds": ["lead-1"]})
    ghost = _rival().model_copy(update={"grounds": ["lead-9"]})

    def problems(found: RivalAnswer) -> list[str]:
        entry = _entry_of(found, _unmeasured())
        return rivals.entry_problems(entry, columns, set(), [], ("OrgSize",), inquiry._grounds(ws))

    assert problems(grounded) == []  # positive control: a lead of the snapshot
    assert problems(ghost) != []
    _answers(monkeypatch, RivalsAnswer(entries=[_entry_of()]))
    assert _record(ws) == ["H1"]
    held = ws.get(rivals.RIVALS)["H1"]
    assert held["by"] == "code" and held["findings"]  # the empty answer is a stated limit
