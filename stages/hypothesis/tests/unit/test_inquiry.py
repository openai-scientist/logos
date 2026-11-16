"""The rivals of each hypothesis: a closed list that the prompt and the checks share, columns and
cards checked by code, whether the table can tell each apart decided by code, the check on the
exploration rows logged as a scan, and the inquiry with its stakes in the hand-off, the selection
question and the Skeptic's view."""

import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.handoff import RivalKind
from logos_contract.handoff_dataset import Timeline
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import exploration, inquiry
from logos_hypothesis.evidence import rivals
from logos_hypothesis.evidence.models import GapType, MapCell
from logos_hypothesis.evidence.rivals import EntryAnswer, RivalAnswer, RivalsAnswer
from logos_hypothesis.handoff import _entry, _scans_read
from logos_hypothesis.hypotheses import EXPLORATION_SCANS, _chosen_line, hypotheses_view
from logos_hypothesis.review import reviewed
from logos_hypothesis.settings import HypothesisSettings
from tests.unit.test_student_claim import SNAPSHOT, agent_claim, workspace

COLUMNS = {"RemoteWork", "OrgSize", "JobSat", "Age"}
CARDS = {"c1"}


def _rival(kind: str = "confounder", columns=("Age",), cards=(), statement="Age drives both."):
    return RivalAnswer(kind=kind, statement=statement, columns=list(columns), card_ids=list(cards))


def _unmeasured():
    return _rival("confounder", (), (), "A cause of both that no column measures.")


def _entry_of(*found: RivalAnswer, hid: str = "H1") -> EntryAnswer:
    return EntryAnswer(hypothesis_id=hid, rivals=list(found))


# -- the closed list, said and checked once -------------------------------------------------------


def test_the_prompt_states_every_rule_and_every_kind_of_the_closed_list():
    text = " ".join(rivals.SYSTEM.split())
    for rule in (*rivals.ANSWER_RULES, *rivals.ENTRY_RULES, *rivals.COVERAGE_RULES):
        assert " ".join(rule.text.split()) in text
    assert tuple(k.value for k in RivalKind) == rivals.KINDS
    for kind in RivalKind:
        assert kind.value in text


def test_a_valid_entry_passes():
    entry = _entry_of(_rival(), _rival("reverse_order", ("OrgSize", "JobSat")), _unmeasured())
    assert rivals.entry_problems(entry, COLUMNS, CARDS) == []


def test_a_rival_on_a_column_the_dictionary_lacks_is_refused():
    entry = _entry_of(_rival(columns=("Income",)), _unmeasured())
    assert rivals.entry_problems(entry, COLUMNS, CARDS) == [
        "H1: Income is not a column of the dictionary"
    ]


@pytest.mark.parametrize(
    ("found", "problem"),
    [
        ((_unmeasured(),), "H1 has 1 rivals"),
        ((_rival(),) * 4 + (_unmeasured(),), "H1 has 5 rivals"),
        ((_rival("luck"), _unmeasured()), "H1: luck is not a kind"),
        ((_rival(cards=("c9",)), _unmeasured()), "H1: c9 is not a card"),
        ((_rival(),) * 4, "H1 has 5 rivals"),  # the line code adds counts
        ((_unmeasured(), _unmeasured()), "H1 has 2 rivals with no column and no card"),
        ((_rival(statement="Age over 40 drives both."), _unmeasured()), "holds a number"),
        ((_rival(statement="  "), _unmeasured()), "a statement is empty"),
    ],
)
def test_each_broken_rule_is_named(found, problem):
    problems = rivals.entry_problems(_entry_of(*found), COLUMNS, CARDS)
    assert any(problem in p for p in problems), problems


def test_an_answer_names_each_hypothesis_of_the_task_once():
    answer = RivalsAnswer(entries=[_entry_of(_unmeasured()), _entry_of(_unmeasured(), hid="H9")])
    assert rivals.answer_problems(answer, ["H1", "H2"]) == [
        "no entry for H2; H9 is not a hypothesis of the task"
    ]


# -- whether the table tells a rival apart, decided by code ---------------------------------------


def _h() -> dict[str, Any]:
    return {"variables": {"exposure": ["OrgSize"], "outcome": ["JobSat"]}, "prediction": "< 0"}


def _timeline(confirmed: dict[str, str]) -> Timeline:
    return Timeline.model_validate(
        {
            "tiers": ["early", "middle", "late"],
            "columns": {
                c: {"value": t, "source": "researcher", "status": "confirmed"}
                for c, t in confirmed.items()
            },
        }
    )


NONE = Timeline(tiers=["unordered"])
ORDERED = _timeline({"OrgSize": "early", "Age": "middle", "JobSat": "late"})
#: The dictionary roles of the columns the rivals name: a dataset stage marks most columns other.
ROLES = {
    "Age": {"role": "other"},
    "OrgSize": {"role": "exposure"},
    "JobSat": {"role": "outcome"},
    "ResponseId": {"role": "key"},
    "Country": {"role": "filter"},
    "CompTotal": {"role": "outcome"},
    "RemoteWork": {"role": "exposure"},
}


@pytest.mark.parametrize(
    ("kind", "columns", "timeline", "told"),
    [
        ("confounder", ["Age"], NONE, True),
        ("confounder", [], NONE, False),
        # another exposure, a key, a filter or another outcome is no third variable to adjust for
        ("confounder", ["RemoteWork"], NONE, False),
        ("confounder", ["ResponseId"], NONE, False),
        ("confounder", ["Country"], NONE, False),
        ("confounder", ["CompTotal"], NONE, False),
        ("direct_effect", ["ResponseId"], NONE, False),
        ("direct_effect", ["OrgSize"], NONE, False),
        ("reverse_order", ["OrgSize", "JobSat"], NONE, False),
        ("reverse_order", ["OrgSize", "JobSat"], ORDERED, True),
        ("mediator", ["Age"], NONE, False),
        ("mediator", ["Age"], ORDERED, True),
        ("selection", ["Age"], NONE, True),
        ("measurement_error", ["OrgSize"], NONE, False),
        ("measurement_error", ["Age"], NONE, True),
    ],
)
def test_code_decides_whether_the_table_tells_a_rival_apart(kind, columns, timeline, told):
    rival = {"kind": kind, "statement": "s", "columns": columns, "card_ids": []}
    found, note = rivals.distinguish(rival, _h(), timeline, ROLES)
    assert found is told and note


def test_the_line_with_no_column_says_it_cannot_be_measured():
    rival = {"kind": "confounder", "statement": "s", "columns": [], "card_ids": []}
    assert rivals.distinguish(rival, _h(), NONE, ROLES) == (
        False,
        "cannot be measured: no column holds it; only a sensitivity analysis bounds it",
    )


# -- the call, the check on the exploration rows and the record -----------------------------------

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


def _scans(monkeypatch, negative: bool = True) -> list[dict[str, Any]]:
    asked: list[dict[str, Any]] = []

    def answer(_ctx, _snapshot, args):
        asked.append(args)
        test = {
            "exposure": args["exposures"][0],
            "outcome": args["outcomes"][0],
            "estimate": {"abs": 0.3, "negative": negative},
            "se": 0.05,
            "p_value": 0.001,
            "n": 290,
            "effect": 0.2,
        }
        return {"exposure_scan": {"tests": [test], "skipped": 0, "n_rows": 300}}

    monkeypatch.setattr(exploration, "_answer", answer)
    return asked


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


def test_the_rivals_are_checked_told_apart_and_the_check_reaches_the_project_record(
    monkeypatch,
):
    ws = _ws()
    tasks = _answers(monkeypatch, GOOD)
    asked = _scans(monkeypatch)
    assert _record(ws) == ["H1"]
    assert _record(ws) == []  # every hypothesis has its rivals: no second call
    (task,) = tasks
    assert task["system"] == rivals.SYSTEM
    record = ws.get(rivals.RIVALS)["H1"]
    assert record["by"] == "model" and record["findings"] == []
    confounder, reverse, line = record["rivals"]
    assert confounder["distinguishable"] and confounder["scan_id"] == "scan-1"
    assert "predicted direction held after adjusting" in confounder["distinguishing_note"]
    assert not reverse["distinguishable"] and not line["distinguishable"]
    # the check read the exploration rows only, adjusted for the rival's column
    (args,) = asked
    assert args["rows"]["parts"] == ["exploration"]
    assert args["adjust"] == {"JobSat": ["Age"]}
    (scan,) = ws.get(EXPLORATION_SCANS)
    assert scan["purpose"] == exploration.RIVAL_CHECK and scan["status"] == "answered"
    # the scan is published for the project record, with no estimate
    (published,) = _scans_read(ws)
    assert (published.scan_id, published.pairs_tested) == ("scan-1", 1)
    assert "0.3" not in published.model_dump_json()
    # a check of a rival never becomes a hypothesis from the data
    assert exploration._answered(ws) is None


def test_an_answer_without_the_line_keeps_the_model_rivals_and_code_adds_the_line(monkeypatch):
    ws = _ws()
    found = _entry_of(
        _rival("confounder", ("Age",)), _rival("reverse_order", ("OrgSize", "JobSat"))
    )
    assert rivals.entry_problems(found, COLUMNS, CARDS) == []
    _answers(monkeypatch, RivalsAnswer(entries=[found]))
    _scans(monkeypatch)
    _record(ws)
    record = ws.get(rivals.RIVALS)["H1"]
    assert record["by"] == "model" and record["findings"] == []
    confounder, reverse, line = record["rivals"]
    assert confounder["columns"] == ["Age"] and confounder["distinguishable"]
    assert line == {
        **rivals.UNMEASURED_LINE,
        "distinguishable": False,
        "distinguishing_note": line["distinguishing_note"],
    }


def test_an_answer_that_still_fails_gives_the_rivals_of_code_and_a_finding(monkeypatch):
    ws = _ws()
    bad = RivalsAnswer(entries=[_entry_of(_rival(columns=("Income",)), _unmeasured())])
    _answers(monkeypatch, bad)
    asked = _scans(monkeypatch)
    _record(ws)
    record = ws.get(rivals.RIVALS)["H1"]
    assert record["by"] == "code"
    assert record["findings"] == ["H1: Income is not a column of the dictionary"]
    assert [r["kind"] for r in record["rivals"]] == ["reverse_order", "confounder"]
    assert asked == []  # no rival of code adjusts for a column
    assert inquiry.rival_findings(ws) == [
        "rivals of H1 were written by code: H1: Income is not a column of the dictionary"
    ]


# -- every candidate confounder judged once -------------------------------------------------------


def _proposed(tiers: dict[str, str]) -> dict[str, Any]:
    return {
        "tiers": ["early", "middle", "late"],
        "columns": {
            c: {"value": t, "source": "model", "status": "proposed"} for c, t in tiers.items()
        },
    }


#: Age was fixed before the exposure, RemoteWork after it: only Age could confound OrgSize.
TIMED = {
    **SPLIT_SNAPSHOT,
    "dictionary": [
        {"column": "RemoteWork"},
        {"column": "OrgSize"},
        {"column": "JobSat"},
        {"column": "Age"},
        {"column": "Region", "role": "filter"},
        {"column": "Sex"},
    ],
    "timeline": _proposed(
        {
            "OrgSize": "middle",
            "Age": "early",
            "Sex": "middle",
            "Region": "early",
            "RemoteWork": "late",
        }
    ),
}


def test_the_candidates_are_the_third_variables_fixed_no_later_than_the_exposure():
    dictionary = {r["column"]: r for r in TIMED["dictionary"]}
    timeline = Timeline.model_validate(TIMED["timeline"])
    # a filter is no third variable, and RemoteWork comes later
    assert rivals.candidates(_h(), dictionary, timeline) == ["Age", "Sex"]
    # an exposure the timeline does not place bounds nothing, so no column is asked for
    assert rivals.candidates(_h(), dictionary, NONE) == []


def test_an_entry_must_judge_each_candidate_once():
    named = _entry_of(_rival("confounder", ("Age",)), _unmeasured())
    assert rivals.coverage_problems(named, ["Age", "Sex"]) == [
        "H1: no judgment of the candidate confounders Sex"
    ]
    both = named.model_copy(update={"not_confounders": ["Age", "Sex"]})
    assert rivals.coverage_problems(both, ["Age", "Sex"]) == [
        "H1: Age is named a confounder and listed in not_confounders"
    ]
    # positive control: each candidate judged once passes
    judged = named.model_copy(update={"not_confounders": ["Sex"]})
    assert rivals.coverage_problems(judged, ["Age", "Sex"]) == []


def test_the_call_lists_the_candidates_and_a_list_judged_in_part_is_kept_with_a_finding(
    monkeypatch,
):
    # adult1 and adult2 named different confounders of the same claim on the same table: the
    # model picked two to four from the dictionary with no list it had to go through
    ws = _ws(TIMED)
    tasks = _answers(monkeypatch, GOOD)  # names Age, says nothing of Sex
    _scans(monkeypatch)
    _record(ws)
    (task,) = tasks
    (hypothesis,) = json.loads(task["task"])["hypotheses"]
    assert hypothesis["candidate_confounders"] == ["Age", "Sex"]
    record = ws.get(rivals.RIVALS)["H1"]
    assert record["by"] == "model" and record["rivals"][0]["columns"] == ["Age"]
    assert record["findings"] == ["H1: no judgment of the candidate confounders Sex"]
    assert inquiry.rival_findings(ws) == [
        "rivals of H1: H1: no judgment of the candidate confounders Sex"
    ]


def test_a_list_judged_in_full_leaves_no_finding(monkeypatch):
    ws = _ws(TIMED)
    entry = GOOD.entries[0].model_copy(update={"not_confounders": ["Sex"]})
    _answers(monkeypatch, RivalsAnswer(entries=[entry]))
    _scans(monkeypatch)
    _record(ws)
    record = ws.get(rivals.RIVALS)["H1"]
    assert record["findings"] == [] and record["not_confounders"] == ["Sex"]


def test_a_run_without_exploration_rows_says_so_and_logs_no_scan(monkeypatch):
    ws = _ws(SNAPSHOT)
    _answers(monkeypatch, GOOD)
    _scans(monkeypatch)
    _record(ws)
    confounder = ws.get(rivals.RIVALS)["H1"]["rivals"][0]
    assert (
        confounder["distinguishable"] and "no exploration rows" in confounder["distinguishing_note"]
    )
    assert "scan_id" not in confounder and not ws.get(EXPLORATION_SCANS)


def test_the_rivals_are_written_before_the_selection_and_before_the_hand_off(monkeypatch):
    ws = _ws()
    tasks = _answers(monkeypatch, GOOD)
    _scans(monkeypatch)
    inquiry.before_item(_Ctx(), ws, ["hypotheses"])
    assert tasks == [] and not ws.get(rivals.RIVALS)
    inquiry.before_item(_Ctx(), ws, ["selected_set"])
    assert list(ws.get(rivals.RIVALS)) == ["H1"]
    ws.put(rivals.RIVALS, {}, Actor.code)
    _answers(monkeypatch, GOOD)
    inquiry.before_handoff(_Ctx(), ws)
    assert list(ws.get(rivals.RIVALS)) == ["H1"]


def test_what_is_surprising_comes_from_code(monkeypatch):
    ws = _ws()
    (h,) = ws.get("hypotheses")
    assert inquiry.surprises(ws, h) == []
    assert inquiry.surprises(ws, {**h, "origin": "data"}) == [
        "the exploration rows show this pair and no stored study reports it"
    ]
    cell = MapCell(
        exposure="size",
        outcome="satisfaction",
        study_count=3,
        directions={"negative": 3},
        gaps=[GapType.conflicting],
    )
    monkeypatch.setattr(inquiry, "_cell", lambda *_: cell)
    assert inquiry.surprises(ws, {**h, "prediction": "> 0"}) == [
        "the prediction runs against most studies of its cell",
        "the studies of its cell disagree",
    ]


# -- the hand-off, the question and the Skeptic ---------------------------------------------------


def test_every_hypothesis_of_the_hand_off_has_an_inquiry_with_its_stakes(monkeypatch):
    ws = _ws()
    (h,) = ws.get("hypotheses")
    written_by_none = _entry(ws, h, "H1", ws.get("cards"), [], 3)
    assert [r.kind.value for r in written_by_none.inquiry.rivals] == [
        "reverse_order",
        "confounder",
    ]
    _answers(monkeypatch, GOOD)
    _scans(monkeypatch)
    _record(ws)
    entry = _entry(ws, h, "H1", ws.get("cards"), [], 3)
    assert [r.kind.value for r in entry.inquiry.rivals] == [
        "confounder",
        "reverse_order",
        "confounder",
    ]
    assert entry.inquiry.rivals[0].scan_id == "scan-1"
    assert entry.inquiry.stakes.confirmation_rows == 800
    assert entry.inquiry.stakes.mde == pytest.approx(0.114, abs=0.001)
    assert entry.inquiry.stakes.scenarios


def test_the_selection_question_shows_the_rivals_and_the_stakes(monkeypatch):
    ws = _ws()
    _answers(monkeypatch, GOOD)
    _scans(monkeypatch)
    _record(ws)
    (h,) = ws.get("hypotheses")
    with bound_workspace(ws):
        line = _chosen_line(h, True, 200, 3)
    assert "Rivals: confounder (Age; the table can tell it apart)" in line
    assert "reverse order (OrgSize, JobSat; it cannot)" in line
    assert "Stakes: the 800 complete confirmation rows detect a correlation of 0.11 or more" in line


def test_the_skeptic_reads_the_rivals_of_each_candidate(monkeypatch):
    ws = _ws()
    with bound_workspace(ws):
        assert "rivals" not in hypotheses_view(ws, ws.get("hypotheses"))[0]
    _answers(monkeypatch, GOOD)
    _scans(monkeypatch)
    _record(ws)
    shown = reviewed(ws)["candidates"][0]
    assert [r["kind"] for r in shown["rivals"]] == ["confounder", "reverse_order", "confounder"]


def test_a_hypothesis_of_two_exposures_runs_no_check_and_says_it_was_not_checked(monkeypatch):
    ws = _ws()
    found = copy.deepcopy(ws.get("hypotheses"))
    found[0]["variables"]["exposure"] = ["OrgSize", "RemoteWork"]
    ws.put("hypotheses", found, Actor.user)
    _answers(monkeypatch, GOOD)
    asked = _scans(monkeypatch)
    _record(ws)
    confounder = ws.get(rivals.RIVALS)["H1"]["rivals"][0]
    assert asked == [] and "scan_id" not in confounder
    assert "not checked on the table" in confounder["distinguishing_note"]
    with bound_workspace(ws):
        line = _chosen_line(ws.get("hypotheses")[0], True, 200, 3)
    assert "confounder (Age; the table could tell it apart, not checked on it yet)" in line


def test_a_check_that_gave_no_answer_is_not_shown_as_checked(monkeypatch):
    ws = _ws()
    _answers(monkeypatch, GOOD)
    monkeypatch.setattr(
        exploration, "_answer", lambda *_: {"exposure_scan": {"reason": "too few rows"}}
    )
    _record(ws)
    confounder = ws.get(rivals.RIVALS)["H1"]["rivals"][0]
    assert confounder["scan_id"] == "scan-1"  # the check is logged all the same
    assert rivals.line(ws.get(rivals.RIVALS)["H1"]).startswith(
        " Rivals: confounder (Age; the table could tell it apart, not checked on it yet)"
    )
