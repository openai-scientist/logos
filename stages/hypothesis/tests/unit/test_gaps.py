"""The choice of gaps: ranked by code, picked by the researcher or taken from the top, the six
sentences of a chosen gap checked, and the hypotheses kept to the chosen cells."""

from types import SimpleNamespace
from typing import Any

from logos_contract.actions import PermissionPolicy, Presence
from logos_contract.base import InteractionMode
from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import coverage, gaps
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.evidence_map import build_map
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    Peco,
    Protocol,
)
from logos_hypothesis.gap_choice import (
    CHOOSE,
    SELECT_GAPS,
    TOP,
    _decide,
    gaps_call,
    question,
)
from logos_hypothesis.hypotheses import ProposeArgs, check_hypotheses, record_hypothesis

CARD = "card-p-0123456789ab"
RECORD = "p-0123456789ab"
PROTOCOL = Protocol(
    version=1,
    question="Does work setting relate to satisfaction?",
    peco=Peco(population="developers", exposure="setting", comparator="office", outcome="outcome"),
    exposures=[
        Concept(key="remote", label="Remote work", columns=["RemoteWork"]),
        Concept(key="size", label="Organisation size", columns=["OrgSize"]),
        Concept(key="tenure", label="Tenure", columns=["Tenure"]),
    ],
    outcomes=[Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"])],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work satisfaction"],
    locked=True,
)
# Tenure is in no dictionary row, so its cell is not testable with the dataset.
SNAPSHOT = {
    "id": "snap",
    "version": 1,
    "fitness": "fit",
    "dictionary": [{"column": c} for c in ("RemoteWork", "OrgSize", "JobSat")],
    "question_map": [],
}
SECOND = "card-p-aaaaaaaaaaaa"


def study(card_id: str, record_id: str, direction: str) -> Card:
    effect = Effect(
        exposure="size",
        outcome="satisfaction",
        measure="correlation",
        direction=direction,
        quote="r",
    )
    return Card(card_id=card_id, record_id=record_id, effects=[effect])


# two studies that disagree on the effect of size
CARDS = [study(CARD, RECORD, "negative"), study(SECOND, "p-aaaaaaaaaaaa", "positive")]
APPRAISALS = [
    Appraisal(
        card_id=c.card_id,
        design=Design.cohort,
        risk_of_bias="low",
        population_match=True,
        reason="x",
    )
    for c in CARDS
]


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


def workspace() -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put("snapshot", SNAPSHOT, Actor.code)
    ws.put("cards", [c.model_dump(mode="json") for c in CARDS], Actor.code)
    ws.put("records", [{"record_id": RECORD, "title": "t"}], Actor.code)
    cells = build_map(PROTOCOL, CARDS, APPRAISALS, SNAPSHOT).model_dump(mode="json")
    for cell in cells["cells"]:
        if cell["exposure"] == "remote":
            cell["sources_answered"] = 1  # one source answered: too few to call it a gap
    ws.put("evidence_map", cells, Actor.code)
    return ws


def chosen(ws: Workspace, *pairs: tuple[str, str]) -> None:
    ws.put(
        gaps.SELECTED,
        {
            "ids": ["G1"],
            "cells": [{"exposure": e, "outcome": o} for e, o in pairs],
            "confirmed": True,
            "by": "researcher",
        },
        Actor.user,
    )


# -- the ranking --------------------------------------------------------------------------------


def test_the_gaps_are_ranked_and_a_cell_the_dataset_cannot_test_is_left_out():
    found = gaps.candidates(workspace())
    # the studies of size conflict, so it goes before the cell with no study
    assert [(g["id"], g["exposure"], g["kind"]) for g in found["ranked"]] == [
        ("G1", "size", "conflict_resolution"),
        ("G2", "remote", "search_limited"),
    ]
    assert found["left_out"] == [
        {"label": "Tenure x Job satisfaction", "reason": "the dataset cannot test it"}
    ]


def test_the_cell_of_the_student_claim_is_a_gap_first_even_when_the_dataset_cannot_test_it():
    found = gaps.candidates(workspace(), ("tenure", "satisfaction"))
    assert [(g["exposure"], g["student"]) for g in found["ranked"]] == [
        ("tenure", True),
        ("size", False),
        ("remote", False),
    ]
    assert found["left_out"] == []


def test_the_question_lists_each_gap_with_its_id_in_the_frame_of_a_decision():
    text = question(gaps.candidates(workspace()))
    assert text.startswith("Decision: Choose which gaps")
    assert "- G1: Organisation size x Job satisfaction; 2 studies; studies disagree" in text
    assert "1 more cells are left out" in text
    assert SELECT_GAPS.name in CHECKPOINTS


def test_a_pick_is_one_to_three_known_gaps_and_none_is_allowed_beside_a_student_claim():
    ranked = gaps.candidates(workspace())["ranked"]
    assert gaps.pick_refusal(["G1", "G2"], ranked) is None
    assert gaps.pick_refusal("G1, G2", ranked) is None
    assert "not one of the gaps" in gaps.pick_refusal(["G9"], ranked)
    assert "at least one" in gaps.pick_refusal([], ranked)
    assert "twice" in gaps.pick_refusal(["G1", "G1"], ranked)
    many = [{**ranked[0], "id": f"G{n}"} for n in range(1, 6)]
    assert "at most 3" in gaps.pick_refusal(["G1", "G2", "G3", "G4"], many)
    own = gaps.candidates(workspace(), ("remote", "satisfaction"))["ranked"]
    assert gaps.pick_refusal([], own) is None
    assert "not one of the gaps" in gaps.pick_refusal(["G1"], own)  # G1 is the student's own


# -- the answer ---------------------------------------------------------------------------------


class _Asking:
    def __init__(self, answers: list[Answer], presence: Presence = Presence.present) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []
        self.assumed: list[str] = []
        self.request = SimpleNamespace(
            permission_policy=PermissionPolicy(presence=presence),
            interaction_mode=InteractionMode.light,
            stage_key="hypothesis",
        )

    async def ask_async(self, text, options, recommended, why, *, counted=True):
        assert recommended == TOP and not counted
        self.asked.append(text)
        return self.answers.pop(0)

    def assume(self, text, options, default, reason):
        self.assumed.append(default)
        return default


def researcher(option: str, **params: Any) -> Answer:
    return Answer(option_id=option, label=option, text="", by="researcher", params=params)


async def decide(ctx: _Asking, found: dict[str, Any]) -> tuple[list[str], bool, str]:
    return await _decide(ctx, found)  # type: ignore[arg-type]


async def test_the_researcher_names_two_gaps_and_confirms_them():
    found = gaps.candidates(workspace())
    ctx = _Asking([researcher(CHOOSE, ids=["G1", "G2"])])
    assert await decide(ctx, found) == (["G1", "G2"], True, "researcher")


async def test_the_top_option_takes_the_first_gap_and_a_wrong_id_is_asked_again():
    found = gaps.candidates(workspace())
    assert await decide(_Asking([researcher(TOP)]), found) == (["G1"], True, "researcher")
    ctx = _Asking([researcher(CHOOSE, ids=["G7"]), researcher(CHOOSE, ids=["G2"])])
    assert await decide(ctx, found) == (["G2"], True, "researcher")
    assert "Your last answer was refused: G7 is not one of the gaps" in ctx.asked[1]


async def test_an_away_researcher_an_auto_answer_and_three_wrong_answers_take_the_top_unconfirmed():
    found = gaps.candidates(workspace())
    away = _Asking([], Presence.away)
    assert await decide(away, found) == (["G1"], False, "code")
    assert away.asked == [] and len(away.assumed) == 1
    auto = Answer(option_id=TOP, label="top", text="", by="agent")
    assert await decide(_Asking([auto]), found) == (["G1"], False, "code")
    wrong = researcher(CHOOSE, ids=["G7"])
    ctx = _Asking([wrong, wrong, wrong])
    assert await decide(ctx, found) == (["G1"], False, "code")
    assert len(ctx.asked) == 3


# -- the item -----------------------------------------------------------------------------------


def anatomy_record(exposure: str, outcome: str) -> dict[str, Any]:
    return {
        "gap_id": "G1",
        "exposure": exposure,
        "outcome": outcome,
        "sentences": [],
        "findings": [],
    }


def test_the_item_is_red_until_the_gaps_are_chosen_and_explained_and_code_makes_the_call():
    ws = workspace()
    assert not gaps.check_selected_gaps(ws).ok
    assert gaps_call(ws) is not None
    chosen(ws, ("size", "satisfaction"))
    assert "no explanation" in gaps.check_selected_gaps(ws).reason
    ws.put(gaps.ANATOMY, [anatomy_record("size", "satisfaction")], Actor.agent)
    assert gaps.check_selected_gaps(ws).ok
    assert gaps_call(ws) is None


def test_a_chosen_cell_that_left_the_map_makes_the_item_red_again():
    ws = workspace()
    chosen(ws, ("size", "pay"))
    ws.put(gaps.ANATOMY, [anatomy_record("size", "pay")], Actor.agent)
    assert "not on the map" in gaps.check_selected_gaps(ws).reason


# -- the six sentences --------------------------------------------------------------------------

KNOWN = {CARD, RECORD}
COLUMNS = {"RemoteWork", "JobSat"}
GOOD = [
    f"Studies such as {CARD} report a link.",
    f"The gap remains because {RECORD} is cross-sectional.",
    "A longitudinal study would fill it.",
    "The table gives `RemoteWork` and `JobSat`; the timing is a limitation.",
    "A positive result would support it, a negative one would reverse it, a null one is no link.",
    "The gap assumes remote work is not chosen by satisfaction.",
]


def with_sentence(index: int, text: str) -> list[str]:
    return [*GOOD[:index], text, *GOOD[index + 1 :]]


def test_six_sentences_that_cite_a_card_name_columns_and_say_all_three_results_pass():
    assert gaps.anatomy_problems(GOOD, KNOWN, COLUMNS) == []


def test_a_first_sentence_without_a_card_or_record_id_is_refused():
    problems = gaps.anatomy_problems(with_sentence(0, "Studies report a link."), KNOWN, COLUMNS)
    assert problems == ["sentence 1 must cite the id of a stored card or search record"]
    assert gaps.anatomy_problems(with_sentence(1, "It is unclear."), KNOWN, COLUMNS) == [
        "sentence 2 must cite the id of a stored card or search record"
    ]


def test_a_sentence_that_cites_an_id_that_is_not_stored_is_refused():
    text = f"{CARD} and card-p-ffffffffffff report a link."
    problems = gaps.anatomy_problems(with_sentence(0, text), KNOWN, COLUMNS)
    assert problems == ["sentence 1 cites ids that are not stored: ['card-p-ffffffffffff']"]


def test_the_fourth_sentence_names_only_columns_of_the_data_card():
    text = "The table gives `RemoteWork` and `Salary`."
    problems = gaps.anatomy_problems(with_sentence(3, text), KNOWN, COLUMNS)
    assert problems == ["sentence 4 names columns that are not in the data card: ['Salary']"]
    assert gaps.anatomy_problems(with_sentence(3, text), KNOWN, None) == []  # no dataset


def test_the_fifth_sentence_needs_all_three_branches_and_the_count_is_six():
    text = "A positive result would support it and a negative one would not."
    problems = gaps.anatomy_problems(with_sentence(4, text), KNOWN, COLUMNS)
    assert "lacks: ['null']" in problems[0]
    assert "exactly 6" in gaps.anatomy_problems(GOOD[:5], KNOWN, COLUMNS)[0]
    assert "exactly 6" in gaps.anatomy_problems(with_sentence(2, " "), KNOWN, COLUMNS)[0]


# -- the hypotheses stay on the chosen cells ----------------------------------------------------


def proposal(exposure: str, column: str, prediction: str = "< 0") -> ProposeArgs:
    return ProposeArgs.model_validate(
        {
            "statement": "Larger organisations have lower satisfaction.",
            "claim_type": "association",
            "exposure": exposure,
            "outcome": "satisfaction",
            "card_ids": [CARD] if exposure == "size" else [],
            "variables": {"exposure": [column], "outcome": ["JobSat"], "covariates": []},
            "draft_estimand": {
                "population": "developers",
                "exposure_contrast": "high versus low",
                "outcome": "satisfaction",
                "summary_measure": "mean difference",
            },
            "prediction": prediction,
            "falsify": {"text": "no difference", "zone": [0.0, None], "unit": "points"},
            "confounders": [{"name": "age", "card_ids": [CARD]}],
        }
    )


def test_a_hypothesis_on_a_cell_the_researcher_did_not_choose_is_refused():
    ws = workspace()
    chosen(ws, ("size", "satisfaction"))
    with bound_workspace(ws):
        refused = record_hypothesis(ws, proposal("remote", "RemoteWork"))
        assert refused["error"].startswith("the cell remote x satisfaction is not a gap")
        assert "propose on one of: size x satisfaction" in refused["error"]
        assert record_hypothesis(ws, proposal("size", "OrgSize"))["id"] == "H1"


def test_a_hypothesis_on_any_cell_is_stored_while_no_gap_is_chosen():
    ws = workspace()
    with bound_workspace(ws):
        assert record_hypothesis(ws, proposal("remote", "RemoteWork"))["id"] == "H1"


def test_the_pool_floor_counts_only_the_chosen_cells():
    ws = workspace()
    ws.put("limits", {"hypotheses_min": 2}, Actor.code)
    with bound_workspace(ws):
        record_hypothesis(ws, proposal("size", "OrgSize"))
        record_hypothesis(ws, proposal("size", "OrgSize", "> 0"))
    assert "1 distinct exposure-outcome pairs" in check_hypotheses(ws).reason
    chosen(ws, ("size", "satisfaction"))
    assert check_hypotheses(ws).ok


def test_a_cell_the_researcher_left_out_needs_no_not_studied_entry_and_gets_one_from_code():
    ws = workspace()
    ws.put("hypotheses", [], Actor.code)
    before = coverage.problems(ws, [], [])
    assert before and "neither studied nor in not_studied" in before[0]  # positive control
    chosen(ws, ("size", "satisfaction"))
    entries, _ = coverage.resolve(ws, [], [])
    assert {e["target"] for e in entries} >= {"Remote work x Job satisfaction"}
    assert all(e["reason"] == coverage.NOT_CHOSEN for e in entries if " x " in e["target"])
    assert not any("Remote work x Job satisfaction" in p for p in coverage.problems(ws, [], []))
