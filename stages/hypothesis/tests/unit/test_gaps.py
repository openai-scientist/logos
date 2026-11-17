"""The choice of gaps: ranked by code, picked by the researcher or taken from the top, the six
sentences of a chosen gap checked, and the hypotheses kept to the chosen cells."""

from types import SimpleNamespace
from typing import Any

from logos_contract.actions import PermissionPolicy, Presence
from logos_contract.base import InteractionMode
from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import coverage, gap_choice, gaps
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.evidence_map import build_map
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    MapCell,
    Peco,
    Protocol,
)
from logos_hypothesis.gap_choice import (
    CHOOSE,
    QUESTION,
    SELECT_GAPS,
    TOP,
    _decide,
    _selection,
    gaps_call,
    question,
)
from logos_hypothesis.hypotheses import (
    ProposeArgs,
    check_hypotheses,
    map_label,
    record_hypothesis,
    unanswered_gaps,
)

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
    "dictionary": [{"column": c} for c in ("RemoteWork", "OrgSize", "JobSat")],
    "question_map": [],
    # a split with an exploration part: the dataset stage judged leakage
    "split": {"fractions": {"exploration": 0.3, "confirmation": 0.7}},
}
SECOND = "card-p-aaaaaaaaaaaa"


def study(card_id: str, record_id: str, direction: str) -> Card:
    effect = Effect(
        exposure="size",
        outcome="satisfaction",
        measure="correlation",
        direction=direction,
        quote="r",
        exposure_column="OrgSize",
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


# -- what the table can answer ------------------------------------------------------------------

_SIDES = ("timing", "measurement", "sample_strength", "missing", "positivity", "cluster")


def fit(exposure: str, ceiling: str = "association", **sides: str) -> dict[str, Any]:
    """A dataset row for a pair on the outcome column; a named side takes that status."""
    row = {side: {"status": sides.get(side, "ok"), "reason": "r"} for side in _SIDES}
    return {"exposure": exposure, "outcome": "JobSat", "claim_ceiling": ceiling, **row}


def on_table(**fields: Any) -> Workspace:
    ws = workspace()
    ws.put("snapshot", {**SNAPSHOT, **fields}, Actor.code)
    return ws


def ranked_columns(ws: Workspace) -> list[tuple[str, str]]:
    return [(g["exposure"], g["feasibility"]) for g in gaps.candidates(ws)["ranked"]]


def test_a_pair_the_table_can_answer_goes_before_one_it_limits():
    ws = on_table(pair_fitness=[fit("OrgSize", missing="limited"), fit("RemoteWork")])
    # size has conflicting studies and would come first if the table were not read
    assert ranked_columns(ws) == [("remote", "answerable"), ("size", "partial")]


def test_positive_control_with_both_pairs_answerable_the_conflicting_cell_comes_first():
    ws = on_table(pair_fitness=[fit("OrgSize"), fit("RemoteWork")])
    assert ranked_columns(ws) == [("size", "answerable"), ("remote", "answerable")]


def test_a_pair_with_no_row_of_the_dataset_stage_is_not_known_and_comes_after_a_limited_one():
    ws = on_table(pair_fitness=[fit("OrgSize", cluster="limited")])
    assert ranked_columns(ws) == [("size", "partial"), ("remote", "unknown")]


def _cut(ws: Workspace) -> list[dict[str, str]]:
    return gaps.candidates(ws)["left_out"]


def test_a_near_copy_of_the_outcome_is_not_ranked():
    near = {"id": "f", "check_id": "near_copy", "columns": ["OrgSize", "JobSat"]}
    ws = on_table(findings=[near])
    assert ("size", "not_answerable") not in ranked_columns(ws)
    assert any("Organisation size" in c["label"] and "near copy" in c["reason"] for c in _cut(ws))
    # positive control: without the finding the pair is ranked
    assert any(e == "size" for e, _ in ranked_columns(on_table()))


def test_an_exposure_a_data_check_flags_as_carrying_the_outcome_is_not_ranked():
    ws = on_table(data_checks=[{"kind": "leakage_flag", "columns": ["OrgSize"]}])
    assert not any(e == "size" for e, _ in ranked_columns(ws))
    assert any("carry the outcome" in c["reason"] for c in _cut(ws))


def _tiers(status: str) -> dict[str, Any]:
    claim = {"value": "before", "source": "researcher", "status": status}
    return {
        "tiers": ["before", "after"],
        "columns": {"JobSat": claim, "OrgSize": {**claim, "value": "after"}},
    }


def test_an_exposure_confirmed_to_come_after_the_outcome_is_not_ranked():
    assert not any(e == "size" for e, _ in ranked_columns(on_table(timeline=_tiers("confirmed"))))
    # positive control: a late tier nobody confirmed orders nothing, so the pair stays
    assert any(e == "size" for e, _ in ranked_columns(on_table(timeline=_tiers("proposed"))))


def test_a_doubt_about_the_values_of_a_column_limits_the_pair():
    request = {"id": "s", "column": "OrgSize", "kind": "suspect_code", "reason": "r"}
    ws = on_table(pair_fitness=[fit("OrgSize")], sensitivity_requests=[request])
    assert ("size", "partial") in ranked_columns(ws)


def test_a_weak_sample_limits_the_pair():
    ws = on_table(pair_fitness=[fit("OrgSize", sample_strength="unknown")])
    assert ("size", "partial") in ranked_columns(ws)


def test_the_claim_of_a_student_stays_first_even_when_the_table_cannot_answer_it():
    near = {"id": "f", "check_id": "near_copy", "columns": ["OrgSize", "JobSat"]}
    found = gaps.candidates(on_table(findings=[near]), ("size", "satisfaction"))
    first = found["ranked"][0]
    assert (first["exposure"], first["student"], first["feasibility"]) == (
        "size",
        True,
        "not_answerable",
    )


def test_the_question_says_what_the_table_can_answer_for_each_gap():
    ws = on_table(pair_fitness=[fit("OrgSize", missing="limited"), fit("RemoteWork")])
    text = question(gaps.candidates(ws))
    assert "gaps the dataset can answer" not in text
    assert "the table can test this pair" in text
    assert "the table can test this pair only in part (missing)" in text


# -- the unit of a gap is a column pair ---------------------------------------------------------

_PAIR_PROTOCOL = PROTOCOL.model_copy(
    update={
        "exposures": [Concept(key="size", label="Size", columns=["OrgSize", "Staff"])],
        "outcomes": [Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"])],
    }
)


def on_pairs(fits: list[dict[str, Any]] | None = None) -> Workspace:
    cards = [
        c.model_copy(
            update={"effects": [c.effects[0].model_copy(update={"exposure_column": "OrgSize"})]}
        )
        for c in CARDS
    ]
    snapshot = {
        **SNAPSHOT,
        "dictionary": [{"column": c} for c in ("OrgSize", "Staff", "JobSat")],
        "pair_fitness": fits or [],
    }
    ws = workspace()
    ws.put("protocol", _PAIR_PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put("snapshot", snapshot, Actor.code)
    built = build_map(_PAIR_PROTOCOL, cards, APPRAISALS, snapshot).model_dump(mode="json")
    ws.put("evidence_map", built, Actor.code)
    return ws


def test_each_column_pair_of_a_cell_is_its_own_gap_with_its_own_studies():
    ranked = gaps.candidates(on_pairs())["ranked"]
    assert [(g["exposure_column"], g["outcome_column"], g["studies"]) for g in ranked] == [
        ("OrgSize", "JobSat", 2),
        ("Staff", "JobSat", 0),
    ]
    assert ranked[0]["kind"] == "conflict_resolution" and ranked[0]["card_ids"] == [CARD, SECOND]
    assert ranked[1]["kind"] != "conflict_resolution" and ranked[1]["card_ids"] == []


def test_a_gap_says_which_columns_it_is_when_the_cell_has_several():
    ranked = gaps.candidates(on_pairs())["ranked"]
    assert ranked[0]["label"] == "Size x Job satisfaction (OrgSize x JobSat)"


def test_one_pair_of_a_cell_can_be_left_out_while_another_is_ranked():
    fits = [fit("OrgSize", ceiling="descriptive"), fit("Staff")]
    found = gaps.candidates(on_pairs(fits))
    assert [g["exposure_column"] for g in found["ranked"]] == ["Staff"]
    assert [c["label"] for c in found["left_out"]] == ["Size x Job satisfaction (OrgSize x JobSat)"]


def test_the_claim_of_a_student_is_only_the_pair_of_its_columns():
    found = gaps.candidates(on_pairs(), ("size", "satisfaction"), ("Staff", "JobSat"))
    assert [(g["exposure_column"], g["student"]) for g in found["ranked"]] == [
        ("Staff", True),
        ("OrgSize", False),
    ]


def test_a_gap_names_why_it_is_open():
    ranked = gaps.candidates(on_pairs())["ranked"]
    assert "inconsistent" in ranked[0]["reasons"]
    assert "the results disagree" in question(gaps.candidates(on_pairs()))


def test_a_choice_keeps_the_columns_of_each_pair():
    ranked = gaps.candidates(on_pairs())["ranked"]
    chosen_cells = _selection(ranked, ["G1"], True, "researcher")["cells"]
    assert chosen_cells == [
        {
            "exposure": "size",
            "outcome": "satisfaction",
            "exposure_column": "OrgSize",
            "outcome_column": "JobSat",
        }
    ]


async def test_two_chosen_pairs_of_one_cell_each_get_an_explanation(monkeypatch):
    async def explained(ctx: Any, ws: Workspace, gap: dict[str, Any]) -> dict[str, Any]:
        return {"gap_id": gap["id"], "exposure": gap["exposure"], "outcome": gap["outcome"]}

    monkeypatch.setattr(gap_choice, "_explain", explained)
    ws = on_pairs()
    ctx = _Asking([researcher(CHOOSE, ids=["G1", "G2"])])
    ctx.asked = []
    with bound_workspace(ws):
        await gap_choice._choose(ctx, gap_choice._NoArgs())  # type: ignore[arg-type]
    assert [a["gap_id"] for a in ws.get(gaps.ANATOMY)] == ["G1", "G2"]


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


# -- the gaps the question asks about -----------------------------------------------------------


def asking_about(ws: Workspace, exposures: list[str], outcomes: list[str]) -> Workspace:
    rows = [{"kind": "exposure", "column": c} for c in exposures]
    rows += [{"kind": "outcome", "column": c} for c in outcomes]
    ws.put("snapshot", {**ws.get("snapshot"), "question_map": rows}, Actor.code)
    return ws


class _Recording(_Asking):
    async def ask_async(self, text, options, recommended, why, *, counted=True):
        self.recommended = recommended
        self.options = [o.id for o in options]
        self.asked.append(text)
        return self.answers.pop(0)


async def test_every_gap_the_question_asks_about_is_recommended_and_taken_when_nobody_answers():
    # the live runs took the top gap alone and left three of the four cells of the question out
    ws = asking_about(on_pairs(), ["OrgSize", "Staff"], ["JobSat"])
    found = gaps.candidates(ws)
    asked = gap_choice._question_gaps(ws, found["ranked"])
    assert asked == ["G1", "G2"]
    auto = _Recording([Answer(option_id=QUESTION, label="q", text="", by="agent")])
    assert await _decide(auto, found, None, asked) == (["G1", "G2"], False, "code")  # type: ignore[arg-type]
    assert auto.recommended == QUESTION and auto.options == [CHOOSE, TOP, QUESTION]
    assert "Your question asks about 2 of them: G1, G2" in auto.asked[0]
    away = _Asking([], Presence.away)
    assert await _decide(away, found, None, asked) == (["G1", "G2"], False, "code")  # type: ignore[arg-type]
    mine = _Recording([researcher(QUESTION)])
    assert await _decide(mine, found, None, asked) == (["G1", "G2"], True, "researcher")  # type: ignore[arg-type]
    # the researcher can still take the top gap alone
    top = _Recording([researcher(TOP)])
    assert await _decide(top, found, None, asked) == (["G1"], True, "researcher")  # type: ignore[arg-type]


def test_only_the_pairs_the_question_names_are_its_gaps():
    ws = asking_about(on_pairs(), ["Staff"], ["JobSat"])
    assert gap_choice._question_gaps(ws, gaps.candidates(ws)["ranked"]) == ["G2"]
    # without a question map no gap is the question's, and the top gap stays the default
    plain = on_pairs()
    assert gap_choice._question_gaps(plain, gaps.candidates(plain)["ranked"]) == []


def test_a_cell_left_out_by_a_choice_nobody_confirmed_does_not_say_the_researcher_left_it():
    ws = workspace()
    ws.put("hypotheses", [], Actor.code)
    ws.put(
        gaps.SELECTED,
        {
            "ids": ["G1"],
            "cells": [{"exposure": "size", "outcome": "satisfaction"}],
            "confirmed": False,
            "by": "code",
        },
        Actor.code,
    )
    entries, _ = coverage.resolve(ws, [], [])
    cells = [e for e in entries if " x " in e["target"]]
    assert cells and all(e["reason"] == coverage.NOBODY_CHOSE for e in cells)
    # positive control: the same choice confirmed by the researcher is theirs
    chosen(ws, ("size", "satisfaction"))
    entries, _ = coverage.resolve(ws, [], [])
    assert all(e["reason"] == coverage.NOT_CHOSEN for e in entries if " x " in e["target"])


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


def _gap(index: int) -> dict[str, Any]:
    return gaps.candidates(on_pairs())["ranked"][index]


def test_code_writes_what_is_known_from_the_cards_of_the_pair():
    known = gaps.built_sentences(_gap(0))[0]
    assert CARD in known and SECOND in known
    assert "1 point to a better outcome" in known and "1 to a worse one" in known


def test_code_says_when_no_study_reports_a_pair():
    assert gaps.built_sentences(_gap(1))[0].startswith("No included study reports")


def test_an_empty_gap_the_search_did_not_read_says_why_and_claims_no_absence():
    unread = {
        **_gap(1),
        "kind": "search_limited",
        "not_read": "the search returned 359 records for it that were never screened",
    }
    assert "359 records for it that were never screened" in gaps.line(unread)
    assert "359 records" in gaps.built_sentences(unread)[1]
    assert "cannot show that none exists" in gaps.kind_words(unread)
    # control: a gap without the reason reads its kind alone, and a true gap names what was read
    assert "not_read" not in _gap(1)
    assert gaps.kind_words({"kind": "true_gap"}) == gaps.KIND_WORDS["true_gap"]
    assert "every record they returned was screened" in gaps.KIND_WORDS["true_gap"]


def test_code_says_why_the_gap_exists_from_its_kind_and_reasons():
    why = gaps.built_sentences(_gap(0))[1]
    assert "studies disagree" in why and "the results disagree" in why


def test_code_says_what_the_table_can_give_with_the_columns_in_backticks():
    fits = [fit("OrgSize", missing="limited"), fit("Staff")]
    table = gaps.built_sentences(gaps.candidates(on_pairs(fits))["ranked"][0])[2]
    assert "`Staff`" in table and "`JobSat`" in table and "can test this pair" in table


def test_code_says_what_each_result_would_mean():
    results = gaps.built_sentences(_gap(0))[3]
    assert all(word in results for word in ("positive", "negative", "null"))
    assert "`OrgSize`" in results and "`JobSat`" in results


def test_the_six_sentences_put_the_two_of_the_model_third_and_last():
    built = ["known", "why", "table", "results"]
    assert gaps.six_sentences(built, "needed", "assumed") == [
        "known",
        "why",
        "needed",
        "table",
        "results",
        "assumed",
    ]


def test_the_two_sentences_of_the_model_must_be_written():
    assert gaps.anatomy_problems(" ", "assumed") == ["evidence_needed is empty; write the sentence"]
    assert gaps.anatomy_problems("needed", "") == ["assumption is empty; write the sentence"]


def test_a_sentence_of_the_model_holds_no_number():
    assert gaps.anatomy_problems("Run 12 more studies.", "assumed") == [
        "evidence_needed holds a number; write it without one"
    ]
    # positive control: the same sentence in words passes
    assert gaps.anatomy_problems("Run more studies.", "assumed") == []


# -- the label of a hypothesis on the map -------------------------------------------------------


def _map_with(directions: dict[str, int], falling_is_good: bool = False) -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]
    cell = MapCell(
        exposure="size",
        outcome="satisfaction",
        study_count=sum(directions.values()),
        directions=directions,
        falling_is_good=falling_is_good,
    )
    ws.put("evidence_map", {"cells": [cell.model_dump(mode="json")]}, Actor.code)
    return ws


def _label(ws: Workspace, prediction: str) -> str:
    claim = {"exposure": "size", "outcome": "satisfaction", "prediction": prediction}
    return map_label(ws, claim).value


def test_a_prediction_most_studies_do_not_share_is_contested():
    # one fifth of the cards point the predicted way: the audited cell read "prior studies agree"
    ws = _map_with({"positive": 14, "negative": 38, "null": 21})
    assert _label(ws, "> 0") == "contested"
    # positive control: the prediction that most of those cards do share
    assert _label(_map_with({"positive": 38, "negative": 4, "null": 3}), "> 0") == "supported_prior"


def test_a_prediction_on_an_outcome_where_a_fall_is_good_is_read_on_the_good_side():
    # the cards say the exposure goes with a better outcome, which here means the column falls
    ws = _map_with({"positive": 9}, falling_is_good=True)
    assert _label(ws, "< 0") == "supported_prior"
    assert _label(ws, "> 0") == "contested"


def test_a_cell_whose_cards_give_no_direction_does_not_read_as_agreement():
    assert _label(_map_with({"mixed": 3}), "> 0") == "contested"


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
        assert record_hypothesis(ws, proposal("size", "OrgSize"))["id"] == "H1"


def test_the_pool_floor_counts_only_the_chosen_cells():
    ws = workspace()
    ws.put("limits", {"hypotheses_min": 2}, Actor.code)
    with bound_workspace(ws):
        record_hypothesis(ws, proposal("size", "OrgSize"))
    assert "propose at least 2" in check_hypotheses(ws).reason
    chosen(ws, ("size", "satisfaction"))
    assert check_hypotheses(ws).ok


def test_a_chosen_gap_without_a_hypothesis_keeps_the_item_red_and_is_named():
    ws = workspace()
    ws.put("limits", {"hypotheses_min": 2}, Actor.code)
    with bound_workspace(ws):
        record_hypothesis(ws, proposal("size", "OrgSize"))
    chosen(ws, ("size", "satisfaction"), ("remote", "satisfaction"))
    result = check_hypotheses(ws)
    assert not result.ok
    assert "no hypothesis sits on the chosen gaps remote x satisfaction" in result.reason
    # the cell holds no card, so the hypothesis on it rests on a mechanism
    remote = ProposeArgs.model_validate(
        {
            **proposal("remote", "RemoteWork").model_dump(),
            "basis": "theory",
            "mechanism": "Remote work removes the commute, which raises satisfaction.",
            "confounders": [{"name": "Size shapes both.", "card_ids": [], "column": "OrgSize"}],
        }
    )
    with bound_workspace(ws):
        assert record_hypothesis(ws, remote)["id"] == "H2"
    assert check_hypotheses(ws).ok


def test_a_chosen_column_pair_counts_by_its_columns():
    ws = on_pairs()
    ws.put(
        gaps.SELECTED,
        {
            "ids": ["G1", "G2"],
            "cells": [
                {**cell, "exposure_column": column, "outcome_column": "JobSat"}
                for column in ("OrgSize", "Staff")
                for cell in [{"exposure": "size", "outcome": "satisfaction"}]
            ],
            "confirmed": True,
            "by": "researcher",
        },
        Actor.user,
    )
    with bound_workspace(ws):
        record_hypothesis(ws, proposal("size", "OrgSize"))
    assert unanswered_gaps(ws) == ["Staff x JobSat"]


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


def test_a_pair_whose_leakage_was_not_judged_is_partial_and_says_so_not_answerable():
    unjudged = {"fractions": {"confirmation": 0.85, "reserve": 0.15}}
    ws = on_table(pair_fitness=[fit("OrgSize"), fit("RemoteWork")], split=unjudged)
    assert ranked_columns(ws) == [("size", "partial"), ("remote", "partial")]
    assert "leakage of OrgSize is not judged" in gaps.candidates(ws)["ranked"][0]["feasibility_why"]


def test_a_pair_with_no_row_stays_unknown_when_leakage_is_not_judged_too():
    unjudged = {"fractions": {"confirmation": 0.85, "reserve": 0.15}}
    ws = on_table(pair_fitness=[fit("OrgSize")], split=unjudged)
    remote = next(g for g in gaps.candidates(ws)["ranked"] if g["exposure"] == "remote")
    assert remote["feasibility"] == "unknown"
    assert "did not assess" in remote["feasibility_why"]
    assert "leakage of RemoteWork is not judged" in remote["feasibility_why"]
