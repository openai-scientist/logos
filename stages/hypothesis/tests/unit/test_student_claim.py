"""The claim a student states: asked once, checked against the dictionary, stored by code as the
first hypothesis, always selected, and kept with the checks it fails."""

from types import SimpleNamespace
from typing import Any

from logos_contract.actions import CATALOGUE, PermissionPolicy, Presence
from logos_contract.base import InteractionMode
from logos_contract.handoff import Origin
from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace, bound_workspace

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
from logos_hypothesis.gaps import SELECTED
from logos_hypothesis.handoff import build_hypotheses, build_hypothesis_set
from logos_hypothesis.hypotheses import (
    GUARDS,
    ProposeArgs,
    SelectArgs,
    check_hypotheses,
    check_selected_set,
    hypothesis_tools,
    record_hypothesis,
    selection_gaps,
)
from logos_hypothesis.student_claim import (
    KEY,
    QUESTION_PARTS,
    SKIP,
    STATE,
    ask_claim,
    claim_call,
    claim_refusal,
    question,
    student_tools,
)

PROTOCOL = Protocol(
    version=1,
    question="Does work setting relate to satisfaction?",
    peco=Peco(population="developers", exposure="setting", comparator="office", outcome="outcome"),
    exposures=[
        Concept(key="remote", label="Remote work", columns=["RemoteWork"]),
        Concept(key="size", label="Organisation size", columns=["OrgSize"]),
    ],
    outcomes=[Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"])],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work satisfaction"],
    locked=True,
)
SNAPSHOT = {
    "id": "snap",
    "version": 1,
    "fitness": "fit",
    "dictionary": [{"column": c} for c in ("RemoteWork", "OrgSize", "JobSat", "Age")],
    "question_map": [],
}
CARDS = [
    Card(
        card_id="c1",
        record_id="r1",
        effects=[
            Effect(
                exposure="size",
                outcome="satisfaction",
                measure="correlation",
                direction="negative",
                quote="r",
            )
        ],
    )
]
APPRAISALS = [
    Appraisal(
        card_id="c1", design=Design.cohort, risk_of_bias="low", population_match=True, reason="x"
    )
]
QUESTION = {
    "topic": "work setting and job satisfaction",
    "question": "Do remote workers like their job more?",
    "why": "Many firms are choosing a work setting this year.",
}
CLAIM = {**QUESTION, "outcome": "JobSat", "exposure": "RemoteWork", "direction": "> 0"}


class _Host:
    def __init__(self) -> None:
        self.writes: dict[str, Any] = {}

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value


def workspace(snapshot: dict[str, Any] | None = SNAPSHOT) -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    if snapshot is not None:
        ws.put("snapshot", snapshot, Actor.code)
    ws.put("cards", [c.model_dump(mode="json") for c in CARDS], Actor.code)
    evidence_map = build_map(PROTOCOL, CARDS, APPRAISALS, snapshot)
    ws.put("evidence_map", evidence_map.model_dump(mode="json"), Actor.code)
    return ws


def stated(ws: Workspace, claim: dict[str, str] | None = None) -> dict[str, Any]:
    """Store the answer as the prelude does, then make the call the contract item makes."""
    ws.put(KEY, {"status": "stated", **(claim or CLAIM)}, Actor.user)
    name, _ = claim_call(ws)  # type: ignore[misc]
    tool = next(ht.tool for ht in student_tools() if ht.tool.name == name)
    with bound_workspace(ws):
        return tool.run(None, tool.args())  # type: ignore[arg-type]


def agent_claim(ws: Workspace) -> dict[str, Any]:
    """A literature hypothesis on the other cell, with the cards and the confounder it needs."""
    return record_hypothesis(
        ws,
        ProposeArgs.model_validate(
            {
                "statement": "Larger organisations have lower satisfaction.",
                "claim_type": "association",
                "exposure": "size",
                "outcome": "satisfaction",
                "card_ids": ["c1"],
                "variables": {"exposure": ["OrgSize"], "outcome": ["JobSat"], "covariates": []},
                "draft_estimand": {
                    "population": "developers",
                    "exposure_contrast": "large versus small",
                    "outcome": "satisfaction",
                    "summary_measure": "mean difference",
                },
                "prediction": "< 0",
                "falsify": {"text": "no difference", "zone": [0.0, None], "unit": "points"},
                "confounders": [{"name": "age", "card_ids": ["c1"]}],
            }
        ),
    )


def select(
    ws: Workspace, ids: list[str], primary: str, dropped: list[dict[str, str]] | None = None
):
    tool = next(
        ht.tool for ht in hypothesis_tools(lambda ctx: None) if ht.tool.name == "select_set"
    )
    with bound_workspace(ws):
        return tool.run(None, SelectArgs(ids=ids, primary=primary, dropped=dropped or []))


def describe(ws: Workspace, args: SelectArgs) -> str:
    held = next(ht for ht in hypothesis_tools(lambda ctx: None) if ht.tool.name == "select_set")
    with bound_workspace(ws):
        return held.describe(args)


# -- the question and its answer ------------------------------------------------------------------


class _Asking:
    """A run context that answers the claim question from a list."""

    def __init__(self, answers: list[Answer], presence: Presence = Presence.present) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []
        self.assumed: list[tuple[str, str]] = []
        self.request = SimpleNamespace(
            permission_policy=PermissionPolicy(presence=presence),
            interaction_mode=InteractionMode.light,
            stage_key="hypothesis",
        )

    def ask(self, text, options, recommended, why, *, counted=True):
        assert recommended == SKIP and not counted
        self.asked.append(text)
        return self.answers.pop(0)

    def assume(self, text, options, default, reason):
        self.assumed.append((text, default))
        return default


def researcher(option: str, **params: Any) -> Answer:
    return Answer(option_id=option, label=option, text="", by="researcher", params=params)


def test_the_question_lists_the_columns_by_code_in_the_frame_of_a_decision():
    text = question({"RemoteWork": {}, "JobSat": {}})
    assert text.startswith("Decision: State the claim you want tested")
    assert "The data shows: The dataset has 2 columns: RemoteWork, JobSat." in text
    assert "> 0 (higher exposure, higher outcome)" in text
    assert "Your last answer was refused: not a column." in question({}, "not a column")


def test_a_claim_with_columns_of_the_dictionary_is_kept():
    ws = workspace()
    ctx = _Asking([researcher(STATE, **CLAIM)])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert ws.get(KEY) == {"status": "stated", **CLAIM}
    assert len(ctx.asked) == 1


def test_an_unknown_column_is_refused_and_after_three_answers_the_run_goes_on_with_no_claim():
    ws = workspace()
    wrong = researcher(STATE, **{**CLAIM, "exposure": "NoSuchColumn"})
    ctx = _Asking([wrong, wrong, wrong])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert len(ctx.asked) == 3 and "'NoSuchColumn' is not a column" in ctx.asked[1]
    assert ws.get(KEY)["status"] == "refused"
    assert claim_call(ws) is None and ws.get("hypotheses") is None


def test_a_refused_answer_can_be_corrected_in_the_next_one():
    ws = workspace()
    ctx = _Asking([researcher(STATE, **{**CLAIM, "direction": "up"}), researcher(STATE, **CLAIM)])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert ws.get(KEY)["status"] == "stated"


def test_the_refusals_name_what_is_wrong():
    names = {"JobSat": {}, "Age": {}}
    full = {**QUESTION, "outcome": "JobSat", "exposure": "Age", "direction": "> 0"}
    assert claim_refusal(full, names) is None
    assert "exposure column is missing" in claim_refusal({**full, "exposure": None}, names)
    assert "direction" in claim_refusal({**full, "direction": "up"}, names)


def test_a_question_with_one_empty_part_is_refused_and_a_full_one_is_stored_trimmed():
    names = {"JobSat": {}, "Age": {}}
    for part in QUESTION_PARTS:
        for empty in ("", "   ", None):
            reason = claim_refusal({**CLAIM, part: empty}, names)
            assert reason == f"the {part} of the question is missing"
    ws = workspace()
    padded = {**CLAIM, "why": "  It shapes hiring.  "}
    ctx = _Asking([researcher(STATE, **{**padded, "topic": ""}), researcher(STATE, **padded)])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert "the topic of the question is missing" in ctx.asked[1]
    assert ws.get(KEY) == {"status": "stated", **CLAIM, "why": "It shapes hiring."}


def test_the_question_asks_for_the_three_parts_before_the_columns():
    text = question({"RemoteWork": {}})
    assert "topic (what the study is about)" in text and "why (why it matters)" in text


def test_a_skip_and_an_away_researcher_go_on_with_no_claim():
    ws = workspace()
    ask_claim(_Asking([researcher(SKIP)]), ws)  # type: ignore[arg-type]
    assert ws.get(KEY)["status"] == "skipped"
    away = _Asking([], Presence.away)
    ws = workspace()
    ask_claim(away, ws)  # type: ignore[arg-type]
    assert away.asked == [] and len(away.assumed) == 1
    assert ws.get(KEY)["status"] == "skipped"
    assert claim_call(ws) is None


def test_a_run_without_a_dataset_asks_nothing():
    ctx = _Asking([])
    ask_claim(ctx, workspace(snapshot=None))  # type: ignore[arg-type]
    assert ctx.asked == []


def test_the_claim_question_has_a_checkpoint_in_the_catalogue():
    assert "hypothesis.state_claim" in CATALOGUE and "hypothesis.state_claim" in CHECKPOINTS


# -- the record -----------------------------------------------------------------------------------


def test_code_stores_the_claim_as_the_first_hypothesis_on_its_cell():
    ws = workspace()
    stored = stated(ws)
    assert stored["id"] == "H1"
    h = ws.get("hypotheses")[0]
    assert h["origin"] == "student" and h["contribution_type"] == "user_defined"
    assert (h["exposure"], h["outcome"], h["prediction"]) == ("remote", "satisfaction", "> 0")
    assert h["variables"] == {"exposure": ["RemoteWork"], "outcome": ["JobSat"], "covariates": []}
    assert h["card_ids"] == []
    assert claim_call(ws) is None  # stored once
    assert agent_claim(ws)["id"] == "H2"


def test_a_claim_with_no_supporting_card_keeps_its_failed_checks_as_known_gaps():
    ws = workspace()
    stated(ws)
    h = ws.get("hypotheses")[0]
    assert h["known_gaps"] == ["name at least one confounder"]
    assert check_hypotheses(ws).reason.startswith("1 hypotheses")  # one known hypothesis so far
    agent_claim(ws)
    assert check_hypotheses(ws).ok  # the student's failed check does not turn the item red


def test_a_claim_on_columns_no_cell_lists_fails_the_cell_check_and_stays():
    ws = workspace()
    stated(ws, {"outcome": "JobSat", "exposure": "Age", "direction": "< 0"})
    h = ws.get("hypotheses")[0]
    assert any("has no cell" in gap for gap in h["known_gaps"])
    agent_claim(ws)
    assert check_hypotheses(ws).ok


def test_a_claim_of_the_agent_that_repeats_the_student_is_refused():
    ws = workspace()
    stated(ws, {"outcome": "JobSat", "exposure": "OrgSize", "direction": "< 0"})
    assert "H1 already makes the claim" in agent_claim(ws)["error"]


# -- the selection --------------------------------------------------------------------------------


def two_claims() -> Workspace:
    ws = workspace()
    stated(ws)
    agent_claim(ws)
    return ws


def test_select_set_holds_the_claim_whatever_ids_the_agent_gives():
    ws = two_claims()
    assert select(ws, ["H2"], "H2")["ids"] == ["H1", "H2"]
    assert ws.get("selected_set")["ids"] == ["H1", "H2"]
    assert check_selected_set(ws).ok


def test_the_claim_is_never_dropped_even_when_the_agent_drops_it():
    ws = two_claims()
    assert select(ws, ["H2"], "H2", [{"id": "H1", "reason": "weak"}])["ok"]
    assert ws.get("selected_set")["dropped"] == []
    guard = GUARDS[0]
    args = {"ids": ["H2"], "primary": "H2", "dropped": [{"id": "H1", "reason": "weak"}]}
    with bound_workspace(ws):
        assert guard(CATALOGUE["hypothesis.select_set"], args) is None


def test_a_stored_selection_without_the_claim_fails_the_set_check():
    ws = two_claims()
    ws.put("selected_set", {"ids": ["H2"], "primary": "H2", "dropped": []}, Actor.user)
    assert (
        "H1" in check_selected_set(ws).reason and "always selected" in check_selected_set(ws).reason
    )


def test_the_question_shows_the_claim_and_the_check_it_fails_and_says_approving_keeps_it():
    ws = two_claims()
    text = describe(ws, SelectArgs(ids=["H2"], primary="H2"))
    assert text.splitlines()[0] == "Selected (2), primary H2:"
    line = next(row for row in text.splitlines() if row.startswith("- H1:"))
    assert "RemoteWork -> JobSat" in line and "This is the claim you stated" in line
    assert "It fails these checks: name at least one confounder." in line
    assert "Approving keeps it with these gaps." in line


def test_the_failed_check_is_a_gap_of_the_stage_once_the_set_is_selected():
    ws = two_claims()
    assert not any("you stated" in gap for gap in selection_gaps(ws))
    select(ws, ["H2"], "H2")
    assert [g for g in selection_gaps(ws) if "you stated" in g] == [
        "H1: the claim you stated is kept although it fails this check: "
        "name at least one confounder"
    ]


def test_the_hand_off_carries_the_origin_student():
    ws = two_claims()
    select(ws, ["H2"], "H1")
    entry = build_hypothesis_set(ws).hypotheses[0]  # type: ignore[union-attr]
    assert entry.origin is Origin.student and entry.primary and entry.id == "H1"
    artifact = build_hypotheses(ws).hypotheses
    assert [h.origin for h in artifact] == ["student", "literature"]


# -- the floors follow the cells the researcher chose, and the stage hands over its best set -------


def one_chosen_cell() -> Workspace:
    """The researcher chose one gap: the cell of the claim the student stated."""
    ws = workspace()
    stated(ws)
    cells = [{"exposure": "remote", "outcome": "satisfaction"}]
    ws.put(SELECTED, {"cells": cells}, Actor.code)
    return ws


def test_one_chosen_cell_that_holds_the_claim_of_the_student_is_a_green_set_of_one():
    ws = one_chosen_cell()
    assert check_hypotheses(ws).ok
    select(ws, ["H1"], "H1")
    assert check_selected_set(ws).ok
    result = build_hypothesis_set(ws)
    assert result is not None and [h.id for h in result.hypotheses] == ["H1"]
    assert result.hypotheses[0].primary
    assert not any("handed over" in gap for gap in selection_gaps(ws))


def test_two_chosen_cells_still_ask_for_two_hypotheses():
    ws = workspace()
    stated(ws)
    cells = [
        {"exposure": "remote", "outcome": "satisfaction"},
        {"exposure": "size", "outcome": "satisfaction"},
    ]
    ws.put(SELECTED, {"cells": cells}, Actor.code)
    assert "propose at least 2" in check_hypotheses(ws).reason
    ws.put("selected_set", {"ids": ["H1"], "primary": "H1", "dropped": []}, Actor.agent)
    assert "select at least 2" in check_selected_set(ws).reason


def test_a_selection_that_fails_a_floor_at_the_end_still_hands_over_the_student_claim():
    ws = two_claims()
    ws.put("selected_set", {"ids": ["H2"], "primary": "H2", "dropped": []}, Actor.agent)
    assert not check_selected_set(ws).ok
    result = build_hypothesis_set(ws)
    assert result is not None
    assert [h.id for h in result.hypotheses] == ["H1", "H2"]
    assert [h.id for h in result.hypotheses if h.primary] == ["H1"], "the student's claim leads"
    gaps = [g for g in selection_gaps(ws) if "handed over" in g]
    assert len(gaps) == 1 and "is the claim the student stated" in gaps[0]


def test_without_a_stored_selection_the_set_holds_every_hypothesis():
    ws = two_claims()
    result = build_hypothesis_set(ws)
    assert result is not None and [h.id for h in result.hypotheses] == ["H1", "H2"]
    assert any("no set of hypotheses is selected" in g for g in selection_gaps(ws))


def test_the_stored_primary_leads_when_no_claim_is_the_student_s():
    ws = workspace()
    agent_claim(ws)
    ws.put("selected_set", {"ids": ["H1", "H9"], "primary": "H1", "dropped": []}, Actor.agent)
    result = build_hypothesis_set(ws)
    assert result is not None and [h.id for h in result.hypotheses] == ["H1"]
    assert result.hypotheses[0].primary


def test_no_hypothesis_gives_no_set_and_no_gap():
    ws = workspace()
    assert build_hypothesis_set(ws) is None
    assert not any("handed over" in g for g in selection_gaps(ws))
