from __future__ import annotations

from typing import Any

import pytest
from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace, bound_workspace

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
from logos_hypothesis.student_claim import (
    KEY,
    AttachArgs,
    CardRole,
    ClaimDraft,
    ReadArgs,
    StatementArgs,
    _attach,
    _cell_keys,
    _checked,
    _goal,
    _other_directions,
    _source,
    _spelled,
    _statement,
    _take,
    claim_call,
    claim_refusal,
    claim_word,
    claim_words,
    decided_of,
    decided_pair,
    decided_words,
    proposal_ask,
    question,
    student_hypothesis,
    student_tools,
)


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


PROTOCOL = Protocol(
    version=1,
    question="Does setting relate to satisfaction?",
    peco=Peco(kind_of_person="developers", exposure="setting", comparator="office", outcome="mood"),
    exposures=[Concept(key="setting", label="Work setting", columns=["RemoteWork"])],
    outcomes=[Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"])],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote satisfaction"],
    locked=True,
)
SNAPSHOT = {
    "dictionary": [
        {"column": "RemoteWork", "meaning": "remote work"},
        {"column": "JobSat", "meaning": "job satisfaction"},
        {"column": "Age", "meaning": "age"},
    ],
    "question_map": [
        {"kind": "exposure", "column": "RemoteWork", "coverage_by": "researcher"},
        {"kind": "outcome", "column": "JobSat", "coverage_by": "researcher"},
    ],
    "ledger": [
        {"id": "q1", "kind": "question", "by": "researcher", "quote": "Remote work and mood"}
    ],
    "decisions": [
        {
            "id": "d1",
            "kind": "question_column",
            "by": "researcher",
            "subject": "exposure:work setting",
            "value": {"column": "RemoteWork"},
        },
        {
            "id": "d2",
            "kind": "question_column",
            "by": "researcher",
            "subject": "outcome:job satisfaction",
            "value": {"column": "JobSat"},
        },
    ],
}
CLAIM = {
    "topic": "work setting",
    "question": "Do remote workers report higher satisfaction?",
    "why": "Employers need evidence before changing work policy.",
    "outcome": "JobSat",
    "exposure": "RemoteWork",
    "direction": "> 0",
}


def _workspace() -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put("snapshot", SNAPSHOT, Actor.code)
    return ws


def _card(card_id: str = "c1", direction: str = "positive") -> Card:
    return Card(
        card_id=card_id,
        record_id=f"r-{card_id}",
        effects=[
            Effect(
                exposure="setting",
                outcome="satisfaction",
                measure="correlation",
                direction=direction,  # type: ignore[arg-type]
                quote="r",
                exposure_column="RemoteWork",
            )
        ],
    )


def _mapped_workspace() -> Workspace:
    ws = _workspace()
    ws.put("snapshot", {k: v for k, v in SNAPSHOT.items() if k != "decisions"}, Actor.code)
    card = _card()
    appraisal = Appraisal(
        card_id=card.card_id,
        design=Design.cohort,
        risk_of_bias="low",
        population_match=True,
        reason="cohort",
    )
    ws.put("cards", [card.model_dump(mode="json")], Actor.code)
    ws.put(
        "appraisals",
        [appraisal.model_dump(mode="json")],
        Actor.code,
    )
    ws.put(
        "evidence_map",
        build_map(PROTOCOL, [card], [appraisal], SNAPSHOT).model_dump(mode="json"),
        Actor.code,
    )
    return ws


def _answer(option_id: str, *, by: str = "researcher", text: str = "", **params: Any) -> Answer:
    return Answer(option_id=option_id, label=option_id, text=text, by=by, params=params)


def test_decided_pair_and_words_require_researcher_confirmed_unique_dictionary_values():
    assert decided_pair(SNAPSHOT, {"RemoteWork": {}, "JobSat": {}}) == {
        "exposure": "RemoteWork",
        "outcome": "JobSat",
    }
    duplicate = {
        **SNAPSHOT,
        "question_map": [
            *SNAPSHOT["question_map"],
            {"kind": "exposure", "column": "Age", "coverage_by": "researcher"},
        ],
    }
    assert decided_pair(duplicate, {"RemoteWork": {}, "JobSat": {}}) == {}
    assert decided_words(SNAPSHOT) == {"question": "Remote work and mood"}
    assert decided_words(
        {"question_map": [{"coverage_by": "researcher", "question": "  map  "}]}
    ) == {"question": "map"}
    assert decided_words({}) == {}
    assert (
        decided_of(SNAPSHOT, {"RemoteWork": {}, "JobSat": {}})["question"] == "Remote work and mood"
    )


def test_claim_question_lists_columns_only_until_the_data_step_decides_them():
    asked = question({f"C{i}": {} for i in range(62)})
    assert "and 2 more" in asked and "C0" in asked
    decided = question(
        {"RemoteWork": {}, "JobSat": {}},
        refusal="missing why",
        before="The previous answer.",
        decided={"question": "ignored", "exposure": "RemoteWork", "outcome": "JobSat"},
    )
    assert "Your last answer was refused: missing why" in decided
    assert "Already decided at the data step" in decided
    assert "send three answers" in decided


@pytest.mark.parametrize(
    ("claim", "part"),
    [
        (
            {
                "question": "",
                "topic": "x",
                "why": "x",
                "exposure": "E",
                "outcome": "O",
                "direction": "> 0",
            },
            "question",
        ),
        (
            {
                "question": "x",
                "topic": "x",
                "why": "x",
                "exposure": "E",
                "outcome": "O",
                "direction": "> 0",
            },
            "topic",
        ),
        (
            {
                "question": "x",
                "topic": "x",
                "why": "x",
                "exposure": "E",
                "outcome": "O",
                "direction": "> 0",
            },
            "why",
        ),
    ],
)
def test_claim_refusal_names_each_empty_question_part(claim: dict[str, Any], part: str):
    claim[part] = ""
    assert f"the {part} of the question is missing" == claim_refusal(claim, {"E": {}, "O": {}})


def test_claim_refusal_rejects_missing_or_unknown_columns_and_directions():
    base = {
        "topic": "t",
        "question": "q",
        "why": "w",
        "exposure": "E",
        "outcome": "O",
        "direction": "> 0",
    }
    assert "outcome column is missing" in claim_refusal({**base, "outcome": ""}, {"E": {}, "O": {}})
    assert "not a column" in claim_refusal({**base, "outcome": "X"}, {"E": {}, "O": {}})
    assert "direction must be" in claim_refusal({**base, "direction": "bad"}, {"E": {}, "O": {}})
    assert claim_refusal(base, {"E": {}, "O": {}}) is None


def test_claim_words_are_stable_and_keep_provenance_fields():
    encoded = claim_word({**CLAIM, "proposed_by": "agent", "question_by": "researcher"})
    assert '"proposed_by": "agent"' in encoded and '"question_by": "researcher"' in encoded
    assert (
        claim_words(CLAIM)
        == "exposure RemoteWork, outcome JobSat, expects higher exposure, higher outcome"
    )


def test_checked_draft_uses_decided_pair_and_rejects_empty_or_same_columns():
    draft = ClaimDraft(
        exposure="E",
        outcome="O",
        direction="> 0",
        says="E is related to O",
        topic="topic",
        why="why it matters",
    )
    assert _checked(draft, {"E": {}}, {"exposure": "E", "outcome": "E"}, "goal") is None
    checked = _checked(draft, {"E": {}, "O": {}}, {}, "goal")
    assert checked is not None and checked.says == "E is related to O"
    assert _checked(draft.model_copy(update={"says": ""}), {"E": {}, "O": {}}, {}, "goal") is None


def test_goal_and_direction_helpers_normalise_words_and_offer_two_alternatives():
    class Ctx:
        language = "en"
        request = type(
            "Request", (), {"inputs": type("Inputs", (), {"params": {"goal": "  A  goal  "}})()}
        )()

    assert _goal(Ctx(), {}, " typed  words ") == "typed words"
    assert _other_directions("> 0") == ["< 0", "!= 0"]
    assert _other_directions("≈ 0") == ["!= 0", "> 0"]
    asked, options = proposal_ask(
        ClaimDraft(
            exposure="E", outcome="O", direction="> 0", says="E rises with O", topic="t", why="w"
        )
    )
    assert asked.startswith("The hypothesis the review proposes")
    assert [o.id for o in options] == ["approve", "alt:< 0", "alt:!= 0"]


def test_source_and_spelled_helpers_return_data_step_refs_and_normalised_text():
    refs, quote = _source(SNAPSHOT, "question", "Remote work and mood")
    assert refs == ["ledger:q1"] and quote == "Remote work and mood"
    assert _source(SNAPSHOT, "exposure", "RemoteWork") == (["decision:d1"], "work setting")
    assert _source(SNAPSHOT, "outcome", "Unknown") == ([], "")
    assert _spelled("Remote_Work   JOBSAT") == "remote work jobsat"


def test_student_hypothesis_uses_the_map_cell_and_marks_a_review_proposal():
    ws = _mapped_workspace()
    stored = student_hypothesis(ws, {**CLAIM, "proposed_by": "agent", "question_by": "researcher"})
    assert stored["origin"] == "model"
    assert stored["exposure"] == "setting" and stored["outcome"] == "satisfaction"
    assert stored["approved_by"] == "researcher"
    assert stored["evidence_trail"][0]["source"].startswith("proposed by")
    assert stored["card_ids"] == []


def test_record_and_read_tools_store_the_student_claim_and_question_kind():
    ws = _mapped_workspace()
    ws.put(KEY, {"status": "stated", **CLAIM}, Actor.user)
    name, _ = claim_call(ws)  # type: ignore[misc]
    assert name == "record_student_claim"
    record_tool = next(ht.tool for ht in student_tools() if ht.tool.name == name)
    with bound_workspace(ws):
        recorded = record_tool.run(None, record_tool.args())
    assert recorded["id"] == "H1"
    assert claim_call(ws) is None
    with bound_workspace(ws):
        read_tool = next(ht.tool for ht in student_tools() if ht.tool.name == "read_student_claim")
        read = read_tool.run(
            None,
            ReadArgs(
                question_kind="associate", kind_reason="The question asks whether they relate."
            ),
        )
    assert read == {"id": "H1", "question_kind": "associate"}
    assert any(d["value"] == "associate" for d in ws.get("decisions"))


def test_take_skips_non_researcher_answers_and_rejects_invalid_researcher_claims():
    ws = _workspace()
    with bound_workspace(ws):
        assert _take(None, ws, _answer("state", by="agent"), {}, None) is None
        assert ws.get(KEY)["status"] == "skipped"
        refusal = _take(
            None,
            ws,
            _answer(
                "state",
                topic="t",
                question="q",
                why="",
                outcome="JobSat",
                exposure="RemoteWork",
                direction="> 0",
            ),
            {"RemoteWork": {}, "JobSat": {}},
        )
    assert "why of the question is missing" in refusal


def test_cell_keys_only_accepts_a_protocol_cell_that_lists_both_columns():
    ws = _mapped_workspace()
    assert _cell_keys(ws, PROTOCOL, "RemoteWork", "JobSat") == ("setting", "satisfaction")
    assert _cell_keys(ws, PROTOCOL, "Age", "JobSat") is None


def test_statement_tool_requires_the_student_direction_and_both_claim_columns():
    ws = _mapped_workspace()
    ws.put(KEY, {"status": "stated", **CLAIM}, Actor.user)
    record_tool = next(ht.tool for ht in student_tools() if ht.tool.name == "record_student_claim")
    with bound_workspace(ws):
        record_tool.run(None, record_tool.args())
        assert "outcome_tasks" not in (ws.get("limits") or {})
        refused = _statement(
            None,
            StatementArgs(
                hypothesis_id="H1",
                statement="RemoteWork is related to JobSat in developers.",
                direction="> 0",
            ),
        )
    assert "written by code" in refused["error"]
    ws.put("limits", {"outcome_tasks": True}, Actor.code)
    with bound_workspace(ws):
        assert (
            "not the student's claim"
            in _statement(
                None,
                StatementArgs(
                    hypothesis_id="H9",
                    statement="RemoteWork is related to JobSat in developers.",
                    direction="> 0",
                ),
            )["error"]
        )
        assert (
            "student's direction"
            in _statement(
                None,
                StatementArgs(
                    hypothesis_id="H1",
                    statement="RemoteWork is related to JobSat in developers.",
                    direction="< 0",
                ),
            )["error"]
        )
        assert (
            "does not name the column"
            in _statement(
                None,
                StatementArgs(
                    hypothesis_id="H1",
                    statement="RemoteWork is related in developers.",
                    direction="> 0",
                ),
            )["error"]
        )
        written = _statement(
            None,
            StatementArgs(
                hypothesis_id="H1",
                statement="RemoteWork is related to JobSat in developers.",
                direction="> 0",
            ),
        )
    assert written["statement"] == "RemoteWork is related to JobSat in developers."
    assert ws.get("hypotheses")[0]["statement_by"] == "agent"


def test_attach_tool_accepts_outside_cards_and_rejects_unknown_or_opposite_support():
    ws = _mapped_workspace()
    ws.put(KEY, {"status": "stated", **CLAIM}, Actor.user)
    record_tool = next(ht.tool for ht in student_tools() if ht.tool.name == "record_student_claim")
    with bound_workspace(ws):
        record_tool.run(None, record_tool.args())
        role = CardRole(card_id="c9", role="contrast", reason="This card is not stored here.")
        assert "not stored" in _attach(None, AttachArgs(hypothesis_id="H1", cards=[role]))["error"]
    outside = _card("c2")
    ws.put("cards", [*ws.get("cards"), outside.model_dump(mode="json")], Actor.code)
    with bound_workspace(ws):
        role = CardRole(card_id="c2", role="contrast", reason="This card is outside the cell.")
        attached = _attach(None, AttachArgs(hypothesis_id="H1", cards=[role]))
    assert attached["attached"][0]["card_id"] == "c2"
    assert attached["attached"][0]["role"] == "contrast"
    assert ws.get("hypotheses")[0]["card_ids"] == ["c2"]
    opposite = _card("c1", "negative")
    ws.put("cards", [opposite.model_dump(mode="json"), outside.model_dump(mode="json")], Actor.code)
    with bound_workspace(ws):
        role = CardRole(card_id="c1", role="support", reason="Its result points the other way.")
        assert "not support" in _attach(None, AttachArgs(hypothesis_id="H1", cards=[role]))["error"]
    ws.put("cards", [_card("c1").model_dump(mode="json")], Actor.code)
    with bound_workspace(ws):
        roles = [
            CardRole(
                card_id="c1", role="support", reason="Its positive result agrees with the claim."
            ),
            CardRole(card_id="c1", role="mechanism", reason="It describes the possible mechanism."),
        ]
        attached = _attach(None, AttachArgs(hypothesis_id="H1", cards=roles))
    assert [s["role"] for s in attached["attached"]] == ["support"]
    assert ws.get("hypotheses")[0]["card_ids"] == ["c2", "c1"]
