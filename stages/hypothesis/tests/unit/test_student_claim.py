"""The claim a student states: asked once, checked against the dictionary, stored by code as the
first hypothesis, always selected, and kept with the checks it fails."""

from typing import Any

from logos_contract.actions import CATALOGUE
from logos_contract.handoff import Origin
from logos_contract.handoff_decisions import DIRECTION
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
from logos_hypothesis.handoff import build_hypotheses, build_hypothesis_set
from logos_hypothesis.hypotheses import (
    GUARDS,
    ProposeArgs,
    SelectArgs,
    hypothesis_tools,
    record_hypothesis,
)
from logos_hypothesis.student_claim import (
    KEY,
    claim_call,
    student_tools,
)

GATE = Answer(option_id="state", label="state", text="", by="researcher", gate_id="claim")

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
    ws.put(KEY, {"status": "stated", **(claim or CLAIM)}, Actor.user, answer=GATE)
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


# -- the selection --------------------------------------------------------------------------------


def two_claims() -> Workspace:
    ws = workspace()
    stated(ws)
    agent_claim(ws)
    return ws


def test_the_claim_is_never_dropped_even_when_the_agent_drops_it():
    ws = two_claims()
    assert select(ws, ["H2"], "H2", [{"id": "H1", "reason": "weak"}])["ok"]
    assert ws.get("selected_set")["dropped"] == []
    guard = GUARDS[0]
    args = {"ids": ["H2"], "primary": "H2", "dropped": [{"id": "H1", "reason": "weak"}]}
    with bound_workspace(ws):
        assert guard(CATALOGUE["hypothesis.select_set"], args) is None


#: Age as a common cause, in the parts the agent states.
AGE_PARTS = {
    key: {"answer": answer, "sentence": "Age is fixed at birth."}
    for key, answer in (
        ("exposure_changes_it", "no"),
        ("outcome_changes_it", "no"),
        ("it_changes_exposure", "yes"),
        ("it_changes_outcome", "yes"),
        ("fixed", "before"),
    )
}


def remote_claim(ws: Workspace) -> dict[str, Any]:
    """An agent's claim on the student's pair, the opposite way."""
    return record_hypothesis(
        ws,
        ProposeArgs.model_validate(
            {
                "statement": "Remote workers are less satisfied.",
                "claim_type": "association",
                "basis": "theory",
                "mechanism": "Isolation lowers satisfaction.",
                "exposure": "remote",
                "outcome": "satisfaction",
                "variables": {"exposure": ["RemoteWork"], "outcome": ["JobSat"], "covariates": []},
                "draft_estimand": {
                    "population": "developers",
                    "exposure_contrast": "remote versus office",
                    "outcome": "satisfaction",
                    "summary_measure": "mean difference",
                },
                "prediction": "< 0",
                "confounders": [{"name": "age", "column": "Age", "parts": AGE_PARTS}],
            }
        ),
    )


def test_the_agent_revises_its_own_claim_and_never_replaces_the_students():
    # positive control: without the student's claim, the agent's claim on that pair is stored
    alone = workspace()
    assert "error" not in remote_claim(alone)
    ws = two_claims()
    before = ws.get("hypotheses")
    assert "error" in remote_claim(ws)
    assert ws.get("hypotheses") == before
    # its own claim on the size pair is revised under the same id, nothing added
    revised = agent_claim(ws)
    hypotheses = ws.get("hypotheses")
    assert revised["id"] == "H2" and len(hypotheses) == 2
    assert hypotheses[0] == before[0]


def _remote_card(card_id: str, direction: str) -> Card:
    return Card(
        card_id=card_id,
        record_id=f"r-{card_id}",
        effects=[
            Effect(
                exposure="remote",
                outcome="satisfaction",
                measure="correlation",
                direction=direction,  # type: ignore[arg-type]
                quote="r",
            )
        ],
    )


def _attach(ws: Workspace, cards: list[dict[str, str]]) -> dict[str, Any]:
    tool = next(ht.tool for ht in student_tools() if ht.tool.name == "attach_evidence")
    with bound_workspace(ws):
        return tool.run(None, tool.args.model_validate({"hypothesis_id": "H1", "cards": cards}))


def test_the_students_hypothesis_cites_no_card_until_the_agent_attaches_each_in_its_role():
    own, against = _remote_card("c2", "positive"), _remote_card("c3", "negative")
    appraised = [
        *APPRAISALS,
        *(
            Appraisal(
                card_id=c,
                design=Design.cohort,
                risk_of_bias="low",
                population_match=True,
                reason="x",
            )
            for c in ("c2", "c3")
        ),
    ]
    ws = workspace()
    ws.put("cards", [c.model_dump(mode="json") for c in [*CARDS, own, against]], Actor.code)
    built = build_map(PROTOCOL, [*CARDS, own, against], appraised, SNAPSHOT)
    ws.put("appraisals", [a.model_dump(mode="json") for a in appraised], Actor.code)
    ws.put("evidence_map", built.model_dump(mode="json"), Actor.code)
    stated(ws)
    [h] = ws.get("hypotheses")
    # the cell holds both cards; the decision is the only source of the claim
    assert h["card_ids"] == []
    assert h["evidence_trail"][0]["card_ids"] == []
    assert h["evidence_trail"][0]["source"] == "stated by the researcher"
    assert h["evidence_trail"][0]["direction"] == "> 0"
    # a card that points the other way is not support (the refusal changes nothing)
    refused = _attach(ws, [{"card_id": "c3", "role": "support", "reason": "it is in the cell"}])
    assert "contrast" in refused["error"] and ws.get("hypotheses")[0]["card_ids"] == []
    # positive control: the same card as contrast, and the supporting card, are attached
    done = _attach(
        ws,
        [
            {"card_id": "c3", "role": "contrast", "reason": "negative correlation, cohort"},
            {"card_id": "c2", "role": "support", "reason": "positive correlation, cohort"},
        ],
    )
    assert [(c["card_id"], c["role"], c["direction"]) for c in done["attached"]] == [
        ("c3", "contrast", "negative"),
        ("c2", "support", "positive"),
    ]
    kept = ws.get("hypotheses")[0]
    assert kept["card_ids"] == ["c3", "c2"] and kept["prediction"] == "> 0"
    assert kept["evidence_trail"][-1]["cards"][0]["design"] == "cohort"
    bare = workspace()  # control: a cell that holds no card gives the claim none
    stated(bare)
    assert bare.get("hypotheses")[0]["card_ids"] == []


def test_the_hand_off_carries_the_origin_student():
    ws = two_claims()
    select(ws, ["H2"], "H1")
    entry = build_hypothesis_set(ws).hypotheses[0]  # type: ignore[union-attr]
    assert entry.origin is Origin.student and entry.primary and entry.id == "H1"
    artifact = build_hypotheses(ws).hypotheses
    assert [h.origin for h in artifact] == ["student", "literature"]


def test_a_claim_the_review_proposed_and_the_student_approved_is_not_handed_over_as_theirs():
    ws = workspace()
    ws.put(KEY, {"status": "stated", **CLAIM, "proposed_by": "agent"}, Actor.user, answer=GATE)
    name, _ = claim_call(ws)  # type: ignore[misc]
    tool = next(ht.tool for ht in student_tools() if ht.tool.name == name)
    with bound_workspace(ws):
        tool.run(None, tool.args())  # type: ignore[arg-type]
    agent_claim(ws)
    # the researcher's approval keeps it in the set, but its origin is the agent's
    assert "error" not in select(ws, ["H2"], "H1", [])
    [first, *_] = build_hypothesis_set(ws).hypotheses  # type: ignore[union-attr]
    assert first.id == "H1" and first.origin is Origin.model and first.primary


def test_the_columns_of_a_case_claim_are_mapped_and_the_claim_keeps_the_students_words():
    from logos_hypothesis import entry

    ws = workspace()
    ws.put(
        entry.ENTRY,
        {"kind": "test", "problem": "Remote staff are happier.", "intent": "t"},
        Actor.code,
    )
    tools = {ht.tool.name: ht.tool for ht in entry.tools()}
    with bound_workspace(ws):
        tools[entry.RECORD_TOOL].run(None, tools[entry.RECORD_TOOL].args())  # type: ignore[arg-type]
        result = tools[entry.MAP_TOOL].run(
            None,
            entry.MapColumnsArgs(  # type: ignore[arg-type]
                exposure="RemoteWork",
                outcome="JobSat",
                direction="> 0",
                direction_reason='"happier" predicts higher satisfaction than office staff',
            ),
        )
    assert "error" not in result, result
    [h1] = [h for h in ws.get("hypotheses") if h["id"] == "H1"]
    assert h1["variables"]["exposure"] == ["RemoteWork"]
    assert h1["draft_estimand"]["student_quote"] == "Remote staff are happier."
    handed = build_hypothesis_set(ws)
    assert handed is not None
    assert [(d.value, d.by) for d in handed.decisions if d.kind == DIRECTION] == [("> 0", "agent")]
