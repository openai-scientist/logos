"""Which hypotheses may be tested: a basis (a chosen gap, the question, a theory) checked by code,
a map position that is a label and never a reason to drop, and testability read from the
dictionary of the table."""

from typing import Any

from logos_contract.handoff import ContributionType, HypothesisEntry, MapLabel, Origin
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import gaps
from logos_hypothesis.evidence.models import Card, Concept, Effect, GapType, MapCell, Peco, Protocol
from logos_hypothesis.handoff import build_hypothesis_set
from logos_hypothesis.hypotheses import (
    SELECT_SET,
    ProposeArgs,
    SelectArgs,
    _select_set,
    map_label,
    record_hypothesis,
    select_guard,
)

CARD = "card-p-0123456789ab"
PROTOCOL = Protocol(
    version=1,
    question="Does rehabilitation intensity relate to recovery and readmission after a stroke?",
    peco=Peco(population="patients", exposure="intensity", comparator="low", outcome="recovery"),
    exposures=[Concept(key="intensity", label="Rehab intensity", columns=["RehabIntensity"])],
    outcomes=[
        Concept(key="recovery", label="Recovery", columns=["Recovery"]),
        Concept(key="readmitted", label="Readmitted", columns=["Readmitted"]),
    ],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["rehabilitation intensity recovery"],
    locked=True,
)
DICTIONARY = [
    {"column": "PatientId", "type": "numeric", "role": "key"},
    {"column": "RehabIntensity", "type": "numeric", "role": "exposure"},
    {"column": "Recovery", "type": "numeric", "role": "outcome"},
    {"column": "Readmitted", "type": "boolean", "role": "outcome"},
    {"column": "Age", "type": "numeric", "role": "other"},
    {"column": "AdmitDate", "type": "date", "role": "other"},
]
# The question names readmission as an outcome; the researcher chose only the recovery gap.
QUESTION_MAP = [
    {"kind": "outcome", "column": "Readmitted", "requirement": "readmission", "coverage": "exact"},
]


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


def _cell(outcome: str, studies: int = 1, conflicting: bool = False) -> dict[str, Any]:
    return MapCell(
        exposure="intensity",
        outcome=outcome,
        card_ids=[CARD] if studies else [],
        study_count=studies,
        testable=True,
        gaps=[GapType.conflicting] if conflicting else [],
    ).model_dump(mode="json")


def workspace(findings: list[dict[str, Any]] | None = None) -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    snapshot = {
        "id": "snap",
        "version": 1,
        "fitness": "fit",
        "dictionary": DICTIONARY,
        "question_map": QUESTION_MAP,
        "findings": findings or [],
    }
    ws.put("snapshot", snapshot, Actor.code)
    effect = Effect(
        exposure="intensity",
        outcome="recovery",
        measure="correlation",
        direction="positive",
        quote="r",
    )
    ws.put(
        "cards",
        [Card(card_id=CARD, record_id="p-0123456789ab", effects=[effect]).model_dump(mode="json")],
        Actor.code,
    )
    ws.put("evidence_map", {"cells": [_cell("recovery"), _cell("readmitted", 0)]}, Actor.code)
    ws.put(
        gaps.SELECTED,
        {
            "ids": ["G1"],
            "cells": [{"exposure": "intensity", "outcome": "recovery"}],
            "confirmed": True,
            "by": "researcher",
        },
        Actor.user,
    )
    return ws


def proposal(
    outcome: str = "readmitted",
    column: str = "Readmitted",
    basis: str = "question",
    exposure: str = "intensity",
    exposure_column: str = "RehabIntensity",
    **over: Any,
) -> ProposeArgs:
    return ProposeArgs.model_validate(
        {
            "statement": "More intensive rehabilitation goes with a better result.",
            "claim_type": "association",
            "basis": basis,
            "exposure": exposure,
            "outcome": outcome,
            "card_ids": [],
            "variables": {"exposure": [exposure_column], "outcome": [column], "covariates": []},
            "draft_estimand": {
                "population": "patients",
                "exposure_contrast": "high versus low",
                "outcome": outcome,
                "summary_measure": "risk difference",
            },
            "prediction": "< 0",
            "falsify": {"text": "no difference", "zone": [0.0, None], "unit": "points"},
            "confounders": [{"name": "age", "card_ids": [CARD]}],
            **over,
        }
    )


# -- the live case: one chosen gap, the question names another outcome ---------------------------


def test_a_question_hypothesis_on_an_outcome_outside_the_chosen_gap_is_kept_and_selected():
    ws = workspace()
    with bound_workspace(ws):
        assert record_hypothesis(ws, proposal("recovery", "Recovery", "gap"))["id"] == "H1"
        # positive control: a set without the named outcome is sent back towards basis question
        refusal = select_guard(_select_action(), {"ids": ["H1"], "primary": "H1"})
        assert refusal and "basis question whose outcome column is Readmitted" in refusal
        assert record_hypothesis(ws, proposal())["id"] == "H2"
        args = {"ids": ["H1", "H2"], "primary": "H1"}
        assert select_guard(_select_action(), args) is None
        assert _select_set(None, SelectArgs.model_validate(args))["ok"]  # type: ignore[arg-type]
    stored = ws.get("hypotheses")[1]
    assert stored["basis"] == "question"
    entry = build_hypothesis_set(ws).hypotheses[1]
    assert (entry.basis, entry.map_label) == ("question", MapLabel.no_prior)


def test_the_same_hypothesis_with_basis_gap_is_refused_off_the_chosen_gap():
    ws = workspace()
    with bound_workspace(ws):
        refused = record_hypothesis(ws, proposal(basis="gap"))
    assert "is not a gap the researcher chose" in refused["error"]
    assert "basis question" in refused["error"]


def test_a_question_hypothesis_needs_a_column_the_question_names():
    ws = workspace()
    with bound_workspace(ws):
        refused = record_hypothesis(ws, proposal("recovery", "Recovery", "question"))
        assert "basis question needs an exposure or outcome column" in refused["error"]
        assert "id" in record_hypothesis(ws, proposal())  # control: the named outcome passes


def _select_action():
    from logos_contract.actions import ActionGroup, ActionType

    return ActionType(name=SELECT_SET, group=ActionGroup.object_drafting)


# -- theory: a mechanism and a falsification that names the columns -----------------------------

_THEORY_TEXT = "A difference in Recovery between high and low Age of zero or below refutes it"


def theory(basis: str = "theory", **over: Any) -> ProposeArgs:
    fields = {
        "mechanism": "Older patients heal more slowly, so recovery falls with age.",
        "falsify": {"text": _THEORY_TEXT, "zone": [0.0, None], "unit": "points"},
    }
    return proposal("recovery", "Recovery", basis, "age", "Age", **{**fields, **over})


def test_a_theory_hypothesis_without_a_mechanism_or_a_naming_falsification_is_refused():
    ws = workspace()
    with bound_workspace(ws):
        no_mechanism = record_hypothesis(ws, theory(mechanism=""))
        assert "basis theory needs a mechanism" in no_mechanism["error"]
        vague = {"text": "no difference refutes it", "zone": [0.0, None], "unit": "points"}
        unnamed = record_hypothesis(ws, theory(falsify=vague))
        assert "names the exposure and the outcome column" in unnamed["error"]
        stored = record_hypothesis(ws, theory())
    assert stored["id"] == "H1"
    h = ws.get("hypotheses")[0]
    assert (h["basis"], h["mechanism"]) == ("theory", theory().mechanism)
    # off the map: no cell was searched for the pair, so code labels it and keeps it
    assert map_label(ws, h) == MapLabel.unmapped
    assert h["contribution_type"] == ContributionType.search_limited.value


def test_a_pair_off_the_map_with_basis_gap_is_refused():
    ws = workspace()
    with bound_workspace(ws):
        refused = record_hypothesis(ws, theory(basis="gap"))
    assert "the evidence map has no cell age x recovery" in refused["error"]


# -- the map label ------------------------------------------------------------------------------


def test_the_map_label_is_computed_for_each_position_on_the_map():
    ws = workspace()
    ws.put(
        "evidence_map",
        {
            "cells": [
                _cell("recovery", 2),
                _cell("readmitted", 2, conflicting=True),
                _cell("mobility", 0),
            ]
        },
        Actor.code,
    )
    labels = [
        map_label(ws, {"exposure": "intensity", "outcome": o})
        for o in ("recovery", "readmitted", "mobility", "pain")
    ]
    assert labels == [
        MapLabel.supported_prior,
        MapLabel.contested,
        MapLabel.no_prior,
        MapLabel.unmapped,
    ]


# -- testability on the table ---------------------------------------------------------------------


def test_a_key_outcome_a_date_or_a_near_copy_is_refused_and_a_plain_pair_passes():
    ws = workspace()
    with bound_workspace(ws):
        key = record_hypothesis(ws, proposal(column="PatientId"))
        assert "outcome columns are keys" in key["error"]
        date = record_hypothesis(ws, proposal(exposure_column="AdmitDate", column="Readmitted"))
        assert "these columns are dates" in date["error"]
        # control: the same claim on usable columns
        assert "id" in record_hypothesis(ws, proposal())
    copied = workspace(
        [
            {
                "id": "f1",
                "check_id": "near_copy",
                "category": "plausibility",
                "columns": ["RehabIntensity", "Readmitted"],
            }
        ]
    )
    with bound_workspace(copied):
        near = record_hypothesis(copied, proposal())
    assert "move almost together" in near["error"]


# -- the wire -------------------------------------------------------------------------------------


def test_an_entry_without_the_new_fields_dumps_as_before():
    fields = {
        "statement": "s",
        "claim_key": "k",
        "claim_type": "association",
        "contribution_type": ContributionType.true_gap,
        "origin": Origin.literature,
        "primary": True,
    }
    old = HypothesisEntry(**fields).model_dump(mode="json")
    assert not {"basis", "map_label", "mechanism"} & set(old)
    new = HypothesisEntry(**fields, basis="theory", map_label="unmapped", mechanism="m")
    assert new.model_dump(mode="json")["basis"] == "theory"  # positive control
