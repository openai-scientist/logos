"""Who decides, who does it and when it is done (``decisions``): each kind of item declared once;
the agent applies an item of the researcher provisionally and the researcher confirms or changes
it; the system applies a kind's default when it is handed over; a phase is done when every item
has an outcome; what a phase moved past leaves open is a limitation derived each time, gone once
the item has an outcome."""

import pytest

from logos_data import decisions, handoff
from logos_data.cleaning import Cleaning
from logos_data.dictionary import propose_meaning
from logos_data.objects import Finding, Look, Step
from logos_data.record import MemoryRecord
from logos_data.study import check
from tests.bank_like import bank_like, checked_bank
from tests.test_phases import _fresh

P = decisions.PROVISIONAL_BY


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    return checked_bank(tmp_path_factory.mktemp("bank"), bank_like(n=400))


def _item(cleaning, item_id, known=None):
    return next(i for i in decisions.items(cleaning, known) if i["id"] == item_id)


def test_every_kind_says_who_proposes_decides_and_does_and_its_default():
    roles = {"researcher", "agent", "system", "critic"}
    for key, kind in decisions.DECISIONS.items():
        assert kind.phase is None or kind.phase in decisions.ORDER, key
        assert kind.decider in roles and kind.executor in roles and set(kind.proposer) <= roles
        assert kind.text and kind.arises
    # only the seal and the publication wait for a click; the outcome has no default
    assert {k for k, v in decisions.DECISIONS.items() if v.click} == {"seal", "publish"}
    assert decisions.DECISIONS["outcome"].default is None
    assert "forbidden" in decisions.DECISIONS["timing"].default
    assert set(decisions.ASKED) == {"data_version", "outcome", "timing", "prediction"}


def test_the_agents_outcome_is_provisional_until_confirmed_and_lowers_the_readiness(bank):
    cleaning = _fresh(bank)
    cleaning.change_outcome("y", P, provisional=True)
    item = _item(cleaning, "outcome")
    assert item["state"] == "provisional" and item["value"] == "y"
    found = handoff.carried(cleaning)
    mine = [x for x in found if x["item"] == "outcome"]
    assert mine and mine[0]["kind"] == decisions.UNCONFIRMED and mine[0]["lowers"]
    ready = handoff.readiness(cleaning, cleaning.head())
    analysis = next(x for x in ready["levels"] if x["level"] == "analysis")
    assert {c["name"]: c["holds"] for c in analysis["conditions"]}["decisions_confirmed"] is False
    # the researcher confirms it as it is: decided, and the limitation goes away
    decisions.note(cleaning, "outcome", "confirmed", "yes", "ana", applied="y")
    assert _item(cleaning, "outcome")["state"] == "decided"
    assert not [x for x in handoff.carried(cleaning) if x["item"] == "outcome"]


def test_the_outcome_changes_to_another_column_or_to_none(bank):
    cleaning = _fresh(bank)
    cleaning.change_outcome("previous", "ana")
    assert cleaning.outcome == "previous"
    assert Cleaning(cleaning.record, cleaning.version).outcome == "previous"
    cleaning.change_outcome(None, "ana")
    again = Cleaning(cleaning.record, cleaning.version)
    assert again.outcome is None and again.declared()
    assert _item(again, "outcome")["state"] == "not_applicable"
    # back to the first: a new declaration, though one like it was made before
    again.change_outcome("y", "ana")
    assert Cleaning(again.record, again.version).outcome == "y"
    outcomes = [c for c in handoff.constraints(again) if c["kind"] == "outcome"]
    assert [c["columns"] for c in outcomes] == [["y"]]


def test_a_timing_applied_provisionally_is_the_safe_side_and_can_be_confirmed(bank):
    cleaning = _fresh(bank)
    handoff.answer_timing(cleaning, "duration", False, "no quote: proposed known before", P)
    item = _item(cleaning, "timing:duration")
    assert item["state"] == "provisional" and item["value"] is False
    assert "duration" in handoff.forbidden(cleaning)
    handoff.answer_timing(cleaning, "duration", True, "the researcher said so", "ana")
    assert _item(cleaning, "timing:duration")["state"] == "decided"
    # a column with no signal gives no item
    assert not any(i["id"] == "timing:age" for i in decisions.items(cleaning))


def test_a_rejected_finding_never_blocks_the_diagnosis(bank):
    cleaning = _fresh(bank)
    record = cleaning.record
    problem = next(i for i in decisions.items(cleaning) if i["kind"] == "classify")
    finding = cleaning.finding(problem["finding"])
    record.append(finding.model_copy(update={
        "id": "", "source": "rejected", "reason": "ana: no", "version": finding.version + 1,
        "based_on": [*finding.based_on, finding.id],
    }))  # fmt: skip
    after = [
        i for i in decisions.items(cleaning)
        if i["kind"] == "classify" and finding.id in cleaning.finding(i["finding"]).based_on
    ]  # fmt: skip
    assert after and after[0]["state"] == "not_applicable"


def test_classifying_every_problem_empties_the_diagnosis_with_no_researcher(bank):
    cleaning = _fresh(bank)
    for i in decisions.items(cleaning):
        if i["kind"] == "classify" and i["state"] == "open":
            cleaning.classify(i["finding"], "signal", "the run shows it", "agent:assistant")
    assert decisions.done(decisions.items(cleaning), "diagnose")


def _error_with_step(cleaning, reviewer, state):
    item = next(i for i in decisions.items(cleaning) if i["kind"] == "classify")
    made = cleaning.classify(item["finding"], "error", "a code", "agent:assistant")
    step = Step(
        kind="clip", step_class="value", columns=["campaign"], params={"upper": 6},
        findings=[made.id], reason="cap", proposed_by="agent:assistant", state=state,
        reviewer=reviewer,
    )  # fmt: skip
    return made, step


def test_a_step_handed_to_the_system_answers_its_error_one_rejected_reopens_it(bank):
    base = _fresh(bank)
    made, step = _error_with_step(base, decisions.DELEGATED_BY, "rejected")
    handed = Cleaning(base.record, base.version, steps=[step.model_dump()])
    assert _item(handed, f"step:{step.id}")["state"] == "delegated"
    assert _item(handed, f"answer:{made.id}")["state"] == "not_applicable"
    refused = step.model_copy(update={"reviewer": "ana"})
    by_person = Cleaning(base.record, base.version, steps=[refused.model_dump()])
    assert _item(by_person, f"answer:{made.id}")["state"] == "open"
    applied = step.model_copy(update={"reviewer": P, "state": "approved"})
    tentative = Cleaning(base.record, base.version, steps=[applied.model_dump()])
    assert _item(tentative, f"step:{step.id}")["state"] == "provisional"
    # the agent says no step is needed: the error is answered
    decisions.note(base, f"answer:{made.id}", "not_applicable", "kept as it is", "agent:a")
    assert _item(base, f"answer:{made.id}")["state"] == "not_applicable"


def test_carried_limitations_are_derived_once_and_go_away_when_decided(bank):
    cleaning = _fresh(bank)
    handoff.change_phase(cleaning, "survey", by="ana", summary="on")
    handoff.change_phase(cleaning, "diagnose", by="ana", summary="on")
    first = handoff.carried(cleaning)
    meanings = [x for x in first if x["item"].startswith("meaning:")]
    assert meanings and len({x["item"] for x in first}) == len(first)  # no duplicate
    assert all(x["kind"] == decisions.UNMET for x in meanings)
    propose_meaning(cleaning, column="age", meaning="age in years", role="measure", by="a")
    unmet = {x["item"] for x in handoff.carried(cleaning) if x["kind"] == decisions.UNMET}
    assert "meaning:age" not in unmet
    # an item that arises later belongs to its phase and shows in the current list
    record = cleaning.record
    record.append(Finding(
        check="agent:late", check_version="agent", kind="outlier", columns=["campaign"],
        source="agent", based_on=[cleaning.version.id],
    ))  # fmt: skip
    phases = handoff.progress(cleaning)
    now = next(p for p in phases if p["current"])
    assert now["key"] == "diagnose"
    late = [i for i in now["todo"] if i["kind"] == "classify"]
    assert late and phases[4]["state"] != "done"


def test_the_exploration_is_not_done_after_a_look_with_no_prediction(bank):
    cleaning = _fresh(bank)
    assert _item(cleaning, "prediction")["state"] == "provisional"
    cleaning.record.append(Look(
        check="eda_outcome", columns=["y"], seal=cleaning.seal.id, rows_read=1, rows_digest="x",
        comparisons=1, sequence=99,
    ))  # fmt: skip
    assert _item(cleaning, "prediction")["state"] == "open"
    assert not decisions.done(decisions.items(cleaning), "explore")


def test_the_seal_handed_over_follows_the_roles_and_is_never_none(bank):
    cleaning = _fresh(bank)
    assert decisions.seal_default(cleaning)["method"] == "random"
    propose_meaning(cleaning, column="job", meaning="the client", role="unit", by="a")
    found = decisions.seal_default(cleaning)
    assert found["method"] == "by_group" and found["columns"] == ["job"]
    assert found["roles"] == {"job": "unit"}


def test_a_workspace_opened_without_a_seal_needs_none(tmp_path):
    path = tmp_path / "t.csv"
    bank_like(n=200).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes", allow_unsealed=True)
    version = next(iter(record.items(__import__("logos_data.objects").objects.DatasetVersion)))
    cleaning = Cleaning(record, version)
    assert _item(cleaning, "seal")["state"] == "open"
    known = decisions.Known(unsealed=True)
    assert _item(cleaning, "seal", known)["state"] == "not_applicable"


def test_data_with_no_outcome_carries_nothing_of_an_outcome(tmp_path):
    path = tmp_path / "t.csv"
    bank_like(n=200).drop(columns=["y"]).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, seal_text="random:0.2")
    from logos_data.objects import DatasetVersion

    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    cleaning.declare_no_outcome(by="ana")
    for to in ("understand", "survey", "diagnose", "treat", "explore", "verify", "handoff"):
        handoff.change_phase(cleaning, to, by="ana", summary="on")
    kinds = {x["item"].split(":")[0] for x in handoff.carried(cleaning)}
    assert not kinds & {"outcome", "prediction", "outcome_look", "timing"}
    # nothing to treat: no error, no step, no limitation of the treatment
    assert not [x for x in handoff.carried(cleaning) if x["phase"] == "treat"]


def test_with_no_answer_every_phase_ends_on_provisional_outcomes(bank):
    """The agent works, the researcher answers nothing: understand to explore are done on
    provisional outcomes, each one a limitation "not confirmed" in the handoff."""
    cleaning = _fresh(bank)
    for column in [str(c) for c in cleaning.frame.columns]:
        propose_meaning(cleaning, column=column, meaning="m", role="measure", by="agent:a")
    from logos_data.dictionary import declare_one_row_per_case

    declare_one_row_per_case(cleaning, "agent:a")
    from logos_data.context import settle_context

    settle_context(
        cleaning.record, by="agent:a", domain="marketing", certainty="uncertain",
        evidence=[{"ref": "column:age"}], alternatives=[], datasheet={},
    )  # fmt: skip
    cleaning.change_outcome("y", P, provisional=True)
    for i in decisions.items(cleaning):
        if i["kind"] == "classify" and i["state"] == "open":
            cleaning.classify(i["finding"], "signal", "read", "agent:a")
    found = decisions.items(cleaning)
    for phase in ("intake", "understand", "survey", "diagnose", "treat", "explore"):
        assert decisions.done(found, phase), phase
    document = handoff.handoff(cleaning)
    assert document["schema_version"] == "1.3" and not handoff.schema_errors(document)
    unconfirmed = [d for d in document["decisions"] if d["state"] == "provisional"]
    assert {d["id"] for d in unconfirmed} >= {"outcome", "prediction"}
    assert all("not confirmed" in (d["limitation"] or "") for d in unconfirmed)


def test_with_no_answer_the_nine_phases_carry_each_provisional_item_once(bank):
    """Through the nine phases with no word of the researcher: no phase moved past leaves an
    item open (the agent settled each provisionally), and each provisional item is carried
    once as "not confirmed", as many times as the phases are walked."""
    cleaning = _fresh(bank)
    for column in [str(c) for c in cleaning.frame.columns]:
        propose_meaning(cleaning, column=column, meaning="m", role="measure", by="agent:a")
    from logos_data.context import settle_context
    from logos_data.dictionary import declare_one_row_per_case

    declare_one_row_per_case(cleaning, "agent:a")
    settle_context(
        cleaning.record, by="agent:a", domain="marketing", certainty="uncertain",
        evidence=[{"ref": "column:age"}], alternatives=[], datasheet={},
    )  # fmt: skip
    cleaning.change_outcome("y", P, provisional=True)
    for i in decisions.items(cleaning):
        if i["kind"] == "classify" and i["state"] == "open":
            cleaning.classify(i["finding"], "signal", "read", "agent:a")
    for _ in range(2):  # walked twice: nothing doubles
        for to in ("understand", "survey", "diagnose", "treat", "explore", "verify", "handoff"):
            handoff.change_phase(cleaning, to, by="ana", summary="on")
        carried = handoff.carried(cleaning)
        handoff.change_phase(cleaning, "intake", by="ana", summary="again", reason="redo")
    passed = ("intake", "understand", "survey", "diagnose", "treat", "explore")
    assert not [x for x in carried if x["kind"] == decisions.UNMET and x["phase"] in passed]
    unconfirmed = [x["item"] for x in carried if x["kind"] == decisions.UNCONFIRMED]
    provisional = {i["id"] for i in decisions.items(cleaning) if i["state"] == "provisional"}
    assert sorted(unconfirmed) == sorted(provisional) and {"outcome", "prediction"} <= provisional


def test_clean_data_with_no_outcome_goes_through_the_treatment_with_no_limitation(tmp_path):
    """Clean synthetic data (no code, no gap, no copy) and no outcome: nothing to treat, the
    treatment is done with no step, and nothing of the treatment or of an outcome is carried."""
    import numpy as np
    import pandas as pd

    from logos_data.objects import DatasetVersion

    rng = np.random.default_rng(3)
    n = 240
    frame = pd.DataFrame(
        {"site": rng.choice(["north", "south", "east"], n),
         "height": rng.normal(170, 8, n).round(1),
         "weight": rng.normal(70, 9, n).round(1), "visits": rng.poisson(4, n)}
    )  # fmt: skip
    path = tmp_path / "clean.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, seal_text="random:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    cleaning.declare_no_outcome(by="ana")
    for i in decisions.items(cleaning):  # what the checks raise, read as signals
        if i["kind"] == "classify" and i["state"] == "open":
            cleaning.classify(i["finding"], "signal", "read", "agent:a")
    for to in ("understand", "survey", "diagnose", "treat", "explore", "verify", "handoff"):
        handoff.change_phase(cleaning, to, by="ana", summary="on")
    found = decisions.items(cleaning)
    assert decisions.done(found, "treat")
    assert not [i for i in found if i["kind"] == "step"]
    carried = handoff.carried(cleaning)
    assert not [x for x in carried if x["phase"] in ("diagnose", "treat")]
    kinds = {x["item"].split(":")[0] for x in carried}
    assert not kinds & {"outcome", "prediction", "outcome_look", "timing"}
