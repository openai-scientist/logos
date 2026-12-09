"""The current phase is a recorded fact: the phase of the last ``PhaseEntered``, else the choice of
data, then the intake once there is a data version. A change writes a summary of the phase left
and the phase entered; going forward with exit conditions not met makes each a limitation that
reaches the handoff; going back needs a reason. Nothing moves by itself."""

import pytest

from logos_data.objects import PhaseEntered, PhaseSummary
from logos_dataset import handoff
from logos_dataset.cleaning import Cleaning, CleaningError
from tests.bank_like import bank_like, checked_bank


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    return checked_bank(tmp_path_factory.mktemp("bank"), bank_like(n=400))


def _fresh(bank) -> Cleaning:
    from logos_data.record import MemoryRecord

    record, version = bank
    copy = MemoryRecord()
    copy.lines, copy.raws, copy.tier1 = list(record.lines), record.raws, record.tier1
    return Cleaning(copy, version)


def _current(phases) -> dict:
    (now,) = [p for p in phases if p["current"]]
    return now


def test_a_new_workspace_is_choosing_its_data():
    phases = handoff.progress(None)
    assert [p["key"] for p in phases] == [k for k, _ in handoff.PHASES]
    assert _current(phases)["key"] == "choose"
    assert all(p["goal"] and p["exit"] for p in phases)
    assert {p["state"] for p in phases[1:]} == {"not_started"}


def test_with_a_data_version_it_is_in_the_intake_and_each_phase_has_goal_and_exit(bank):
    phases = handoff.progress(_fresh(bank))
    assert len(phases) == 9 and _current(phases)["key"] == "intake"
    for phase in phases:
        assert phase["goal"] == handoff.GOALS[phase["key"]]
        assert [c["key"] for c in phase["exit"]] == [k for k, _ in handoff.EXITS[phase["key"]]]
        done = all(c["met"] for c in phase["exit"])
        assert (phase["state"] == "done") is done
        assert all(c["state"] in handoff.CRITERION_STATES and c["why"] for c in phase["exit"])
        assert phase["decision"] in ("complete", "open", "blocked")
    understand = next(p for p in phases if p["key"] == "understand")
    states = {c["key"]: c["state"] for c in understand["exit"]}
    # the outcome is named by the check; no column has a meaning yet, no unit, no context:
    # each is "unknown", never a pass for lack of evidence
    assert states == {
        "columns_read": "unknown",
        "unit_settled": "unknown",
        "context_settled": "unknown",
        "outcome_decided": "pass",
    }
    survey = next(p for p in phases if p["key"] == "survey")
    assert {c["key"]: c["state"] for c in survey["exit"]}["checks_ran"] == "pass"


def test_moving_forward_records_the_summary_and_carries_unmet_conditions(bank):
    cleaning = _fresh(bank)
    done, entered, limits = handoff.change_phase(
        cleaning, "diagnose", by="agent:assistant", summary="Read the columns and the seal."
    )
    assert entered.phase == "diagnose" and entered.from_phase == "intake" and entered.number == 1
    assert done.phase == "intake" and done.text == "Read the columns and the seal."
    assert done.counts == {"sealed": True}
    assert _current(handoff.progress(cleaning))["key"] == "diagnose"
    # what the phases moved past left open is carried, each with its state and why
    texts = [x.text for x in limits]
    assert any("10 columns have no meaning yet" in t for t in texts)
    assert all("(unknown: " in t or "(fail: " in t for t in texts)
    assert not [t for t in texts if "the checks ran over the table" in t]
    # moving on past a treatment with nothing proposed carries its conditions as limitations
    _, _, limits = handoff.change_phase(cleaning, "explore", by="ana", summary="Classified.")
    texts = [x.text for x in limits]
    assert any("every problem finding is classified" in t for t in texts)
    assert all(x.kind == handoff.PHASE_EXIT for x in limits)
    assert {x.id for x in limits} <= {x.id for x in cleaning.limitations()}
    assert list(cleaning.record.items(PhaseSummary))[-1].open == [
        t.removesuffix(" (not met when the study moved to Khám phá)") for t in texts
    ]


def test_going_back_needs_a_reason_and_records_it(bank):
    cleaning = _fresh(bank)
    handoff.change_phase(cleaning, "survey", by="ana", summary="Understood.")
    with pytest.raises(CleaningError, match="needs a reason"):
        handoff.change_phase(cleaning, "understand", by="ana", summary="Back.")
    assert _current(handoff.progress(cleaning))["key"] == "survey"
    _, entered, limits = handoff.change_phase(
        cleaning, "understand", by="ana", summary="Back.", reason="the codebook disagrees"
    )
    assert entered.reason == "the codebook disagrees" and entered.from_phase == "survey"
    assert limits == []
    assert [e.phase for e in cleaning.record.items(PhaseEntered)] == ["survey", "understand"]


def test_a_change_needs_a_known_other_phase_and_a_summary(bank):
    cleaning = _fresh(bank)
    with pytest.raises(CleaningError, match="no phase"):
        handoff.change_phase(cleaning, "nowhere", by="ana", summary="x")
    with pytest.raises(CleaningError, match="already"):
        handoff.change_phase(cleaning, "intake", by="ana", summary="x")
    with pytest.raises(CleaningError, match="summary"):
        handoff.change_phase(cleaning, "survey", by="ana", summary="  ")


def test_every_seed_skill_names_the_phases_it_serves():
    from logos_agent import parse_skill

    from logos_dataset.findings import SKILLS

    keys = {k for k, _ in handoff.PHASES}
    seeds = {p.stem: parse_skill(p.read_text(encoding="utf-8")) for p in SKILLS.glob("*.md")}
    assert seeds and all(s.phases and set(s.phases) <= keys for s in seeds.values())
    assert seeds["dataset-context"].phases == ("understand",)
    assert set(seeds["leakage-and-timing"].phases) == {"understand", "diagnose", "treat", "explore"}
    assert set(seeds["codes-and-zeros"].phases) == {"survey", "diagnose"}


def test_data_with_no_outcome_goes_through_understanding_and_exploration_unforced(tmp_path):
    """A study with no outcome (a description, a search for groups) is not short of anything:
    declaring none settles the understanding, and a pattern recorded from a run is the
    exploration. Moving on carries no "outcome is named" limitation."""
    from logos_data.objects import DatasetVersion
    from logos_data.record import MemoryRecord
    from logos_dataset.explore import Exploration
    from logos_dataset.runs import add_run
    from logos_dataset.study import check

    path = tmp_path / "people.csv"
    bank_like(n=200).drop(columns=["y"]).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, allow_unsealed=True)
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    cleaning.declare_no_outcome()
    understand = next(p for p in handoff.progress(cleaning) if p["key"] == "understand")
    assert {c["key"]: c["met"] for c in understand["exit"]}["outcome_decided"] is True
    explore = next(p for p in handoff.progress(cleaning) if p["key"] == "explore")
    assert explore["exit"][0]["met"] is False
    run = add_run(
        record, command="python3 groups.py", image="img", status="ok",
        version_id=cleaning.version.id, output={"groups": 3},
    )  # fmt: skip
    Exploration(cleaning).add_pattern(
        description="three groups of clients", run=run.id, columns=["age"], size=200, by="a:x"
    )
    explore = next(p for p in handoff.progress(cleaning) if p["key"] == "explore")
    assert explore["exit"][0]["met"] is True and explore["patterns"] == 1
    _, _, limits = handoff.change_phase(cleaning, "survey", by="ana", summary="Understood.")
    assert not [x for x in limits if "outcome" in x.text]
