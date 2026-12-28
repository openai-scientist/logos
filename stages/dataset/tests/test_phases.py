"""The current phase is a recorded fact: the phase of the last ``PhaseEntered``, else the choice of
data, then the intake once there is a data version. The phases are best done in order: a change
forward goes to the next phase once the minimum holds, and writes a summary of the phase left
and the phase entered; each condition past the minimum not met becomes a limitation that reaches
the handoff; going back needs a reason. Nothing moves by itself."""

import pytest

from logos_data import phase_plan
from logos_data.objects import PhaseEntered, PhaseSummary
from logos_dataset import handoff, phases
from logos_dataset.cleaning import Cleaning
from logos_dataset.explore import Exploration
from logos_dataset.runs import add_run
from tests.bank_like import bank_like, checked_bank
from tests.phasing import change, move, progress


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
    phases = progress(None)
    assert [p["key"] for p in phases] == [k for k, _ in handoff.PHASES]
    assert _current(phases)["key"] == "choose"
    assert all(p["value"] and p["exit"] for p in phases)
    assert {p["state"] for p in phases[1:]} == {"not_started"}


def test_with_a_data_version_it_is_in_the_intake_and_each_phase_has_goal_and_exit(bank):
    phases = progress(_fresh(bank))
    assert len(phases) == 9 and _current(phases)["key"] == "intake"
    for phase in phases:
        assert phase["value"] == handoff.GOALS[phase["key"]]
        assert [c["key"] for c in phase["exit"]] == [k for k, _ in handoff.EXITS[phase["key"]]]
        done = all(c["met"] for c in phase["exit"])
        assert (phase["state"] == "done") is done
        assert all(c["state"] in phase_plan.STATES and c["why"] for c in phase["exit"])
        assert phase["decision"] in ("complete", "open", "blocked")
    understand = next(p for p in phases if p["key"] == "understand")
    states = {c["key"]: c["state"] for c in understand["exit"]}
    # the outcome is named by the check; no column has a meaning yet, no unit, no context:
    # each is "unknown", never a pass for lack of evidence
    assert states == {
        "columns_read": "unknown",
        "unit_settled": "unknown",
        "context_settled": "unknown",
        "timing_read": "na",  # no document times a column yet
        "outcome_decided": "pass",
    }
    survey = next(p for p in phases if p["key"] == "survey")
    assert {c["key"]: c["state"] for c in survey["exit"]}["checks_ran"] == "pass"


def test_a_move_forward_says_what_it_leaves_open(bank):
    cleaning = _fresh(bank)
    passed_over = change(cleaning, "diagnose")
    assert list(passed_over["over"]) == ["understand", "survey"]
    assert "10 columns have no meaning yet" in str(passed_over["carried_over"])
    done, entered, limits = move(
        cleaning, "understand", by="agent:assistant", summary="Read the table and the seal."
    )
    assert entered.phase == "understand" and entered.from_phase == "intake" and entered.number == 1
    assert done.phase == "intake" and done.text == "Read the table and the seal."
    assert done.counts == {"sealed": True} and limits == []
    assert _current(progress(cleaning))["key"] == "understand"
    # no column has a meaning yet: the move holds nobody back and says so, with each state's why
    left = change(cleaning, "survey")
    assert left["ready"] is False and "10 columns have no meaning yet" in str(left["carried"])


def test_a_condition_past_the_minimum_left_open_becomes_a_limitation(bank):
    cleaning = _fresh(bank)
    done = PhaseSummary(
        plan="data",
        phase="understand",
        text="Understood.",
        by="ana",
        number=1,
        open=[],
        counts={},
        carried=["Understand: the context is settled (unknown: no data context)"],
    )
    entered = PhaseEntered(plan="data", phase="survey", from_phase="understand", by="ana",
                           number=1, based_on=[done.id])  # fmt: skip
    (limit,) = phases.carry(cleaning, done, entered)
    assert limit.kind == handoff.PHASE_EXIT
    assert limit.text.endswith("(not met when the study moved to Survey)")
    assert limit.id in {x.id for x in cleaning.limitations()}


def test_an_unchecked_pattern_is_carried_and_never_holds_the_study(bank):
    cleaning = _fresh(bank)
    run = add_run(
        cleaning.record, command="c", image="img", status="ok", version_id=cleaning.version.id,
        output={"p_value": 0.01},
    )  # fmt: skip
    pattern = Exploration(cleaning).add_pattern(
        description="a pattern", run=run.id, columns=["age"], size=3, by="agent:x"
    )
    move(cleaning, "explore", by="ana", summary="To the exploration.")
    after = phases.PLAN.keys[phases.PLAN.keys.index("explore") + 1]
    _, entered, limits = move(cleaning, after, by="ana", summary="On.")
    assert entered.phase == after
    (limit,) = [x for x in limits if pattern.id in x.text and "against chance" in x.text]
    assert limit.kind == handoff.PHASE_EXIT


def test_going_back_needs_a_reason_and_records_it(bank):
    cleaning = _fresh(bank)
    move(cleaning, "understand", by="ana", summary="Read it.")
    with pytest.raises(ValueError, match="needs a reason"):
        move(cleaning, "intake", by="ana", summary="Back.")
    assert _current(progress(cleaning))["key"] == "understand"
    _, entered, limits = move(
        cleaning, "intake", by="ana", summary="Back.", reason="the seal must change"
    )
    assert entered.reason == "the seal must change" and entered.from_phase == "understand"
    assert limits == []
    assert [e.phase for e in cleaning.record.items(PhaseEntered)] == ["understand", "intake"]


def test_a_change_needs_a_known_other_phase_and_a_summary(bank):
    cleaning = _fresh(bank)
    with pytest.raises(ValueError, match="no phase"):
        move(cleaning, "nowhere", by="ana", summary="x")
    with pytest.raises(ValueError, match="already"):
        move(cleaning, "intake", by="ana", summary="x")
    with pytest.raises(ValueError, match="summary"):
        move(cleaning, "survey", by="ana", summary="  ")


def test_every_seed_skill_names_the_phases_it_serves():
    from logos_agent import parse_skill

    from logos_dataset.findings import READINGS, SKILLS

    keys = {k for k, _ in handoff.PHASES}
    seeds = {p.stem: parse_skill(p.read_text(encoding="utf-8")) for p in SKILLS.glob("*.md")}
    assert seeds and all(s.phases and set(s.phases) <= keys for s in seeds.values())
    # every finding with several readings points to a Skill that exists
    assert READINGS and {skill for _, skill in READINGS.values()} <= seeds.keys()
    assert seeds["dataset-context"].phases == ("understand",)
    assert set(seeds["leakage-and-timing"].phases) == {"understand", "diagnose", "treat", "explore"}
    assert set(seeds["codes-and-zeros"].phases) == {"survey", "diagnose"}


def test_data_with_no_outcome_goes_through_understanding_and_exploration_unforced(tmp_path):
    """A study with no outcome (a description, a search for groups) is not short of anything:
    declaring none settles the understanding, and a pattern recorded from a run is the
    exploration."""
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
    understand = next(p for p in progress(cleaning) if p["key"] == "understand")
    assert {c["key"]: c["met"] for c in understand["exit"]}["outcome_decided"] is True
    explore = next(p for p in progress(cleaning) if p["key"] == "explore")
    assert explore["exit"][0]["met"] is False
    run = add_run(
        record, command="python3 groups.py", image="img", status="ok",
        version_id=cleaning.version.id, output={"groups": 3},
    )  # fmt: skip
    Exploration(cleaning).add_pattern(
        description="three groups of clients", run=run.id, columns=["age"], size=200, by="a:x"
    )
    explore = next(p for p in progress(cleaning) if p["key"] == "explore")
    assert explore["exit"][0]["met"] is True and explore["patterns"] == 1


def test_a_unit_nobody_can_establish_settles_the_understanding_as_a_limitation(bank):
    """When the sources do not say what one row is, and the researcher does not know, the
    understanding is not stuck: the unit is settled as not known and carried to the handoff."""
    from logos_dataset.dictionary import UNIT_UNKNOWN, declare_unit_unknown

    cleaning = _fresh(bank)
    understand = next(p for p in progress(cleaning) if p["key"] == "understand")
    assert {c["key"]: c["state"] for c in understand["exit"]}["unit_settled"] == "unknown"
    declare_unit_unknown(cleaning, "no client id and the codebook does not say")
    understand = next(p for p in progress(cleaning) if p["key"] == "understand")
    unit = next(c for c in understand["exit"] if c["key"] == "unit_settled")
    assert unit["state"] == "pass" and "limitation" in unit["why"]
    (limit,) = [x for x in cleaning.limitations() if x.kind == UNIT_UNKNOWN]
    assert "rows may repeat one case" in limit.text


def test_rows_in_time_order_are_kept_in_order_and_a_random_seal_says_it_mixes_periods(tmp_path):
    from logos_data.objects import Constraint, DatasetVersion
    from logos_data.record import MemoryRecord
    from logos_dataset.dictionary import declare_time_order
    from logos_dataset.seal import SEAL_MIXES_PERIODS
    from logos_dataset.study import check

    path = tmp_path / "bank.csv"
    bank_like(n=300).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes", seal_text="random:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    declare_time_order(cleaning, "the codebook says the rows are ordered by date", "agent:a")
    kept = [c for c in record.items(Constraint) if c.kind == "keep_row_order"]
    assert kept and kept[0].value["reason"].startswith("the codebook")
    assert any(x.kind == SEAL_MIXES_PERIODS for x in cleaning.limitations())
    assert any(c["kind"] == "keep_row_order" for c in handoff.constraints(cleaning))


def test_the_source_of_the_time_order_is_handed_on_when_the_seal_kept_the_order_first(tmp_path):
    from logos_data.objects import DatasetVersion
    from logos_data.record import MemoryRecord
    from logos_dataset.dictionary import declare_time_order
    from logos_dataset.study import check

    path = tmp_path / "bank.csv"
    bank_like(n=300).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    passage = {"ref": "doc", "quote": "ordered by date"}
    for _ in range(2):  # settled twice, it is one constraint
        declare_time_order(cleaning, "the codebook", "agent:a", [passage])
    (kept,) = [c for c in handoff.constraints(cleaning) if c["kind"] == "keep_row_order"]
    assert kept["value"]["evidence"] == [passage]
