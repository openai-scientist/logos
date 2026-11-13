"""The hypothesis stage orders columns only through a confirmed timeline, and reads the ceiling of
each pair from the dataset stage. A snapshot without a timeline orders nothing.

The snapshots are written by hand, so a test can also hold a confirmed tier, which the dataset
stage does not write yet."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.handoff_dataset import (
    FLOOR_CEILING,
    LEAKAGE_FLAG,
    NO_TIMELINE,
    RARE_EVENT,
    SCALE_SHIFT,
    UNIT_BREAK,
    Claim,
    ClaimEvidence,
    Timeline,
)
from logos_engine import StepError

from logos_hypothesis import column_logic, exposure_listing, time_order
from logos_hypothesis.engine import (
    SNAPSHOT_SCHEMA,
    SNAPSHOT_WITHOUT_SPLIT,
    _prelude_snapshot,
    build_harness,
)
from logos_hypothesis.hypotheses import _after_outcome, _column_risks
from logos_hypothesis.review import reviewed

_QUOTE = ClaimEvidence(quote="asked at the end of the survey", locator="codebook, page 2")
TIERS = ["background", "work", "result"]


def _confirmed(tier: str) -> Claim:
    return Claim(value=tier, source="codebook", status="confirmed", evidence=_QUOTE)


def _guessed(tier: str) -> Claim:
    return Claim(value=tier, source="model", status="proposed")


def _timeline(**columns: Claim) -> Timeline:
    return Timeline(tiers=TIERS, columns=columns)


VARIABLES = {"exposure": ["remote"], "outcome": ["pay"], "covariates": []}
#: A mark left in the dictionary says the exposure came after the outcome; it orders nothing.
GUESS = {"remote": {"column": "remote", "time_axis": "after"}, "pay": {"column": "pay"}}


def test_a_confirmed_order_refuses_an_exposure_after_its_outcome():
    timeline = _timeline(remote=_confirmed("result"), pay=_confirmed("work"))
    found = column_logic.refusals(VARIABLES, {}, timeline)
    assert any("measured after the outcome" in text for text in found)


def test_a_model_guess_on_the_timeline_refuses_nothing():
    timeline = _timeline(remote=_guessed("result"), pay=_confirmed("work"))
    assert column_logic.refusals(VARIABLES, GUESS, timeline) == []


def test_a_snapshot_without_a_timeline_orders_nothing_whatever_its_dictionary_says():
    assert Timeline.of_snapshot({}) is NO_TIMELINE
    assert column_logic.refusals(VARIABLES, GUESS) == []
    # positive control: the same claim on a confirmed order is refused
    settled = _timeline(remote=_confirmed("result"), pay=_confirmed("work"))
    assert column_logic.refusals(VARIABLES, GUESS, settled)


def test_a_covariate_is_refused_only_on_a_confirmed_order():
    h = {"variables": {"exposure": ["remote"], "outcome": ["pay"], "covariates": ["bonus"]}}
    dictionary = {"bonus": {"column": "bonus", "time_axis": "after"}}
    settled = _timeline(bonus=_confirmed("result"), pay=_confirmed("work"))
    open_order = _timeline(bonus=_guessed("result"), pay=_confirmed("work"))
    assert _after_outcome(h, dictionary, settled)
    assert not _after_outcome(h, dictionary, open_order)
    assert not _after_outcome(h, dictionary, NO_TIMELINE)


def _snapshot(timeline: Timeline | None) -> dict[str, Any]:
    return {
        "dictionary": [
            {"column": "remote", "role": "exposure"},
            {"column": "bonus", "role": "covariate", "time_axis": "after"},
            {"column": "pay", "role": "outcome"},
        ],
        **({"timeline": timeline.model_dump(mode="json")} if timeline else {}),
    }


def _state(snapshot: dict[str, Any], column: str) -> dict[str, str]:
    return {e["column"]: e for e in exposure_listing.build(snapshot, [], ["pay"])}[column]


def test_the_listing_leaves_a_column_out_only_on_a_confirmed_order():
    settled = _snapshot(_timeline(bonus=_confirmed("result"), pay=_confirmed("work")))
    guessed = _snapshot(_timeline(bonus=_guessed("result"), pay=_confirmed("work")))
    assert _state(settled, "bonus")["state"] == exposure_listing.LEFT_OUT
    assert _state(guessed, "bonus")["state"] == exposure_listing.CANDIDATE
    assert _state(_snapshot(None), "bonus")["state"] == exposure_listing.CANDIDATE


def test_a_model_reads_the_tier_and_its_status_and_not_the_time_axis():
    row = {"column": "bonus", "type": "numeric", "time_axis": "after", "role": "covariate"}
    fields = time_order.column_fields(row, _timeline(bonus=_guessed("result")))
    assert fields == {
        "column": "bonus",
        "type": "numeric",
        "role": "covariate",
        "time_tier": "result",
        "time_status": "proposed",
    }
    assert time_order.column_fields(row, NO_TIMELINE) == {
        "column": "bonus",
        "type": "numeric",
        "role": "covariate",
        "time_tier": None,
        "time_status": "unknown",
    }


def test_an_exposure_on_the_last_proposed_tier_is_a_risk_and_refuses_nothing():
    timeline = _timeline(remote=_guessed("result"))
    (found,) = time_order.time_risks(VARIABLES, timeline)
    assert found[0] == time_order.UNCONFIRMED_TIME and "remote" in found[1]
    assert found[0] in time_order.SHOWN_ONLY
    assert column_logic.refusals(VARIABLES, {}, timeline) == []


def test_an_exposure_proposed_later_than_its_outcome_is_a_risk():
    timeline = _timeline(remote=_guessed("work"), pay=_guessed("background"))
    assert time_order.time_risks(VARIABLES, timeline)


def test_an_exposure_proposed_before_its_outcome_is_no_risk():
    timeline = _timeline(remote=_guessed("background"), pay=_guessed("work"))
    assert time_order.time_risks(VARIABLES, timeline) == []


def test_a_confirmed_tier_and_no_tier_are_no_unconfirmed_risk():
    assert time_order.time_risks(VARIABLES, _timeline(remote=_confirmed("result"))) == []
    assert time_order.time_risks(VARIABLES, NO_TIMELINE) == []


def _pair(ceiling: str, timing: str = "ok", reason: str = "too few events") -> dict[str, Any]:
    ok = {"status": "ok", "reason": ""}
    return {
        "exposure": "remote",
        "outcome": "pay",
        "timing": {"status": timing, "reason": ""},
        "measurement": ok,
        "sample_strength": {"status": "limited", "reason": reason},
        "missing": ok,
        "positivity": ok,
        "cluster": ok,
        "generalisation": ok,
        "claim_ceiling": ceiling,
    }


def test_a_pair_that_can_only_be_described_is_a_risk_for_any_claim():
    found = time_order.ceiling_risks(VARIABLES, "association", [_pair("descriptive")])
    assert found[0][0] == time_order.CEILING
    assert "too few events" in found[0][1]


def test_a_causal_claim_on_a_settled_pair_held_at_an_association_is_a_risk():
    assert time_order.ceiling_risks(VARIABLES, "causal", [_pair("association")])


def test_a_pair_held_only_by_its_open_time_order_waits_for_the_design_question():
    pair = _pair("association", timing="unknown") | {
        "sample_strength": {"status": "ok", "reason": ""}
    }
    assert time_order.ceiling_risks(VARIABLES, "causal", [pair]) == []


def test_a_causal_claim_on_a_pair_held_also_by_another_limit_is_a_risk():
    pair = _pair("association", timing="unknown") | {
        "timing": {"status": "unknown", "reason": "the time order is not confirmed"}
    }
    (found,) = time_order.ceiling_risks(VARIABLES, "causal", [pair])
    assert found[0] == time_order.CEILING and "too few events" in found[1]
    assert "time order" not in found[1]  # an answer on timing cannot lift this limit


def test_the_reason_of_a_pair_that_can_only_be_described_is_not_its_time_order():
    pair = _pair("descriptive", timing="unknown") | {
        "timing": {"status": "unknown", "reason": "the time order is not confirmed"}
    }
    (found,) = time_order.ceiling_risks(VARIABLES, "causal", [pair])
    assert "too few events" in found[1] and "time order" not in found[1]


def test_another_pair_of_the_table_is_no_risk_of_this_claim():
    other = {**_pair("descriptive"), "exposure": "age"}
    assert time_order.ceiling_risks(VARIABLES, "association", [other]) == []


def test_a_pair_with_no_row_is_not_known_and_a_pair_with_a_row_is_no_such_risk():
    (found,) = time_order.unassessed_risks(VARIABLES, [{**_pair("association"), "exposure": "age"}])
    assert found[0] == time_order.UNASSESSED_PAIR and "not known" in found[1]
    assert time_order.unassessed_risks(VARIABLES, [_pair("association")]) == []


@pytest.mark.parametrize("snapshot", [{}, {"pair_fitness": []}])
def test_a_snapshot_with_no_pair_row_leaves_every_pair_of_the_claim_unknown(snapshot):
    kinds = [kind for kind, _ in time_order.table_risks(VARIABLES, "association", snapshot)]
    assert kinds == [time_order.UNASSESSED_PAIR]


def test_a_side_the_dataset_stage_limits_is_named_without_its_reason():
    reason = "only 37 events"
    assert reason in json.dumps(_pair("association", reason=reason))  # positive control
    (found,) = time_order.ceiling_risks(
        VARIABLES, "association", [_pair("association", reason=reason)]
    )
    assert found[0] == time_order.PAIR_LIMIT and "sample_strength" in found[1]
    assert "37" not in found[1]


def test_a_pair_already_held_by_its_ceiling_is_not_reported_twice():
    found = time_order.ceiling_risks(VARIABLES, "causal", [_pair("association")])
    assert [kind for kind, _ in found] == [time_order.CEILING]


@pytest.mark.parametrize(
    ("check", "column", "named"),
    [
        (FLOOR_CEILING, "pay", True),
        (RARE_EVENT, "remote", True),
        (UNIT_BREAK, "pay", True),
        (SCALE_SHIFT, "pay", True),
        (FLOOR_CEILING, "age", False),
        ("zero_inflation", "pay", False),
    ],
)
def test_a_measured_finding_on_a_named_column_is_a_risk_without_its_number(check, column, named):
    finding = {"check_id": check, "columns": [column], "statistic": {"value": 0.6183}}
    found = time_order.finding_risks(VARIABLES, [finding, finding])
    assert len(found) == (1 if named else 0)
    assert all("0.6183" not in text for _, text in found)


def test_a_finding_judges_its_first_column_and_not_what_it_was_compared_with():
    finding = {"check_id": SCALE_SHIFT, "columns": ["age", "pay"]}
    assert time_order.finding_risks(VARIABLES, [finding]) == []


def test_what_code_measured_is_written_on_the_hypothesis_and_never_sent_back():
    ws = _Workspace()
    ws.objects["snapshot"] = {
        "findings": [{"check_id": RARE_EVENT, "columns": ["pay"]}],
        "pair_fitness": [{**_pair("association"), "exposure": "age"}],
    }
    stored = _stored()
    assert _column_risks(ws, stored, user=False) is None  # type: ignore[arg-type]
    assert any("rare" in text for text in stored["risks"])
    assert any("not known" in text for text in stored["risks"])


def _ctx(
    tmp_path,
    pairs: list[dict[str, Any]],
    split: dict[str, Any] | None = None,
) -> SimpleNamespace:
    path = tmp_path / "snapshot.json"
    body = {
        "id": "s",
        "version": 1,
        "fitness": "fit",
        "split": split or {},
        "pair_fitness": pairs,
    }
    path.write_text(json.dumps(body), encoding="utf-8")
    found = SimpleNamespace(path=path)
    return SimpleNamespace(input=lambda schema: found if schema == SNAPSHOT_SCHEMA else None)


class _Workspace:
    def __init__(self) -> None:
        self.objects: dict[str, object] = {}

    def put(self, name: str, value: object, actor: object) -> None:
        self.objects[name] = value

    def get(self, name: str) -> Any:
        return self.objects.get(name)


def _stored() -> dict[str, Any]:
    return {"claim_key": "k", "claim_type": "association", "variables": VARIABLES}


def test_an_unconfirmed_tier_is_written_on_the_hypothesis_and_never_sent_back():
    ws = _Workspace()
    ws.objects["snapshot"] = {
        "timeline": _timeline(remote=_guessed("result")).model_dump(mode="json")
    }
    stored = _stored()
    assert _column_risks(ws, stored, user=False) is None  # type: ignore[arg-type]
    assert any("proposed and not confirmed" in risk for risk in stored["risks"])


#: A reason of the shape the dataset stage writes: it quotes counts of the table.
COUNTED = "fewer than 5 of 812 rows are not complete"


@pytest.mark.parametrize(
    ("ceiling", "claim"), [("descriptive", "association"), ("association", "causal")]
)
def test_a_risk_sent_back_names_the_side_and_no_count_of_the_dataset_stage(ceiling, claim):
    ws = _Workspace()
    ws.objects["snapshot"] = {"pair_fitness": [_pair(ceiling, reason=COUNTED)]}
    stored = {**_stored(), "claim_type": claim}
    refusal = _column_risks(ws, stored, user=False)  # type: ignore[arg-type]
    assert COUNTED in stored["risks"][0]  # positive control: the researcher reads the count
    assert refusal is not None and "sample_strength" in refusal
    assert "812" not in refusal and "fewer than" not in refusal


@pytest.mark.parametrize(
    ("ceiling", "claim"), [("descriptive", "association"), ("association", "causal")]
)
def test_a_claim_above_its_ceiling_proposed_again_is_kept_with_its_ceiling_as_a_risk(
    ceiling, claim
):
    ws = _Workspace()
    ws.objects["snapshot"] = {"pair_fitness": [_pair(ceiling, reason=COUNTED)]}
    first = {**_stored(), "claim_type": claim}
    sent = _column_risks(ws, first, user=False)  # type: ignore[arg-type]
    assert sent is not None and "held at what the pair can carry" in sent
    again = {**_stored(), "claim_type": claim}
    assert _column_risks(ws, again, user=False) is None  # type: ignore[arg-type]
    assert "not_testable" not in again  # a selection may hold it
    assert any(COUNTED in risk for risk in again["risks"])  # the researcher reads the ceiling


def test_a_risk_below_the_ceiling_proposed_again_is_kept_with_the_risk_not_retained():
    ws = _Workspace()
    ws.objects["snapshot"] = {"data_checks": [{"kind": LEAKAGE_FLAG, "columns": ["remote"]}]}
    refusal = _column_risks(ws, _stored(), user=False)  # type: ignore[arg-type]
    assert refusal is not None and "risk shown to the researcher" in refusal
    again = _stored()
    assert _column_risks(ws, again, user=False) is None  # type: ignore[arg-type]
    assert again["risks"] and "not_testable" not in again


def test_a_model_reads_no_risk_of_a_stored_hypothesis_and_the_skeptic_neither():
    stored = {"id": "H1", "evidence_trail": [], "risks": [COUNTED]}
    assert COUNTED in json.dumps(stored)  # positive control: the matcher finds it when present
    view = build_harness().agent_views["hypotheses"]
    assert COUNTED not in json.dumps(view(None, [stored]))
    assert view(None, [stored])[0]["id"] == "H1"
    ws = _Workspace()
    ws.objects["hypotheses"] = [stored]
    assert COUNTED not in json.dumps(reviewed(ws))  # type: ignore[arg-type]


def test_a_risk_that_is_not_a_tier_is_still_sent_back():
    ws = _Workspace()
    ws.objects["snapshot"] = {"data_checks": [{"kind": LEAKAGE_FLAG, "columns": ["remote"]}]}
    assert "possible leakage" in (_column_risks(ws, _stored(), user=False) or "")  # type: ignore[arg-type]


def test_no_split_and_only_descriptive_pairs_ends_the_run(tmp_path):
    with pytest.raises(StepError) as raised:
        _prelude_snapshot(_ctx(tmp_path, [_pair("descriptive")]), _Workspace())  # type: ignore[arg-type]
    assert raised.value.code == SNAPSHOT_WITHOUT_SPLIT


def test_no_split_ends_the_run_even_when_a_pair_could_carry_an_association(tmp_path):
    ws = _Workspace()
    with pytest.raises(StepError) as raised:
        _prelude_snapshot(_ctx(tmp_path, [_pair("association")]), ws)  # type: ignore[arg-type]
    assert raised.value.code == SNAPSHOT_WITHOUT_SPLIT
    assert ws.objects == {}


def test_a_decided_split_goes_on_with_an_association_pair(tmp_path):
    ws = _Workspace()
    split = {"kind": "none", "fractions": {"confirmation": 1.0}, "reason": "too few rows"}
    ctx = _ctx(tmp_path, [_pair("association")], split=split)
    _prelude_snapshot(ctx, ws)  # type: ignore[arg-type]
    assert "snapshot" in ws.objects
