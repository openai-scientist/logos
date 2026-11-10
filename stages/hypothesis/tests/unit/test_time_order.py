"""The hypothesis stage orders columns only through a confirmed timeline, and reads the ceiling of
each pair from the dataset stage. A snapshot without a timeline orders nothing.

The snapshots are written by hand: the dataset stage does not publish a timeline yet."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.handoff_dataset import NO_TIMELINE, Claim, ClaimEvidence, Timeline
from logos_engine import StepError

from logos_hypothesis import column_logic, exposure_listing, time_order
from logos_hypothesis.engine import SNAPSHOT_SCHEMA, SNAPSHOT_WITHOUT_SPLIT, _prelude_snapshot
from logos_hypothesis.hypotheses import _after_outcome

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
