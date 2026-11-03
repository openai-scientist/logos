"""The gates run the default plan of the product on generated tables: product code picks the
covariates and gives the verdicts, and the truth is read by the scorer only."""

from __future__ import annotations

import pytest

from logos_eval.gate_run import SUPPORTED, analyse, dictionary_of, flip_time_axis, score_table
from logos_eval.gate_table import EXPOSURES, generate
from logos_eval.gates import NULL_SEED0, PLANTED_SEED0, judge_gates


def read(seed: int, null: bool, flipped: bool = False) -> list[dict]:
    frame, truth = generate(seed, 8000, null=null)
    rows = dictionary_of(frame, EXPOSURES)
    rows = flip_time_axis(rows, seed) if flipped else rows
    return score_table(analyse(frame, rows, f"gate:{seed}:{null}"), truth)


@pytest.fixture(scope="module")
def planted() -> list[list[dict]]:
    return [read(PLANTED_SEED0 + i, null=False) for i in range(4)]


def test_a_null_table_gives_no_supported_claim_on_most_seeds():
    tables = [read(NULL_SEED0 + i, null=True) for i in range(6)]
    with_false = sum(any(r["verdict"] == SUPPORTED for r in records) for records in tables)
    assert with_false <= 1
    assert all(r["kind"] in (None, "absent") for records in tables for r in records)


def test_a_strong_planted_effect_is_supported_with_its_sign(planted):
    support = [r for records in planted for r in records if r["plant"] == "real_support"]
    assert len(support) == 4
    assert all(r["verdict"] == SUPPORTED and r["right_sign"] for r in support)


def test_code_adjusts_for_the_confounder_and_never_for_the_mediator_or_the_outcome_copy(planted):
    for records in planted:
        cane = next(r for r in records if r["plant"] == "confounded_cane")
        assert "baseline_severity" in cane["covariates"]
        for r in records:
            assert not {"discharge_pain", "followup_score", r["outcome"]} & set(r["covariates"])


def test_the_same_table_and_name_give_the_same_choices():
    frame, _ = generate(PLANTED_SEED0, 8000)
    rows = dictionary_of(frame, EXPOSURES)
    first = analyse(frame, rows, "same")
    again = analyse(frame, rows, "same")
    assert [r["covariates"] for r in first] == [r["covariates"] for r in again]


def test_a_flipped_dictionary_changes_about_a_tenth_of_the_time_axis_values():
    frame, _ = generate(PLANTED_SEED0, 500)
    rows = dictionary_of(frame, EXPOSURES)
    flipped = flip_time_axis(rows, 1)
    assert flipped == flip_time_axis(rows, 1)
    changed = sum(a["time_axis"] != b["time_axis"] for a, b in zip(rows, flipped, strict=True))
    assert 0 < changed < len(rows) / 2


def table(null: bool, flipped: bool, verdicts: list[str], kind: str = "real") -> dict:
    records = [
        {"verdict": v, "kind": None if null else kind, "plant": "p", "right_sign": True}
        for v in verdicts
    ]
    return {"null": null, "flipped": flipped, "records": records}


def test_a_gate_fails_when_the_bar_is_missed_and_has_no_result_below_the_full_size():
    tables = [table(True, False, [SUPPORTED]), table(True, False, ["equivalent"])]
    tables += [table(False, False, [SUPPORTED, "inconclusive"])]
    tables += [table(True, True, ["equivalent"]), table(False, True, ["inconclusive"] * 2)]
    result = judge_gates(tables, required=1)
    g1, g2, g3 = result["gates"]
    assert (g1["counts"]["count"], g1["counts"]["total"], g1["passed"]) == (1, 2, False)
    assert (g2["counts"]["count"], g2["counts"]["total"], g2["passed"]) == (1, 2, False)
    assert g3["passed"] is False  # G2 falls from 50% to 0%
    assert all(g["passed"] is None for g in judge_gates(tables, required=200)["gates"])
