"""The gates run the default plan of the product on generated tables: product code picks the
covariates and gives the verdicts, and the truth is read by the scorer only."""

from __future__ import annotations

import json

import pytest

from logos_eval.gate_run import (
    SUPPORTED,
    analyse,
    dictionary_of,
    flip_tiers,
    mostly_unlabelled,
    outcome_relative,
    score_table,
    timeline_of_rows,
)
from logos_eval.gate_table import EXPOSURES, generate
from logos_eval.gates import (
    MOSTLY_UNLABELLED,
    NULL_SEED0,
    PLANTED_SEED0,
    judge_gates,
    load_partial,
    main,
    run_tables,
    scenario_result,
)


def read(seed: int, null: bool, flipped: bool = False) -> list[dict]:
    frame, truth = generate(seed, 8000, null=null)
    rows = dictionary_of(frame, EXPOSURES)
    rows = flip_tiers(rows, seed) if flipped else rows
    return score_table(analyse(frame, rows, f"gate:{seed}:{null}"), truth)


@pytest.fixture(scope="module")
def planted() -> list[list[dict]]:
    return [read(PLANTED_SEED0 + i, null=False) for i in range(4)]


@pytest.mark.slow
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


def test_a_flipped_dictionary_changes_about_a_tenth_of_the_tiers():
    frame, _ = generate(PLANTED_SEED0, 500)
    rows = dictionary_of(frame, EXPOSURES)
    flipped = flip_tiers(rows, 1)
    assert flipped == flip_tiers(rows, 1)
    changed = sum(a["tier"] != b["tier"] for a, b in zip(rows, flipped, strict=True))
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
    false, real, wrong_time = result["gates"]
    assert (false["counts"]["count"], false["counts"]["total"], false["passed"]) == (1, 2, False)
    assert (real["counts"]["count"], real["counts"]["total"], real["passed"]) == (1, 2, False)
    assert wrong_time["passed"] is False  # the real effects fall from 50% to 0%
    assert all(g["passed"] is None for g in judge_gates(tables, required=200)["gates"])


def test_mostly_unlabelled_keeps_one_true_before_column_chosen_by_the_seed() -> None:
    frame, _ = generate(PLANTED_SEED0, 300)
    clean = dictionary_of(frame, EXPOSURES)
    before = {r["column"] for r in clean if r["tier"] == "before"}
    kept = []
    for seed in range(20):
        rows = mostly_unlabelled(clean, seed)
        (one,) = [r["column"] for r in rows if r["tier"] != "unknown"]
        assert one in before and rows == mostly_unlabelled(clean, seed)
        kept.append(one)
    assert len(set(kept)) > 1


def test_a_scenario_changes_the_other_columns_and_keeps_the_exposures_concurrent() -> None:
    frame, _ = generate(PLANTED_SEED0, 300)
    clean = dictionary_of(frame, EXPOSURES)
    for rows in (
        mostly_unlabelled(clean, 0),
        outcome_relative(clean, 0),
        flip_tiers(clean, 0, share=1.0),
    ):
        columns = timeline_of_rows(rows)["columns"]
        assert {columns[e]["value"] for e in EXPOSURES} == {"concurrent"}


def test_a_mostly_unlabelled_dictionary_adjusts_for_the_one_column_it_dates() -> None:
    frame, _ = generate(PLANTED_SEED0, 2000)
    rows = mostly_unlabelled(dictionary_of(frame, EXPOSURES), 0)
    (kept,) = [r["column"] for r in rows if r["tier"] != "unknown"]
    assert any(kept in r["covariates"] for r in analyse(frame, rows, "kept"))


def test_a_scenario_reports_its_gates_and_the_mediator_counts_on_small_tables() -> None:
    tables = list(run_tables(1, 2000, (MOSTLY_UNLABELLED,)))
    assert [t["null"] for t in tables] == [False, True]
    result = scenario_result(tables, MOSTLY_UNLABELLED, 1)
    assert result["false_claims"]["total"] == 1 and result["real_effects"]["total"] == 4
    assert set(result["apart"]["by_kind"]) == {
        "real",
        "absent",
        "confounded",
        "confounded_unmeasured",
    }
    effect = result["mediator"]["mediated_effect"]
    assert effect["with_mediator"]["claims"] + effect["without_mediator"]["claims"] == 1


def test_a_stopped_scenario_run_goes_on_from_its_saved_lines_with_the_same_counts(tmp_path) -> None:
    out = tmp_path / "result.json"
    args = ["--tables", "1", "--rows", "2000", "--scenarios", MOSTLY_UNLABELLED, "--out", str(out)]
    assert main(args) == 0
    whole = json.loads(out.read_text(encoding="utf-8"))["scenarios"]
    partial = out.with_suffix(".partial.jsonl")
    first, second = partial.read_text(encoding="utf-8").splitlines(keepends=True)
    partial.write_text(first + second[:40], encoding="utf-8")  # the stop cut the second line
    assert [t["null"] for t in load_partial(partial)] == [False]
    assert partial.read_text(encoding="utf-8") == first
    assert main(args) == 0
    again = json.loads(out.read_text(encoding="utf-8"))
    assert [t["null"] for t in again["tables"]] == [False, True]
    assert again["scenarios"] == whole  # a saved line scores as a fresh one
