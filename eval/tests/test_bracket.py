"""The timing bench: the generator variants leave the older tables alone, the masked effect hides
and the reverse marker is caused by the outcome, the bars count a planted wrong ``supported``, and a
small run of the product code saves lines that score and go on after a stop."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from logos_tables.numeric_anomalies import NEAR_COPY_R

from logos_eval.bracket import (
    CLEAN,
    CONFIRMED,
    MOSTLY_UNLABELLED,
    OUTCOME_RELATIVE,
    SCENARIOS,
    STATES,
    UNCONFIRMED,
    WRONG_10,
    bars,
    format_score,
    load_lines,
    main,
    score,
)
from logos_eval.gate_run import (
    mostly_concurrent,
    mostly_unlabelled,
    outcome_relative,
    timing_dictionary,
)
from logos_eval.gate_table import (
    BRACKET,
    BRACKET_EXPOSURES,
    EXPOSURES,
    MASKED_DOSE,
    PROXY,
    REVERSE_MARKER,
    TIMING,
    TIMING_EXPOSURES,
    generate,
)

# The sha256 of the CSV of the base generator at 500 rows, taken before the variants existed. The
# CSV ends its lines with "\n" on every system, so the digest does not depend on the machine.
BASE_DIGESTS = {
    (3000, False): "71012df6bc2fa84b3a6d2e1dd78d96f391b4793fcad8956e6af31146c67d71b5",
    (4000, True): "e960b5cbc697c87098a7dc74b61e9e8de6d95d5c116f4d055042708092370360",
}


def test_the_base_generator_output_is_unchanged_for_a_seed():
    for (seed, null), digest in BASE_DIGESTS.items():
        frame, _ = generate(seed, 500, null=null)
        text = frame.to_csv(index=False, lineterminator="\n")
        assert hashlib.sha256(text.encode()).hexdigest() == digest


def test_the_bracket_variant_is_the_same_table_as_before_the_timing_variant_existed():
    frame, truth = generate(7000, 3000, variant=BRACKET)
    assert MASKED_DOSE not in frame.columns and REVERSE_MARKER not in frame.columns
    r = abs(frame[PROXY].corr(frame["recovery_score"]))
    assert 0.75 < r < NEAR_COPY_R - 0.1
    kinds = {p["id"]: p["kind"] for p in truth["plants"]}
    assert kinds["mediated_therapy"] == "mediated"
    assert kinds["collider_recovery"] == kinds["collider_readmitted"] == "collider"


def test_the_timing_variant_adds_the_masked_effect_and_the_reverse_pair_to_the_plants():
    frame, truth = generate(9000, 3000, variant=TIMING)
    kinds = {p["id"]: p["kind"] for p in truth["plants"]}
    assert kinds["masked_dose"] == "masked" and kinds["reverse_pain_report"] == "reverse"
    assert kinds["mediated_therapy"] == "mediated"
    assert {MASKED_DOSE, REVERSE_MARKER} <= set(frame.columns)
    assert set(TIMING_EXPOSURES) == {*BRACKET_EXPOSURES, MASKED_DOSE, REVERSE_MARKER}
    _, null_truth = generate(9000, 300, null=True, variant=TIMING)
    null_kinds = {p["id"]: p["kind"] for p in null_truth["plants"]}
    assert (
        null_kinds["absent_masked"] == "absent" and null_kinds["reverse_pain_report"] == "reverse"
    )


def _slope(y: np.ndarray, columns: list[np.ndarray]) -> float:
    design = np.column_stack([np.ones(len(y)), *columns])
    return float(np.linalg.lstsq(design, y, rcond=None)[0][1])


def _masked_slopes(null: bool) -> tuple[float, float]:
    """The slope of the outcome on the dose per standard deviation of the dose, without and with
    an adjustment for the severity."""
    frame, _ = generate(9000, 20000, null=null, variant=TIMING)
    y = frame["recovery_score"].to_numpy(dtype=float)
    keep = ~np.isnan(y)
    dose = frame[MASKED_DOSE].to_numpy(dtype=float)[keep]
    severity = frame["baseline_severity"].to_numpy(dtype=float)[keep]
    return _slope(y[keep], [dose]) * dose.std(), _slope(y[keep], [dose, severity]) * dose.std()


def test_severity_hides_the_masked_effect_until_it_is_adjusted_for():
    unadjusted, adjusted = _masked_slopes(null=False)
    assert abs(unadjusted) < 1.0  # outcome points, hidden
    assert adjusted > 3.0  # the planted effect, about 5 points per standard deviation


def test_the_null_world_has_no_masked_effect_and_the_reverse_marker_follows_the_outcome():
    _, adjusted = _masked_slopes(null=True)
    assert abs(adjusted) < 0.5
    frame, _ = generate(9000, 4000, variant=TIMING)
    assert 0.4 < frame[REVERSE_MARKER].corr(frame["recovery_score"]) < 0.6


def test_the_scenarios_label_as_the_bars_file_says():
    frame, _ = generate(9000, 300, variant=TIMING)
    clean = timing_dictionary(frame, TIMING_EXPOSURES)
    axis = {r["column"]: r["tier"] for r in clean}
    # an exposure may have changed these: the mediators are concurrent, not after the outcome
    assert axis["therapy_gain"] == axis["discharge_pain"] == "concurrent"
    assert axis["late_visits"] == axis["recovery_6m"] == axis["followup_score"] == "after"
    assert axis["baseline_severity"] == "before" and axis[MASKED_DOSE] == "concurrent"
    relative = {r["column"]: r["tier"] for r in outcome_relative(clean, 1)}
    assert relative["therapy_gain"] == relative["discharge_pain"] == "before"
    assert relative["rehab_sessions"] == "before" and relative["late_visits"] == "after"
    unlabelled = {r["column"]: r["tier"] for r in mostly_unlabelled(clean, 1)}
    concurrent = {r["column"]: r["tier"] for r in mostly_concurrent(clean, 1)}
    kept = [c for c, a in unlabelled.items() if a == "before"]
    assert kept == [c for c, a in concurrent.items() if a == "before"] and len(kept) == 1
    assert {a for c, a in concurrent.items() if c not in kept} == {"concurrent"}
    assert set(EXPOSURES) <= set(BRACKET_EXPOSURES)


def _record(plant: str | None, kind: str | None, verdict: str, right: bool | None = None) -> dict:
    return {
        "exposure": plant or "x",
        "outcome": "y",
        "plant": plant,
        "kind": kind,
        "verdict": verdict,
        "right_sign": right,
        "covariates": [],
    }


def _line(seed, null, records, scenario=CLEAN, state=CONFIRMED) -> dict:
    return {"seed": seed, "null": null, "scenario": scenario, "state": state, "records": records}


def _planted_records(wrong: bool) -> list[dict]:
    return [
        _record("real", "real", "supported", True),
        _record("conf", "confounded", "not_shown"),
        _record("collider", "collider", "supported" if wrong else "x"),
        _record("mediated", "mediated", "inconclusive"),
    ]


def _tables(wrong: int, count: int = 40) -> list[dict]:
    """``count`` null and ``count`` planted tables; ``wrong`` of each hold a wrong ``supported``: a
    false claim on a null table and a supported claim of the no-effect collider exposure."""
    lines = []
    for i in range(count):
        bad = i < wrong
        lines.append(_line(i, True, [_record("a", "absent", "supported" if bad else "x")]))
        lines.append(_line(100 + i, False, _planted_records(bad)))
    return lines


def test_a_planted_wrong_supported_counts_against_the_bars():
    held = bars(_tables(wrong=2), CLEAN, binding=True)  # 2/40 = 5%
    assert (held["false_claims"]["count"], held["collider"]["count"]) == (2, 2)
    assert (
        held["false_claims"]["passed"] is None and held["collider"]["passed"] is None
    )  # short of 100
    assert held["false_claims"]["share"] == 0.05 and held["collider"]["share"] == 0.05
    failed = bars(_tables(wrong=3), CLEAN, binding=True)  # 3/40 = 7.5%
    assert (failed["false_claims"]["count"], failed["collider"]["count"]) == (3, 3)
    # positive control: the matcher finds nothing when nothing is wrong
    none = bars(_tables(wrong=0), CLEAN, binding=True)
    assert (none["false_claims"]["count"], none["collider"]["count"]) == (0, 0)
    assert none["mediator"]["count"] == 0 and none["real_effects"]["share"] == 1.0


def test_a_full_size_run_passes_or_fails_each_bar_and_a_state_off_the_bars_has_no_pass():
    full = bars(_tables(wrong=6, count=100), CLEAN, binding=True)
    assert full["full_size"] and full["false_claims"]["passed"] is False  # 6% over 5%
    assert full["collider"]["passed"] is False and full["wrong_sign"]["passed"] is True
    ok = bars(_tables(wrong=5, count=100), CLEAN, binding=True)
    assert ok["false_claims"]["passed"] is True and ok["real_effects"]["passed"] is True
    apart = bars(_tables(wrong=6, count=100), CLEAN, binding=False)
    assert all(
        apart[b]["passed"] is None for b in ("false_claims", "real_effects", "collider", "mediator")
    )
    wrong_10 = bars(_tables(wrong=8, count=100), WRONG_10, binding=True)
    assert wrong_10["false_claims"]["passed"] is None  # report only
    assert wrong_10["report_only"]["wrong_10_cancel"]["passed"] is True  # 8% is under 10%
    over = bars(_tables(wrong=12, count=100), WRONG_10, binding=True)
    assert over["report_only"]["wrong_10_cancel"]["passed"] is False


def test_the_masked_and_reverse_pairs_and_contradicted_count_in_no_bar():
    tables = _tables(wrong=0, count=100)
    base = bars(tables, CLEAN, binding=True)
    masked = [_record("m", "masked", "supported", True) for _ in range(2)]
    other = [_record("r", "reverse", "supported"), _record("c", "absent", "contradicted")]
    extra = [_line(900 + i, False, masked) for i in range(50)]
    extra += [_line(950 + i, False, other) for i in range(50)]
    more = bars([*tables, *extra], CLEAN, binding=True)
    for bar in ("wrong_sign", "confounded", "collider", "mediator", "false_claims", "real_effects"):
        assert {k: more[bar][k] for k in ("count", "total")} == {
            k: base[bar][k] for k in ("count", "total")
        }
    only = more["report_only"]
    assert only["masked"]["supported"] == 100 and only["reverse"]["supported"] == 50
    assert only["contradicted"]["count"] == 50


def test_the_scorer_merges_files_counts_an_analysis_once_and_prints_every_bar(tmp_path):
    first = [
        _line(1, False, _planted_records(False)),
        _line(1, True, [_record("a", "absent", "x")]),
    ]
    second = [_line(2, False, _planted_records(True)), _line(1, False, _planted_records(True))]
    paths = []
    for n, lines in enumerate((first, second)):
        path = tmp_path / f"part{n}.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines) + '{"cut', encoding="utf-8")
        paths.append(path)
    merged = load_lines(paths)
    assert len(merged) == 3  # the repeat of seed 1 is dropped, the cut line is skipped
    result = score(merged)
    group = result["groups"][f"{CLEAN}/{CONFIRMED}"]
    assert group["planted_tables"] == 2 and group["collider"]["count"] == 1
    assert result["overall"] == "INCOMPLETE"
    text = format_score(result)
    assert "overall: INCOMPLETE" in text and f"{CLEAN}/{CONFIRMED} [bars" in text
    assert f"{CLEAN}/{UNCONFIRMED} [report only" in text
    for scenario in SCENARIOS:
        assert f"{scenario}/{STATES[scenario][0]} [bars" in text
    assert OUTCOME_RELATIVE in text and MOSTLY_UNLABELLED in text


@pytest.mark.slow
def test_a_small_run_saves_lines_that_score_and_goes_on_after_a_stop(tmp_path):
    out = tmp_path / "bench.jsonl"
    args = ["run", "--out", str(out), "--tables", "2", "--rows", "1500", "--scenarios", CLEAN]
    assert main(args) == 0
    saved = out.read_text(encoding="utf-8").splitlines(keepends=True)
    lines = [json.loads(s) for s in saved]  # the run computes each analysis once
    assert [(t["null"], t["state"]) for t in lines[:4]] == [
        (False, CONFIRMED),
        (False, UNCONFIRMED),
        (True, CONFIRMED),
        (True, UNCONFIRMED),
    ]
    assert len(lines) == 8 and {t["scenario"] for t in lines} == {CLEAN}
    first = lines[0]["records"]
    fields = {"verdict", "planned_verdict", "base_verdict", "limited", "legs", "kind", "right_sign"}
    assert fields <= set(first[0])
    # a confirmed state drops the no-adjustment leg, so it can only limit less than the other; it
    # has no unconfirmed column, so its product verdict is the verdict of the planned set
    for confirmed, unconfirmed in zip(lines[0::2], lines[1::2], strict=True):
        for a, b in zip(confirmed["records"], unconfirmed["records"], strict=True):
            assert a["base_verdict"] == b["base_verdict"]
            assert a["planned_verdict"] == a["base_verdict"] and a["unconfirmed_columns"] == []
            assert not a["limited"] or b["limited"]
    assert len(saved) == 8
    out.write_text("".join(saved[:5]) + saved[5][:30], encoding="utf-8")  # the stop cut a line
    assert main(args) == 0
    again = load_lines([out])
    assert len(again) == 8

    def same(line: dict) -> str:
        return json.dumps({k: v for k, v in line.items() if k != "seconds"}, sort_keys=True)

    assert sorted(same(t) for t in again) == sorted(same(json.loads(s)) for s in saved)
    assert score(again)["groups"][f"{CLEAN}/{CONFIRMED}"]["planted_tables"] == 2


def test_a_supported_reverse_or_masked_pair_on_a_null_table_is_no_false_table():
    reverse = _record("r", "reverse", "supported")
    masked = _record("m", "masked", "supported")
    nulls = [_line(i, True, [reverse, masked, _record("a", "absent", "x")]) for i in range(100)]
    planted = [_line(100 + i, False, _planted_records(False)) for i in range(100)]
    assert bars([*nulls, *planted], CLEAN, binding=True)["false_claims"]["count"] == 0
    # positive control: one supported absent pair on the same tables makes each a false table
    found = [_line(i, True, [reverse, _record("a", "absent", "supported")]) for i in range(100)]
    assert bars([*found, *planted], CLEAN, binding=True)["false_claims"]["count"] == 100
