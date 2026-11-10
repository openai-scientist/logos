"""The scorer of the calibration bench on small fixtures, and the check of a rehearsal result."""

import math

import numpy as np
import pandas as pd
from logos_execution.settings import ExecutionSettings

from logos_eval import calibrate as c


def _vif_line(null, supported, flagged, kind=None):
    kind = kind or ("absent" if null else "real")
    return {
        "null": null,
        "claims": [
            {
                "exposure": "x50",
                "kind": kind,
                "verdict": "supported" if supported else "equivalent",
                "right_sign": None if null else True,
            }
        ],
        "flagged": {"5": flagged[0], "10": flagged[1], "20": flagged[2]},
    }


def test_the_scan_leaves_out_a_column_the_tiers_place_after_the_outcome(monkeypatch):
    columns = {
        c.MAIN_OUTCOME: "after",
        c.MAIN_EXPOSURE: "concurrent",
        "early": "before",
        "late": "after",
    }
    frame = pd.DataFrame({name: np.arange(40.0) * (i + 1) for i, name in enumerate(columns)})
    rows = [{"column": name, "tier": tier} for name, tier in columns.items()]
    fitted = []

    def no_fit(_frame, exposure, **_kwargs):
        fitted.append(exposure)

    monkeypatch.setattr(c, "fit_pair", no_fit)
    labels = np.full(len(frame), c.CONFIRMATION)
    assert c._scan_and_confirm(frame, rows, labels, [], ExecutionSettings()) == {"cards": []}
    assert fitted == ["early"]  # a column before the outcome is screened, the later one is not


def test_the_false_claim_limit_is_the_level_plus_two_standard_errors():
    assert math.isclose(c.false_claim_limit(100), 0.05 + 2 * math.sqrt(0.05 * 0.95 / 100))
    assert c.false_claim_limit(200) < c.false_claim_limit(100)


def test_the_vif_choice_is_the_value_with_the_fewest_signals_among_those_that_pass():
    lines = [_vif_line(True, False, (["x90"], ["x95"], []))] * 100
    lines += [_vif_line(False, True, (["x90"], [], []))] * 100
    stats = c.vif_stats(lines)
    assert stats["limits"]["5"]["signals"] == 200 and stats["limits"]["20"]["signals"] == 0
    assert c.vif_choice(stats) == 20.0  # every value passes; 20 raises no signal


def test_a_value_that_breaks_the_hard_constraint_is_never_picked():
    # 20 of 100 null tables hold a supported claim: the false claims are 20%, above their limit at
    # every value
    lines = [_vif_line(True, i < 20, ([], [], [])) for i in range(100)]
    lines += [_vif_line(False, True, ([], [], []))] * 100
    stats = c.vif_stats(lines)
    assert stats["limits"]["10"]["false_claims"]["passed"] is False
    assert c.vif_choice(stats) is None


def test_the_recall_bar_is_the_gap_to_the_best_value_of_the_grid():
    stats = c.vif_stats([_vif_line(True, False, ([], [], []))] * 100)
    stats["limits"]["5"]["recall"] = {"count": 90, "total": 100, "share": 0.90}
    stats["limits"]["10"]["recall"] = {"count": 95, "total": 100, "share": 0.95}
    stats["limits"]["20"]["recall"] = {"count": 98, "total": 100, "share": 0.98}
    assert c.vif_bars(stats, 20.0)["B_recall"]["passed"] is True
    assert c.vif_bars(stats, 10.0)["B_recall"]["passed"] is True  # exactly 3 points below
    assert c.vif_bars(stats, 5.0)["B_recall"]["passed"] is False


def _rehearsal_line(kind, misfit, flagged_at, leak=False):
    return {
        "kind": kind,
        "misfit": misfit,
        "runs": {
            str(n): {
                "flagged": n in flagged_at,
                "seconds": 0.1 * n,
                "leak": leak,
                "controls": [True, True],
            }
            for n in c.REHEARSAL_GRID
        },
    }


def test_the_rehearsal_choice_is_the_smallest_value_that_passes_all_three_bars():
    # the misfit is found from 20 permutations on; the clean twins are never flagged
    lines = [_rehearsal_line("heavy_tail", True, (20, 50)) for _ in range(10)]
    lines += [_rehearsal_line("clean_linear", False, ()) for _ in range(10)]
    stats = c.rehearsal_stats(lines)
    assert stats["10"]["A_detection"]["passed"] is False
    assert stats["20"]["A_detection"]["count"] == 10
    assert stats["20"]["seconds_per_rehearsal"] == 2.0
    assert c.rehearsal_choice(stats) == 20


def test_a_false_misfit_or_a_leak_fails_the_rehearsal_value():
    flagged = [_rehearsal_line("clean_linear", False, (20, 50)) for _ in range(2)]
    stats = c.rehearsal_stats(
        [_rehearsal_line("heavy_tail", True, (10, 20, 50)) for _ in range(8)] + flagged
    )
    assert stats["20"]["B_false_misfit"]["passed"] is False  # 2 of 2 clean twins flagged
    assert c.rehearsal_choice(stats) == 10
    leaking = c.rehearsal_stats(
        [_rehearsal_line("heavy_tail", True, (10, 20, 50), leak=True) for _ in range(4)]
    )
    assert c.rehearsal_choice(leaking) is None


def test_a_matcher_that_finds_nothing_would_fail_the_positive_control():
    result = {"permutations": 20, "rejections": 1, "rejection_rate": 0.05, "misfit": []}
    assert not c.holds_estimate(result, 0.187)  # the real result of a rehearsal is clean
    assert c.holds_estimate({**result, "estimate": 0.5}, 0.187)  # a key that names an estimate
    assert c.holds_estimate({**result, "note": [{"x": 0.187}]}, 0.187)  # the real number, nested
    assert not c.holds_estimate({**result, "note": 0.2}, None)


def test_a_rehearsal_of_a_clean_twin_holds_no_estimate_and_both_controls_find_one():
    line = c.run_rehearsal(17000, "clean_linear")
    assert set(line["runs"]) == {str(n) for n in c.REHEARSAL_GRID}
    for run in line["runs"].values():
        assert run["leak"] is False
        assert run["controls"] == [True, True]


def _reserve_line(null, verdict, candidate_tier):
    return {
        "null": null,
        "fractions": {
            f"{f:g}": {
                "split": "two_way",
                "verdict": verdict,
                "right_sign": True,
                "cards": [{"exposure": c.CANDIDATE, "tier": candidate_tier}],
            }
            for f in c.RESERVE_GRID
        },
    }


def test_the_reserve_choice_is_the_smallest_fraction_that_passes_all_three_bars():
    lines = [_reserve_line(False, "supported", "reserve") for _ in range(10)]
    lines += [_reserve_line(True, "equivalent", None) for _ in range(100)]
    stats = c.reserve_stats(lines)
    assert c.reserve_choice(stats) == 0.15


def test_a_fraction_whose_reserve_confirms_too_few_candidates_is_skipped():
    lines = [_reserve_line(False, "supported", "reserve" if i < 8 else None) for i in range(10)]
    lines += [_reserve_line(True, "equivalent", None) for _ in range(100)]
    stats = c.reserve_stats(lines)
    for key in ("0.15", "0.2"):
        stats[key]["B_candidate"] = c._cell(3, 10, c.CANDIDATE_MIN, False)
    assert c.reserve_choice(stats) == 0.3


def test_the_seed_sets_are_the_two_ranges_of_the_bars_file():
    assert c.SETS == {"dev": (17000, 100), "confirm": (18000, 200)}


def test_the_score_text_names_each_bar_and_the_result_on_confirm():
    dev = [_reserve_line(False, "supported", "reserve") for _ in range(10)]
    dev += [_reserve_line(True, "equivalent", None) for _ in range(100)]
    text = c.score_text("reserve", dev, dev)
    assert "A main effect power" in text and "B planted candidate confirmed" in text
    assert "result: 0.15 passes its bars on the confirm seeds" in text
