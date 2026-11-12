"""Hypothesis selection bench: the new generator variant leaves the older tables alone, the bars
fail when they should, the bootstrap interval is right on a known difference, arm B reads only the
exploration rows, and a small run of the product code saves lines that score and go on after a
stop."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from logos_eval import selection_bench
from logos_eval.gate_run import timing_dictionary
from logos_eval.gate_table import (
    BRACKET,
    CASE_MIX,
    STRONG,
    STRONG_EXPOSURES,
    STRONG_OUTCOMES,
    TIMING,
    generate,
)
from logos_eval.selection_bench import (
    ARMS,
    SEED_PREFIX,
    TABLES,
    WORLDS,
    A,
    B,
    bootstrap_interval,
    choose_set,
    discovery_min_rows,
    format_score,
    jaccard,
    load_lines,
    main,
    power_at,
    prepare_table,
    rank_pairs,
    score,
    stability_line,
)

# The sha256 of the CSV at 500 rows, taken before the ``strong`` variant existed. The CSV ends its
# lines with "\n" on every system, so the digest does not depend on the machine.
OLDER_DIGESTS = {
    (BRACKET, 12000, False): "66e8e2ff63bf3ed3fcfae10116691e11eb2d9c08ac5516bc017b184455a5dc50",
    (BRACKET, 13000, True): "f5a84f772d88c94590f6ac584220e6b94eca5bb2085565d652a26b4e01551275",
    (TIMING, 12000, False): "f01bb961dfe7e490d5c0273ba263ed401bb12ba5417fff0084641f2262a4bf6d",
    (TIMING, 13000, True): "354c1c53fa5d38dc6b01eaf548cbf24e48e5fdcd0e53ec63689f9e78e3f6c113",
}


def test_the_older_variants_are_the_same_tables_after_the_strong_variant_exists():
    for (variant, seed, null), digest in OLDER_DIGESTS.items():
        frame, _ = generate(seed, 500, null=null, variant=variant)
        text = frame.to_csv(index=False, lineterminator="\n")
        assert hashlib.sha256(text.encode()).hexdigest() == digest


def test_the_strong_variant_adds_correlated_pairs_that_the_case_mix_explains():
    frame, truth = generate(12000, 4000, variant=STRONG)
    older, older_truth = generate(12000, 4000, variant=TIMING)
    assert frame[list(older.columns)].equals(older)
    kinds = {p["id"]: p["kind"] for p in truth["plants"]}
    assert sum(k == "strong" for k in kinds.values()) == 15
    assert {p["id"] for p in older_truth["plants"]} <= set(kinds)
    x, y = frame[STRONG_EXPOSURES[0]], frame[STRONG_OUTCOMES[0]]
    assert 0.55 < x.corr(y) < 0.75
    # the same pair is null once the case mix is taken out: the residuals do not correlate
    case = frame[CASE_MIX]
    residual = [v - np.polyval(np.polyfit(case, v, 1), case) for v in (x, y)]
    assert abs(np.corrcoef(*residual)[0, 1]) < 0.06
    # positive control: the raw correlation of a pair of different blocks is nowhere near
    assert abs(x.corr(frame["recovery_score"])) < 0.1
    _, null_truth = generate(12000, 300, null=True, variant=STRONG)
    assert {p["kind"] for p in null_truth["plants"] if p["id"].startswith("strong_")} == {"strong"}


# -- the bars on hand-made lines ----------------------------------------------------------------


COLLIDER_KIND = "collider"


def _record(kind: str | None, verdict: str = "inconclusive", right: bool | None = None):
    return {
        "exposure": "x",
        "outcome": "y",
        "verdict": verdict,
        "estimate": 1.0,
        "plant": None,
        "kind": kind,
        "right_sign": right,
    }


def _line(world: str, arm: str, seed: int, null: bool, records: list[dict[str, Any]]):
    return {
        "arm": arm,
        "world": world,
        "seed": seed,
        "null": null,
        "selected": len(records),
        "pairs": 20,
        "real_total": 0 if null else 4,
        "seconds": 1.0,
        "records": records,
    }


def _world(
    world: str,
    false_null: dict[str, int] | None = None,
    confounded: dict[str, int] | None = None,
    right: dict[str, int] | None = None,
    tables: int = TABLES,
) -> list[dict[str, Any]]:
    """The lines of one world for each arm: ``false_null[arm]`` null tables with a supported claim
    of a collider, ``confounded[arm]`` supported confounded pairs and ``right[arm]`` right-sign
    supported real effects in total (at most one per table), over ``tables`` tables of each kind."""
    false_null, confounded, right = false_null or {}, confounded or {}, right or {}
    lines = []
    for arm in ARMS:
        for i in range(tables):
            wrong = [_record(COLLIDER_KIND, "supported")] if i < false_null.get(arm, 0) else []
            lines.append(_line(world, arm, 100 + i, True, wrong))
            planted = []
            if i < confounded.get(arm, 0):
                planted.append(_record("confounded", "supported"))
            planted.append(
                _record("real", "supported", True)
                if i < right.get(arm, 0)
                else _record("real", "inconclusive", True)
            )
            lines.append(_line(world, arm, 1100 + i, False, planted))
    return lines


def _all_worlds(**kwargs: dict[str, int]) -> list[dict[str, Any]]:
    good = {"right": {A: 20, B: 60}}
    return [
        line
        for world in WORLDS
        for line in _world(world, **{**good, **kwargs} if world == "bracket" else good)
    ]


def test_every_bar_passes_on_lines_that_meet_them():
    result = score(_all_worlds())
    bars = result["worlds"]["bracket"]
    assert bars["false_claims"][A]["passed"] and bars["false_claims"][B]["passed"]
    assert bars["confounded"]["passed"] and bars["recall"]["passed"]
    assert result["overall"] == "PASS"  # the derived row count is not a bar
    assert all(w["full_size"] for w in result["worlds"].values())


def test_false_claims_fail_for_each_arm_over_five_percent_of_null_tables():
    for arm in ARMS:
        edge = score(_all_worlds(false_null={arm: 5}))["worlds"]["bracket"]["false_claims"][arm]
        assert edge["count"] == 5 and edge["passed"] is True
        over = score(_all_worlds(false_null={arm: 6}))
        assert over["worlds"]["bracket"]["false_claims"][arm]["passed"] is False
        assert over["overall"] == "FAIL"
    other = score(_all_worlds(false_null={A: 6}))["worlds"]["bracket"]["false_claims"][B]
    assert other["count"] == 0 and other["passed"] is True


def test_false_claims_leave_the_masked_and_reverse_pairs_out_and_counts_every_other_kind():
    lines = _world("bracket", right={A: 20, B: 60})
    for kind in ("masked", "reverse"):
        left = [dict(t, records=[_record(kind, "supported")]) if t["null"] else t for t in lines]
        assert score(left)["worlds"]["bracket"]["false_claims"][B]["count"] == 0
    counted = [dict(t, records=[_record(None, "supported")]) if t["null"] else t for t in lines]
    assert score(counted)["worlds"]["bracket"]["false_claims"][B]["count"] == TABLES


def test_the_confounded_bar_fails_when_b_has_more_supported_than_a():
    equal = score(_all_worlds(confounded={A: 2, B: 2}))["worlds"]["bracket"]["confounded"]
    assert equal["passed"] is True
    fewer = score(_all_worlds(confounded={A: 3, B: 1}))["worlds"]["bracket"]["confounded"]
    assert fewer["passed"] is True
    more = score(_all_worlds(confounded={A: 2, B: 3}))
    assert more["worlds"]["bracket"]["confounded"]["passed"] is False
    assert more["overall"] == "FAIL"


def test_the_recall_bar_needs_b_above_a_with_an_interval_that_excludes_zero():
    passes = score(_all_worlds(right={A: 20, B: 60}))["worlds"]["bracket"]["recall"]
    assert passes["passed"] is True and passes["interval"][0] > 0
    assert (passes["A"], passes["B"], passes["total"]) == (20, 60, 4 * TABLES)
    tie = score(_all_worlds(right={A: 40, B: 40}))["worlds"]["bracket"]["recall"]
    assert tie["passed"] is False
    below = score(_all_worlds(right={A: 60, B: 20}))["worlds"]["bracket"]["recall"]
    assert below["passed"] is False
    # one table of 100 is above zero by its own weight but not by the interval
    thin = score(_all_worlds(right={A: 40, B: 41}))
    assert thin["worlds"]["bracket"]["recall"]["interval"][0] <= 0
    assert thin["worlds"]["bracket"]["recall"]["passed"] is False
    assert thin["overall"] == "FAIL"


def test_a_right_effect_with_the_wrong_sign_is_not_recalled():
    lines = _world("bracket", right={A: 20, B: 60})
    wrong = [
        dict(t, records=[_record("real", "supported", False)]) if t["arm"] == B else t
        for t in lines
    ]
    assert score(wrong)["worlds"]["bracket"]["recall"]["B"] == 0


def test_a_world_short_of_tables_or_missing_makes_the_verdict_incomplete():
    short = score(_world("bracket", right={A: 5, B: 9}, tables=TABLES - 1))
    assert short["worlds"]["bracket"]["false_claims"][A]["passed"] is None
    assert short["overall"] == "INCOMPLETE"
    # a failed bar is still a failure when another world has not run
    failed = score(_world("bracket", false_null={B: 9}))
    assert failed["worlds"]["bracket"]["false_claims"][B]["passed"] is False
    assert failed["overall"] == "FAIL"


def test_only_tables_that_both_arms_hold_are_scored():
    lines = [
        t
        for t in _world("bracket", right={A: 20, B: 60})
        if not (t["arm"] == B and (t["seed"] - 100) % 1000 < 10)
    ]
    bars = score(lines)["worlds"]["bracket"]
    assert bars["null_tables"] == TABLES - 10
    assert bars["recall"]["total"] == 4 * (TABLES - 10)


def test_the_overall_line_and_every_bar_are_printed():
    text = format_score(score(_all_worlds()))
    for world in WORLDS:
        assert world in text
    for part in (
        "false claims arm A",
        "false claims arm B",
        "confounded supported",
        "recall:",
        "discovery_min_rows",
    ):
        assert part in text
    assert text.splitlines()[-1] == "overall: PASS"


def test_the_report_only_rows_count_the_unmeasured_confounder_collider_and_mediator():
    lines = _world("bracket", right={A: 20, B: 60})
    planted = [
        _record("confounded_unmeasured", "supported"),
        _record("mediated", "trivial"),
        _record("collider", "supported"),
        _record("strong", "supported"),
    ]
    lines = [dict(t, records=planted) if not t["null"] and t["arm"] == B else t for t in lines]
    report = score(lines)["worlds"]["bracket"]["report_only"][B]
    assert report["confounded_unmeasured"] == {"supported": TABLES, "total": TABLES}
    assert report["mediated"] == {"supported": 0, "flat": TABLES, "total": TABLES}
    assert report["collider"]["supported"] == TABLES
    assert report["strong"]["supported"] == TABLES


# -- the bootstrap interval and the derived row count --------------------------------------------


def test_the_bootstrap_interval_of_a_known_difference_is_that_difference():
    gain, total = np.ones(100), np.full(100, 4.0)
    assert bootstrap_interval(gain, total) == (0.25, 0.25)
    # half the tables gain 2 and half lose none: the share is 0.25 and the interval surrounds it
    gain = np.array([2.0, 0.0] * 50)
    low, high = bootstrap_interval(gain, total)
    assert 0.18 < low < 0.25 < high < 0.32
    # a difference of zero has an interval that holds zero
    low, high = bootstrap_interval(np.array([1.0, -1.0] * 50), total)
    assert low < 0 < high


def test_the_bootstrap_interval_is_the_same_for_the_same_seed():
    gain, total = np.array([1.0, 0.0, 2.0, 0.0] * 25), np.full(100, 4.0)
    assert bootstrap_interval(gain, total) == bootstrap_interval(gain, total)
    assert bootstrap_interval(gain, total) != bootstrap_interval(gain, total, seed=1)


def test_power_at_is_one_half_at_the_critical_value_and_eighty_percent_at_its_shift():
    assert power_at(0.0, 1.0, 0.05) == pytest.approx(0.05)
    assert power_at(1.959964, 1.0, 0.05) == pytest.approx(0.5, abs=0.001)
    assert power_at(2.8016, 1.0, 0.05) == pytest.approx(0.8, abs=0.002)
    assert power_at(2.8016, 1.0, 0.005) < 0.5


def _stable(rows: int, overlap: float, tables: int = 3) -> list[dict[str, Any]]:
    return [
        {"seed": s, "rows": rows, "exploration_rows": rows, "k": 3, "overlaps": [overlap] * 50}
        for s in range(tables)
    ]


def test_discovery_min_rows_is_the_smallest_count_whose_median_overlap_reaches_the_bar():
    lines = [*_stable(400, 0.2), *_stable(800, 0.69), *_stable(1600, 0.7), *_stable(3200, 0.9)]
    found = discovery_min_rows(lines)
    assert found["rows"] == 1600
    assert found["median_overlap"][800] == pytest.approx(0.69)
    assert found["median_overlap"][6400] is None
    assert discovery_min_rows(_stable(400, 0.1))["rows"] is None


def test_the_median_is_over_every_split_pair_not_the_table_medians():
    mixed = {
        "seed": 1,
        "rows": 400,
        "exploration_rows": 400,
        "k": 3,
        "overlaps": [1.0] * 20 + [0.0] * 30,
    }
    assert discovery_min_rows([mixed])["median_overlap"][400] == 0.0
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0


def test_load_lines_drops_a_line_that_an_earlier_file_holds(tmp_path: Path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    lines = _world("bracket", tables=2)
    first.write_text("".join(json.dumps(t) + "\n" for t in lines[:5]), encoding="utf-8")
    cut = json.dumps(lines[5])[:20]
    second.write_text("".join(json.dumps(t) + "\n" for t in lines[3:]) + cut, encoding="utf-8")
    merged = load_lines([first, second])
    assert len(merged) == len(lines)


# -- arm B reads the exploration rows only -------------------------------------------------------


@pytest.fixture(scope="module")
def planted_table():
    spec = WORLDS["strong"]
    frame, _ = generate(12001, 3000, variant=spec.variant)
    clean = timing_dictionary(frame, spec.exposures, spec.outcomes, spec.before)
    return prepare_table(frame, clean, f"{SEED_PREFIX}:test")


def _scramble(table, where: np.ndarray, seed: int = 0):
    """The table with the outcome columns of the rows ``where`` shuffled among those rows."""
    frame = table.frame.copy()
    rng = np.random.default_rng(seed)
    index = np.flatnonzero(where)
    for column in ("recovery_score", "readmitted", *STRONG_OUTCOMES):
        frame.loc[frame.index[index], column] = rng.permutation(frame[column].to_numpy()[index])
    return dataclasses.replace(table, frame=frame)


def test_the_ranking_and_the_chosen_set_ignore_the_confirmation_and_reserve_rows(planted_table):
    table = planted_table
    ranked = rank_pairs(table, table.exploration)
    chosen = [h["id"] for h in choose_set(table, ranked, 10)]
    assert ranked and chosen
    outside = _scramble(table, ~table.exploration)
    assert rank_pairs(outside, outside.exploration) == ranked
    assert [h["id"] for h in choose_set(outside, ranked, 10)] == chosen
    # positive control: the same change on the exploration rows moves the ranking
    inside = _scramble(table, table.exploration)
    assert rank_pairs(inside, inside.exploration) != ranked


def test_the_ranking_adjusts_for_the_default_covariates_so_the_case_mix_does_not_rank_a_pair(
    planted_table,
):
    table = planted_table
    ranked = {(r["exposure"], r["outcome"]): r for r in rank_pairs(table, table.exploration)}
    strong = [ranked[(x, y)] for x in STRONG_EXPOSURES for y in STRONG_OUTCOMES]
    assert len(strong) == 15
    assert min(r["q_value"] for r in strong) > 0.05
    # positive control: a real pair of the same table is a candidate
    assert ranked[("rehab_sessions", "recovery_score")]["q_value"] < 0.05


def test_the_chosen_set_is_the_longest_prefix_whose_every_member_keeps_its_power(monkeypatch):
    table = SimpleNamespace(
        alpha=0.05,
        min_power=0.8,
        hypotheses=[{"id": f"H{i}", "exposure": [f"x{i}"], "outcome": ["y"]} for i in range(1, 7)],
    )
    ranked = [{"exposure": f"x{i}", "outcome": "y", "q_value": 0.001} for i in range(1, 7)]
    ranked.append({"exposure": "x6", "outcome": "y", "q_value": 0.5})

    def power(_table, h, level, _cache):
        if h["id"] == "H5":
            return 0.5  # never reaches the bar
        return 0.9 if level >= 0.05 / 4 else 0.7

    monkeypatch.setattr(selection_bench, "power_after_holm", power)
    assert [h["id"] for h in choose_set(table, ranked, 10)] == ["H1", "H2", "H3", "H4"]
    assert [h["id"] for h in choose_set(table, ranked, 2)] == ["H1", "H2"]
    monkeypatch.setattr(selection_bench, "power_after_holm", lambda *_: None)
    assert choose_set(table, ranked, 10) == []


# -- a small run -------------------------------------------------------------------------------


@pytest.mark.slow
def test_a_small_run_saves_lines_that_score_and_goes_on_after_a_stop(tmp_path: Path, capsys):
    out = tmp_path / "smoke.jsonl"
    common = ["run", "--out", str(out), "--rows", "2500"]
    assert main([*common, "--tables", "1"]) == 0
    first = [json.loads(t) for t in out.read_text(encoding="utf-8").splitlines()]
    assert len(first) == 2 * len(WORLDS) * len(ARMS)
    assert main([*common, "--tables", "2"]) == 0
    lines = [json.loads(t) for t in out.read_text(encoding="utf-8").splitlines()]
    assert lines[: len(first)] == first
    keys = [(t["seed"], t["null"], t["world"], t["arm"]) for t in lines]
    assert len(keys) == len(set(keys)) == 4 * len(WORLDS) * len(ARMS)
    for line in lines:
        assert line["selected"] == len(line["records"])
        assert line["arm"] != A or line["selected"] == line["pairs"]
        assert line["arm"] != B or line["selected"] <= line["cap"]
    # a stop that cut the last line is repaired and the run goes on from the line before it
    out.write_text(out.read_text(encoding="utf-8") + '{"seed": 1', encoding="utf-8")
    assert main([*common, "--tables", "2"]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == len(lines)
    result_path = tmp_path / "bars.json"
    assert main(["score", str(out), "--json", str(result_path)]) == 0
    printed = capsys.readouterr().out
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert set(result["worlds"]) == set(WORLDS)
    assert all(
        w["null_tables"] == 2 and w["planted_tables"] == 2 for w in result["worlds"].values()
    )
    assert result["overall"] == "INCOMPLETE" and printed.splitlines()[-1] == "overall: INCOMPLETE"


def test_the_stability_line_holds_one_overlap_for_each_split_pair():
    line = stability_line(12000, 1600, splits=4)
    assert line["rows"] == 1600 and abs(line["exploration_rows"] - 1600) < 200
    assert len(line["overlaps"]) == 4 and all(0.0 <= o <= 1.0 for o in line["overlaps"])
    assert line["k"] >= 0
