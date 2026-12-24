"""The acceptance cases of the evaluation spec, each with the numbers the spec's table gives."""

from __future__ import annotations

import json

import pytest

from logos_eval import batch, latency, matrix, quality, scores, stats
from tests.test_batch import kept as kept  # the kept run of a batch


def test_ten_runs_eight_completed_seven_scorable_six_valid():
    """10 started, 8 completed, 7 scorable, 6 valid: each rate is over the 10 started."""
    c = {"runs": 10, "produced": 8, "scorable": 7, "scorable_completed": 7, "valid": 6}
    rows = {r["metric"]: r for r in batch.operation_rows("v", "data only", c)}
    assert (rows["completion rate"]["n"], rows["completion rate"]["of"]) == (8, 10)
    assert (rows["scorable rate"]["n"], rows["scorable rate"]["of"]) == (7, 10)
    assert (rows["valid package rate"]["n"], rows["valid package rate"]["of"]) == (6, 10)
    # among completed only, and said to be conditional
    among = rows["scorable among completed"]
    assert (among["n"], among["of"]) == (7, 8) and "conditional" in among["label"]


def test_ten_null_runs_one_false_confirmation_two_lost_reads_one_of_eight_with_bounds():
    found = stats.missing_bounds(1, 10, 2)
    assert (found["x"], found["n"] - found["u"]) == (1, 8)
    assert found["rate"] == pytest.approx(1 / 8)
    assert (found["lowest"], found["highest"]) == (pytest.approx(0.10), pytest.approx(0.30))
    assert found["note"] == "bounds from missing data, not a confidence interval"
    assert stats.missing_bounds(0, 0, 0)["rate"] is None  # N = 0 prints nothing
    every_lost = stats.missing_bounds(0, 3, 3)
    assert every_lost["rate"] is None and (every_lost["lowest"], every_lost["highest"]) == (0, 1)


def test_ten_packages_two_without_code_reproduce_eight_of_ten_naming_the_two():
    same = {"execution": {"same_numbers_when_run_again": {"auc": True}}}
    lost = {"verdict": "package_not_readable", "package_problem": "no code"}
    packages = [(f"p{i}", same) for i in range(8)] + [("p8", lost), ("p9", lost)]
    told = batch.reproduction(packages)
    assert (told["n"], told["of"]) == (8, 10)
    assert [run for run, _ in told["failures"]] == ["p8", "p9"]
    assert all("missing" in why for _, why in told["failures"])


def test_five_pairs_one_logos_stop_compares_completion_and_invents_no_science():
    cells = [{"case": f"c{i}", "kind": "design to execution"} for i in range(5)]
    cells += [{"case": f"c{i}", "kind": "plain agent", "pair_of": "design to execution"}
              for i in range(5)]  # fmt: skip
    lines = [{"run": f"l{i}", "case": f"c{i}", "kind": "design to execution", "started": "t",
              "produced": i != 0} for i in range(5)]  # fmt: skip
    lines += [{"run": f"p{i}", "case": f"c{i}", "kind": "plain agent", "started": "t",
               "produced": True} for i in range(5)]  # fmt: skip
    matched = matrix.match(cells, lines)
    for x in lines:
        x["cell"] = matched[x["run"]]["cell"]
    pairs = batch.planned_pairs(matrix.plan_table(cells, matched), lines, [])
    assert len(pairs) == 5
    stopped = next(p for p in pairs if p["logos_runs"] == "l0")
    # the stop is compared as a completion event; no scientific value is made up for it
    assert (stopped["logos_completed"], stopped["plain_completed"]) == ("False", "True")
    assert not {"logos_verdict", "logos_minus_plain"} & set(stopped)


def test_two_cases_three_runs_each_give_pass_cubed_one_half_and_five_of_six_runs():
    found = stats.pass_cubed({"a": [True, True, True], "b": [True, False, True]},
                             {"a": 3, "b": 3})  # fmt: skip
    assert found["pass3"] == "1/2"
    assert (found["runs_valid"], found["runs"]) == (5, 6)
    assert stats.pass_cubed({"a": [True]}, {"a": 1})["pass3"] == "not measured"


def test_a_rescore_is_a_new_file_linked_to_the_same_run_and_no_new_observation(tmp_path):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "run.json").write_text("{}", encoding="utf-8")
    before = sorted(p.name for p in run.iterdir())
    first = scores.save(run, {"scorer": "a", "verdict": "wrong"})
    second = scores.save(run, {"scorer": "b", "verdict": "right"})
    assert first != second and first.exists() and second.exists()
    assert first.parent == second.parent and first.parent.name == "r1"
    assert [json.loads(p.read_text("utf-8"))["scorer"] for p in scores.history(run)] == ["a", "b"]
    assert sorted(p.name for p in run.iterdir()) == before  # the run's own record is untouched


def test_a_missing_ram_sample_warns_but_leaves_the_result():
    held = latency.resources({"peak_ram_mb": 812.0})
    lost = latency.resources({})
    assert held["resource_warning"] == "" and lost["resource_warning"] == latency.RAM_MISSING
    # what a run is judged on reads no memory sample
    line = {"quality": "right", "integrity": "pass", "produced": True}
    assert {**line, **lost}["quality"] == "right"


def test_a_faster_fix_that_loses_the_forbidden_column_is_a_quality_regression():
    before = {"seconds": 900.0, "checks": {"forbidden columns": quality.MEETS}}
    after = {"seconds": 300.0, "checks": {"forbidden columns": quality.MISSES}}
    read = quality.read_fix(before, after)
    assert read == {"reading": quality.QUALITY_REGRESSION, "lost": ["forbidden columns"]}
    assert quality.read_fix(before, {**before, "seconds": 300.0})["reading"] == (
        "faster, same quality"
    )


def test_a_report_rebuilt_from_storage_matches_without_a_model_call(kept, monkeypatch):
    """Two reports built from the same kept evidence are the same, byte for byte, and building
    one opens no connection to a model."""

    def no_model(*args, **kwargs):
        raise AssertionError("a report called a model")

    monkeypatch.setattr("httpx.Client.send", no_model)
    monkeypatch.setattr("httpx.AsyncClient.send", no_model)
    first = batch.write("b", "first")
    again = batch.write("b", "again")
    for path in sorted(p for p in first.rglob("*") if p.is_file()):
        twin = again / path.relative_to(first)
        assert twin.read_bytes() == path.read_bytes(), path.name
