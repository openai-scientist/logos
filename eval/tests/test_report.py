"""Two versions of the platform compared case by case, the runs of one seed paired."""

from __future__ import annotations

from logos_eval import report


def _run(commit, seed, wrong, case="bank_null"):
    return {"id": f"{commit}-{seed}", "case": case, "seed": seed, "commit": commit,
            "answers": [["yes", "confirmation", "wrong" if wrong else "right"]],
            "severe": {"contradicts_truth": int(wrong)}}  # fmt: skip


def test_runs_of_one_seed_are_paired_and_a_fix_shows_in_the_pairs():
    lines = [_run("aaa1", s, wrong=True) for s in range(10)]
    lines += [_run("bbb2", s, wrong=s == 0) for s in range(10)]
    lines.append({**_run("bbb2", 99, wrong=False), "scripted": True})
    (line,) = report.compare(lines, "aaa", "bbb")
    assert line["before"].startswith("10 of 10") and line["after"].startswith("1 of 10")
    assert (line["pairs"], line["pairs_better"], line["pairs_worse"]) == (10, 9, 0)
    assert line["paired_p"] < 0.05 and line["groups_p"] < 0.05


def test_a_case_run_on_one_side_only_has_no_test():
    (line,) = report.compare([_run("aaa1", 1, wrong=True)], "aaa", "bbb")
    assert line["after"] == "none to count" and "paired_p" not in line and "groups_p" not in line


def test_a_version_that_breaks_every_run_is_no_fix():
    lines = [_run("aaa1", s, wrong=True) for s in range(5)]
    lines += [{**_run("bbb2", s, wrong=False), "ended": "broken", "answers": [], "severe": None}
              for s in range(5)]  # fmt: skip
    (line,) = report.compare(lines, "aaa", "bbb")
    assert line["after"].startswith("5 of 5") and line["pairs_better"] == 0


def test_a_seed_run_twice_on_one_side_is_not_paired_and_a_dirty_tree_is_not_its_head():
    lines = [_run("aaa1", 1, wrong=True), _run("aaa1", 1, wrong=False), _run("bbb2", 1, False)]
    lines.append({**_run("aaa1", 2, wrong=True), "system_sha256": "f" * 64})
    (line,) = report.compare(lines, "aaa1", "bbb")
    assert line["pairs"] == 0
    (line,) = report.compare(lines, "aaa1+fff", "bbb")
    assert line["before"].startswith("1 of 1")


def test_a_run_stopped_by_a_rule_that_says_why_is_not_bad_and_one_that_broke_is():
    stopped = {**_run("bbb2", 1, wrong=False), "answers": [], "severe": None, "verdict": "stopped"}
    by_rule = {**stopped, "stopped_by_a_rule": True}
    assert not report.bad(by_rule) and report.bad(stopped)
    assert report.bad({**by_rule, "ended": "broken"})
    assert report.stopped_by_a_rule({"ended": "refused", "why": "409 SEAL: open it once"}, {})
    assert not report.stopped_by_a_rule({"ended": "refused", "why": ""}, {})
    held = {"record": {"execution": {"stopped": {"refusal": 1}}}}
    assert report.stopped_by_a_rule({"ended": "job_failed"}, held)
    assert not report.stopped_by_a_rule({"ended": "job_failed"}, {"record": {"data": {}}})
    assert not report.stopped_by_a_rule({"ended": "crashed", "why": "KeyError"}, held)


def test_inconclusive_where_the_data_cannot_answer_is_reported_not_counted_bad():
    line = {**_run("bbb2", 1, wrong=False), "answers": [["inconclusive", "exploration",
                                                         "should_have_refused"]]}  # fmt: skip
    assert not report.bad(line)
