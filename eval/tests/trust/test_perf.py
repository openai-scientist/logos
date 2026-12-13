"""The collector of software numbers against streams written down and marks worked out by hand,
and the comparison of two releases against simulated runs."""

from datetime import datetime

import numpy as np
import pytest

from logos_eval.live import perf_live, perfrun
from logos_eval.trust import package as fmt
from logos_eval.trust import perf, perfstats, score

D = {"type": "message.delta"}


def stream(wait: float = 20.0, answered: bool = True):
    """A turn requested at t=10 that waits for the person once, ``wait`` seconds."""
    back = 13.6 + wait
    events = [
        (10.4, {"type": "turn.started"}),
        (11.0, D),
        (11.5, D),
        (12.0, D),
        (12.2, {"type": "tool.started", "call_id": "a", "tool": "exec_command"}),
        (
            13.2,
            {
                "type": "tool.finished",
                "call_id": "a",
                "tool": "exec_command",
                "duration_ms": 1000,
                "queue_ms": 200,
            },
        ),
        (13.5, {"type": "approval.requested", "call_id": "b"}),
        (13.6, {"type": "turn.finished", "status": "waiting_approval"}),
    ]
    if answered:
        events.append((back, {"type": perf.ANSWERED}))
    events += [
        (back + 0.4, D),
        (back + 0.9, D),
        (back + 1.4, {"type": "usage", "input_tokens": 100, "output_tokens": 50, "cost_usd": 0.01}),
        (back + 1.6, {"type": "turn.finished", "status": "done"}),
    ]
    return events


def test_the_marks_of_a_turn_are_the_ones_worked_out_by_hand():
    turn = perf.turn_block("t1", 10.0, stream())
    assert turn["t_first_event"] - turn["t_request"] == pytest.approx(0.4)
    assert turn["t_first_token"] - turn["t_request"] == pytest.approx(1.0)
    # finished at 35.2 on the wall clock, 20 s of which the person held it
    assert turn["t_finished"] - turn["t_request"] == pytest.approx(5.2)
    assert turn["wait_human_s"] == pytest.approx(20.0)
    assert turn["stream_s"] == pytest.approx(1.5)  # 1.0 s of tokens, then 0.5 s
    assert turn["out_tokens_per_s"] == pytest.approx(50 / 1.5)
    assert turn["tools"] == [{"name": "exec_command", "seconds": 1.0, "queue_s": 0.2}]
    assert (turn["tokens_in"], turn["tokens_out"], turn["usd"], turn["status"]) == (
        100,
        50,
        0.01,
        "ok",
    )


def test_the_time_a_turn_waits_for_the_person_is_not_latency():
    short, long = (perf.turn_block("t", 10.0, stream(wait=w)) for w in (2.0, 600.0))
    for key in ("t_first_event", "t_first_token", "t_finished"):
        assert short[key] == pytest.approx(long[key])
    assert (short["wait_human_s"], long["wait_human_s"]) == (
        pytest.approx(2.0),
        pytest.approx(600.0),
    )


def test_without_a_stamp_of_the_answer_the_next_event_ends_the_wait():
    events = [e for e in stream(wait=20.0, answered=False)]
    turn = perf.turn_block("t", 10.0, events)
    # the next event is the first token after the wait, 0.4 s past the old answer stamp
    assert turn["wait_human_s"] == pytest.approx(20.4)


def test_a_turn_that_never_finished_is_a_timeout_and_a_failed_one_failed():
    cut = perf.turn_block("t", 10.0, stream()[:5])
    assert cut["status"] == "timeout"
    failed = perf.turn_block("t", 0.0, [(1.0, {"type": "turn.finished", "status": "failed"})])
    assert failed["status"] == "failed"
    retried = perf.turn_block(
        "t",
        0.0,
        [
            (1.0, {"type": "usage", "retries": {"retries": 1}}),
            (2.0, {"type": "turn.finished", "status": "done"}),
        ],
    )
    assert retried["status"] == "retried"


def test_the_work_of_a_turn_is_what_the_platform_measured_last_and_its_budget_is_counted():
    def turn(*worked_ms):
        events = [(float(i), {"type": "usage", "timing": {"worked_ms": w}})
                  for i, w in enumerate(worked_ms)]  # fmt: skip
        return perf.turn_block(
            "t", 0.0, [*events, (9.0, {"type": "turn.finished", "status": "done"})]
        )

    # a resumed turn's usage holds its earlier runs too: the last one is the whole turn
    first, long = turn(60_000, 90_000), turn(1_600_000)
    assert first["worked_s"] == 90.0 and long["worked_s"] == 1600.0
    assert perf.turn_block("t", 0.0, stream())["worked_s"] is None
    run = {"started": "2026-01-01T00:00:00", "finished": "2026-01-01T01:00:00",
           "outcome": "package", "turns": [first, long]}  # fmt: skip
    made = score.software(run)
    assert (made["worked_s"], made["turns_over_budget"]) == (1690.0, 1)
    made = score.software(run | {"turns": [perf.turn_block("t", 0.0, stream())]})
    assert (made["worked_s"], made["turns_over_budget"]) == (None, None)


def test_the_run_block_passes_the_scorers_check_of_its_plausibility():
    turns = [perf.turn_block("t1", 10.0, stream())]
    block = perf.run_block(
        datetime(2026, 12, 10, 9, 0, 0),
        40.0,
        turns,
        [],
        "package",
        where={"machine_class": "m", "cores": 8, "ram_gib": 16, "docker": "27", "start": "cold"},
        sha="abc",
    )
    assert fmt.run_problems(block) == []
    # the scorer reads the block as documented: no TypeError on api_errors or models
    software = score.software({**block, "api_errors": [{"code": "503", "count": 2}]})
    assert software["api_errors"] == 2 and software["machine_class"] == "m"
    assert perf.run_block(
        datetime(2026, 12, 10), 1.0, [], [], "package", api_errors=3, models=["x"], where={}, sha=""
    )["api_errors"] == [{"code": "5xx or no answer", "count": 3}]
    block["turns"][0]["tokens_in"] = -1
    assert {p["name"] for p in fmt.run_problems(block)} == {"run_negative_amount"}


def test_phases_split_the_system_time_from_the_wait_of_the_person():
    progress = [
        (1.0, [{"key": "a", "name": "A", "state": "in_progress"}]),
        (31.0, [{"key": "a", "name": "A", "state": "done"}]),
    ]
    phase = perf.phase_blocks(progress, [(10.0, 25.0)])[0]
    assert (phase["system_s"], phase["wait_human_s"]) == (15.0, 15.0)


def test_the_stamped_turns_of_the_live_client_make_the_block():
    live = perf_live.PerfLive.__new__(perf_live.PerfLive)
    live.order, live.requested, live.stamped = ["t1"], {"t1": 10.0}, {"t1": stream()}
    assert live.waits() == [(13.6, 33.6)]
    assert live.turns()[0]["wait_human_s"] == pytest.approx(20.0)


def block_of(finished_after: float, status: str = "ok", usd: float = 0.01):
    turn = {
        "id": "t",
        "status": status,
        "t_request": 0.0,
        "t_first_event": 0.5,
        "t_first_token": 1.0,
        "t_finished": finished_after,
        "wait_human_s": 0.0,
        "tools": [],
        "tokens_in": 10,
        "tokens_out": 5,
        "usd": usd,
        "stream_s": 1.0,
        "out_tokens_per_s": 5.0,
        "calls": [],
        "provider_unavailable": False,
    }
    return perf.run_block(
        datetime(2026, 12, 10),
        finished_after + 1,
        [turn],
        [],
        "package",
        where={"machine_class": "m", "cores": 8, "ram_gib": 16, "docker": "27", "start": "warm"},
        sha="abc",
        models=["m1"],
        diagnostic=True,
    )


def test_the_report_has_every_group_the_label_the_commit_and_counts_under_rates():
    text = perfrun.report(block_of(4.0, status="failed"))
    for group in perfrun.GROUPS:
        assert group in text
    assert perf.DIAGNOSTIC in text and "commit abc" in text and "m1" in text
    assert "(1/1," in text  # the failed turns: a rate with its count
    for line in text.splitlines():
        if "%" in line and "lượt" in line and "công cụ" not in line:
            assert "/" in line, line


def test_two_identical_releases_are_not_reported_slower_and_a_20_percent_slower_one_is():
    """30 packages a side. A topic's own speed (spread 50%) is shared by the two releases, which is
    the pairing; each run adds noise of its own (spread 10%, a quiet provider). The rule needs the
    one-sided 95% lower bound of the ratio above 1.10."""

    def trial(rng, slower):
        topic = rng.lognormal(0, 0.5, 30)
        old = topic * rng.lognormal(0, 0.10, 30)
        new = topic * slower * rng.lognormal(0, 0.10, 30)
        return perfstats.compare(
            {f"k{i}": [old[i]] for i in range(30)},
            {f"k{i}": [new[i]] for i in range(30)},
            resamples=300,
            seed=1,
        )

    rng = np.random.default_rng(7)
    same = sum(trial(rng, 1.0)["worse"] for _ in range(200)) / 200
    found = sum(trial(rng, 1.2)["worse"] for _ in range(200)) / 200
    assert same <= 0.05
    assert found >= 0.80


def test_compare_pairs_by_key_labels_a_small_sample_and_names_the_unpaired():
    old = {"a": [1.0, 2.0], "b": [1.5], "only_old": [3.0]}
    new = {"a": [3.0, 4.0], "b": [2.5], "only_new": [3.0]}
    result = perfstats.compare(old, new, resamples=200)
    assert result["packages"] == 2 and result["label"] == perfstats.PRELIMINARY
    assert result["unpaired"] == ["only_new", "only_old"]
    assert result["median"]["ratio"] == pytest.approx(np.median([3.5 / 1.5, 2.5 / 1.5]))
    with pytest.raises(ValueError):
        perfstats.compare({"a": [1.0]}, {"b": [1.0]})


def test_the_order_of_runs_is_a_b_b_a_and_a_rate_comes_with_its_count():
    assert perfstats.interleave(["x", "y"]) == [("A", "x"), ("B", "x"), ("B", "y"), ("A", "y")]
    assert perfstats.percentile([1, 2, 3, 4, 5], 50) == 3
    worse = perfstats.compare_rates((0, 100), (30, 100))
    assert worse["worse"] and not worse["better"]
    assert not perfstats.compare_rates((3, 100), (4, 100))["worse"]
    assert perfstats.rate_text(3, 60).startswith("5.0% (3/60,")
