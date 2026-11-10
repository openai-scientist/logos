"""The watchdog sweep asks engines at the same time under a bound; the work-time rule excludes
gates and pauses."""

import asyncio
import time
from datetime import UTC, datetime, timedelta

from management.research.orchestrator import ask_engines, time_worked

DELAY = 0.2  # injected: a slow engine answers after this long
BOUND = 1.0
STAGES_PER_ENGINE = 50


def candidates():
    """100 stage runs, the two engines interleaved: (stage, run, engine, engine run, last seq)."""
    return [
        (f"s{i}", f"r{i}", "slow" if i % 2 == 0 else "fast", f"e{i}", 0)
        for i in range(2 * STAGES_PER_ENGINE)
    ]


async def test_a_slow_engine_does_not_hold_the_others_and_the_pass_ends_under_the_bound():
    answered = {"slow": 0, "fast": 0}

    async def ask(candidate):
        await asyncio.sleep(DELAY if candidate[2] == "slow" else 0)
        answered[candidate[2]] += 1

    begun = time.monotonic()
    unreached = await ask_engines(candidates(), ask, per_engine=5, seconds=BOUND)
    elapsed = time.monotonic() - begun

    assert answered["fast"] == STAGES_PER_ENGINE
    assert elapsed < BOUND + 0.5
    assert 0 < answered["slow"] < STAGES_PER_ENGINE  # bounded, and the slow engine still moved
    assert unreached == STAGES_PER_ENGINE - answered["slow"]


async def test_asking_one_stage_after_another_would_not_reach_the_fast_engine_in_the_bound():
    # Positive control for the test above: the old order, with the same engines and delay.
    answered = {"slow": 0, "fast": 0}

    async def sequentially():
        for candidate in candidates():
            await asyncio.sleep(DELAY if candidate[2] == "slow" else 0)
            answered[candidate[2]] += 1

    try:
        await asyncio.wait_for(sequentially(), timeout=BOUND)
    except TimeoutError:
        pass

    reached = f"sequential order reached {sum(answered.values())} of {2 * STAGES_PER_ENGINE} calls"
    assert sum(answered.values()) < 2 * STAGES_PER_ENGINE, reached
    assert answered["fast"] < STAGES_PER_ENGINE, f"{reached}; fast {answered['fast']}"
    print(f"{reached} (slow {answered['slow']}, fast {answered['fast']}) in {BOUND}s")


START = datetime(2026, 1, 1, tzinfo=UTC)


def at(minutes):
    return START + timedelta(minutes=minutes)


def test_time_at_a_gate_and_time_paused_do_not_count_and_overlaps_count_once():
    events = [
        ("run.gate_opened", None, {"gate_id": "g"}, at(10)),
        ("run.phase_changed", "paused", {}, at(20)),  # paused inside the open gate
        ("run.gate_closed", None, {"gate_id": "g"}, at(30)),
        ("run.phase_changed", "running", {}, at(40)),  # the pause lasted 20 to 40
        ("run.phase_changed", "paused", {}, at(50)),  # still paused now
    ]
    # 100 minutes since the start; out: 10 to 40 (gate and pause) and 50 to 100 (pause).
    assert time_worked(START, at(100), events) == timedelta(minutes=20)


def test_with_nothing_recorded_the_whole_time_counts():
    assert time_worked(START, at(90), []) == timedelta(minutes=90)
