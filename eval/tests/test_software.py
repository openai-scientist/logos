"""What a run takes of the machine, and the table that reads runs as software."""

from __future__ import annotations

import json
import sys

from logos_eval import software, usage


def _sample(at, name, ram, cpu=100.0):
    return {"at": at, "name": name, "ram_mb": ram, "cpu_percent": cpu}


def test_a_line_of_docker_stats_is_read_and_a_starting_container_is_not():
    line = '\x1b[H{"Name":"box","CPUPerc":"150.5%","MemUsage":"1.5GiB / 4GiB"}'
    assert usage.sample(line) == {"name": "box", "ram_mb": 1610.6, "cpu_percent": 150.5}
    assert usage.sample('{"Name":"box","CPUPerc":"--","MemUsage":"-- / --"}') is None
    assert usage.sample("not json") is None


def test_memory_is_added_only_for_containers_alive_together():
    together = usage.summed([_sample(0, "a", 100), _sample(1, "b", 50), _sample(2, "a", 120)])
    assert together["peak_ram_mb"] == 170 and together["containers"] == 2
    apart = usage.summed([_sample(0, "a", 100), _sample(60, "b", 50)])
    assert apart["peak_ram_mb"] == 100
    assert together["cpu_seconds"] == 2.0 and apart["cpu_seconds"] == 0.0


def test_a_run_nobody_sampled_says_so_and_is_never_zero():
    watch = usage.Watch(lambda name: None, ("no-such-program",))
    watch.start()
    watch.stop()
    made = watch.result()
    assert made["peak_ram_mb"] is None and "did not start" in made["why"]
    assert made["sandbox"]["cpu_seconds"] is None


def test_only_the_containers_of_the_run_are_counted():
    held = {"CPUPerc": "1%", "MemUsage": "10MB / 1GB"}
    said = "\n".join(json.dumps(held | {"Name": n}) for n in "ab")
    watch = usage.Watch(lambda name: "sandbox" if name == "a" else None,
                        (sys.executable, "-c", f"print({said!r})"))  # fmt: skip
    watch.start()
    watch._reader.join(timeout=20)
    watch.stop()
    assert watch.result(1)["sandbox"]["samples"] == 1


def _run(start, end, ended="finished", **more):
    at = "2026-01-01T{}:00+00:00"
    return {"started": at.format(start), "finished": at.format(end), "ended": ended, **more}


def test_the_table_counts_every_run_and_tells_the_n_of_each_figure():
    tool = {"layer": "tool", "kind": "x", "duration_ms": 1000, "status": "failed"}
    kept = [
        ("a", _run("00:00", "01:00", peak_ram_mb=10.0), [tool], "data only", 500),
        ("b", _run("00:30", "01:30", ended="crashed"), [tool | {"status": "ok"}], "data only", 500),
    ]
    first = next(r for r in software.table(kept, None) if r["cut"] == "all")
    assert (first["runs"], first["finished"], first["other ends"]) == (2, 1, "crashed 1")
    assert first["hours open"] == 1.5 and first["finished an hour"] == 0.67
    assert first["peak_ram_mb n"] == 1 and first["cpu_s median"] is None
    assert first["tool calls not done, share"] == 0.5
    assert first["wall_s p95"] is None  # two runs are too few for a tail
    shown = {r["figure"]: r["data only, all"] for r in software.turned(software.table(kept, None))}
    assert shown["runs"] == 2 and shown["cpu_s median"] is None
