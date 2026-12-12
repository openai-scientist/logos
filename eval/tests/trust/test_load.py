"""The grid of table sizes, the levels of load and the reading of docker stats, with the platform
simulated: the real run needs a stack and is done by hand."""

import asyncio
import json

import pytest

from logos_eval.trust import hosts, load


def test_the_targets_are_the_old_packages_and_grow_past_the_last_step():
    assert load.target("read", 1_000, 170) == 2
    assert load.target("screening", 50_000, 170) == 80
    assert load.target("screening", 50_000, 20) == 80 * 0.25
    assert load.target("screening", 200_000, 170) == 80 * 4  # in proportion to the rows
    assert load.target("unknown", 1_000, 170) is None
    assert "f83dc9bb2" in load.SOURCE


def test_the_table_has_the_size_asked():
    lines = load.table_csv(50, 20).decode().splitlines()
    assert len(lines) == 51 and len(lines[0].split(",")) == 20
    assert load.table_csv(5, 20, seed=1) == load.table_csv(5, 20, seed=1)


def test_the_grid_runs_all_eight_sizes_and_names_the_phases_over_target():
    async def measure(rows, columns, data):
        assert data.count(b"\n") == rows + 1
        slow = rows == 200_000 and columns == 170
        return {"intake": 0.1, "checks": 999.0 if slow else 0.1}

    cells = asyncio.run(load.grid(measure, rows=(5, 10, 20, 40), columns=(20, 170)))
    assert len(cells) == 8
    report = load.grid_report(cells)
    assert "chẩn đoán, không phải số benchmark" in report and load.SOURCE in report
    assert load.over_target(cells) == []  # no cell here is of a size that is slow
    assert load.over_target(
        [{"rows": 200_000, "columns": 170, "seconds": {"intake": 1.0, "checks": 999.0}}]
    ) == ["200000x170 checks: 999.0 s > 320.0 s"]
    assert "Pha vượt mốc: không" in report


def test_the_default_grid_is_four_row_counts_by_two_widths():
    assert (len(load.GRID_ROWS), len(load.GRID_COLUMNS)) == (4, 2)


class FakeSampler(hosts.Sampler):
    def __init__(self):
        super().__init__(
            read=lambda: {"platform": {"cpu_pct": 50.0, "mem_bytes": 2 * 1024**3}}, every=0.01
        )


def test_each_level_of_load_records_latency_errors_cpu_and_memory():
    async def study(level, i):
        await asyncio.sleep(0.03)
        if level == 5 and i == 0:
            raise RuntimeError("the platform fell over")
        return {"turn_s": [level * 1.0, level * 2.0], "errors": 1 if level == 10 else 0, "ok": True}

    results = asyncio.run(load.levels(study, (1, 5, 10), sampler=FakeSampler))
    assert [r["studies"] for r in results] == [1, 5, 10]
    assert results[0]["turn_latency_s"]["median"] == pytest.approx(1.5)
    assert results[1]["errors"] == 1 and results[1]["studies_ok"] == 4  # one study broke
    assert results[2]["errors"] == 10
    host = results[0]["hosts"]["containers"]["platform"]
    assert host["cpu_peak_pct"] == 50.0 and host["mem_peak_mib"] == 2048
    text = load.levels_report(results)
    assert "chẩn đoán" in text and "CPU đỉnh 50%" in text and "RAM đỉnh 2048 MiB" in text


def test_docker_stats_are_read_into_cpu_and_bytes():
    out = "\n".join(
        json.dumps(r)
        for r in (
            {"Name": "management", "CPUPerc": "12.5%", "MemUsage": "512MiB / 7.7GiB"},
            {"Name": "db", "CPUPerc": "0.00%", "MemUsage": "1.5GiB / 7.7GiB"},
        )
    )
    got = hosts.parse(out)
    assert got["management"] == {"cpu_pct": 12.5, "mem_bytes": 512 * 1024**2}
    assert got["db"]["mem_bytes"] == pytest.approx(1.5 * 1024**3)
    with pytest.raises(ValueError):
        hosts.parse(json.dumps({"Name": "x", "CPUPerc": "1%", "MemUsage": "lots / 1GiB"}))
