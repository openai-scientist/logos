"""The batch ledger: past its target a run still opens and the ledger says so once; past its hard
cap a run is refused before it opens; each finished run adds its cost at list price; two processes
writing at once lose nothing. Nothing is paid."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from logos_eval import cli, drive, ledger, plant


@pytest.fixture
def ledgers(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "LEDGERS", tmp_path / "ledgers")
    return tmp_path / "ledgers"


def test_a_run_is_held_at_its_cap_then_counted_at_its_cost(ledgers):
    first = ledger.open_run("small", 400.0, 500.0, 70.0, "logos", "abc")
    assert first["spent_or_held_before_usd"] == 0 and not first["past_target"]
    second = ledger.open_run("small", 400.0, 500.0, 70.0, "plain_agent", "abc")
    assert second["spent_or_held_before_usd"] == 70.0  # the first, still open, at its cap
    assert second["open_runs"] == 2
    held = ledger.close_run("small", first["ticket"], "run-1", 21.79)
    assert held["spent_usd"] == pytest.approx(21.79)
    assert held["held_by_open_runs_usd"] == 70.0 and held["open_runs"] == 1
    kept = json.loads((ledgers / "small.json").read_text("utf-8"))
    assert [r["usd"] for r in kept["runs"]] == [21.79, None]
    assert (kept["target_usd"], kept["hard_usd"], kept["over_target_usd"]) == (400.0, 500.0, 0)


def test_past_the_target_a_run_still_opens_and_the_ledger_says_so_once(ledgers):
    one = ledger.open_run("small", 100.0, 150.0, 60.0, "logos", "abc")
    ledger.close_run("small", one["ticket"], "run-1", 55.0)
    two = ledger.open_run("small", 100.0, 150.0, 50.0, "logos", "abc")
    assert two["past_target"]
    three = ledger.open_run("small", 100.0, 150.0, 20.0, "plain_agent", "abc")
    assert three["past_target"]
    kept = ledger.read("small")
    (event,) = kept["events"]
    assert event["event"] == "target_reached" and event["spent_or_held_usd"] == 55.0
    assert event["at"] and len(kept["runs"]) == 3
    assert kept["over_target_usd"] == pytest.approx(55.0 + 50.0 + 20.0 - 100.0)


def test_past_the_hard_cap_a_run_is_refused_in_one_sentence(ledgers):
    one = ledger.open_run("small", 100.0, 150.0, 60.0, "logos", "abc")
    ledger.close_run("small", one["ticket"], "run-1", 120.0)
    with pytest.raises(plant.CaseError) as refused:
        ledger.open_run("small", 100.0, 150.0, 50.0, "logos", "abc")
    said = str(refused.value)
    assert "hard cap of 150.00" in said and "lower --max-usd, raise --batch-hard-usd" in said
    assert said.count(". ") == 0 and said.endswith(".")
    assert len(ledger.read("small")["runs"]) == 1  # nothing was opened


WRITER = """
import sys
from pathlib import Path
from logos_eval import ledger
ledger.LEDGERS = Path(sys.argv[1])
for n in range(20):
    held = ledger.open_run("small", 1000.0, 2000.0, 1.0, sys.argv[2], str(n))
    ledger.close_run("small", held["ticket"], f"{sys.argv[2]}-{n}", 0.5)
"""


def test_two_processes_writing_at_once_lose_no_run(ledgers):
    writers = [
        subprocess.Popen([sys.executable, "-c", WRITER, str(ledgers), arm])
        for arm in ("logos", "plain_agent")
    ]
    assert [w.wait(120) for w in writers] == [0, 0]
    kept = ledger.read("small")
    assert len(kept["runs"]) == 40 and all(r["usd"] == 0.5 for r in kept["runs"])
    assert kept["spent_usd"] == pytest.approx(20.0) and kept["open_runs"] == 0
    assert not (ledgers / "small.lock").exists()


def test_the_command_refuses_before_it_reaches_the_platform(ledgers, monkeypatch, capsys):
    one = ledger.open_run("small", 80.0, 100.0, 90.0, "logos", "abc")
    ledger.close_run("small", one["ticket"], "run-1", 90.0)

    async def never(*args, **kwargs):
        raise AssertionError("the run was opened")

    monkeypatch.setattr(drive, "play", never)
    argv = ["run", "abc", "--max-usd", "20", "--batch", "small", "--batch-usd", "80",
            "--batch-hard-usd", "100"]  # fmt: skip
    assert cli.main(argv) == 2 and "hard cap" in capsys.readouterr().err


def test_a_run_past_the_target_runs_is_told_loudly_and_adds_its_cost(ledgers, monkeypatch, capsys):
    one = ledger.open_run("small", 30.0, 100.0, 25.0, "logos", "abc")
    ledger.close_run("small", one["ticket"], "run-1", 25.0)
    seen = {}

    async def play(code, client, **kwargs):
        seen.update(kwargs)
        return {"id": "run-7", "usd": 12.5, "ended": "finished"}

    monkeypatch.setattr(drive, "play", play)
    monkeypatch.setenv("BENCH_PLATFORM_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("BENCH_PLATFORM_TOKEN", "t")
    argv = ["run", "abc", "--max-usd", "20", "--workspace", "execution", "--batch", "small",
            "--batch-usd", "30", "--batch-hard-usd", "100"]  # fmt: skip
    assert cli.main(argv) == 0
    loud = capsys.readouterr().err
    assert "PAST ITS TARGET" in loud and "25.00" in loud and "target 30.00" in loud
    assert (seen["first"], seen["last"]) == ("design", "execution")
    assert seen["batch"]["name"] == "small" and seen["batch"]["past_target"]
    entry = ledger.read("small")["runs"][-1]
    assert (entry["run"], entry["usd"], entry["cap_usd"]) == ("run-7", 12.5, 20.0)


def test_a_batch_needs_its_target_and_its_hard_cap(ledgers):
    assert cli.main(["run", "abc", "--max-usd", "20", "--batch", "small"]) == 2
    argv = ["run", "abc", "--max-usd", "20", "--batch", "small", "--batch-usd", "400"]
    assert cli.main(argv) == 2
