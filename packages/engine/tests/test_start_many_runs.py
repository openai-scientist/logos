"""A start over thousands of finished runs ends inside the engine's health window."""

import json
import re
import time
from pathlib import Path

COMPOSE = Path(__file__).resolve().parents[3] / "deploy" / "docker-compose.prod.yml"
RUN_COUNT = 5000


def _health_window_seconds() -> float:
    """Compose lets an engine fail `retries` probes, one every `interval`, before it is down."""
    text = COMPOSE.read_text(encoding="utf-8")
    block = text.split("x-engine-health:", 1)[1].split("\n\n", 1)[0]
    interval = int(re.search(r"interval: (\d+)s", block).group(1))
    retries = int(re.search(r"retries: (\d+)", block).group(1))
    return float(interval * retries)


async def test_a_start_over_5000_finished_runs_ends_inside_the_health_window(make):
    h = await make()
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    source = h.runs_root / run_id
    record = json.loads((source / "run.json").read_text())
    request = json.loads((source / "request.json").read_text())
    await h.stop()

    for number in range(RUN_COUNT - 1):
        directory = h.runs_root / f"run-copy{number:06d}"
        directory.mkdir()
        copy_record = {**record, "engine_run_id": directory.name, "stage_run_id": f"sr-{number}"}
        (directory / "run.json").write_text(json.dumps(copy_record))
        (directory / "request.json").write_text(
            json.dumps({**request, "stage_run_id": f"sr-{number}"})
        )

    started = time.monotonic()
    await h.start()
    elapsed = time.monotonic() - started

    assert len(h.manager.runs) == RUN_COUNT  # the matcher sees every directory
    assert elapsed < _health_window_seconds(), f"start took {elapsed:.1f}s"
