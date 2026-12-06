"""No estimate of the data is in the workspace before the unseal."""

import json
from collections.abc import Iterator
from typing import Any

from logos_engine.harness import Actor

from tests.support import world
from tests.support.world import call


def planned_world(tmp_path, **settings):
    ctx, ws = world.world(tmp_path, settings=settings)
    world.fill(ctx, ws, until="design_diagnosis")
    return ctx, ws


def numbers(value: Any) -> Iterator[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from numbers(item)


def workspace_holds(ws, target: float) -> bool:
    """Whether any number of any object of the workspace equals ``target`` (or its negative) to
    six significant digits."""
    for name in ws.names():
        stored = json.loads(json.dumps(ws.get(name), default=str))
        if any(abs(abs(x) - abs(target)) <= 1e-6 * abs(target) for x in numbers(stored)):
            return True
    return False


def test_no_estimate_of_the_data_is_in_the_workspace_before_the_unseal(tmp_path):
    ctx, ws = planned_world(tmp_path)
    call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    frame = world.make_frame()
    remote = frame["JobSat"][frame["RemoteWork"] == "Remote"].mean()
    in_person = frame["JobSat"][frame["RemoteWork"] == "In-person"].mean()
    estimate = float(remote - in_person)
    assert abs(estimate) > 0.1  # a real effect, so the check below has something to find
    assert not workspace_holds(ws, estimate)
    # positive control: the matcher finds the value once an agent writes it into the workspace
    ws.put("probe", {"mean_difference": estimate}, Actor.agent)
    assert workspace_holds(ws, estimate)
