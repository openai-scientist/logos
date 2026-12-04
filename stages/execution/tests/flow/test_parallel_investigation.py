"""An explore round with one investigator for each hypothesis, side by side, then the Engineer who
consolidates. The same scripted analyses run with the stage's ``concurrency`` at 1 (the Engineer
alone, one turn after another) and at 3 (the investigators): the published result must hold the
same analyses with the same numbers, while the intervals of the model calls and of the node runs
overlap only in the second run. The checks are on data the run recorded."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from pathlib import Path
from typing import Any

from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness

from logos_execution import explore, investigators
from tests.flow.test_engine import drive, turn, uploaded
from tests.support import world

ORIGINAL_EXECUTE = explore._execute
HYPOTHESES = ("H1", "H2")
#: What the sessions of an investigator and of the Engineer cannot do, by tool name.
ENGINEER_ONLY = {
    "ask_researcher",
    "choose_findings",
    "run_locked",
    "request_unseal",
    "accept_claim",
}


class Clock:
    """The intervals in which the scripted model answered and a node ran, with their agents."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float, float]] = []
        self.nodes: list[tuple[str, float, float, str]] = []
        self.lock = threading.Lock()

    def widest(self, spans: list[tuple[float, float]]) -> int:
        """The most intervals that were open at one moment."""
        edges = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans], key=lambda e: e)
        open_now = widest = 0
        for _, step in edges:
            open_now += step
            widest = max(widest, open_now)
        return widest


class Explorer:
    """One model for every role. An investigator of H runs its planned program and its comparison
    and asks for another hypothesis's once; the Engineer, when no investigator ran, does the same
    analyses itself, then ends the tree with no finding to confirm."""

    max_tokens = 1

    def __init__(self, forks: dict[str, str | None], clock: Clock) -> None:
        self.forks, self.clock = forks, clock
        self.seen: dict[str, list[list[str]]] = {}
        self.tools_given: dict[str, set[str]] = {}
        self._ids = 0

    def _calls(
        self, agent: str, messages: list[dict[str, Any]]
    ) -> list[tuple[str, dict[str, Any]]]:
        step = sum(1 for m in messages if m["role"] == "assistant")
        if agent.startswith("investigator-"):
            hid = agent.removeprefix("investigator-")
            other = next(h for h in HYPOTHESES if h != hid)
            script = [
                turn(("analyze", {"hypothesis_id": hid})),
                turn(("analyze", {"hypothesis_id": other})),
            ]
            if self.forks[hid]:
                script.append(turn(("analyze", {"hypothesis_id": hid, "fork": self.forks[hid]})))
            script.append(turn(("finish", {"note": f"{hid} was investigated."})))
        else:
            alone = "Their notes" not in messages[1]["content"]
            script = []
            if alone:
                for hid in HYPOTHESES:
                    script.append(turn(("analyze", {"hypothesis_id": hid})))
                    if self.forks[hid]:
                        script.append(
                            turn(("analyze", {"hypothesis_id": hid, "fork": self.forks[hid]}))
                        )
            script += [
                turn(("read_object", {"name": "tree"})),
                turn(("choose_findings", {"findings": [], "reasons": "Nothing to confirm."})),
                turn(("finish", {"reason": "done"})),
            ]
        return script[step] if step < len(script) else turn(("finish", {}))

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        import asyncio

        system = messages[0]["content"]
        if system.startswith("You are the Exploration Reader"):
            return Reply(content='{"findings": []}', usage=Usage(10, 5))
        if system.startswith("You are the investigator of hypothesis "):
            agent = "investigator-" + system.split("hypothesis ")[1][:2]
        else:
            agent = "engineer"
        self.tools_given.setdefault(agent, {t["function"]["name"] for t in tools})
        self.seen.setdefault(agent, []).append([m.get("content") or "" for m in messages])
        began = time.monotonic()
        await asyncio.sleep(0.05)
        calls = self._calls(agent, messages)
        built = []
        for name, args in calls:
            self._ids += 1
            built.append(ToolCall(f"call-{self._ids}", name, json.dumps(args)))
        with self.clock.lock:
            self.clock.calls.append((agent, began, time.monotonic()))
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))


async def run_round(tmp_path: Path, concurrency: int, monkeypatch) -> dict[str, Any]:
    made = world.build(tmp_path / "world")
    made = dataclasses.replace(made, plan={**made.plan, "row_mode": "explore"})
    forks = {
        hid: next(
            (f["name"] for f in (made.plan["robustness"].get(hid) or {}).get("forks", [])), None
        )
        for hid in HYPOTHESES
    }
    clock = Clock()
    model = Explorer(forks, clock)
    real = ORIGINAL_EXECUTE

    def timed(ctx, ws, node):
        began = time.monotonic()
        time.sleep(0.1)  # a node takes time, as a fit on the rows does
        real(ctx, ws, node)
        with clock.lock:
            clock.nodes.append((node["node_id"], began, time.monotonic(), node["hypothesis_id"]))

    monkeypatch.setattr(explore, "_execute", timed)
    from logos_execution.engine import build_spec

    h = EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings={**world.FAST, "concurrency": concurrency},
    )
    started = await h.start()
    async with started:
        state = await drive(started, made, answer="none")
        assert state["phase"] == "published", state
        files = {name: body for name, (_meta, body) in uploaded(started).items()}
    return {"files": files, "model": model, "clock": clock}


def analyses_of(files: dict[str, bytes]) -> dict[tuple[str, str], tuple[Any, ...]]:
    """What each analysis of the tree says, by the hypothesis and the comparison it ran: node ids
    depend on the order of the runs, the numbers do not."""
    nodes = json.loads(files["research_tree.json"])["nodes"]
    found = {}
    for n in nodes:
        estimate = n["estimate"] or {}
        found[(n["hypothesis_id"], n.get("line", "")[:0] + str(n["stage"]) + str(n["kind"]))] = (
            estimate.get("value"),
            estimate.get("ci_low"),
            estimate.get("ci_high"),
            n["p_raw"],
            n["p_bh"],
            n["status"],
        )
    return found


async def test_hypotheses_are_investigated_side_by_side_and_the_package_keeps_its_content(
    tmp_path, monkeypatch
):
    alone = await run_round(tmp_path / "alone", 1, monkeypatch)
    side = await run_round(tmp_path / "side", 3, monkeypatch)

    # the intervals overlap with the investigators, and with no overlap when the Engineer is alone
    # (the positive control of the same measure)
    investigated = [(a, b) for who, a, b in side["clock"].calls if who.startswith("investigator-")]
    assert side["clock"].widest(investigated) >= len(HYPOTHESES)
    assert side["clock"].widest([(a, b) for _, a, b in alone["clock"].calls]) == 1
    assert side["clock"].widest([(a, b) for _, a, b, _ in side["clock"].nodes]) >= 2
    assert alone["clock"].widest([(a, b) for _, a, b, _ in alone["clock"].nodes]) == 1
    assert {who for who, *_ in side["clock"].calls} >= {"investigator-H1", "investigator-H2"}
    assert all(who == "engineer" for who, *_ in alone["clock"].calls)

    # every node has an id of its own, whatever order they ran in
    ids = [n for n, *_ in side["clock"].nodes]
    assert len(ids) == len(set(ids)) == len(alone["clock"].nodes)

    # the investigators have the tools that read and compute, none of the Engineer's decisions
    for hid in HYPOTHESES:
        given = side["model"].tools_given[f"investigator-{hid}"]
        assert given <= investigators.TOOLS | {"finish"} and "analyze" in given
        assert not given & ENGINEER_ONLY
    assert ENGINEER_ONLY & side["model"].tools_given["engineer"] >= {"choose_findings"}
    # a call that names another hypothesis is refused, and the answer says whose it is
    asked = side["model"].seen["investigator-H1"][2]
    assert any("you investigate H1; H2 has its own investigator" in m for m in asked)
    # the Engineer's task carries what the investigators wrote
    task = side["model"].seen["engineer"][0][1]
    assert "H1: H1 was investigated." in task and "H2: H2 was investigated." in task

    # the published package holds the same files and the same analyses with the same numbers
    assert set(side["files"]) == set(alone["files"])
    assert analyses_of(side["files"]) == analyses_of(alone["files"])
    assert len(analyses_of(side["files"])) >= len(HYPOTHESES)
    records = [json.loads(r["files"]["records.json"]) for r in (side, alone)]
    for r in records:
        r.pop("engine_run_id")
    assert records[0] == records[1]
