"""A dropped connection does not end a run: a read is made again, and a write whose answer was
lost goes on from what the platform recorded of it, never sent twice blindly."""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter

import httpx
import pytest

from logos_eval import drive, trace
from tests import test_drive as real

W = "00000000-0000-0000-0000-00000000000a"
PROJECT = "00000000-0000-0000-0000-00000000000b"
SPACE = f"/projects/{PROJECT}/workspaces/{W}"


class Cut(httpx.AsyncByteStream):
    """A stream of records whose connection drops after ``keep`` of them."""

    def __init__(self, text: list[str], keep: int) -> None:
        self.text, self.keep = text, keep

    async def __aiter__(self):
        for one in self.text[: self.keep]:
            yield one.encode()
        raise httpx.RemoteProtocolError("peer closed connection")


class Study:
    """A platform of one Workspace that records each write under the id of its request. ``drops``:
    (method, end of the route, when), each once: ``before`` the platform saw the request, or
    ``after`` it did what was asked, or ``refused`` when nothing listens."""

    def __init__(self, *drops: tuple[str, str, str]) -> None:
        self.drops, self.records, self.did = list(drops), [], Counter()
        self.later: list[tuple[str, dict, str]] = []  # what a long request writes after a while
        self.cut: int | None = None

    def write(self, kind: str, payload: dict, correlation: str) -> None:
        self.records.append({"seq": len(self.records) + 1, "kind": kind, "payload": payload,
                             "correlation_id": correlation})  # fmt: skip

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix(drive.API)
        drop = next((d for d in self.drops if d[0] == request.method and path.endswith(d[1])), None)
        if drop:
            self.drops.remove(drop)
        if drop and drop[2] == "refused":
            raise httpx.ConnectError("connection refused", request=request)
        if drop and drop[2] == "before":
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        data = self.read(path, request) if request.method == "GET" else self.act(path, request)
        if drop:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return (
            data if isinstance(data, httpx.Response) else httpx.Response(200, json={"data": data})
        )

    def read(self, path: str, request: httpx.Request):
        if path.endswith("/events"):
            after = int(request.url.params["after"])
            text = [f"event: record\ndata: {json.dumps(r)}\n\n" for r in self.records[after:]]
            if self.cut is not None:
                keep, self.cut = self.cut, None
                return httpx.Response(200, stream=Cut(text, keep))
            return httpx.Response(200, text="".join(text))
        if path.endswith("/workspaces"):
            if self.later:
                self.write(*self.later.pop(0))
            return [{"id": W, "kind": "execution", "last_seq": len(self.records)}]
        if path.endswith("/projects"):
            return [{"id": PROJECT, "name": "Study"}] if self.did["/projects"] else []
        return []

    def act(self, path: str, request: httpx.Request):
        asked = request.headers["X-Request-ID"]
        route = path.removeprefix(SPACE)
        self.did[route] += 1
        if route.endswith("/turns"):
            turn = f"t{self.did[route]}"
            said = json.loads(request.content)["text"]
            self.write("turn.started", {"turn_id": turn, "role": "assistant", "said": said}, turn)
            return {"turn_id": turn}
        if route == "/execution/seal":
            self.write("execution.seal_opened", {}, asked)
        elif route == "/data/verify":
            self.write("job.queued", {"job_id": "j1"}, asked)
            return {"id": "j1", "status": "queued"}
        elif route == "/execution/package":  # the review works on after the connection dropped
            critic = {"turn_id": "c1", "role": "critic"}
            self.write("final_review.started", {}, asked)
            self.write("turn.started", critic, "c1")
            self.later = [("agent.reasoning", critic, "c1"), ("turn.finished", critic, "c1"),
                          ("object.committed", {}, asked)]  # fmt: skip
        elif route == "/projects":
            return {"id": PROJECT}
        return {}


@pytest.fixture(autouse=True)
def soon(monkeypatch):
    for name, seconds in (("LANDED_S", 0.02), ("CALM_S", 0.05), ("RECONNECT_S", 3.0)):
        monkeypatch.setattr(drive, name, seconds)


def _with(study: Study, go):
    async def run():
        transport = httpx.MockTransport(study)
        async with httpx.AsyncClient(
            base_url="http://platform", transport=transport, timeout=600
        ) as client:
            api = drive.Platform(client)
            api.reached = True
            return api, await go(api)

    return asyncio.run(run())


def test_a_read_that_lost_its_answer_is_made_again_and_both_calls_are_kept():
    """Bench run 1221-111401-f954 ended here: a poll of the Workspaces lost its answer."""
    study = Study(("GET", "/workspaces", "before"), ("GET", "/workspaces", "refused"))
    api, listed = _with(study, lambda api: api.get(f"/projects/{PROJECT}/workspaces"))
    assert listed[0]["id"] == W
    lost, refused, done = api.calls
    assert (lost["status"], refused["status"], done["status"]) == ("lost", "lost", "200")
    assert lost["why"].startswith("RemoteProtocolError: Server disconnected")
    assert lost["timeout_s"] == 600 and lost["start"] and lost["end"]


@pytest.mark.parametrize(
    ("route", "body", "gives"),
    [
        (f"{SPACE}/sessions/s/turns", {"text": "Go on."}, {"turn_id": "t1"}),
        (f"{SPACE}/execution/seal", {"reason": "The plan is locked."}, None),
        (f"{SPACE}/data/verify", {}, {"id": "j1", "status": "queued"}),
        ("/projects", {"name": "Study"}, {"id": PROJECT, "name": "Study"}),
        (f"{SPACE}/execution/package", {"title": "T"}, None),
    ],
)
@pytest.mark.parametrize("when", ["after", "before", "refused"])
def test_a_write_that_lost_its_answer_is_done_once(route, body, gives, when):
    study = Study(("POST", route, when))
    # a critic whose turn was left open long before is not at work on this write
    study.write("turn.started", {"turn_id": "old", "role": "critic"}, "old")
    api, got = _with(study, lambda api: api.post(route, **body))
    assert study.did == {route.removeprefix(SPACE): 1}
    if when == "after":  # what the answer would have given, read from what the platform recorded
        assert got == gives
    lost = next(c for c in api.calls if c["status"] == "lost")
    said = {"after": "the platform had recorded it: not sent again",
            "before": "the platform recorded nothing of it: sent again"}  # fmt: skip
    assert lost.get("recovery") == said.get(when)
    if route.endswith("/package"):  # the bench went on once the package was made, not before
        assert when != "after" or study.records[-1]["kind"] == "object.committed"


def test_the_same_words_said_twice_are_two_turns_and_the_lost_one_is_the_second():
    study = Study()
    route = f"{SPACE}/sessions/s/turns"

    async def go(api):
        first = await api.post(route, text="Go on.")
        study.drops.append(("POST", "/turns", "before"))
        return first, await api.post(route, text="Go on.")

    _, (first, second) = _with(study, go)
    assert (first["turn_id"], second["turn_id"]) == ("t1", "t2")
    assert study.did["/sessions/s/turns"] == 2


def test_a_stream_of_records_that_is_cut_goes_on_after_its_last_record():
    study = Study()
    for n in range(5):
        study.write("object.committed", {"n": n}, "x")
    study.cut = 3
    api, found = _with(study, lambda api: api.records(SPACE, 5))
    assert [r["seq"] for r in found] == [1, 2, 3, 4, 5]
    assert [(c["status"], c["records"]) for c in api.calls] == [("lost", 3), ("200", 2)]


def test_a_platform_that_stays_away_ends_the_run_with_the_call_that_failed(monkeypatch):
    monkeypatch.setattr(drive, "RECONNECT_S", 0.1)
    study = Study(*[("GET", "/workspaces", "refused")] * 9)

    async def go(api):
        with pytest.raises(httpx.ConnectError):
            await api.get(f"/projects/{PROJECT}/workspaces")
        tried = len(api.calls)
        with pytest.raises(httpx.ConnectError):  # the reads at the end do not wait again
            await api.get(f"/projects/{PROJECT}/workspaces")
        return tried

    api, tried = _with(study, go)
    assert tried == 2 and len(api.calls) == 3
    assert api.calls[-1]["why"] == "ConnectError: connection refused"


@pytest.mark.parametrize("read", ["get", "records", "post"])
def test_a_refusal_leaves_an_event_with_its_code_place_time_and_reason(read):
    """Bench runs 1221-105537-c0ba, 574f and af6a: why the platform refused was in run.json only."""
    said = {"error": {"code": "REVIEW_REQUIRED", "message": "Complete an independent review"}}
    calls = {"get": lambda api: api.get(f"{SPACE}/data/handoff"),
             "records": lambda api: api.records(SPACE, 5),
             "post": lambda api: api.post(f"{SPACE}/data/revisions/1/publish")}  # fmt: skip

    async def go(api):
        with pytest.raises(drive.Refused):
            await calls[read](api)

    api, _ = _with(lambda request: httpx.Response(409, json=said), go)
    (event,) = drive.own_events(api.calls, [], [{"id": W, "kind": "data"}])
    assert (event["status"], event["code"]) == ("409", "REVIEW_REQUIRED")
    assert event["why"] == "Complete an independent review"
    assert event["workspace"] == "data" and event["parent"] == f"workspace:{W}"
    assert event["start"] and event["kind"].startswith(("GET /projects/", "POST /projects/"))


class Dropping(httpx.AsyncBaseTransport):
    """The real platform behind a connection that drops the answer of the first call to each
    route, reads and writes alike, once the platform has done what was asked."""

    def __init__(self) -> None:
        self.inner, self.seen = httpx.AsyncHTTPTransport(), set()

    async def handle_async_request(self, request):
        answer = await self.inner.handle_async_request(request)
        route = request.method, re.sub(r"[0-9a-f-]{36}", "{id}", request.url.path)
        if route in self.seen or route[1].endswith(("/csrf-token", "/events")):
            return answer
        self.seen.add(route)
        await answer.aread()
        await answer.aclose()
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")


def _dropped_client(url, said):
    return httpx.AsyncClient(
        base_url=url, cookies=said["cookies"], headers={"Origin": said["origin"]}, timeout=300,
        transport=Dropping(),
    )  # fmt: skip


@pytest.mark.slow
def test_a_run_whose_every_route_drops_once_ends_as_one_that_never_did(tmp_path, monkeypatch):
    real._desk(tmp_path, monkeypatch)
    monkeypatch.setattr(drive, "CALM_S", 5.0)
    monkeypatch.setattr(drive, "LANDED_S", 0.5)

    async def go(url, said):
        async with _dropped_client(url, said) as client:
            return await drive.play(
                "abc", client, last="data", max_usd=1, person=real.Scripted, poll_s=0.2
            )

    with real.platform("blank") as (url, said):
        run = asyncio.run(go(url, said))
    assert (run["ended"], run["not_read"]) == ("no_product", {}), run["why"]
    tree = trace.load(tmp_path / "runs" / run["id"])
    lost = [e for e in tree if e["layer"] == "http" and e["status"] == "lost"]
    writes = [e for e in lost if not e["kind"].startswith("GET")]
    assert len(lost) > len(writes) > 5
    assert {e["recovery"] for e in writes} == {"the platform had recorded it: not sent again"}
    assert sum(e["kind"] == "workspace" for e in tree) == 1
    said = [e["text"] for e in tree if e["kind"] == "turn" and e["role"] == "assistant"]
    assert len(said) == len(set(said)), said  # no turn was started twice
    found = {k: c for k, c in run["checks"].items() if not c["ok"] and k != "request_ids"}
    assert not found, found


@pytest.mark.slow
def test_the_seal_is_opened_once_and_one_package_made_when_their_answers_are_lost(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(drive, "CALM_S", 5.0)
    monkeypatch.setattr(drive, "LANDED_S", 0.5)

    async def go(url, said):
        async with _dropped_client(url, said) as client:
            api = drive.Platform(client)
            await api.sign_in()
            run = drive.Run(api, real.Scripted(tmp_path / "desk"), tmp_path, 1, said["project"],
                            poll_s=0.2)  # fmt: skip
            path = f"/projects/{said['project']}/workspaces/{said['workspace']}"
            source = drive.Space(said["workspace"], "design", path)
            await run.execution(await run.hand_on(source, "execution", "Run the locked design"))
            await run.leave()
            return run

    with real.platform("locked") as (url, said):
        run = asyncio.run(go(url, said))
    kinds = Counter(r["kind"] for r in run.spaces["execution"].records)
    assert kinds["execution.seal_opened"] == 1
    done = Counter(k["answer"]["do"] for k in run.person.kept)
    assert done["open_seal"] == 1 and done["package"] == 1, done
    dropped = [c for c in run.platform.calls if c["status"] == "lost" and c["method"] == "POST"]
    lost = {c["path"].rsplit("/", 1)[-1]: c["recovery"] for c in dropped}
    # the locked plan was approved with its lock: its link needs no decision and no answer
    assert {"seal", "package", "links", "runs"} <= set(lost), lost
    # on a slow machine a conclusion may come before the platform froze the reading: refused, so
    # nothing of it is recorded and it is truly sent again
    lost.pop("conclusions", None)
    assert set(lost.values()) == {"the platform had recorded it: not sent again"}, lost
