"""The driver against the real management app (its models scripted), and what a person answers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import pytest
from management.workspace.sandbox import REGISTRY, SandboxRegistry, reap_orphans

from logos_eval import drive, plant, score, tables, trace, truth


class Scripted(drive.Person):
    """A person whose answers are already decided: by what is asked, then by what it needs."""

    async def ask(self, workspace, about, shown, options):
        number = len(self.kept) + 1
        offered = {o["do"] for o in options}
        answer = self.choose(about, shown, offered)
        drive.write_json(
            self.desk / "answer" / f"{number:03}.json",
            {"from": "reasoned", "reason": "A scripted answer of a test.", **answer},
        )
        return await super().ask(workspace, about, shown, options)

    def choose(self, about, shown, offered):
        if about == "open":
            return {"do": "predict_or_test", "outcome": "y"}
        if about == "question":
            return {"do": "choose", "answer": shown["options"][0]["label"]}
        if "open_seal" in offered:
            return {"do": "open_seal"}
        for member in shown.get("members") or []:
            if member["member"] not in (shown["conclusions"] or {}):
                return {"do": "conclude", "member": member["member"],
                        "text": "I read the interval as the rule reads it."}  # fmt: skip
        if "package" in offered:
            return {"do": "package", "title": "The campaign"}
        return {"do": "stop", "why": "The scripted assistant goes no further."}


#: seconds the platform may take to start: a Docker that hangs (the app looks for its sandbox
#: when it starts) fails the test instead of holding it
START = 180


def _ready_line(server: subprocess.Popen) -> str | None:
    """The line the server prints when it is up, or None by the deadline."""
    found: list[str] = []

    def read() -> None:  # and drain the rest, so the server never waits on a full pipe
        for x in server.stdout:
            if x.startswith('{"cookies"'):
                found.append(x)

    threading.Thread(target=read, daemon=True).start()
    for _ in range(START * 10):
        if found or server.poll() is not None:
            break
        threading.Event().wait(0.1)
    return found[0] if found else None


@contextmanager
def platform(mode: str):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    script = tables.ROOT / "eval" / "tests" / "platform_server.py"
    storage = Path(tempfile.mkdtemp(prefix="logos-test-storage-"))
    server = subprocess.Popen(
        [sys.executable, str(script), mode, str(port)], cwd=tables.ROOT / "services/management",
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "STORAGE_LOCAL_ROOT": str(storage)},
    )  # fmt: skip
    try:
        line = _ready_line(server)
        assert line, (
            f"the platform stopped while starting, exit code {server.poll()}"
            if server.poll() is not None
            else f"the platform did not start within {START} s (a Docker that hangs?)"
        )
        yield f"http://127.0.0.1:{port}", json.loads(line)
    finally:
        server.kill()
        server.wait(30)
        # killed in the middle of a run, as a crash would: the next start removes its sandboxes
        reap_orphans(held=SandboxRegistry(storage / REGISTRY))
        shutil.rmtree(storage, ignore_errors=True)


def _client(url, said):
    return httpx.AsyncClient(
        base_url=url, cookies=said["cookies"], headers={"Origin": said["origin"]}, timeout=300
    )


def _desk(tmp_path, monkeypatch):
    monkeypatch.setattr(plant, "DESK", tmp_path / "desk")
    monkeypatch.setattr(plant, "PEOPLE", tmp_path / "people")
    monkeypatch.setattr(drive, "RUNS", tmp_path / "runs")
    desk = tmp_path / "desk" / "abc"
    desk.mkdir(parents=True)
    rows = "".join(f"{i},{20 + i % 50},{'yes' if i % 7 == 0 else 'no'}\n" for i in range(300))
    (desk / "calls.csv").write_text("id,age,y\n" + rows, encoding="utf-8")
    (desk / "calls.txt").write_text("age: age of the client; y: subscribed", encoding="utf-8")
    (desk / "brief.md").write_text("Who subscribes?", encoding="utf-8")
    drive.write_json(desk / "desk.json", {"file": "calls.csv", "document": "calls.txt"})


@pytest.mark.slow
def test_a_run_goes_through_the_public_api_and_keeps_every_branch(tmp_path, monkeypatch):
    _desk(tmp_path, monkeypatch)

    async def go(url, said):
        async with _client(url, said) as client:
            return await drive.play(
                "abc", client, last="data", max_usd=1, person=Scripted, poll_s=0.2
            )

    with platform("blank") as (url, said):
        run = asyncio.run(go(url, said))
    # its assistant stops with work left and asks nothing: the platform's fault, not a person's
    assert (run["ended"], run["not_read"]) == ("no_product", {}), run
    checks = run["checks"]
    # the scripted model names every call by one response id, which no provider does; the check
    # of ids is tested on its own in test_trace
    found = {k: c for k, c in checks.items() if not c["ok"] and k != "request_ids"}
    assert not found, found
    assert checks["person"]["asked"] == 1 and checks["person"]["without_source"] == 0
    folder = tmp_path / "runs" / run["id"]
    tree = trace.load(folder)
    assert {e["layer"] for e in tree} >= {"run", "software", "agent", "model", "person", "http"}
    (answer,) = [e for e in tree if e["kind"] == "answer" and e.get("call_id")]
    (asked,) = [e for e in tree if e["kind"] == "approval.requested"]
    assert answer["call_id"] == asked["data"]["call_id"] and answer["from"] == "reasoned"
    kinds = {e["kind"] for e in tree if e["layer"] == "http"}
    assert "POST /projects/{id}/datasets" in kinds and run["file_sha256"]
    # the file that describes the table is a source document, not text pasted in a message
    assert any(k.startswith("POST") and k.endswith("/data/documents") for k in kinds), kinds


@pytest.mark.slow
def test_a_design_run_starts_from_the_standard_input_with_no_assistant_in_data(
    invented, monkeypatch
):
    monkeypatch.setattr(drive, "RUNS", invented / "runs")
    code = plant.write(plant.make("bank_signal", 3))

    async def go(url, said):
        async with _client(url, said) as client:
            return await drive.play(
                code, client, first="design", last="design", max_usd=1, person=Scripted, poll_s=0.2
            )

    with platform("blank") as (url, said):
        run = asyncio.run(go(url, said))
    # its assistant leaves a plan that cannot be submitted and asks nothing: not the person's stop
    assert run["ended"] == "no_product", run["why"]
    assert set(run["used"]) == {"design"}  # its assistant starts by itself from the input
    assert [w["kind"] for w in run["workspaces"]] == ["data", "design"]
    products = json.loads((invented / "runs" / run["id"] / "products.json").read_text("utf-8"))
    (design,) = products["design"]["designs"]
    question = design["protocol"]["question"]
    assert question["hypothesis"]["direction"] == "increase"
    assert any(x["field"] == "sesoi" and x["value"] == 0.02 for x in design["suggestions"])


@pytest.mark.slow
def test_a_question_run_passes_the_data_critique_before_the_data_is_handed_on(
    invented, monkeypatch
):
    monkeypatch.setattr(drive, "RUNS", invented / "runs")
    code = plant.write(plant.make("concrete_signal", 1))

    async def go(url, said):
        async with _client(url, said) as client:
            return await drive.play(
                code, client, first="question", last="question", max_usd=1, person=Scripted,
                poll_s=0.2,
            )  # fmt: skip

    with platform("blank") as (url, said):
        run = asyncio.run(go(url, said))
    assert run["ended"] != "refused", run["why"]
    assert [w["kind"] for w in run["workspaces"]] == ["data", "question"]


@pytest.mark.slow
def test_findings_that_block_the_data_step_are_decided_by_the_person_then_published(
    invented, tmp_path
):
    """The Data step by rule, on a platform whose critique raises two findings that block
    publishing: the person decides each through the platform's route, then it publishes. The
    step alone: the test database has one connection, which a later Workspace would share with
    the critique still writing."""
    code = plant.write(plant.make("bank_signal", 1))
    (table,) = (plant.DESK / code).glob("*.csv")
    rows = table.read_text("utf-8").splitlines()
    table.write_text("\n".join([*rows, *rows[1:20]]) + "\n", "utf-8")  # a finding to cite

    class Accepts(Scripted):
        def choose(self, about, shown, offered):
            if about == "finding":
                return {"do": "accept", "needs": "I accept it as a limitation."}
            return super().choose(about, shown, offered)

    async def go(url, said):
        async with _client(url, said) as client:
            api = drive.Platform(client)
            await api.sign_in()
            person = Accepts(tmp_path / "asked")
            run = drive.Run(api, person, plant.DESK / code, 1, poll_s=0.2)
            run.project = (await api.post("/projects", name="Study of a test"))["id"]
            space = await run.data_by_rule(drive.given_of(code))
            run.handoff = await api.get(f"{space.path}/data/handoff")
            return run

    with platform("rechecked") as (url, said):
        run = asyncio.run(go(url, said))
    decided = [k for k in run.person.kept if k["question"]["about"] == "finding"]
    assert len(decided) == 2, run.person.kept
    assert run.products["data"]["published"]
    # the table is sealed, so its timing questions are withheld: what is known only after the
    # outcome is handed on as forbidden all the same
    forbidden = {c for x in run.handoff["constraints"] if x["kind"] == "forbidden_column"
                 for c in x["columns"]}  # fmt: skip
    assert "duration" in forbidden, run.handoff["constraints"]


@pytest.mark.slow
def test_a_locked_family_is_run_confirmed_concluded_and_packed(tmp_path):
    async def go(url, said):
        async with _client(url, said) as client:
            api = drive.Platform(client)
            await api.sign_in()
            run = drive.Run(api, Scripted(tmp_path / "desk"), tmp_path, 1, said["project"],
                            poll_s=0.2)  # fmt: skip
            path = f"/projects/{said['project']}/workspaces/{said['workspace']}"
            source = drive.Space(said["workspace"], "design", path)
            await run.settle(source)  # as ``until`` does before any handing on
            await run.execution(await run.hand_on(source, "execution", "Run the locked design"))
            lost = await run.leave()
            return run, lost

    with platform("locked") as (url, said):
        run, lost = asyncio.run(go(url, said))
    assert lost == {}
    done = [k["answer"]["do"] for k in run.person.kept]
    assert done[0] == "open_seal" and done[-1] == "package", done
    package = truth.Package(run.package)
    assert len(package.json("readings.json")) == 4  # two hypotheses, each on two parts
    kinds = [r["kind"] for r in run.spaces["execution"].records]
    assert kinds.count("execution.seal_opened") == 1


def test_an_answer_its_writer_still_holds_is_not_there_yet(tmp_path, monkeypatch):
    """Run 1221-133207-a559 ended on a PermissionError: Windows had the file open elsewhere."""
    path, read, tries = tmp_path / "001.json", drive.read_json, []
    path.write_text("{}", encoding="utf-8")

    def held(which):
        tries.append(which)
        if len(tries) == 1:
            raise PermissionError(13, "Permission denied")
        return read(which)

    monkeypatch.setattr(drive, "read_json", held)
    given = drive.Person(tmp_path, patience_s=10)._given(path, drive.time.monotonic())
    assert asyncio.run(given) == ({}, None) and len(tries) == 2


def test_an_answer_without_its_source_is_asked_again(tmp_path):
    async def go():
        person = drive.Person(tmp_path, patience_s=10)
        options = [drive.option("submit", "Submit", "design_id"), drive.STOP]
        asking = asyncio.create_task(person.ask("design", "next", {}, options))
        for wrong in ({"do": "submit", "design_id": "d"}, {"do": "submit", "from": "brief"},
                      {"do": "fly", "from": "brief"}, {"do": "stop", "why": "x",
                                                       "from": "reasoned"}):  # fmt: skip
            while drive.waiting(tmp_path) is None:
                await asyncio.sleep(0.01)
            drive.write_json(tmp_path / "answer" / "001.json", wrong)
            while (tmp_path / "answer" / "001.json").is_file():
                await asyncio.sleep(0.01)
        while "mend" not in (drive.waiting(tmp_path) or {}):
            await asyncio.sleep(0.01)
        assert "reason" in drive.waiting(tmp_path)["mend"]
        drive.write_json(
            tmp_path / "answer" / "001.json",
            {"do": "submit", "design_id": "d", "from": "brief"},
        )
        return await asking

    assert asyncio.run(go())["design_id"] == "d"


def test_the_words_the_person_is_given_are_those_of_this_series():
    """A person told more than before would do part of the product's work, and a regression
    against earlier runs would credit the product. A change of these words is a new series:
    every comparator runs again under it. This one began on 2026-12-24, when the answer
    ``suy_luan`` became ``reasoned``; the small batch is of the series before."""
    said = hashlib.sha256(drive.RULES.encode()).hexdigest()
    # ``rules`` of ask/001.json, the same on the desk of every run of the series
    assert said == "cbeeb05bd81fe4ffe50c654b151bf375ec2a00c85fc50b62142c93aa094b7fe4"
    assert "exploration" not in drive.RULES and "package" not in drive.RULES


def test_the_frames_of_a_stream_are_read_whole():
    async def lines():
        for line in (": keep-alive", "", "id: 1", "event: record", 'data: {"a":', "data: 1}", "",
                     "event: delta", "data: x", ""):  # fmt: skip
            yield line

    async def go():
        return [f async for f in drive.frames(lines())]

    assert asyncio.run(go()) == [("record", '{"a":\n1}'), ("delta", "x")]


def test_a_question_corrected_while_design_works_is_sent_on_again_once():
    """The newcomer's run of 24 December: Design asked for a correction, Question published it,
    nobody sent it, and the plan stayed blocked on the old question."""

    def handed(seq, id_):
        return {"seq": seq, "kind": "object.committed", "object_kind": "question.handed",
                "object_id": id_, "payload": {}}  # fmt: skip

    class Platform:
        async def get(self, path):
            return [{"id": "run", "number": 2, "status": "completed"}] if "/runs" in path else []

        async def post(self, path, **body):
            tried.append(path)
            if len(tried) == 1:
                raise drive.Refused(409, "REVIEW_REQUIRED", "Complete the independent review.")
            told.append((path, body.get("target_workspace_id")))
            return {"id": "link", "version": 1}

        async def records(self, path, last, after):
            return []

    told, tried = [], []
    run = drive.Run(Platform(), None, None, 1.0, project="p")
    question = drive.Space("q", "question", "/q", [handed(1, "first")])
    design = drive.Space("d", "design", "/d")
    run.spaces = {"question": question, "design": design}
    run.sent["q"] = "first"

    async def go():
        await run._send_again(question, design)
        assert told == []  # nothing new
        question.records.append(handed(2, "second"))
        question.asked.add("turn")
        await run._send_again(question, design)
        assert told == []  # still being written
        question.asked.clear()
        for _ in range(3):
            await run._send_again(question, design)
        assert told == [] and len(tried) == 1  # refused, and not asked again for nothing
        question.records.append({"seq": 3, "kind": "turn.finished", "payload": {"turn_id": "t"}})
        for _ in range(3):
            await run._send_again(question, design)

    asyncio.run(go())
    # asked for, approved and received by the Design that works, not a new one
    sent = "/projects/p/links"
    assert told == [
        (sent, "d"), (f"{sent}/link/decision", None), (f"{sent}/link/response", None),
    ]  # fmt: skip


def test_the_person_may_say_what_is_wrong_in_a_plan_before_it_is_locked():
    """support2 of 26 December was right because of such a sentence: the day-3 scores."""
    told, offered = [], []

    class Platform:
        async def get(self, path):
            if path.endswith("/designs"):
                return [] if told else [{"id": "d1"}]
            return {"id": "d1", "submit_blockers": []}

    run = drive.Run(Platform(), None, None, 1.0, project="p")

    async def say(space, text):
        told.append(text)

    async def until(space, look, act):
        _, options = await look()
        offered.extend(o["do"] for o in options)
        await act({"do": "say", "text": "Hold the day-3 scores equal too."})

    run.say, run.until = say, until
    asyncio.run(run.design(drive.Space("d", "design", "/d")))
    assert told == ["Hold the day-3 scores equal too."]
    assert offered == ["limit", "state", "submit", "say"]


def test_the_person_is_not_given_the_turn_while_another_workspace_works():
    """The newcomer was asked what to do next in Design while Data was still correcting the
    prices the plan waited for, and put the study off for nothing."""

    def turn(seq, kind):
        return {"seq": seq, "kind": kind, "payload": {"turn_id": "t"}}

    class Platform:
        reads = 0

        async def get(self, path):
            return []

        async def records(self, path, last, after):
            if path == "/d":
                self.reads += 1
                return [turn(9, "turn.finished")] if self.reads == 5 else []
            return []

    platform = Platform()
    run = drive.Run(platform, None, None, 1.0, project="p", poll_s=0)
    data = drive.Space("x", "data", "/d", [turn(1, "turn.started")])
    design = drive.Space("d", "design", "/p")
    run.spaces = {"data": data, "design": design}
    asyncio.run(asyncio.wait_for(run._settled(design), 10))
    assert platform.reads >= 5 and not data.open_turns()


class Steps(drive.Run):
    """A run whose Workspaces only say they were opened, in order."""

    def __init__(self):
        super().__init__(None, None, None, 1.0)
        self.opened = []

    async def data(self):
        self.opened.append("data")
        return "data"

    async def data_by_rule(self, given):
        self.opened.append("data")
        return "data"

    async def design_from(self, given):
        self.opened.append("design")
        return "design"

    async def hand_on(self, source, kind, message):
        self.opened.append(kind)
        return kind

    async def question(self, space): ...

    async def design(self, space): ...

    async def execution(self, space): ...


@pytest.mark.parametrize(
    ("workspace", "opened"),
    [
        ("data", ["data"]),
        ("question", ["data", "question"]),
        ("design", ["data", "design"]),
        ("execution", ["data", "design", "execution"]),  # the run Design -> Execution
        (None, ["data", "question", "design", "execution"]),  # end to end
    ],
)
def test_each_kind_of_run_ends_at_its_last_workspace(workspace, opened):
    first, last = drive.bounds(workspace)
    steps = Steps()
    asyncio.run(steps.walk(first, last, None if first == "data" else {"outcome": "y"}))
    assert steps.opened == opened
    assert last == opened[-1]


def test_the_help_of_run_says_design_alone_stops_before_execution(capsys):
    from logos_eval import cli

    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert "design stops at Design" in said and "this is the run Design -> Execution" in said


class Sealing:
    """The platform as the Data step by rule sees it: each call kept, each job finished."""

    def __init__(self):
        self.posts = []

    async def send(self, method, path, **body):
        if path.endswith("/data/documents"):
            return {"sha256": "document-sha"}
        return {"id": "dataset"}

    async def get(self, path, **params):
        if path.endswith("/versions"):
            return [{"id": "v1"}] if params.get("kind") == "intake" else []
        return []

    async def post(self, path, **body):
        self.posts.append((path, body))
        if path.endswith("/workspaces"):
            return {"id": "00000000-0000-0000-0000-000000000001"}
        return {"id": "job", "status": "finished"}


@pytest.mark.parametrize("case", ["concrete_signal", "bank_signal"])
def test_the_seal_of_the_data_step_by_rule_is_the_case_s(invented, case):
    from logos_dataset.seal import confirmation_mask, rows_digest

    code = plant.write(plant.make(case, 1))
    key = plant.read_key(code)
    given = drive.given_of(code)
    run = drive.Run(Sealing(), None, plant.DESK / code, 1.0, "project")

    async def calm(space): ...

    run.reviewed = calm
    asyncio.run(run.data_by_rule(given))
    (asked,) = [b for p, b in run.platform.posts if p.endswith("/data/seal")]
    assert asked == {"method": "tail_by_order", "fraction": 0.2, "columns": []}
    # the rows the platform seals for this request, by its own rule, are the scorer's
    picked = np.flatnonzero(confirmation_mask(key.table, asked["method"], asked["fraction"], 0,
                                              asked["columns"]))  # fmt: skip
    assert rows_digest(picked) == rows_digest(truth.sealed_rows(key.body["spec"], key.table))


#: lines of the documents of uci_bank (with the spaces its line 17 ends with) and support2, as
#: their sources wrote them
BANK_LINES = (
    "   Input variables:\n"
    "  17 - cons.price.idx: consumer price index - monthly indicator (numeric)     \n"
    "  20 - nr.employed: number of employees - quarterly indicator (numeric)\n"
)
SUPPORT2_LINES = """id | ID | Integer |  |  | no
dzgroup | Feature | Categorical | The patient's disease sub category. |  | no
"""


class Documented(Sealing):
    """The platform holding columns that may name a unit, and each document route kept."""

    def __init__(self, candidates):
        super().__init__()
        self.candidates = candidates

    async def get(self, path, **params):
        if path.endswith("/data/findings"):
            return [{"kind": "unit_candidate", "columns": [c], "source": "library"}
                    for c in self.candidates]  # fmt: skip
        return await super().get(path, **params)


def _by_rule_with(document, candidates, case="bank_signal"):
    code = plant.write(plant.make(case, 1))
    desk = plant.DESK / code
    (desk / drive.read_json(desk / "desk.json")["document"]).write_text(document, "utf-8")
    run = drive.Run(Documented(candidates), None, desk, 1.0, "project")

    async def calm(space): ...

    run.reviewed = calm
    asyncio.run(run.data_by_rule(drive.given_of(code)))
    posts = run.platform.posts
    return run, [b for p, b in posts if p.endswith("/documents/document-sha/extracts")], posts


def test_the_data_step_by_rule_settles_each_possible_unit_as_the_document_says(invented):
    run, kept, posts = _by_rule_with(
        "The calls.\n" + BANK_LINES, ["cons.price.idx", "nr.employed", "x"]
    )
    quoted = "17 - cons.price.idx: consumer price index - monthly indicator (numeric)"
    assert kept[0] == {"kind": "column_meaning", "content": quoted, "quote": quoted,
                       "columns": ["cons.price.idx"], "role": "measure"}  # fmt: skip
    assert [(b["columns"], b["role"]) for b in kept] == [
        (["cons.price.idx"], "measure"),
        (["nr.employed"], "measure"),
    ]
    # the bank case says clients repeat with no number: no unit is invented, the limit is stated
    (unknown,) = [b for p, b in posts if p.endswith("/data/unit/unknown")]
    assert "no client number" in unknown["reason"]
    units = run.products["data"]["units"]
    assert units["open"] == [
        {"column": "x", "why": "the document of the table does not describe x"}
    ]


def test_an_id_the_document_names_is_a_unit_and_a_feature_a_measure(invented):
    _, kept, posts = _by_rule_with(SUPPORT2_LINES, ["dzgroup", "id"], case="concrete_signal")
    assert [(b["columns"], b["role"], b["quote"]) for b in kept] == [
        (["dzgroup"], "measure", SUPPORT2_LINES.splitlines()[1]),
        (["id"], "unit", "id | ID | Integer |  |  | no"),
    ]
    assert not [p for p, _ in posts if p.endswith("/data/unit/unknown")]


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("BENCH_CACHE") or not tables.PUBLIC.is_dir(),
    reason="minutes on the real tables: set BENCH_CACHE to the folder that holds them",
)
@pytest.mark.parametrize("case", ["bank_signal", "bank_null", "support2_null"])
def test_the_data_step_by_rule_hands_design_real_data_ready_for_confirmation(
    case, tmp_path, monkeypatch
):
    """Runs 1221-220054-a301, f358 and 1222-002203-f924 gave Design data held at analysis: columns
    that may name a unit stayed open. On the real tables and the platform's own checks, none does
    now, and the platform itself says the data is ready for confirmation. No model is called."""
    for name in ("DESK", "PEOPLE", "KEYS"):
        monkeypatch.setattr(plant, name, tmp_path / name.lower())
    code = plant.write(plant.make(case, 1))

    async def go(url, said):
        async with _client(url, said) as client:
            api = drive.Platform(client)
            await api.sign_in()
            run = drive.Run(api, Scripted(tmp_path / "asked"), plant.DESK / code, 1, poll_s=0.5)
            run.project = (await api.post("/projects", name="Study of a test"))["id"]
            space = await run.data_by_rule(drive.given_of(code))
            return run, await api.get(f"{space.path}/data/handoff")

    with platform("blank") as (url, said):
        run, handoff = asyncio.run(go(url, said))
    units = run.products["data"]["units"]
    assert units["settled"] and units["open"] == [], units
    assert run.products["data"]["published"]
    assert handoff["readiness"]["level"] == "confirmation", handoff["readiness"]
    levels = {x["level"]: x["conditions"] for x in handoff["readiness"]["levels"]}
    (kept,) = [c for c in levels["confirmation"] if c["name"] == "units_kept_together"]
    assert kept["holds"], kept["why"]


def test_a_column_the_owner_added_or_a_longer_name_is_no_documented_attribute():
    document = BANK_LINES + "\nColumns added by the owner of this file:\n   offer - drawn\n"
    assert drive.documented_role(document, "offer")[0] is None
    assert drive.documented_role(document, "cons.price")[0] is None
    assert drive.documented_role("age | Other | Integer |", "age") == (
        None,
        "the document gives age the role Other, no basis for one",
    )


class Critiqued:
    """The platform's Data critique, in the states it is given one read after another."""

    def __init__(self, states):
        self.states, self.posts = list(states), []

    async def get(self, path, **params):
        if path.endswith("/workspaces"):
            return [{"id": "w", "last_seq": 0}]
        return {"state": self.states.pop(0) if len(self.states) > 1 else self.states[0]}

    async def records(self, path, last, after):
        return []

    async def post(self, path, **body):
        self.posts.append(path)
        return {"state": "running"}


def _critique_run(states):
    run = drive.Run(Critiqued(states), None, Path("."), 1.0, "project", poll_s=0)
    space = drive.Space("w", "data", "/projects/project/workspaces/w")
    return run, space


def test_a_failed_data_critique_is_started_again_once_and_then_read():
    run, space = _critique_run(["running", "failed", "running", "done"])
    asyncio.run(run.reviewed(space))
    assert run.platform.posts == [f"{space.path}/data/critique"]


def test_a_data_critique_that_fails_twice_lets_the_run_go_on():
    run, space = _critique_run(["failed", "running", "unavailable"])
    asyncio.run(run.reviewed(space))
    assert run.platform.posts == [f"{space.path}/data/critique"]


def test_a_case_with_no_seal_is_sealed_as_before():
    assert drive.seal_asked(None) == {"method": "random", "fraction": 0.2, "columns": []}


class Admin:
    async def get(self, path, **params):
        assert path == "/admin/models"
        return {"stage": {"model": "cx/gpt-6.1-terra",
                          "extra": {"api": "responses", "reasoning_effort": "high"}}}  # fmt: skip


def test_the_platform_setup_is_read_from_the_platform_and_its_container(monkeypatch):
    asked = []

    def docker(*words):
        asked.append(words)
        if words[0] == "ps":
            return "logos-management-1"
        if words[0] == "inspect":
            return "LOGOS_DATA_SANDBOX_IMAGE=logos-data-sandbox:pinned"
        return 'sha256:abc|["logos-data-sandbox@sha256:abc"]'

    monkeypatch.setattr(drive, "_docker", docker)
    products = {"design": {"runs": [{"configuration": {"values": {
        "agent.effort": "medium", "critic.effort": "low"}}}]}}  # fmt: skip
    made = asyncio.run(drive.platform_setup(Admin(), products, "http://127.0.0.1:8191"))
    assert made["api"] == "responses" and made["reasoning_effort"] == "medium"
    assert made["sandbox_image"]["digest"] == "sha256:abc"
    assert made["sandbox_image"]["image"] == "logos-data-sandbox:pinned"
    assert asked[0] == ("ps", "--filter", "publish=8191", "--format", "{{.Names}}")
    # only the one setting that names the image leaves the container, never its whole env
    template = asked[1][-1]
    assert "LOGOS_DATA_SANDBOX_IMAGE" in template and "{{if eq" in template


def test_a_logos_run_records_its_cap_its_batch_its_setup_and_its_limitations(tmp_path, monkeypatch):
    _desk(tmp_path, monkeypatch)
    monkeypatch.setattr(drive, "_docker", lambda *words: "")
    refuse = httpx.MockTransport(lambda request: httpx.Response(503, text="down"))

    async def go():
        async with httpx.AsyncClient(base_url="http://127.0.0.1:9", transport=refuse) as client:
            return await drive.play("abc", client, last="data", max_usd=3.0,
                                    batch={"name": "small", "batch_usd": 400.0})  # fmt: skip

    made = asyncio.run(go())
    assert made["ended"] == "refused"
    assert made["max_usd"] == 3.0 and made["batch"]["name"] == "small"
    assert any("one turn" in x for x in made["limitations"])
    setup = made["platform_setup"]
    assert set(setup) >= {"api", "reasoning_effort", "sandbox_image"}
    assert setup["api"] is None and setup["api_from"].startswith("not read")
    assert setup["sandbox_image"]["digest"] is None and setup["sandbox_image"]["why"]
    given = made["person_given"]
    assert Path(given["folder"]) == tmp_path / "people" / "abc" / made["id"]
    brief = (tmp_path / "desk" / "abc" / "brief.md").read_bytes()
    assert given["files_sha256"]["brief.md"] == tables.sha256(brief)
    # what could not be read is recorded as unverified, and the run went on
    assert setup["unverified"] == ["api", "reasoning_effort", "sandbox_image"]
    # what the run was handed, by hash, as it was when the run started
    desk = drive.plant.DESK / "abc"
    handed = made["inputs"]
    assert handed["brief_sha256"] == tables.sha256((desk / "brief.md").read_bytes())
    assert handed["document_sha256"] == tables.sha256((desk / "calls.txt").read_bytes())
    assert handed["file_sha256"] == made["file_sha256"]
    assert handed["standard_input_sha256"] is None  # a run from Data is handed none
    assert made["tools"] == {} and made["person_model"]["models"] == []


def test_each_run_gives_its_person_a_folder_that_holds_only_what_it_may_see(tmp_path, monkeypatch):
    _desk(tmp_path, monkeypatch)
    one, given = plant.person_folder("abc", "run-one")
    other, _ = plant.person_folder("abc", "run-other")
    held = {p.relative_to(one).as_posix() for p in one.rglob("*") if p.is_file()}
    # the brief and the document; not the table, which holds the sealed rows
    assert held == {"brief.md", "calls.txt", ".claude/settings.json"}
    assert {p.name for p in one.iterdir() if p.is_dir()} == {".claude", "ask", "answer"}
    assert not other.is_relative_to(one) and not one.is_relative_to(other)
    desk = tmp_path / "desk" / "abc"
    assert given["files_sha256"] == {
        n: tables.sha256((desk / n).read_bytes()) for n in ("brief.md", "calls.txt")
    }
    deny = json.loads((one / ".claude" / "settings.json").read_text("utf-8"))["permissions"]["deny"]
    for closed in (tables.ROOT, tables.CACHE, tmp_path / "desk"):
        assert f"Read(/{plant._posix(closed)}/**)" in deny
    # the questions of a run are written in its own folder only
    asking = drive.Person(one, patience_s=0.05)
    with pytest.raises(drive.Stopped):
        asyncio.run(asking.ask("data", "open", {}, [drive.STOP]))
    assert (one / "ask" / "001.json").is_file() and not list((other / "ask").iterdir())


def _session(home, folder, *reads):
    """A transcript of the person opened in ``folder`` that reads each of ``reads``."""
    kept = home / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(folder))
    kept.mkdir(parents=True)
    read = [{"type": "tool_use", "name": "Read", "input": {"file_path": str(r)}} for r in reads]
    rows = [{"message": {"role": "assistant", "content": [x]}} for x in read]
    (kept / "s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")


def test_the_check_of_the_person_flags_a_read_of_another_run_s_folder(tmp_path, monkeypatch):
    _desk(tmp_path, monkeypatch)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    one, _ = plant.person_folder("abc", "1221-223814-f358")
    other, _ = plant.person_folder("abc", "1221-135055-9ca5")
    since = drive.now()
    _session(tmp_path / "claude", one, one / "brief.md", "ask/001.json",
             other / "answer" / "001.json", "../1221-135055-9ca5/ask/001.json",
             tmp_path / "desk" / "abc" / "calls.csv")  # fmt: skip
    found = drive.person_session(one, since, tmp_path / "runs" / "r")
    assert [x["text"] for x in found["outside_its_folder"]] == [
        str(other / "answer" / "001.json"), "../1221-135055-9ca5/ask/001.json",
        str(tmp_path / "desk" / "abc" / "calls.csv"),
    ]  # fmt: skip
    assert found["tool_calls"] == 5 and (tmp_path / "runs" / "r" / "person" / "s.jsonl").is_file()
    assert score.left_its_folder({"person": found})


def test_two_runs_of_one_desk_at_once_each_read_only_their_own_person(tmp_path, monkeypatch):
    """Bench runs 1221-133207-a559 and 1221-152607-5808 met on one desk: two people answered the
    questions of one run. Each run now asks and reads in a folder of its own."""
    _desk(tmp_path, monkeypatch)
    monkeypatch.setattr(drive, "_docker", lambda *words: "")

    def handle(request):
        path = request.url.path
        if path.endswith("/csrf-token"):
            return httpx.Response(200, json={"data": {"csrf_token": "t"}})
        if path.endswith("/versions"):
            return httpx.Response(200, json={"data": [{"id": "v", "column_names": ["y"]}]})
        if request.method == "POST" and not path.endswith("/data/open"):
            return httpx.Response(
                200, json={"data": {"id": "00000000-0000-0000-0000-00000000000a"}}
            )
        return httpx.Response(409, json={"error": {"code": "END", "message": "The test ends."}})

    async def answer(folder):  # the person of one run: opened in its folder, it sees no other
        while (question := drive.waiting(folder)) is None:
            await asyncio.sleep(0.01)
        name = f"{question['n']:03}.json"
        said = {"do": "predict_or_test", "outcome": folder.name, "from": "brief"}
        drive.write_json(folder / "answer" / name, said)

    async def go():
        people = tmp_path / "people" / "abc"
        async with httpx.AsyncClient(
            base_url="http://platform", transport=httpx.MockTransport(handle)
        ) as client:
            runs = [asyncio.create_task(drive.play("abc", client, last="data", max_usd=1.0))
                    for _ in range(2)]  # fmt: skip
            while (
                not people.is_dir()
                or len(folders := list(people.iterdir())) < 2
                or not all(drive.waiting(f) for f in folders)
            ):
                await asyncio.sleep(0.01)
            await asyncio.gather(*(answer(f) for f in folders))
            return await asyncio.gather(*runs)

    made = asyncio.run(asyncio.wait_for(go(), 60))
    assert len({m["id"] for m in made}) == 2
    for run in made:
        folder = tmp_path / "runs" / run["id"]
        (kept,) = [
            json.loads(x) for x in (folder / "answers.jsonl").read_text("utf-8").splitlines()
        ]
        assert kept["answer"]["outcome"] == run["id"] and not kept["refused"]
        own = plant.PEOPLE / "abc" / run["id"]
        assert [p.name for p in (own / "ask").iterdir()] == ["001.json"]
        assert [p.name for p in (own / "answer").iterdir()] == ["001.json"]


def test_a_wait_for_the_person_s_session_is_kept_with_the_run(tmp_path, monkeypatch):
    """Bench run 1221-175708-f7f0: question 016 waited half an hour for a session the signed-in
    account could not resume, and only the launcher's log said so."""
    _desk(tmp_path, monkeypatch)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    own, _ = plant.person_folder("abc", "1221-175708-f7f0")
    since = drive.now()
    _session(tmp_path / "claude", own, "brief.md")
    assert "waits" not in drive.person_session(own, since, tmp_path / "runs" / "r")
    waits = [
        {"at": "2026-12-21T18:33:37Z", "event": "waiting", "question": "016.json"},
        {"at": "2026-12-21T19:03:13Z", "event": "resumed", "question": "016.json"},
    ]
    text = "".join(json.dumps(w) + "\n" for w in waits)
    (own / ".person-wait.jsonl").write_text(text, encoding="utf-8")
    assert drive.person_session(own, since, tmp_path / "runs" / "r")["waits"] == waits


def test_the_tools_offered_and_the_person_s_model_are_read_from_what_the_run_kept(tmp_path):
    started = [{"kind": "turn.started", "payload": {"role": r, "tools": t}}
               for r, t in (("assistant", ["read_skill", "run"]), ("critic", ["critic_note"]),
                            ("assistant", ["list_skills"]))]  # fmt: skip
    found = drive.tools_of([{"kind": "design", "records": started}])
    assert found == {"design": {"assistant": ["list_skills", "read_skill", "run"],
                                "critic": ["critic_note"]}}  # fmt: skip
    (tmp_path / "person").mkdir()
    lines = [{"message": {"model": "claude-sonnet-9"}}, {"message": {"model": "<synthetic>"}},
             {"type": "summary"}]  # fmt: skip
    (tmp_path / "person" / "s.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + "\nnot json\n", encoding="utf-8"
    )
    assert drive.person_models(tmp_path)["models"] == ["claude-sonnet-9"]
    assert drive.person_models(tmp_path / "none")["why"]


class Timed(Sealing):
    """The platform holding the table of when each column is known, as the agent filled it in."""

    async def get(self, path, **params):
        if path.endswith("/runs"):
            return [{"id": "r1", "status": "running"}]
        filled = {"known_before": True, "reason": "by its meaning"}
        return [
            {"column": "age", "answer": {**filled, "sure": True}, "withheld": False},
            {"column": "slos", "answer": {**filled, "sure": False}, "withheld": False},
            {"column": "dnr", "answer": None, "withheld": False},
        ]


def test_the_table_of_columns_is_put_to_the_person_once_with_the_unsure_marked(tmp_path):
    asked = []

    class Corrects:
        async def ask(self, workspace, about, shown, options):
            asked.append((about, {c["column"]: c["sure"] for c in shown["columns"]}))
            fixes = [{"column": "slos", "known_before": False, "why": "at discharge"},
                     {"column": "none", "known_before": True, "why": "not in the table"}]
            return {"do": "confirm", "corrections": fixes}

    run = drive.Run(Timed(), Corrects(), tmp_path, 1.0, "project")
    space = drive.Space("data", "/w", "w")
    asyncio.run(run._columns(space))
    asyncio.run(run._columns(space))  # the same table is not asked again
    assert asked == [("columns", {"age": True, "slos": False, "dnr": False})]
    assert [b for _, b in run.platform.posts] == [
        {"column": "slos", "known_before": False, "reason": "at discharge"}
    ]


def test_a_question_repaired_after_its_review_is_handed_on_with_what_changed(tmp_path):
    run = drive.Run(Timed(), None, tmp_path, 1.0, "project")
    space = drive.Space("question", "/w", "w")
    asyncio.run(run.finish(space, "The timing of the column was added."))
    asyncio.run(run.finish(space))
    assert [b for _, b in run.platform.posts] == [
        {"status": "completed", "restatement": "The timing of the column was added."},
        {"status": "completed"},
    ]


def test_a_run_waits_out_a_provider_that_is_down_and_asks_nobody(monkeypatch, tmp_path):
    """A live run ended as given up: its provider was down, the person was asked what to do."""
    monkeypatch.setattr(drive, "OUTAGE_WAIT_S", 0)
    space = drive.Space(id="w", kind="data", path="/w")

    def ended(status, reason=None):
        payload = {"turn_id": "t", "role": "assistant", "status": status, "reason": reason}
        space.records.append({"kind": "turn.finished", "seq": 1, "payload": payload})

    class Down(drive.Run):
        said = []

        async def _settled(self, _space):
            if not space.records:
                ended("interrupted", "provider_unavailable")

        async def say(self, _space, text):
            self.said.append(text)
            ended(*(("done",) if len(self.said) == 2 else ("interrupted", "provider_unavailable")))

    run = Down(platform=None, person=None, desk=tmp_path, max_usd=1)
    asyncio.run(run.settle(space))
    assert run.said == ["continue", "continue"]

    # the platform goes on by itself at the time it gives, so nothing is said
    ended("interrupted", "provider_unavailable")
    at = drive.datetime.now(drive.UTC).isoformat()
    space.records[-1]["payload"]["resume_at"] = at

    async def resumed(_space):
        if len(waits) == 1:
            ended("done")

    waits = []

    async def slept(seconds):
        waits.append(seconds)

    run._settled = resumed
    monkeypatch.setattr(drive.asyncio, "sleep", slept)
    asyncio.run(run.settle(space))
    assert run.said == ["continue", "continue"] and len(waits) == 1


@pytest.mark.parametrize(
    ("initial", "ended"),
    [({"H1": {}}, "initial_answer"), ({}, "person_stopped"), (None, "over_budget")],
)
def test_a_person_who_stops_with_an_initial_conclusion_ends_with_an_answer(initial, ended):
    """A newcomer who keeps the sealed rows closed is not counted as one who gave up."""
    run = drive.Run.__new__(drive.Run)
    run.products = {}

    async def until(space, look, act):
        if initial is None:  # the money ends before the screen was read once
            raise drive.Stopped("over_budget", "spent")
        state = {"family": {"members": [{"member": "H1"}]}, "initial": initial}
        run.products["execution"] = {"state": state}
        raise drive.Stopped("person_stopped", "enough for now")

    run.until = until
    with pytest.raises(drive.Stopped) as stopped:
        asyncio.run(run.execution(type("Space", (), {"path": "/w"})()))
    assert stopped.value.how == ended


def test_a_card_with_a_brief_shows_it_and_not_the_whole_package():
    shown = drive._card({
        "title": "Choose the main research question", "why": "It is fairer.",
        "preview": {"brief": {"question": "Is it below 250?", "reason": "It decides."},
                    "proposed": {"targets": {"covariates": ["carat"]}}},
        "arguments": {"reason": "It decides.", "summary": "Two limits go with it."},
    })  # fmt: skip
    assert shown["preview"] == {"question": "Is it below 250?", "reason": "It decides."}
    assert shown["arguments"] == {"summary": "Two limits go with it."}


def test_the_table_is_published_at_the_revision_the_critique_left():
    """Live, the critique mended a column by itself: the bench published revision 1, was refused,
    and the case ended before its plan began."""
    done = []

    class Space:
        path = "/w"

    class Run(drive.Run):
        def __init__(self):
            self.platform = self

        async def post(self, path, **_):
            done.append(path)
            if path.endswith("/1/publish"):
                raise drive.Refused(409, "REVISION_NOT_LATEST",
                                    "Revision 1 is not the latest (2): read it again and retry")

        async def job(self, space, name, **_):
            done.append(name)

        async def reviewed(self, space):
            done.append("reviewed")

    asyncio.run(Run().publish(Space()))
    assert done == ["/w/data/revisions/1/publish", "verify", "reviewed",
                    "/w/data/revisions/2/publish"]  # fmt: skip


def test_a_change_the_critique_proposed_waits_for_the_person_then_is_published():
    """support2 on 24 December: the critique proposed to read "NaN" as an empty cell, nobody was
    shown it, and the run ended refused before Design."""
    done, asked = [], []
    recipe = {"kind": "object.committed", "object_kind": "recipe", "payload": {"data": {"steps": [
        {"id": "s1", "state": "proposed", "kind": "to_missing", "columns": ["urine"],
         "reason": "4,862 cells hold the word NaN."}]}}}  # fmt: skip

    class Platform:
        async def post(self, path, **_):
            done.append(path)
            if path.endswith("/1/publish"):
                raise drive.Refused(409, "PUBLISH_BLOCKED", "unapproved_steps: 1 steps are not")
            return {"number": 2}

    class Person:
        async def ask(self, workspace, about, shown, options):
            asked.append(shown)
            return {"do": "approve", "why": "The document says so."}

    class Run(drive.Run):
        async def refresh(self, space): ...

        async def job(self, space, name, **_):
            done.append(name)

        async def reviewed(self, space):
            done.append("reviewed")

    run = Run(Platform(), Person(), None, 1.0)
    asyncio.run(run.publish(drive.Space("w", "data", "/w", [recipe])))
    assert asked[0]["columns"] == ["urine"] and "4,862" in asked[0]["reason"]
    assert done == ["/w/data/revisions/1/publish", "/w/data/revisions/1/steps/s1/approve",
                    "verify", "reviewed", "/w/data/revisions/2/publish"]  # fmt: skip


def test_the_counts_of_a_cleaning_step_are_shown_in_words():
    shown = drive._card({
        "tool": "data_decide", "title": "Make these changes to the data",
        "preview": {"rows_changed": {"n": 832}, "agreeing": "Your file stays as it is.",
                    "card": {"title": "Make these changes to the data"}},
    })  # fmt: skip
    assert shown["preview"] == {
        "rows changed": 832, "agreeing": "Your file stays as it is.",
    }  # fmt: skip


def test_what_the_app_keeps_beside_a_sentence_is_not_shown_to_the_person():
    """Runs 1224 showed counts, blocker codes, hashes and better_meaningful beside its words."""
    several = drive._card({"tool": "data_decide", "preview": {"steps": {
        "step-1": {"label": "values renamed", "column": "cut", "rows_changed": {"n": 2}},
    }}})  # fmt: skip
    assert several["preview"] == {"steps": {  # the id stays: it is how one is left out
        "step-1": {"label": "values renamed", "column": "cut", "rows changed": 2},
    }}  # fmt: skip
    shown = drive._shown({"id": "d", "submit_blockers": [
        {"code": "SUBMISSION_NOT_READY", "field": "dry_run", "message": "Rehearse it first."},
    ]})  # fmt: skip
    assert shown["blockers"] == ["Rehearse it first."]
    assert drive._read({"forks": [{
        "fork": "own:hac_week", "name": "Errors by week", "main": "better_meaningful",
        "main_text": "Higher by a meaningful amount", "sha": "a" * 64, "holds": True,
    }]}) == {"forks": [{"name": "Errors by week", "main_text": "Higher by a meaningful amount",
                        "holds": True}]}  # fmt: skip


def test_a_card_shows_the_words_of_a_request_and_not_its_bookkeeping():
    shown = drive._card({
        "tool": "data_request_handoff", "title": "Pass the data on", "why": "It is ready.",
        "labels": {"decision": True}, "summary": "Needs your approval",
        "arguments": {"revision": 7, "step_id": "2049da8da879", "summary": "12 prices are unsure"},
    })  # fmt: skip
    assert shown == {
        "title": "Pass the data on", "why": "It is ready.",
        "arguments": {"summary": "12 prices are unsure"},
    }  # fmt: skip


def test_the_person_reads_every_reply_since_they_last_wrote_and_each_card_once():
    """In a trial of 2026-12-27 the averages were in the first of two replies, and the person, who
    was shown the second alone, gave up."""

    def record(kind, **payload):
        return {"kind": kind, "payload": payload}

    card = record("researcher.shown", headline="The reviewer disagrees.")
    space = drive.Space("w", "data", "/w", [
        record("message.done", role="assistant", text="Video 15260, photos 9383."),
        record("message.done", role="critic", text="Mine alone."),
        card,
        record("message.done", role="assistant", text="Anything else?"),
    ])  # fmt: skip
    first = space.read()
    assert first["assistant_said"] == "Video 15260, photos 9383.\n\nAnything else?"
    assert len(first["assistant_showed"]) == 1
    # nothing came since: what they answer to is still there, the card is not shown as new
    assert space.read() == {"assistant_said": "Anything else?"}
