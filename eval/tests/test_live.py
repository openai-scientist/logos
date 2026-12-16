"""The live run of the data Workspace against a platform in memory and a scripted turn: the flow,
the lines it prints and what they may hold. No network, no model, no Docker."""

import asyncio
import hashlib
import io
import json
import re
from email.parser import BytesParser

import httpx
import pandas as pd
import pytest
from httpx_sse import ServerSentEvent

from logos_eval.live import __main__ as cli
from logos_eval.live import replay, scenarios
from logos_eval.live.monitor import Monitor
from logos_eval.live.platform import Live
from logos_eval.live.tables import BCW_COLUMNS
from logos_eval.s1 import person
from logos_eval.s1.key import BenchError
from logos_eval.s1.meter import Meter

SECRET = "zqx-secret-cell-value"


@pytest.fixture(autouse=True)
def prices(monkeypatch):
    monkeypatch.setenv("BENCH_USD_PER_MTOK_INPUT", "1")
    monkeypatch.setenv("BENCH_USD_PER_MTOK_OUTPUT", "10")


def _upload(request):
    """The file of a multipart request: (name, bytes)."""
    head = b"content-type: " + request.headers["content-type"].encode() + b"\r\n\r\n"
    message = BytesParser().parsebytes(head + request.read())
    part = next(p for p in message.get_payload() if p.get_filename())
    return part.get_filename(), part.get_payload(decode=True)


class FakePlatform:
    """The routes the live run uses, kept in memory. ``events``: the records of the one scripted
    turn; ``recipe``: the clean recipe that turn leaves behind."""

    def __init__(self, events=(), recipe=()):
        self.events, self.recipe = list(events), list(recipe)
        self.versions, self.records, self.revisions = {}, {}, {}
        self.broken, self.decisions, self.turns, self.number = set(), [], 0, 0

    def new(self, kind):
        self.number += 1
        return f"{kind}-{self.number}"

    def write(self, workspace, kind, payload=None, **more):
        rows = self.records[workspace]
        rows.append(
            {
                "seq": len(rows) + 1,
                "workspace_id": workspace,
                "kind": kind,
                "payload": payload or {},
                **more,
            }
        )

    def version(self, dataset, kind, parent, output, **more):
        made = {
            "id": self.new(kind),
            "dataset_id": dataset,
            "kind": kind,
            "parent_version_id": parent,
            "output_sha256": output,
            "status": "active",
            "sha256": output,
            "source": None,
            **more,
        }
        self.versions[made["id"]] = made
        return made

    def take(self, dataset, request):
        name, data = _upload(request)
        raw = self.version(dataset, "original", None, None, content=data)
        raw["sha256"] = hashlib.sha256(data).hexdigest()
        # what the platform states about its Intake, as the replay finds it for a CSV
        text = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)

        def typed(column):
            """The first type most filled cells write back as themselves."""
            cells = [t for t in text[column] if t != ""]
            for kind in replay.NUMBER_TYPES:
                read = [t for t in cells if replay.intake_cell(t, kind) is not None]
                if len(read) > 0.9 * len(cells):
                    return kind
            return "text"

        types = {c: typed(c) for c in text.columns}
        _, unreadable = replay.intake(data, types)
        source = {"types": types, "unreadable_by_column": unreadable, "coded_missing": {}}
        self.version(dataset, "intake", raw["id"], hashlib.sha256(data).hexdigest(), source=source)
        return raw

    def public(self, version):
        return {k: v for k, v in version.items() if k != "content"}

    def revise(self, workspace, change):
        latest = self.revisions[workspace][-1]
        made = {**latest, "number": latest["number"] + 1, "steps": change(latest["steps"])}
        self.revisions[workspace].append(made)
        self.write(
            workspace,
            "object.committed",
            {"data": made},
            object_kind="recipe",
            version=made["number"],
        )
        return made

    def publish(self, workspace):
        revision = self.revisions[workspace][-1]
        parent = self.versions[revision["parent"]]
        codes = [s["kind"] for s in revision["steps"] if s["state"] != "approved"]
        errors = ["unapproved_steps"] if codes else []
        if parent["id"] in self.broken:
            errors.append("parent_unreadable")
        if errors:
            return httpx.Response(409, json={"code": "PUBLISH_BLOCKED", "details": errors})
        dataset = parent["dataset_id"]
        made = self.version(dataset, "published", parent["id"], self.new("sha"))
        for old in self.versions.values():
            if old["kind"] == "published" and old["id"] == parent["id"]:
                old["status"] = "superseded"
                for other, revisions in self.revisions.items():
                    if revisions[0]["parent"] == old["id"] and other != workspace:
                        self.write(other, "input.stale")
        return self.ok(self.public(made))

    def __call__(self, request):
        path, method = request.url.path.removeprefix("/api/v1"), request.method
        parts = path.strip("/").split("/")
        body = {}
        if request.headers.get("content-type", "").startswith("application/json"):
            body = json.loads(request.content)
        if path == "/auth/csrf-token":
            return self.ok({"csrf_token": "csrf"})
        if path == "/projects":
            return self.ok({"id": "p"})
        if path == "/projects/p/settings" or path.startswith("/projects/p/settings/"):
            return self.ok({"version": 0})
        if path == "/projects/p/spending/usage":
            used = self.turns
            return self.ok({"totals": {"input_tokens": 1000 * used, "output_tokens": 100 * used}})
        if path == "/projects/p/datasets":
            dataset = self.new("dataset")
            self.take(dataset, request)
            return self.ok({"id": dataset})
        if parts[2] == "datasets":
            return self.dataset(request, method, parts[3], parts[5:])
        if path == "/projects/p/workspaces":
            if method == "GET":
                return self.ok([{"id": w, "last_seq": len(r)} for w, r in self.records.items()])
            made = self.new("workspace")
            self.records[made] = []
            return self.ok({"id": made})
        return self.workspace(request, method, parts[3], parts[4:], body)

    def dataset(self, request, method, dataset, rest):
        if not rest and method == "POST":
            return self.ok(self.public(self.take(dataset, request)))
        if not rest:
            kind = request.url.params["kind"]
            return self.ok(
                [
                    self.public(v)
                    for v in self.versions.values()
                    if v["dataset_id"] == dataset and v["kind"] == kind
                ]
            )
        version = self.versions[rest[0]]
        if rest[1] == "download":
            return httpx.Response(200, content=version["content"])
        parent = self.versions.get(version["parent_version_id"])
        return self.ok(
            {
                "parent": parent and self.public(parent),
                "workspaces": [
                    {"workspace_id": w}
                    for w, r in self.revisions.items()
                    if r[0]["parent"] == version["id"]
                ],
            }
        )

    def workspace(self, request, method, workspace, rest, body):
        if rest == ["events"]:
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=self.sse(workspace)
            )
        if rest == ["sessions"]:
            return self.ok({"id": "s"})
        if rest[-1] == "turns":
            self.turns += 1
            for event in self.events:
                self.write(
                    workspace,
                    event.get("type", "object.committed"),
                    event,
                    **{k: event[k] for k in ("object_kind", "object_id") if k in event},
                )
            return self.ok({"turn_id": "t1"})
        if rest[-1] == "approvals":
            self.decisions += body["decisions"]
            for decision in body["decisions"]:
                self.write(workspace, "approval.decided", {"type": "approval.decided", **decision})
            return self.ok({"turn_id": "t1"})
        if rest == ["phases"]:  # the platform's phases, the same route for every kind
            phases = [{"phase": 0, "key": "choose", "name": "Chọn dữ liệu", "state": "done"}]
            return self.ok({"phases": phases, "current": "choose"})
        what = rest[1:]
        if what == ["open"]:
            parent = self.versions[body["version_id"]]
            first = {
                "number": 1,
                "parent": parent["id"],
                "steps": [],
                "output_sha256": parent["output_sha256"],
            }
            self.revisions[workspace] = [first]
            self.write(
                workspace,
                "object.committed",
                {"data": first},
                object_kind="recipe",
                version=1,
            )
            return self.ok({"revision": first})
        if what == ["findings"]:  # the platform answers a list, never an object
            return self.ok([])
        if what == ["progress"]:
            return self.ok({"clean_version": "clean-1"})
        if what[0] == "revisions" and what[-1] == "publish":
            return self.publish(workspace)
        if what[0] == "revisions" and what[-1] == "approve":
            made = self.revise(workspace, lambda steps: [{**s, "state": "approved"} for s in steps])
            return self.ok(made)
        if what[0] == "revisions":
            step = {**body, "id": self.new("step"), "state": "proposed"}
            return self.ok(self.revise(workspace, lambda steps: [*steps, step]))
        if what == ["versions"]:
            return self.ok([{"id": "clean-1", "recipe": self.recipe}])
        return self.ok({"id": "job", "status": "finished"})

    async def sse(self, workspace):
        """Read when the client reads: a turn's stream opens before the turn is sent."""
        frames = [f"event: record\ndata: {json.dumps(r)}\n\n" for r in self.records[workspace]]
        if self.turns and self.events:
            end = {"type": "turn.finished", "turn_id": "t1", "status": "done"}
            usage = {
                "type": "usage",
                "turn_id": "t1",
                "requests": 1,
                "input_tokens": 1000,
                "output_tokens": 100,
            }
            frames += [
                f"event: record\ndata: {json.dumps({'kind': e['type'], 'payload': e})}\n\n"
                for e in (usage, end)
            ]
        yield "".join(frames).encode()

    @staticmethod
    def ok(data):
        return httpx.Response(200, json={"success": True, "data": data})


def run(number, tmp_path, server, logs="management: started"):
    lines = []
    passed = asyncio.run(
        cli.run(
            number,
            tmp_path,
            "http://platform.test",
            "secret",
            transport=httpx.MockTransport(server),
            out=lines.append,
            logs=lambda: logs,
            tamper=lambda key, mode: (
                server.broken.add(key.split("/")[-2]) if mode == "break" else server.broken.clear()
            ),
        )
    )
    return passed, "\n".join(lines)


#: rows of the original BCW file as written: no header, "?" in Bare Nuclei, a sample code that
#: repeats, one row entered twice
BCW_ROWS = [
    "1000025,5,1,1,1,2,1,3,1,1,2",
    "1002945,5,4,4,5,7,10,3,2,1,2",
    "1015425,3,1,1,1,2,2,3,1,1,2",
    "1016277,6,8,8,1,3,4,3,7,1,2",
    "1017023,4,1,1,3,2,1,3,1,1,2",
    "1017122,8,10,10,8,7,10,9,7,1,4",
    "1018099,1,1,1,1,2,10,3,1,1,2",
    "1018561,2,1,2,1,2,1,3,1,1,2",
    "1033078,2,1,1,1,2,1,1,1,5,2",
    "1033078,4,2,1,1,2,1,2,1,1,2",
    "1035283,1,1,1,1,1,1,3,1,1,2",
    "1036172,2,1,1,1,2,1,2,1,1,2",
    "1041801,5,3,3,3,2,3,4,4,1,4",
    "1043999,1,1,1,1,2,3,3,1,1,2",
    "1044572,8,7,5,10,7,9,5,5,4,4",
    "1047630,7,4,6,4,6,1,4,3,1,4",
    "1048672,4,1,1,1,2,1,2,1,1,2",
    "1049815,4,1,1,1,2,1,3,1,1,2",
    "1050670,10,7,7,6,4,10,4,1,2,4",
    "1050718,6,1,1,1,2,1,3,1,1,2",
    "1054590,7,3,2,10,5,10,5,4,4,4",
    "1054593,10,5,5,3,6,7,7,10,1,4",
    "1056784,3,1,1,1,2,1,2,1,1,2",
    "1057013,8,4,5,1,2,?,7,3,1,4",
    "1059552,1,1,1,1,2,1,3,1,1,2",
    "1065726,5,2,3,4,2,7,3,6,1,4",
    "1066373,3,2,1,1,1,1,2,1,1,2",
    "1066979,5,1,1,1,2,1,2,1,1,2",
    "1067444,2,1,1,1,2,1,2,1,1,2",
    "1070935,1,1,3,1,2,1,1,1,1,2",
    "1070935,3,1,1,1,1,1,2,1,1,2",
    "1071760,2,1,1,1,2,1,3,1,1,2",
    "1072179,10,7,7,3,8,5,7,4,3,4",
    "1074610,2,1,1,2,2,1,3,1,1,2",
    "1075123,3,1,2,1,2,1,2,1,1,2",
    "1079304,2,1,1,1,2,1,2,1,1,2",
    "1080185,10,10,10,8,6,1,8,9,1,4",
    "1081791,6,2,1,1,1,1,7,1,1,2",
    "1084584,5,4,4,9,2,10,5,6,1,4",
    "1091262,2,5,3,3,6,7,7,5,1,4",
    "1096800,6,6,6,9,6,?,7,8,1,2",
    "1099510,10,4,3,1,3,3,6,5,2,4",
    "1100524,6,10,10,2,8,10,7,3,3,4",
    "1102573,5,6,5,6,10,1,3,1,1,4",
    "1103608,10,10,10,4,8,1,8,10,1,4",
    "1103722,1,1,1,1,2,1,2,1,2,2",
    "1105257,3,7,7,4,4,9,4,8,1,4",
    "1105524,1,1,1,1,2,1,2,1,1,2",
    "1106095,4,1,1,3,2,1,3,1,1,2",
    "1106829,7,8,7,2,4,8,3,8,2,4",
    "1106829,7,8,7,2,4,8,3,8,2,4",
]


@pytest.fixture
def bcw(tmp_path, monkeypatch):
    """The BCW file and its documentation where the scenarios look for them."""
    folder = tmp_path / "bcw"
    folder.mkdir()
    path = folder / "breast-cancer-wisconsin.data"
    path.write_text("\n".join(BCW_ROWS) + "\n", encoding="utf-8")
    (folder / "breast-cancer-wisconsin.names").write_text(
        "11. Class: (2 for benign, 4 for malignant)\n", encoding="utf-8"
    )
    monkeypatch.setattr(scenarios, "s1_file", lambda dataset, name: path)
    return path


def test_the_lifecycle_scenario_runs_from_the_raw_file_to_the_blocked_publications(tmp_path, bcw):
    passed, text = run(5, tmp_path, FakePlatform())
    assert passed, text
    for name in (
        "lineage từ V2 về V1, Intake, R1",
        "V1 chuyển superseded khi có V2",
        "công bố bị chặn: bước chưa duyệt",
        "công bố bị chặn: hash lệch",
        "sổ chi phí khớp sự kiện usage",
    ):
        assert f"ĐẠT: {name}" in text
    assert "| phải thấy | thấy | đạt |" in text
    assert (tmp_path / "summary.log").read_text(encoding="utf-8") == text + "\n"


def test_a_row_in_the_log_of_the_platform_fails_the_scenario(tmp_path, bcw):
    passed, text = run(5, tmp_path, FakePlatform(), logs=f"leak {BCW_ROWS[0]}")
    assert not passed
    assert "TRƯỢT: không giá trị dòng thô trong log của management" in text


def _step(kind, column, **params):
    return {"kind": kind, "columns": [column], "params": params, "step_class": "value"}


TURN = [
    {"type": "tool.started", "turn_id": "t1", "tool": "data_propose_step", "call_id": "c1"},
    {
        "type": "tool.finished",
        "turn_id": "t1",
        "tool": "data_propose_step",
        "call_id": "c1",
        "status": "ran",
        "duration_ms": 1500,
    },
]


def test_the_dirty_data_scenario_replays_the_recipe_on_the_real_table(tmp_path, bcw):
    every = [c for c in BCW_COLUMNS if c != "Class"]  # a step sees the table without the outcome
    recipe = [{"kind": "drop_duplicates", "columns": every, "params": {}}]
    passed, text = run(4, tmp_path, FakePlatform(TURN, recipe))
    # the fake turn never walks to the handoff nor writes a constraint: only those checks fail
    failed = {line.split("TRƯỢT: ")[1].split(" (")[0] for line in text.splitlines()
              if "TRƯỢT: " in line}  # fmt: skip
    assert failed <= {
        "Sample code number không là biến dự đoán",
        "mã mẫu lặp được nêu: dòng không độc lập",
        "phản biện chạy trên model khác",
        "agent tự vào pha Bàn giao",
        "agent đề nghị công bố và người dùng duyệt",
    }, text
    assert 'ĐẠT: Bare Nuclei: "?" là mã thiếu, không thành giá trị (thấy: 2/2)' in text
    assert "ĐẠT: không mất dòng ngoài dòng trùng hoàn toàn (thấy: mất 1 dòng" in text
    assert "ĐẠT: sổ ngoại lệ giữ chữ gốc của mọi ô hỏng" in text
    assert BCW_ROWS[0] not in text


def test_a_recipe_that_fills_the_missing_cells_fails(tmp_path, bcw):
    recipe = [_step("fill_mean", "Bare Nuclei")]
    passed, text = run(4, tmp_path, FakePlatform(TURN, recipe))
    assert not passed
    assert 'TRƯỢT: Bare Nuclei: "?" là mã thiếu, không thành giá trị (thấy: 0/2)' in text


def _event(kind, **more):
    return {"type": kind, "turn_id": "t1", "model": "model-a", **more}


def _object(what, ident, **data):
    return {"object_kind": what, "object_id": ident, "data": data}


def test_each_milestone_is_one_line_as_it_arrives_and_holds_no_value(tmp_path):
    events = [
        _event("tool.started", tool="exec_command", call_id="c0", arguments={"cmd": SECRET}),
        _object(
            "data.run", "r1", execution_status="succeeded", output_status="shown", output=SECRET
        ),
        _event("tool.finished", tool="exec_command", call_id="c0", status="ran", duration_ms=2500),
        _object("data.look", "l1", check="eda_outcome"),
        _object("data.finding", "f1", kind="end_code", columns=["pdays"], counts={"x": SECRET}),
        _object("data.finding", "f2"),  # a later record (stale): no kind, not a new finding
        _event("tool.started", tool="critique", call_id="c1", model="model-b"),
        _event("tool.finished", tool="critique", call_id="c1", model="model-b", status="ran"),
        _event(
            "approval.requested",
            tool="ask_researcher",
            call_id="c2",
            arguments={"kind": "fact", "question": SECRET, "options": [SECRET, "khác"]},
        ),
        _event("turn.finished", status="waiting_approval"),
    ]
    server = FakePlatform(events)
    lines = []

    async def go():
        async with httpx.AsyncClient(
            base_url="http://platform.test", transport=httpx.MockTransport(server)
        ) as client:
            meter = Meter()
            monitor = Monitor(tmp_path, 1, meter, out=lambda text: lines.append(text))
            live = Live(client, meter, monitor, logs=str, tamper=print)
            await live.new_project()
            workspace = await live.workspace("w")
            session = await live.session(workspace)
            await live.say(workspace, session, "none", "hãy làm")

    asyncio.run(go())
    said = [line.split(" | ")[3] for line in lines]
    assert said[-3].startswith("ĐẠT: lượt 1 trong ngân sách 25 phút")
    assert said == [
        "lượt 1 bắt đầu",
        "tool exec_command bắt đầu",
        "Run: ok",
        "tool exec_command kết thúc: ran",
        "Chọn dữ liệu: xong",
        "Look",
        "Finding mới: end_code [pdays]",
        "phản biện (model model-b) bắt đầu",
        "phản biện (model model-b) kết thúc: ran",
        "câu hỏi cho người dùng (loại fact, 2 phương án)",
        "người giả lập trả lời: không biết (Other)",
        said[-3],  # the budget, measured: its seconds vary
        "lượt 1 kết thúc",
        "ĐẠT: lượt 1 có token, tiền và độ trễ (thấy: 1100 token, 0.002 USD, "
        + said[-1].split("USD, ")[1],
    ]
    # not knowing is said in its own words on the platform
    assert server.decisions[0] == {
        "call_id": "c2",
        "approve": True,
        "response": "answer",
        "answer": person.DONT_KNOW,
    }
    assert lines[3].endswith("| 2.5s")
    assert all(re.match(r"\d\d:\d\d:\d\d \| kb1 \| ", line) for line in lines)
    assert "1100 token, 0.0020 USD" in lines[-1]
    written = (tmp_path / "summary.log").read_text(encoding="utf-8")
    assert written.splitlines() == lines
    assert SECRET not in written


def test_scenarios_are_named_by_number_or_range():
    assert cli.wanted(["1..3", "6"]) == [1, 2, 3, 6]
    beyond = str(max(scenarios.SCENARIOS) + 1)  # one past the last scenario
    for words in ([], [beyond], ["a"], ["1..x"]):
        with pytest.raises(BenchError):
            cli.wanted(words)


def test_the_replay_writes_the_flags_and_lets_a_step_on_the_outcome_see_it():
    frame = pd.DataFrame({"days": [999, 4, 999], "y": ["a", "b", "a"]})
    steps = [
        {"kind": "to_missing", "columns": ["days"],
         "params": {"values": [999], "reason": "not_applicable"}},
        {"kind": "map_values", "columns": ["y"], "params": {"mapping": {"a": "no", "b": "yes"}}},
        # the platform compares every column of the clean table, its flags included
        {"kind": "drop_duplicates", "columns": ["days", "days__not_applicable"], "params": {}},
    ]  # fmt: skip
    out = replay.recipe(frame, steps, "y")
    assert out["y"].tolist() == ["no", "yes"]
    assert out["days__not_applicable"].tolist() == [True, False]
    with pytest.raises(replay.Unreplayable, match="days_text"):
        replay.recipe(frame, [{"kind": "cast", "columns": ["days_text"], "params": {}}], "y")


def _monitor(tmp_path):
    lines = []
    return Monitor(tmp_path, 1, Meter(), out=lines.append), lines


def test_a_call_shows_its_title_and_why_a_held_run_is_not_an_error_and_a_thought_one_line(
    tmp_path,
):
    monitor, lines = _monitor(tmp_path)
    for body in (
        _event(
            "tool.started",
            tool="exec_command",
            call_id="c0",
            title="Run code",
            why="To size the groups.",
        ),
        _event(
            "tool.finished",
            tool="exec_command",
            call_id="c0",
            status="withheld",
            execution_status="succeeded",
            output_status="withheld",
        ),
        _object("data.run", "r1", execution_status="succeeded", output_status="withheld"),
        _object(
            "data.run",
            "r2",
            execution_status="succeeded",
            output_status="partial",
            output={"a": {"n": 9, "max": {"withheld": "extreme_value"}}},
        ),
        _object("data.run", "r3", execution_status="failed", output_status="withheld"),
        _event("agent.reasoning", tokens=21, text=SECRET),
        _event(
            "usage",
            retries={
                "withheld_runs": 1,
                "retries": 1,
                "input_tokens": 200,
                "output_tokens": 20,
                "cost_usd": 0.5,
                "duration_ms": 1500,
            },
        ),
    ):
        monitor.record(body)
    said = [line.split(" | ")[3] for line in lines]
    assert said == [
        "Run code (To size the groups.) bắt đầu",
        "Run code (To size the groups.) chạy xong, bị giữ lại",
        "Run: chạy xong, bị giữ lại",
        "Run: chạy xong, giữ lại một phần (1 trường)",
        "Run: lỗi khi chạy",
        "agent suy nghĩ (21 token)",
        "1 Run bị giữ lại, 1 lần chạy lại",
    ]
    table = monitor.table()
    assert "Run bị giữ lại: 1 · chạy lại: 1" in table
    assert "220 token, 0.5000 USD, 1.5s" in table
    assert "cộng khi hết lượt" in table
    assert SECRET not in "".join(lines) + table


class Unfinished(FakePlatform):
    """The first ``short`` turns end ``incomplete``, the next ones ``done``."""

    def __init__(self, short):
        super().__init__([_event("tool.started", tool="read_input", call_id="c0")])
        self.short, self.texts = short, []

    def workspace(self, request, method, workspace, rest, body):
        if rest and rest[-1] == "turns":
            self.texts.append(body["text"])
        return super().workspace(request, method, workspace, rest, body)

    async def sse(self, workspace):
        async for chunk in super().sse(workspace):
            if self.turns <= self.short:
                chunk = chunk.replace(b'"status": "done"}}', b'"status": "incomplete"}}')
            yield chunk


class Dropped(FakePlatform):
    """The turn's event stream drops after its first event, as a long-lived connection may; the
    platform goes on, and the stream opened again from that event carries the end of the turn."""

    def __init__(self):
        super().__init__([_event("tool.started", tool="read_input", call_id="c0")])
        self.opened = []

    def workspace(self, request, method, workspace, rest, body):
        if rest == ["events"]:
            self.opened.append(request.headers.get("Last-Event-ID"))
        return super().workspace(request, method, workspace, rest, body)

    async def sse(self, workspace):
        if len(self.opened) == 1:
            first = _event("tool.started", tool="read_input", call_id="c0")
            yield f"event: record\nid: 7\ndata: {json.dumps({'payload': first})}\n\n".encode()
            raise httpx.RemoteProtocolError("peer closed connection without a complete body")
        async for chunk in super().sse(workspace):
            yield chunk


def _say(tmp_path, server):
    lines = []

    async def go():
        async with httpx.AsyncClient(
            base_url="http://platform.test", transport=httpx.MockTransport(server)
        ) as client:
            meter = Meter()
            monitor = Monitor(tmp_path, 1, meter, out=lines.append)
            live = Live(client, meter, monitor, logs=str, tamper=print)
            await live.new_project()
            workspace = await live.workspace("w")
            session = await live.session(workspace)
            ran = await live.say(workspace, session, "none", "hãy làm")
            return ran, monitor.table()

    ran, table = asyncio.run(go())
    return ran, table, "\n".join(lines)


def test_an_incomplete_turn_is_sent_continue_and_the_table_counts_it(tmp_path):
    server = Unfinished(short=1)
    ran, table, text = _say(tmp_path, server)
    assert ran, text
    assert server.texts == ["hãy làm", "tiếp tục"]
    assert 'người giả lập gửi "tiếp tục" (lần 1)' in text
    assert "Tiếp tục: 1 lần" in table


def test_a_dropped_event_stream_is_opened_again_from_the_last_event_and_the_turn_ends(tmp_path):
    server = Dropped()
    ran, _, text = _say(tmp_path, server)
    assert ran, text
    assert server.opened == [None, "7"]  # opened again from the last event it saw


def test_resuming_a_turn_counts_only_its_new_usage(tmp_path):
    async def events(*payloads):
        for payload in payloads:
            yield ServerSentEvent(event="record", data=json.dumps({"payload": payload}))

    async def go():
        meter = Meter()
        monitor = Monitor(tmp_path, 12, meter)
        async with httpx.AsyncClient(
            base_url="http://platform.test",
            transport=httpx.MockTransport(lambda _: httpx.Response(404)),
        ) as client:
            live = Live(client, meter, monitor, logs=str, tamper=print)
            first = _event("usage", requests=1, input_tokens=100, output_tokens=10)
            with pytest.raises(RuntimeError, match="closed before the turn finished"):
                await live._follow(events(first), meter.turn(), "s", "data", "t1", [])
            later = _event("usage", requests=2, input_tokens=180, output_tokens=14)
            done = _event("turn.finished", status="done")
            await live._follow(events(later, done), meter.turn(), "s", "data", "t1", [])
        assert (meter.tokens["input"], meter.tokens["output"]) == (180, 14)

    asyncio.run(go())


def test_continue_is_sent_only_as_many_times_as_the_scenario_allows(tmp_path):
    server = Unfinished(short=99)
    ran, _, text = _say(tmp_path, server)
    assert not ran
    assert len(server.texts) == 4  # the request and three times "continue"


def _ask(call_id, question):
    options = [{"label": "a", "consequence": "a is used", "recommended": True},
               {"label": "b", "consequence": "b is used", "recommended": False}]  # fmt: skip
    return _event(
        "approval.requested",
        tool="ask_researcher",
        call_id=call_id,
        question=question,
        arguments={"kind": "fact", "question": question, "options": options},
    )


def test_the_beginner_answers_with_the_five_responses_on_a_platform_in_memory(tmp_path):
    events = [
        _ask("q1", "Đơn vị của col1?"),
        _ask("q2", "Đơn vị của col1?"),  # asked again after the question back
        _ask("q3", "Dữ liệu lấy từ đâu?"),
        _ask("q4", "Mỗi dòng là gì?"),
        _event("turn.finished", status="waiting_approval"),
    ]
    server = FakePlatform(events)
    lines = []

    async def go():
        async with httpx.AsyncClient(
            base_url="http://platform.test", transport=httpx.MockTransport(server)
        ) as client:
            meter = Meter()
            monitor = Monitor(tmp_path, 3, meter, out=lines.append)
            live = Live(client, meter, monitor, logs=str, tamper=print)
            await live.new_project()
            workspace = await live.workspace("wine")
            live.answer = scenarios.five_responses()
            session = await live.session(workspace, "guided")
            await live.say(workspace, session, "wine", "hãy hỏi tôi")
            return await live.records(workspace)

    records = asyncio.run(go())
    responses = {d["call_id"]: d.get("response") for d in server.decisions}
    assert responses == {"q1": "clarify", "q2": "defer", "q3": "answer", "q4": "answer"}
    assert server.decisions[2]["answer"] == person.DONT_KNOW
    assert server.decisions[0]["answer"] == scenarios.CLARIFY
    assert all("prediction" not in d for d in server.decisions)  # a response needs none
    said = [line.split(" | ")[3] for line in lines if "người giả lập" in line]
    assert said == [
        "người giả lập trả lời: hỏi lại",
        "người giả lập trả lời: để sau",
        "người giả lập trả lời: không biết (Other)",
        "người giả lập trả lời: trả lời theo tài liệu",
    ]
    assert {"clarify", "defer", "answer"} <= scenarios.responses_of(records)
    assert scenarios.asked_again(records) == []


def test_a_question_asked_again_after_its_answer_is_caught():
    def record(kind, **payload):
        return {"kind": kind, "payload": {"type": kind, **payload}}

    asked = {"tool": "ask_researcher", "question": "Mỗi dòng là gì?"}
    records = [
        record("approval.requested", call_id="q1", **asked),
        record("approval.decided", call_id="q1", response="clarify", answer="?"),
        record("approval.requested", call_id="q2", **asked),  # after a question back: fine
        record("approval.decided", call_id="q2", response="answer", answer="một mẫu"),
        record("approval.requested", call_id="q3", **{**asked, "question": " mỗi dòng LÀ gì? "}),
    ]
    assert scenarios.asked_again(records) == ["q3"]


def test_a_provider_down_shows_its_reason_and_the_turn_is_continued_not_raised(tmp_path):
    provider = {"status_code": 503, "attempts": 6, "elapsed_ms": 600000}
    events = [
        _event("turn.finished", status="interrupted", reason="provider_unavailable",
               provider=provider),
    ]  # fmt: skip
    server = FakePlatform(events)
    lines = []

    async def go():
        async with httpx.AsyncClient(
            base_url="http://platform.test", transport=httpx.MockTransport(server)
        ) as client:
            meter = Meter()
            monitor = Monitor(tmp_path, 1, meter, out=lines.append)
            live = Live(client, meter, monitor, logs=str, tamper=print)
            await live.new_project()
            workspace = await live.workspace("w")
            session = await live.session(workspace)
            await live.say(workspace, session, "none", "hãy làm")  # no RuntimeError

    asyncio.run(go())
    said = [line.split(" | ")[3] for line in lines]
    assert "lượt dừng: provider_unavailable (mã 503, 6 lần thử, 600s)" in said
    assert server.turns >= 2  # "continue" was sent


def test_the_output_the_model_was_allowed_to_see_is_not_searched_for_rows_but_the_rest_is():
    from logos_eval.live.platform import _unshown

    run = {"id": "run-1", "output_status": "shown", "output": {"text": SECRET}, "command": "x"}
    core = json.dumps({"object": {"output": {"text": SECRET}, "command": "x"}})
    record = {"kind": "object.committed", "payload": {"data": run, "core": core}}
    assert SECRET not in json.dumps(_unshown(record))
    held = {**run, "output_status": "withheld"}
    assert SECRET in json.dumps(_unshown({"payload": {"data": held}}))
    elsewhere = {"payload": {"data": {"id": "step-1", "output_status": "shown", "why": SECRET}}}
    assert SECRET in json.dumps(_unshown(elsewhere))


def test_the_replay_reads_dates_as_the_platform_does_and_refuses_an_ambiguous_one():
    frame = pd.DataFrame({"joined": ["2024-06-21", "21/06/2024", None]})
    step = {"kind": "parse_date", "columns": ["joined"],
            "params": {"formats": ["%Y-%m-%d", "%d/%m/%Y"]}}  # fmt: skip
    out = replay.recipe(frame, [step], None)
    assert out["joined"].tolist()[:2] == ["2024-06-21", "2024-06-21"]
    with pytest.raises(replay.Unreplayable):
        both = {**step, "params": {"formats": ["%d/%m/%Y", "%m/%d/%Y"]}}
        replay.recipe(pd.DataFrame({"joined": ["03/04/2024"]}), [both], None)


def test_the_replay_converts_units_only_beyond_the_bound_the_step_names():
    frame = pd.DataFrame({"w": [60.0, 72000.0]})
    step = {"kind": "convert_units", "columns": ["w"], "params": {"factor": 0.001, "above": 1000}}
    assert replay.recipe(frame, [step], None)["w"].tolist() == [60.0, 72.0]


def test_the_question_researcher_tells_its_goal_once_and_a_stop_asked_again_is_left_to_person():
    goal = "Tôi muốn so sánh các thuật toán phân loại."
    answer = scenarios._question_answers({"goal": goal, "domain": "Mẫu sinh thiết vú."})

    def asked(stop: str) -> dict:
        decision: dict = {}
        answer({"tool": "ask_researcher", "arguments": {"stop": stop}}, decision)
        return decision

    assert asked("goal") == {"response": "answer", "answer": goal}
    # asked under the same stop again, the agent wants something else: the person answers it
    assert asked("goal") == {} and asked("domain")["answer"] and asked("domain") == {}
    assert asked("rivals") == {}


def test_the_turns_work_is_the_platforms_own_measure_its_waits_apart():
    meter = Meter()
    # a turn that stopped for a card, then went on: its second usage holds both runs' work
    meter.usage({"turn_id": "t1", "timing": {"worked_ms": 60_000}})
    meter.usage({"turn_id": "t1", "timing": {"worked_ms": 90_000}})
    meter.usage({"turn_id": "t2", "timing": {"worked_ms": 30_000}})  # "continue": another turn
    meter.usage({"turn_id": "t3"})  # an older platform without the measure
    assert meter.worked() == 120.0
    assert meter.summary()["worked_s"] == 120.0


def test_the_looks_at_the_outcome_are_told_apart_by_the_seal_they_came_before_or_under():
    def core(kind: str, **obj) -> dict:
        return {"payload": {"core": json.dumps({"type": kind, "object": obj})}}

    records = [
        core("Look", seal="unsealed", rows_read=600),
        {"payload": {"summary": "not a core"}},
        core("Seal", method="random"),
        core("Look", seal="seal-1", rows_read=480),
        core("Look", seal="unsealed", rows_read=600),  # other content, not yet sealed
    ]
    before, after = scenarios.outcome_looks(records)
    assert [x["rows_read"] for x in before] == [600, 600]
    assert [x["rows_read"] for x in after] == [480]


def test_the_late_seal_case_is_registered_before_the_handed_on_ones():
    names = [s.__name__ for s in scenarios.SCENARIOS.values()]  # by_cause keeps the name
    assert names[-4:] == [
        "late_seal_to_question",
        "question_value_bank",
        "question_value_bcw",
        "question_open_bank",
    ]


@pytest.mark.parametrize(
    ("synthesis", "matrix", "passes"),
    [
        ({"state": "grounded"}, {"claims": []}, False),
        (
            {"state": "grounded"},
            {
                "claims": [
                    {
                        "studies": [
                            {
                                "findings": [
                                    {
                                        "citation": {
                                            "quote": "Four participants changed their use",
                                            "source_version": "text-1",
                                        }
                                    }
                                ]
                            }
                        ]
                    }
                ]
            },
            True,
        ),
        ({"state": "limited", "scope_note": "Full text is unavailable"}, {}, False),
        (
            {"state": "grounded"},
            {
                "claims": [
                    {
                        "studies": [
                            {
                                "findings": [
                                    {"citation": {"quote": "Four participants changed their use"}}
                                ]
                            }
                        ]
                    }
                ]
            },
            False,
        ),
    ],
)
def test_expected_evidence_does_not_pass_on_a_publication_or_scope_note_alone(
    synthesis,
    matrix,
    passes,
):
    document = {"evidence": {"synthesis": synthesis, "matrix": matrix}}
    verified, _ = scenarios._grounded_synthesis(document)
    assert verified is passes
