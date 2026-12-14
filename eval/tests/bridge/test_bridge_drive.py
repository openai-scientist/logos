"""The runner against a platform in memory that replays the Bank fixture, and what it refuses
before any call. No network, no model, no Docker."""

import hashlib
import json
import socket
from pathlib import Path

import httpx
import pytest

from logos_eval.bridge import drive, keys
from logos_eval.bridge.__main__ import main
from logos_eval.s1 import key, tables
from logos_eval.s1.key import BenchError
from logos_eval.trust.package import shape_problems

BANK = Path(__file__).with_name("fixtures") / "bank"
CSV = "age;job;duration;pdays;y\n40;admin.;10;999;no\n41;unknown;20;3;yes\n"
DOCUMENT = 'y - has the client subscribed a term deposit? (binary: "yes","no")'


def fixture(name):
    return json.loads((BANK / f"{name}.json").read_text(encoding="utf-8"))


class Replay:
    """The routes the runner calls, answered from the fixture. ``answers`` overrides one by the
    end of its path."""

    def __init__(self, **answers):
        self.answers, self.calls = answers, []

    def __call__(self, request):
        path = request.url.path.removeprefix("/api/v1")
        last = path.rsplit("/", 1)[-1]
        self.calls.append((request.method, path, request.read()))
        if last in self.answers:
            return self.answers[last](request)
        if last == "events":
            frames = [f"event: record\ndata: {json.dumps(r)}\n\n" for r in fixture("records")]
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, text="".join(frames)
            )
        if last == "versions":
            kind = request.url.params["kind"]
            return self.ok([fixture("raw_version" if kind == "raw" else kind)])
        if last == "workspaces" and request.method == "GET":
            return self.ok([{"id": "ws-1", "last_seq": len(fixture("records"))}])
        made = {
            "csrf-token": {"csrf_token": "t"},
            "projects": {"id": "p"},
            "settings": {"version": 0},
            "datasets": {"id": "ds-1"},
            "workspaces": {"id": "ws-1"},
            "sessions": {"id": "s-1"},
            "turns": {"turn_id": "turn-1"},
            "publish": {"id": "dv-published"},
            "usage": {"totals": {"input_tokens": 2_000_000, "output_tokens": 1_000_000}},
        }
        for job in ("open", "checks", "seal", "verify"):
            made[job] = {"id": job, "status": "finished"}
        if last in made:
            return self.ok(made[last])
        return self.ok(fixture(last))  # findings, handoff, phases, steps

    @staticmethod
    def ok(data):
        return httpx.Response(200, json={"success": True, "data": data})

    def asked(self, last):
        return [json.loads(body) for _, path, body in self.calls if path.endswith(f"/{last}")]


@pytest.fixture
def topics(tmp_path, monkeypatch):
    """Two topics on one small Bank file; prices of 1 and 10 USD for a million tokens."""
    monkeypatch.setenv("BENCH_USD_PER_MTOK_INPUT", "1")
    monkeypatch.setenv("BENCH_USD_PER_MTOK_OUTPUT", "10")
    known = keys.topics("mvp")["bank"]
    path = (tmp_path / "raw").joinpath(*known.path.split("\\"))
    path.parent.mkdir(parents=True)
    path.write_text(CSV, encoding="utf-8")
    path.with_name("bank-additional-names.txt").write_text(DOCUMENT, encoding="utf-8")
    return [
        keys.Topic(name, "mvp", "bank", known.path, key.sha256(path), known.items)
        for name in ("one", "two")
    ]


def go(topics, tmp_path, platform, **more):
    lines = []
    options = drive.Options(tmp_path / "run", tmp_path / "raw", **({"max_usd": 100.0} | more))
    transport = httpx.MockTransport(platform)
    code = drive.run(topics, options, "http://platform.test", "t", lines.append, transport)
    return code, lines, tmp_path / "run"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_flow_keeps_every_response_and_makes_a_package(topics, tmp_path):
    platform = Replay()
    code, lines, run = go(topics[:1], tmp_path, platform)
    assert code == 0, lines
    assert lines == ["one 1: package, 12.0000 USD so far"]
    folder = run / "raw" / "one.1"
    for name in ("raw_version", "intake", "records", "findings", "handoff", "steps", "published"):
        assert read(folder / f"{name}.json") == fixture(name), name
    package = read(run / "packages" / "one.1.json")
    assert shape_problems(package) == []
    assert {c["id"] for c in package["claims"]} == {
        "data:unknown_code",
        "data:duplicates",
        "data:pdays_sentinel",
    }
    assert package["round"] == "development"
    sent = tables.csv_bytes(tmp_path.joinpath("raw", *topics[0].path.split("\\")))
    assert any(sent in body for _, path, body in platform.calls if path.endswith("/datasets"))
    assert package["data"]["sha256"] == hashlib.sha256(sent).hexdigest()


def test_the_workspace_is_opened_as_a_run_does_and_the_agent_decides_the_seal(topics, tmp_path):
    platform = Replay()
    go(topics[:1], tmp_path, platform)
    assert platform.asked("open") == [
        {"version_id": "dv-intake", "purpose": "predict_or_test", "outcome": "y"}
    ]
    # as a Run does: checks that read the outcome here would look at it before any seal
    assert platform.asked("checks") == [{"dataset_version_id": "dv-intake"}]
    assert platform.asked("seal") == []
    assert "Dự đoán y" in platform.asked("turns")[0]["text"]
    assert DOCUMENT in platform.asked("turns")[0]["text"]


def test_the_harness_writes_only_what_a_person_does(topics, tmp_path):
    platform = Replay()
    _, _, run = go(topics[:1], tmp_path, platform)
    wrote = {path.rsplit("/", 1)[-1] for method, path, _ in platform.calls if method != "GET"}
    assert wrote and wrote <= drive.HUMAN_ACTIONS
    assert not {"verify", "publish", "approve"} & drive.HUMAN_ACTIONS
    assert set(read(run / "raw" / "one.1" / "calls.json")) == wrote


def test_what_the_scripted_agent_does_is_not_the_harness(topics, tmp_path):
    platform = Replay()
    _, lines, run = go(topics[:1], tmp_path, platform, fake=True, max_usd=None)
    assert lines[0].startswith("one 1: package")
    paths = [path for _, path, _ in platform.calls]
    assert "/projects/p/workspaces/ws-1/data/revisions/3/publish" in paths
    assert set(read(run / "raw" / "one.1" / "calls.json")) <= drive.HUMAN_ACTIONS


def test_a_topic_that_breaks_leaves_its_raw_and_the_next_one_starts(topics, tmp_path):
    down = Replay(checks=lambda r: httpx.Response(500, text="down"))
    code, lines, run = go(topics, tmp_path, down)
    assert code == 1
    assert [line.split(",")[0] for line in lines] == ["one 1: crashed", "two 1: crashed"]
    assert read(run / "raw" / "one.1" / "findings.json") == fixture("findings")
    package = read(run / "packages" / "one.1.json")
    assert package["run"]["outcome"] == "crashed"
    assert shape_problems(package) == []


def test_a_turn_out_of_time_is_a_timeout(topics, tmp_path):
    def late(request):
        raise TimeoutError

    # the turn runs out of time, and so does the attempt to resume it
    code, lines, _ = go(topics[:1], tmp_path, Replay(turns=late, **{"s-1": late}))
    assert (code, lines[0].split(",")[0]) == (1, "one 1: timeout")


def test_an_agent_that_never_asks_to_publish_leaves_no_package(topics, tmp_path):
    def versions(request):
        kind = request.url.params["kind"]
        none = kind == "published"
        return Replay.ok([] if none else [fixture("raw_version" if kind == "raw" else kind)])

    code, lines, run = go(topics[:1], tmp_path, Replay(versions=versions))
    assert (code, lines[0].split(",")[0]) == (0, "one 1: no_package")
    assert not (run / "raw" / "one.1" / "published.json").exists()


def test_the_same_run_goes_on_where_it_stopped(topics, tmp_path):
    go(topics[:1], tmp_path, Replay(checks=lambda r: httpx.Response(500)))
    code, lines, run = go(topics, tmp_path, Replay())
    assert code == 0
    # what failed runs again and its money stays counted
    assert lines == ["one 1: package, 24.0000 USD so far", "two 1: package, 36.0000 USD so far"]
    assert read(run / "packages" / "one.1.json")["attempt"] == 2
    assert (run / "attempts" / "one.1.1" / "run.json").is_file()
    idle = Replay()
    _, lines, _ = go(topics, tmp_path, idle)
    assert lines == ["one 1: already done", "two 1: already done"]
    assert idle.calls == []
    _, lines, _ = go(topics[:1], tmp_path, Replay(), again=True)
    assert lines == ["one 1: package, 48.0000 USD so far"]


def test_a_run_does_not_change_its_setting(topics, tmp_path):
    go(topics[:1], tmp_path, Replay())
    with pytest.raises(BenchError, match="another setting"):
        go(topics[:1], tmp_path, Replay(), transform="rows")


def test_no_topic_starts_once_the_money_is_spent(topics, tmp_path):
    code, lines, _ = go(topics, tmp_path, Replay(), max_usd=12.0)
    assert code == 1
    assert lines[0].startswith("one 1: package")
    assert lines[1].startswith("stopped before two 1: 12.0000 USD spent")


def test_a_ledger_without_totals_falls_back_to_the_stream(topics, tmp_path):
    empty = Replay(usage=lambda r: Replay.ok({"totals": {"input_tokens": None}}))
    _, lines, _ = go(topics[:1], tmp_path, empty)
    assert lines == ["one 1: package, 0.0050 USD so far"]


def test_a_changed_file_stops_the_run_before_a_call(topics, tmp_path):
    tmp_path.joinpath("raw", *topics[0].path.split("\\")).write_text("a\n1\n", encoding="utf-8")
    platform = Replay()
    with pytest.raises(BenchError, match="sha256"):
        go(topics, tmp_path, platform)
    assert platform.calls == []


def test_a_topic_without_an_outcome_is_dropped_with_its_reason(topics, tmp_path, monkeypatch):
    monkeypatch.setattr(keys, "outcome", lambda *_: None)
    platform = Replay()
    code, lines, run = go(topics[:1], tmp_path, platform)
    assert (code, lines, platform.calls) == (0, ["one: dropped, no_outcome"], [])
    assert read(run / "dropped.json") == [{"topic": "one", "reason": "no_outcome"}]


# ---- what is refused before any call -----------------------------------------------------------


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("a call left the machine")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def test_a_held_out_topic_needs_the_confirmation_round(no_network, capsys):
    words = ["run", "--tier", "p60", "--topic", "C03", "--max-usd", "1"]
    assert main(words) == 2
    assert "--round confirm" in capsys.readouterr().err
    assert [t.id for t in drive.chosen("p60", ["C03"], "confirm")] == ["C03"]


def test_a_round_holds_its_own_topics_only():
    development = {t.id for t in drive.chosen("p60", [], "development")}
    confirm = {t.id for t in drive.chosen("p60", [], "confirm")}
    assert confirm == drive.held_out()
    assert len(development | confirm) == len(development) + len(confirm) == 60
    with pytest.raises(BenchError, match="held-out topics only"):
        drive.chosen("p60", ["C01"], "confirm")


def test_a_real_model_needs_a_limit_of_money(no_network, capsys):
    assert main(["run", "--tier", "p60", "--topic", "C01"]) == 2
    assert "--max-usd" in capsys.readouterr().err
    drive.require_limit(True, None)
