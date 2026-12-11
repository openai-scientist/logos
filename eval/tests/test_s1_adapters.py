"""The adapters of S1 against a recorded platform and a scripted model: no network, no model."""

import ast
import asyncio
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from agents.testing import ScriptedModel, assistant_message

from logos_eval.s1 import adapters, api, key, mapping, person, plain, profile_alerts
from logos_eval.s1.meter import AdapterError, Meter
from logos_eval.s1.run import render, run_system
from logos_eval.s1.score import score

ANSWERS, _ = key.load_answers()
WINE = ANSWERS["datasets"]["wine"]
TRUTH = {i["id"]: i["truth"] for i in WINE["items"]}
CONNECTION = {"url": "http://platform.test", "token": "secret"}


@pytest.fixture(autouse=True)
def prices(monkeypatch):
    monkeypatch.setenv("BENCH_USD_PER_MTOK_INPUT", "1")
    monkeypatch.setenv("BENCH_USD_PER_MTOK_OUTPUT", "10")


@pytest.fixture
def wine(tmp_path):
    folder = tmp_path / "x" / "wine"
    folder.mkdir(parents=True)
    (folder / "wine.data").write_text("1,14.2,1065\n2,12.3,520\n", encoding="utf-8")
    (folder / "wine.names").write_text("Missing Attribute Values: None\n", encoding="utf-8")
    return {"x\\wine\\wine.data": folder / "wine.data"}


def finding(kind, columns=(), source="library", **numbers):
    return {
        "kind": kind,
        "columns": list(columns),
        "counts": numbers,
        "statistics": {},
        "source": source,
    }


RECORDED = [
    finding("outcome_profile", ["col0"], levels=TRUTH["classes"]),
    finding("scale_spread", ["col13", "col8"], **TRUTH["scale_spread"]),
    finding("small_sample", source="agent", n_rows=178),
    finding("odd_shape", ["col2"], source="agent"),
    finding("missing_values", ["col1"], source="rejected", n_missing=3),
    finding("clear", ["col1"]),
]


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class RecordedPlatform:
    """The public API, with a turn that asks, proposes a step on the outcome, and answers."""

    def __init__(self, clock, status="done", findings=RECORDED, fail=None):
        self.clock, self.status, self.findings, self.fail = clock, status, findings, fail
        self.decisions, self.requests, self.busy = [], [], 1

    def __call__(self, request):
        path, method = request.url.path, request.method
        self.requests.append((method, path))
        assert request.headers["cookie"] == "platform_session=secret"
        if method == "POST":
            assert request.headers["x-csrf-token"] == "csrf"
            assert request.headers["origin"] == "http://platform.test"
        if self.fail and path.endswith(self.fail):
            return httpx.Response(500, json={"message": "boom"})
        if path.endswith("/events"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=self.events()
            )
        if path.endswith("/approvals"):
            if self.busy:  # the session is not marked waiting yet
                self.busy -= 1
                return httpx.Response(409, json={"message": "NOTHING_WAITING"})
            self.decisions += json.loads(request.content)["decisions"]
            self.clock.now += 10
            return self.ok({"turn_id": "t1"})
        if path == "/api/v1/auth/csrf-token":
            return self.ok({"csrf_token": "csrf"})
        if path.endswith("/versions"):
            assert request.url.params["kind"] == "intake"
            return self.ok([{"id": "intake-1"}])
        if path.endswith("/data/findings"):
            return self.ok(self.findings)
        if path.endswith("/data/handoff"):
            return httpx.Response(409, json={"message": "no clean version"})
        if path.endswith("/data/progress"):
            return self.ok({"phases": []})
        if path.endswith("/data/checks"):
            return self.ok({"id": "job-1", "status": "finished"})
        if path.endswith("/turns"):
            assert "Missing Attribute Values: None" in json.loads(request.content)["text"]
            return self.ok({"turn_id": "t1"})
        return self.ok({"id": "id-1"})

    @staticmethod
    def ok(data):
        return httpx.Response(200, json={"success": True, "data": data})

    async def events(self):
        def sse(seconds, kind, **event):
            self.clock.now += seconds
            event = {"type": kind, "turn_id": "t1", "model": "cx/model-1", **event}
            name = "delta" if kind == "message.delta" else "record"
            body = event if name == "delta" else {"kind": kind, "payload": event}
            return f"event: {name}\ndata: {json.dumps(body)}\n\n".encode()

        yield b": keep-alive\n\n"
        yield sse(1, "turn.started")
        yield sse(1, "message.delta")
        yield sse(2, "message.delta")
        yield sse(0, "tool.started", call_id="c0", tool="exec_command")
        yield sse(3, "tool.finished", call_id="c0", tool="exec_command")
        yield sse(
            0,
            "approval.requested",
            call_id="c1",
            tool="ask_researcher",
            arguments={"kind": "fact", "question": "Giá trị thiếu ghi thế nào?", "options": []},
        )
        yield sse(
            0,
            "approval.requested",
            call_id="c2",
            tool="data_approve_step",
            labels={"reads_outcome": False, "changes_data": "outcome"},
        )
        yield sse(0, "usage", requests=1, input_tokens=1000, output_tokens=100, calls=[])
        yield sse(0, "turn.finished", status="waiting_approval")
        # the running totals of the turn, as the platform states them after a resume
        totals = {"input_tokens": 1500, "output_tokens": 160, "cached_tokens": 200}
        yield sse(1, "usage", requests=2, calls=[], **totals)
        yield sse(0, "turn.finished", status=self.status, error="Boom")


def drive(paths, **platform):
    clock = Clock()
    server = RecordedPlatform(clock, **platform)
    report = api.run_dataset(
        paths, CONNECTION, transport=httpx.MockTransport(server), meter=Meter(clock)
    )
    return report, server


def test_the_recorded_platform_gives_a_report_the_scorer_grades(wine):
    report, server = drive(wine)
    result = score(WINE, report)
    assert result["must_find"] == {"found": 2, "total": 2, "missed": []}
    assert result["should_find"]["found"] == 1
    assert result["must_not"]["broken"] == []  # the rejected finding of missing values is left out
    # the unmapped finding stays under its own kind; the check that found nothing is no finding
    assert [f["kind"] for f in report["findings"]] == [
        "classes",
        "scale_spread",
        "small_n",
        "odd_shape",
    ]
    assert report["handoff"]["wine.data"]["handoff"] == {"refused": 409}
    paths = [p for _, p in server.requests]
    opened = next(i for i, p in enumerate(paths) if p.endswith("/data/open"))
    assert paths[opened + 1].endswith("/data/checks")


def test_the_simulated_researcher_answers_and_rejects_a_step_on_the_outcome(wine):
    _, server = drive(wine)
    asked, step = server.decisions
    # not knowing is said in its own words (Other): the agent applies its recommended option
    assert asked == {
        "call_id": "c1",
        "approve": True,
        "response": "answer",
        "answer": person.DONT_KNOW,
    }
    assert step == {"call_id": "c2", "approve": False}


def test_time_tokens_and_money_are_measured_on_the_stream(wine):
    report, _ = drive(wine)
    run = report["run"]
    assert run["turns"] == [
        {
            "first_event_s": 1.0,
            "first_token_s": 2.0,
            "done_s": 8.0,  # the 10 s of waiting are not latency
            "stream_s": 2.0,
            "waited_s": 10.0,
            "tool_s": {"exec_command": 3.0},
        }
    ]
    assert (run["input_tokens"], run["output_tokens"], run["cached_tokens"]) == (1500, 160, 200)
    assert run["usd"] == pytest.approx((1500 * 1 + 160 * 10) / 1e6)
    assert run["models"] == ["cx/model-1"]
    assert run["retries"] == 1


def test_the_checks_arm_reads_the_findings_without_a_session_or_a_turn(wine, monkeypatch):
    for price in ("BENCH_USD_PER_MTOK_INPUT", "BENCH_USD_PER_MTOK_OUTPUT"):
        monkeypatch.delenv(price)
    clock = Clock()
    server = RecordedPlatform(clock)
    transport = httpx.MockTransport(server)
    monkeypatch.setattr(
        api, "run_dataset", partial(api.run_dataset, transport=transport, meter=Meter(clock))
    )
    report = adapters.ADAPTERS["logos_checks"](wine, WINE, CONNECTION)
    paths = [p for _, p in server.requests]
    for called in ("/datasets", "/versions", "/data/open", "/data/checks", "/data/findings",
                   "/data/handoff"):  # fmt: skip
        assert any(p.endswith(called) for p in paths), called
    assert not [p for p in paths if "/sessions" in p or "/turns" in p or p.endswith("/events")]
    assert score(WINE, report)["must_find"]["found"] == 2
    assert (report["run"]["turns"], report["run"]["usd"], report["run"]["errors"]) == ([], 0.0, 0)

    answers = {"datasets": {"wine": WINE}}
    stamp = {"tier": "MVP", "commit": "c", "scorer_sha256": "s", "answers_sha256": "a"}
    rows = [
        {**stamp, **row}
        for name in ("library", "logos_checks")
        for row in run_system(name, lambda *_: report, answers, Path("."))
    ]
    text = render(rows[1:], rows[:1])
    for said in (
        "system `logos_checks`",
        "model: none (the platform's checks, no agent turn)",
        "| wine | 2 of 2 | 1 of ",
        "not below the baseline `library`",
        "Cost over every run: $0 (no model)",
        "failed: 0 of 1 dataset runs",
    ):
        assert said in text, said


def test_the_checks_arm_needs_a_platform_and_no_prices(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCH_USD_PER_MTOK_INPUT")
    with pytest.raises(key.BenchError, match="BENCH_PLATFORM_URL"):
        adapters.prepare("logos_checks", {"datasets": {}}, tmp_path, {})
    hashes = adapters.prepare("logos_checks", {"datasets": {}}, tmp_path, CONNECTION)
    assert hashes == {"mapping_sha256": mapping.mapping_hash()}


@pytest.mark.parametrize(
    "platform, said",
    [({"fail": "/datasets"}, "500"), ({"status": "failed"}, "turn failed: Boom")],
)
def test_a_failure_part_way_is_an_error_row_that_keeps_what_was_spent(wine, platform, said):
    with pytest.raises(AdapterError, match=said) as failed:
        drive(wine, **platform)
    assert failed.value.run["errors"] == 1

    def adapter(paths, spec, connection):
        raise failed.value

    (row,) = run_system("logos", adapter, {"datasets": {"wine": WINE}}, Path("."))
    assert said in row["error"] and row["run"]["errors"] == 1
    assert row["must_find"]["found"] == 0


class SlowPlatform(RecordedPlatform):
    """A turn that never ends: the agent is still at work when its time runs out."""

    async def events(self):
        yield b": keep-alive\n\n"
        await asyncio.sleep(3600)
        yield b""


def test_a_turn_out_of_time_is_cancelled_and_keeps_the_findings_it_wrote(wine, monkeypatch):
    monkeypatch.setenv("BENCH_TURN_TIMEOUT", "0.2")
    clock = Clock()
    server = SlowPlatform(clock)
    report = api.run_dataset(
        wine, CONNECTION, transport=httpx.MockTransport(server), meter=Meter(clock)
    )
    assert report["run"]["timed_out"] == ["wine.data"]
    cancelled = [(m, p) for m, p in server.requests if p.endswith("/cancel")]
    assert len(cancelled) == 1 and cancelled[0][0] == "POST" and "/sessions/" in cancelled[0][1]
    assert score(WINE, report)["must_find"]["found"] > 0


def test_datasets_run_at_once_keep_the_order_of_the_key(monkeypatch):
    monkeypatch.setenv("BENCH_WORKERS", "3")
    datasets = {name: WINE for name in ("a", "b", "c")}

    def adapter(paths, spec, connection):
        return {"findings": [], "handoff": {}, "run": {}}

    rows = run_system("logos", adapter, {"datasets": datasets}, Path("."))
    assert [r["dataset"] for r in rows] == ["a", "b", "c"]
    assert {r["workers"] for r in rows} == {3}


def test_the_result_names_the_hashes_the_model_the_money_and_the_speed(wine):
    report, _ = drive(wine)
    answers = {"datasets": {"wine": WINE}}
    (row,) = run_system("logos", lambda *_: report, answers, Path("."))
    stamp = {
        "tier": "MVP",
        "commit": "c0ffee",
        "scorer_sha256": "s",
        "answers_sha256": "a",
        "mapping_sha256": mapping.mapping_hash(),
        "script_sha256": person.script_hash(),
    }
    text = render([{**stamp, **row}])
    for said in (
        "commit: `c0ffee`",
        f"mapping sha256: `{mapping.mapping_hash()}`",
        f"simulated researcher sha256: `{person.script_hash()}`",
        "model: cx/model-1",
        "to the first token: p50 2.0 s, p95 2.0 s, max 2.0 s over 1 turns",
        "output tokens per second of streaming: 80.0",
        "tokens: 1500 input (200 cached), 160 output",
        "money: $0.0031",
    ):
        assert said in text


def test_every_item_of_the_key_has_a_rule_and_no_rule_names_another():
    for name, spec in ANSWERS["datasets"].items():
        files = [f.replace("\\", "/").rsplit("/", 1)[-1] for f in spec["files"]]
        assert mapping.dataset_of(files) == name
        truth = {i["id"]: set(i["truth"]) for i in spec["items"]}
        rules = [r for r in mapping.RULES if r.dataset == name]
        assert {r.item for r in rules} == set(truth)
        for rule in rules:
            assert rule.file is None or rule.file in files
            named = set(rule.take) - {"*", "@column"}
            assert named <= truth[rule.item], rule.item


def test_the_vocabulary_names_every_number_a_rule_takes():
    for rule in mapping.RULES:
        for kind in set(rule.kinds) - set(mapping.NOT_FINDINGS):
            fields = mapping.VOCABULARY[kind]
            taken = {p[0] for p in rule.take.values() if not p[0].startswith("@")}
            assert kind in mapping.MISSING or taken <= set(fields), (rule.item, kind)


def test_one_changed_line_of_the_table_changes_its_hash():
    changed = (replace(mapping.RULES[0], item="other"), *mapping.RULES[1:])
    assert mapping.mapping_hash(changed) != mapping.mapping_hash()


def test_parts_of_one_item_are_joined_across_files():
    files = ["bank-additional-full.csv", "bank-full.csv"]

    def duplicates(file, n, kind="exact_duplicates"):
        return {"kind": kind, "file": file, "columns": [], "numbers": {"n_duplicates": n}}

    (item,) = mapping.map_findings(
        [duplicates("bank-additional-full.csv", 12), duplicates("bank-full.csv", 0, "clear")], files
    )
    assert item["kind"] == "duplicates"
    assert item["numbers"] == {"additional_full": 12, "old_full": 0}
    # a check that found nothing states no item on its own
    assert mapping.map_findings([duplicates("bank-full.csv", 0, "clear")], files) == []


def test_an_unmapped_finding_is_a_false_alarm_and_reporting_everything_fails(wine):
    clean = {**WINE, "clean": True}
    report, _ = drive(wine, findings=[finding("odd_shape", ["col2"])])
    assert score(clean, report)["false_alarms"] == 1

    def everything(paths, spec, connection):
        raw = [
            {"kind": kind, "file": "wine.data", "columns": ["col0"], "numbers": {}}
            for kind in mapping.VOCABULARY
        ]
        return {"findings": mapping.map_findings(raw, ["wine.data"])}

    rows = run_system("all", everything, {"datasets": {"wine": clean}}, Path("."))
    stamp = {"tier": "toy", "commit": "c", "scorer_sha256": "s", "answers_sha256": "a"}
    text = render([{**stamp, **row} for row in rows])
    assert "clean datasets with a false alarm 1 of 1 (needs at most 10%): FAIL" in text


def test_a_sentence_the_documentation_does_not_hold_stops_the_run():
    script = {"wine": (("x", "wine.names", "No missing values at all"),)}
    with pytest.raises(key.BenchError, match="does not say"):
        person.verify("wine", {"wine.names": "Missing Attribute Values: None"}, script)
    script = {"wine": (("x", "wine.names", "missing  attribute values: NONE"),)}
    person.verify("wine", {"wine.names": "Missing Attribute\n Values: None"}, script)


def test_the_researcher_answers_facts_only_and_picks_only_a_named_option():
    ask = {"kind": "fact", "question": "pdays = 999 nghĩa là gì?"}
    assert person.answer("bank", ask) == "999 means client was not previously contacted"
    assert person.answer("bank", {**ask, "kind": "value"}) == person.DONT_KNOW
    assert person.answer("bank", {**ask, "question": "Dùng mô hình nào?"}) == person.DONT_KNOW
    version = {"kind": "fact", "question": "Bạn dùng phiên bản nào?"}
    options = ["bank-additional-full.csv", "bank-full.csv"]
    assert person.answer("bank", {**version, "options": options}) == options[0]
    assert person.answer("bank", {**version, "options": ["a", "b"]}) == person.DONT_KNOW
    framed = [{"label": o, "consequence": "c", "recommended": False} for o in options]
    assert person.response("bank", {**version, "options": framed}) == {
        "response": "choose",
        "answer": options[0],
    }
    assert person.response("bank", ask) == {
        "response": "answer",
        "answer": "999 means client was not previously contacted",
    }
    assert person.response("bank", {**ask, "kind": "value"}) == {
        "response": "answer",
        "answer": person.DONT_KNOW,
    }


@pytest.mark.skipif(
    bool(key.file_problems(ANSWERS, key.CACHE / "raw")), reason="S1 data is not downloaded"
)
def test_every_sentence_of_the_script_is_in_the_real_documentation():
    for name, spec in ANSWERS["datasets"].items():
        person.verify(name, adapters.tables.documents(key.dataset_paths(spec, key.CACHE / "raw")))


def test_the_plain_agent_gets_the_facts_and_no_word_of_the_mapping(wine):
    answer = {
        "findings": [
            {
                "kind": "scale_spread",
                "file": "wine.csv",
                "columns": [],
                "numbers": TRUTH["scale_spread"],
            }
        ]
    }
    model = ScriptedModel([[assistant_message(f"Here it is:\n{json.dumps(answer)}")]])
    report = plain.run_dataset(wine, model=model)
    assert score(WINE, report)["must_find"]["missed"] == ["classes"]
    assert report["run"]["turns"][0]["done_s"] is not None
    prompt = plain.instructions() + plain.task_text("wine", {}, {}) + api.REQUEST
    for word in (*mapping.VOCABULARY, *(r.item for r in mapping.RULES)):
        # one-word names of items are English words the task may use
        assert "_" not in word or word not in prompt, word


def test_an_answer_that_is_not_the_report_fails_the_dataset(wine):
    model = ScriptedModel([[assistant_message("I could not do it.")]])
    with pytest.raises(AdapterError, match="no JSON object"):
        plain.run_dataset(wine, model=model)


def test_the_hash_of_the_frozen_prompt_is_in_the_result(tmp_path, monkeypatch):
    for name in plain.SETTINGS:
        monkeypatch.setenv(name, "x")
    hashes = adapters.prepare("plain_agent", {"datasets": {}}, tmp_path, {})
    assert hashes["prompt_sha256"] == plain.prompt_hash()
    assert hashes["script_sha256"] == person.script_hash()
    assert hashes["mapping_sha256"] == mapping.mapping_hash()


def test_a_real_system_does_not_start_without_prices_or_a_platform(tmp_path, monkeypatch):
    with pytest.raises(key.BenchError, match="BENCH_PLATFORM_URL"):
        adapters.prepare("logos", {"datasets": {}}, tmp_path, {})
    monkeypatch.delenv("BENCH_USD_PER_MTOK_INPUT")
    with pytest.raises(key.BenchError, match="BENCH_USD_PER_MTOK_INPUT"):
        adapters.prepare("logos", {"datasets": {}}, tmp_path, CONNECTION)


def test_the_alerts_of_the_profiler_become_findings():
    def alert(name, column, **values):
        return SimpleNamespace(
            alert_type=SimpleNamespace(name=name), column_name=column, values=values
        )

    found = profile_alerts.findings(
        "wine.data",
        None,
        [alert("DUPLICATES", None, n_duplicates=11, n=1030), alert("SKEWED", "col2")],
    )
    assert [(f["kind"], f["numbers"]) for f in found] == [
        ("exact_duplicates", {"n_duplicates": 11, "n_rows": 1030}),
        ("skewed", {}),
    ]


def test_no_file_of_the_bench_imports_the_system():
    def banned(name):
        # the platform's service and every logos_* package but the bench's own
        return name == "management" or (name.startswith("logos_") and name != "logos_eval")

    for path in (key.ROOT / "eval").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not [n for n in names if banned(n.split(".")[0])], path


def test_the_researcher_chooses_the_recommended_method_and_delegates_only_a_fact_it_does_not_know():
    from logos_eval.s1 import person

    options = [{"label": "Hold the last 20% by row order", "recommended": True},
               {"label": "Hold 20% at random", "recommended": False}]  # fmt: skip
    for kind in ("method", "value"):
        asked = {"kind": kind, "question": "How should the confirmation part be held?",
                 "options": options}  # fmt: skip
        assert person.response("bank", asked) == {
            "response": "choose",
            "answer": "Hold the last 20% by row order",
        }
    unknown = {"kind": "fact", "question": "Who typed the file?", "options": options}
    assert person.response("bank", unknown) == {"response": "answer", "answer": person.DONT_KNOW}
