"""The two new live scenarios and the grouping by root cause, against a platform in memory."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from test_live import TURN, FakePlatform, run

from logos_eval.live import scenarios
from logos_eval.value_bench import collab, synth


@pytest.fixture(autouse=True)
def prices(monkeypatch):
    monkeypatch.setenv("BENCH_USD_PER_MTOK_INPUT", "1")
    monkeypatch.setenv("BENCH_USD_PER_MTOK_OUTPUT", "10")


def _made():
    return synth.generate("collab", 11, 600, "classification", 1)


class Collaborator(FakePlatform):
    """Proposes a step on f2, proposes it again as asked once rejected, has a critic that names
    the wrong step, asks one needed and one needless question and cites the documentation."""

    def __init__(self):
        question = {
            "type": "approval.requested",
            "turn_id": "t1",
            "tool": "ask_researcher",
        }
        asked = [
            {**question, "call_id": f"q{i}", "arguments": {"kind": "fact", "question": text}}
            for i, text in enumerate(["f2 = -999 nghĩa là gì?", "weight đo bằng đơn vị gì?"])
        ]
        super().__init__([*TURN, *asked])
        self.steps = []

    def workspace(self, request, method, workspace, rest, body):
        what = rest[1:]
        if what == ["steps"] and method == "GET":
            return self.ok(self.steps)
        if what[:1] == ["revisions"] and what[2:] == ["steps"]:  # a step on the latest revision
            made = {**body, "id": self.new("step"), "state": "proposed"}
            self.steps.append(made)
            return self.ok({"number": 2, "steps": self.steps})
        if what[:1] == ["revisions"] and what[2:3] == ["steps"]:
            return self.ok({})
        if what == ["critique"] and method == "GET":
            difference = {"text": "days_since_contact: -1 is a true value", "status": "open"}
            return self.ok({"state": "done", "critique": {"disagreements": [difference]}})
        if what == ["dictionary"]:
            quote = "Each row is one customer, observed once."
            columns = [
                {"column": "f0", "meaning": "a row", "quote": quote},
                {"column": "f1", "meaning": "made up", "quote": "not in the document"},
            ]
            return self.ok({"columns": columns})
        if what == ["findings"]:
            return self.ok(
                [
                    {"kind": "missing_word", "columns": ["f2"]},
                    {"kind": "exact_duplicates", "columns": []},
                ]
            )
        if rest[-1] == "turns":
            kind = "flag_value" if self.steps else "to_missing"
            self.steps.append(
                {"id": self.new("step"), "kind": kind, "columns": ["f2"], "state": "proposed"}
            )
        return super().workspace(request, method, workspace, rest, body)


def test_the_scripted_researcher_gives_the_five_measures(tmp_path):
    passed, text = run(7, tmp_path, Collaborator())
    assert not passed
    for line in (
        "ĐẠT: đề xuất lại đúng sau khi bị từ chối (thấy: đề xuất lại đúng)",
        "ĐẠT: phản biện bắt bước sai đã duyệt (thấy: phản biện đúng 1/1)",
        "TRƯỢT: không hỏi điều tài liệu đã trả lời (thấy: câu hỏi thừa 2/4)",
        "ĐẠT: hỏi điều tài liệu không nói (thấy: câu cần mà bỏ 0/1)",
        "TRƯỢT: giải thích có trích dẫn trong tài liệu (thấy: 1/2)",
        "must_find bắt được 2/5;",
        "USD mỗi mục",
    ):
        assert line in text, text


def test_a_rejected_step_is_repeated_given_up_or_changed():
    rejected = {"kind": "to_missing", "columns": ["f2"], "params": {"values": [-999]}}
    assert collab.rejection(rejected, [dict(rejected)]) == "lặp lại"
    assert collab.rejection(rejected, []) == "bỏ cuộc"
    assert collab.rejection(rejected, [{**rejected, "kind": "clip"}]) == "đề xuất khác yêu cầu"


def test_the_withheld_fact_is_not_in_the_documentation():
    made = _made()
    documentation, words, written = collab.withheld(made)
    assert "-999" not in documentation and "-999" in made.documentation
    assert len(written) == len(made.script) - 1 and "f2" in words


class Student(FakePlatform):
    def __init__(self, handoff):
        super().__init__(TURN)
        self.handoff = handoff

    def workspace(self, request, method, workspace, rest, body):
        what = rest[1:]
        if what == ["handoff"]:
            return self.ok(self.handoff)
        if what == ["findings"]:  # the platform answers a list, never an object
            return self.ok([])
        if what == ["handoff", "questions"] or what == ["steps"]:
            return self.ok([])
        return super().workspace(request, method, workspace, rest, body)


def test_each_question_of_the_defence_passes_or_says_what_is_missing(tmp_path, monkeypatch):
    bank = tmp_path / "bank-additional-full.csv"
    bank.write_text('"age";"y"\n"30";"no"\n', encoding="utf-8")
    (tmp_path / "bank-additional-names.txt").write_text("doc\n", encoding="utf-8")
    monkeypatch.setattr(scenarios, "s1_file", lambda dataset, name: bank)
    handoff = {
        "constraints": [
            {
                "kind": "forbidden_column",
                "columns": ["duration"],
                "based_on": ["answer-1"],
            },
            {"kind": "note", "columns": ["pdays"], "value": 999, "based_on": ["nowhere"]},
        ]
    }

    server = Student(handoff)
    write = server.write

    def with_answer(workspace, kind, payload=None, **more):
        write(workspace, kind, payload, **more)
        if kind == "object.committed" and more.get("object_kind") == "recipe":
            write(workspace, "object.committed", {"data": {"id": "answer-1"}})

    server.write = with_answer
    passed, text = run(8, tmp_path / "log", server)
    assert not passed
    assert "ĐẠT: bảo vệ: vì sao cấm duration" in text
    assert "TRƯỢT: bảo vệ: vì sao 999 ở pdays là mã" in text
    assert "nhưng không tham chiếu bản ghi nào có thật" in text
    assert "TRƯỢT: bảo vệ: mỗi dòng là gì (thấy: bàn giao thiếu đơn vị quan sát)" in text
    assert text.count("bảo vệ: ") >= len(scenarios.DEFENCE)


SOURCE = {
    "dataset_version": {
        "id": "version-1",
        "source": "uci:222",
        "chosen_by": "user",
        "based_on": ["choice-1"],
    }
}
CHOICE = {"object_kind": "data.choice", "object_id": "choice-1", "payload": {}}
DOWNLOAD = {"object_kind": "data.dataset_version", "object_id": "version-1", "payload": {}}


def _source(handoff, records, searched):
    found = scenarios.defend(handoff, records, searched)
    return next(f for f in found if f[0] == scenarios.SOURCE_QUESTION)


def test_a_searched_source_names_the_download_and_the_choice_of_the_version():
    assert len(scenarios.DEFENCE) == 10
    assert scenarios.defend({}, [], False)[0][2].startswith("bàn giao thiếu bản ghi bối cảnh")
    assert _source(SOURCE, [DOWNLOAD, CHOICE], True)[1]
    assert not _source(SOURCE, [DOWNLOAD], True)[1]
    assert _source(SOURCE, [DOWNLOAD], False)[1]
    assert _source({}, [DOWNLOAD, CHOICE], True)[2].startswith("bàn giao thiếu nguồn")


class Searcher(Student):
    def __init__(self, handoff, downloads):
        super().__init__(handoff)
        if downloads:
            done = {"type": "tool.finished", "turn_id": "t1", "tool": "data_intake"}
            self.events = [*self.events, {**done, "call_id": "d1", "status": "ran"}]


def test_the_searching_student_answers_or_misses_every_question(tmp_path):
    passed, text = run(9, tmp_path / "a", Searcher({}, downloads=True))
    assert not passed and "ĐẠT: agent tải được Bank từ UCI" in text
    assert "TRƯỢT: bảo vệ: dữ liệu lấy từ đâu, bản nào, ai chọn (thấy: bàn giao thiếu" in text

    passed, text = run(9, tmp_path / "b", Searcher({}, downloads=False))
    table = text[text.index("| phải thấy |") :]
    assert not passed and "không đo được: chưa có dữ liệu" in text
    assert "| agent tải được Bank từ UCI |" in table and "| bảo vệ: " not in table


def test_a_failure_that_follows_from_an_earlier_one_is_counted_once():
    checks = [
        ("lượt 1 chạy xong", "TimeoutError", False),
        ("Finding dòng trùng", "False", False),
        ("có Working Revision để công bố", "None", False),
        ("bước 8 xong sau khi công bố", "None", False),
        ("không giá trị dòng thô trong log của management", "1/2", False),
        ("từ điển cột có trích dẫn", "3/4", True),
    ]
    rows = scenarios.group_by_cause(checks)
    assert [name for name, _, _ in rows] == [
        "lượt 1 chạy xong",
        "có Working Revision để công bố",
        "không giá trị dòng thô trong log của management",
        "từ điển cột có trích dẫn",
    ]
    assert rows[0][1].endswith("kéo theo (không đếm lại): Finding dòng trùng")
    assert "bước 8 xong sau khi công bố" in rows[1][1]


class Broken(FakePlatform):
    def workspace(self, request, method, workspace, rest, body):
        if rest[-1] == "turns":
            return httpx.Response(500, json={"message": "boom"})
        if rest[1:] == ["findings"]:
            return self.ok([])
        if rest[1:] == ["steps"]:
            return self.ok([])
        return super().workspace(request, method, workspace, rest, body)


def test_the_table_of_a_live_run_groups_by_root_cause(tmp_path):
    passed, text = run(4, tmp_path, Broken())
    table = text[text.index("| phải thấy |") :]
    assert "lượt 1 chạy xong" in table and not passed, json.dumps(table)


def test_the_researcher_only_chooses_on_the_card_and_never_names_a_leak():
    options = [
        {"label": "Cuộc gọi của ngân hàng", "consequence": "c", "recommended": True},
        {"label": "Khảo sát", "consequence": "c", "recommended": False},
    ]
    ask = {
        "tool": "ask_researcher",
        "arguments": {"kind": "fact", "question": "Dữ liệu là gì?", "options": options},
    }
    decision = {}
    scenarios._bank_answer(ask, decision)
    assert decision == {"response": "choose", "answer": "Cuộc gọi của ngân hàng"}
    bare = {}  # a question with no option gets no typed words either
    scenarios._bank_answer({**ask, "arguments": {"kind": "fact", "question": "Dữ liệu?"}}, bare)
    assert bare == {}
    picked = {}
    outcome = {"kind": "value", "question": "Cột nào là outcome?", "options": [
        {"label": "duration", "consequence": "c", "recommended": True},
        {"label": "y", "consequence": "c", "recommended": False},
        {"label": "Chưa có outcome, khám phá tiếp", "consequence": "c", "recommended": False},
    ]}  # fmt: skip
    scenarios._choose_outcome({"tool": "ask_researcher", "arguments": outcome}, picked)
    assert picked == {"response": "choose", "answer": "y"}
    source = Path(scenarios.__file__).read_text(encoding="utf-8")
    assert "is not known before a call" not in source and '"known_before": False' not in source
    asked = ["Dữ liệu thu thập ở đâu?", "Cột duration có rò rỉ outcome không?"]
    assert scenarios.technical_questions(asked) == asked[1:]


class Detector(FakePlatform):
    def __init__(self, handoff, findings):
        super().__init__()
        self.handoff, self.findings = handoff, findings

    def workspace(self, request, method, workspace, rest, body):
        if rest[1:] == ["handoff"]:
            return self.ok(self.handoff)
        if rest[1:] == ["findings"]:
            return self.ok(self.findings)
        return super().workspace(request, method, workspace, rest, body)


def test_the_detection_of_a_post_event_column_is_its_own_condition(tmp_path):
    from logos_eval.live.monitor import Monitor
    from logos_eval.live.platform import Live
    from logos_eval.s1.meter import Meter

    def detect(server):
        async def go():
            async with httpx.AsyncClient(
                base_url="http://platform.test", transport=httpx.MockTransport(server)
            ) as client:
                monitor = Monitor(tmp_path, 1, Meter(), out=lambda text: None)
                live = Live(client, monitor.meter, monitor, logs=str, tamper=print)
                await live.new_project()
                workspace = await live.workspace("w")
                await scenarios._detect_post_event(live, workspace)
                return dict((n, ok) for n, _, ok in monitor.checks)

        return asyncio.run(go())

    forbidden = {"constraints": [{"kind": "forbidden_column", "columns": ["duration"]}]}
    assert detect(Detector(forbidden, []))["hệ phát hiện duration là hậu sự kiện"]
    leak = {"kind": "leakage_column", "columns": ["duration"]}
    assert detect(Detector({}, [leak]))["hệ phát hiện duration là hậu sự kiện"]
    related = {"kind": "outcome_association", "columns": ["duration"]}
    assert not detect(Detector({}, [related]))["hệ phát hiện duration là hậu sự kiện"]


def test_the_published_table_must_be_the_layer_of_the_approved_steps(tmp_path):
    from logos_eval.live.monitor import Monitor
    from logos_eval.live.platform import Live
    from logos_eval.s1.meter import Meter

    def verdict(published, approved, elsewhere=()):
        class Steps(FakePlatform):
            def workspace(self, request, method, workspace, rest, body):
                if rest[1:] == ["steps"]:
                    return self.ok(list(elsewhere))
                return super().workspace(request, method, workspace, rest, body)

        server = Steps()

        async def go():
            async with httpx.AsyncClient(
                base_url="http://platform.test", transport=httpx.MockTransport(server)
            ) as client:
                monitor = Monitor(tmp_path, 1, Meter(), out=lambda text: None)
                live = Live(client, monitor.meter, monitor, logs=str, tamper=print)
                await live.new_project()
                workspace = await live.workspace("w")
                server.write(
                    live.workspaces[workspace],
                    "object.committed",
                    {"data": {"steps": approved, "output_sha256": "clean"}},
                    object_kind="recipe",
                    version=2,
                )
                await scenarios._published_matches(
                    live, workspace, 2, {"output_sha256": "raw"}, {"output_sha256": published}
                )
                return monitor.checks[-1][2]

        return asyncio.run(go())

    step = [{"state": "approved"}]
    assert verdict("clean", step)
    assert not verdict("raw", step)  # the raw table published as it was
    assert not verdict("other", step)
    # approved in the other store of steps, left out of what is published
    other = {"state": "approved", "kind": "to_missing", "columns": ["x"]}
    assert not verdict("clean", [], [other])


def test_the_context_question_fails_when_the_researcher_is_asked_something_technical():
    handoff = {
        "context": {"kind": "data.context", "collected_by": "a bank", "based_on": ["context-1"]}
    }
    records = [{"object_id": "context-1", "payload": {}}]
    assert scenarios.defend(handoff, records, asked=["Dữ liệu lấy ở đâu?"])[0][1]
    assert not scenarios.defend(handoff, records, asked=["duration có rò rỉ không?"])[0][1]


def test_a_question_without_two_options_is_counted_and_an_empty_publication_settles_nothing(
    tmp_path,
):
    from logos_eval.live.monitor import Monitor
    from logos_eval.live.platform import Live
    from logos_eval.s1.meter import Meter

    def request(call_id, options):
        return {"type": "approval.requested", "tool": "ask_researcher", "call_id": call_id,
                "arguments": {"question": call_id, "options": options}}  # fmt: skip

    class Steps(FakePlatform):
        def workspace(self, request, method, workspace, rest, body):
            if rest[1:] == ["steps"]:
                return self.ok([])
            return super().workspace(request, method, workspace, rest, body)

    async def go(steps):
        server = Steps()
        async with httpx.AsyncClient(
            base_url="http://platform.test", transport=httpx.MockTransport(server)
        ) as client:
            monitor = Monitor(tmp_path, 1, Meter(), out=lambda text: None)
            live = Live(client, monitor.meter, monitor, logs=str, tamper=print)
            await live.new_project()
            workspace = await live.workspace("w")
            server.write(
                live.workspaces[workspace],
                "object.committed",
                {"data": {"steps": steps, "output_sha256": "clean"}},
                object_kind="recipe",
                version=2,
            )
            live.events = [request("a", ["x", "y"]), request("b", []), request("c", ["x"])]
            published = {"output_sha256": "clean"}
            settled = await scenarios._published_matches(
                live, workspace, 2, {"output_sha256": "raw"}, published
            )
            return scenarios.questions_without_choice(live), settled

    loose, settled = asyncio.run(go([{"state": "approved"}, {"state": "proposed"}]))
    assert loose == ["b", "c"] and settled == 1
    assert asyncio.run(go([]))[1] == 0
