"""The project tools read the frozen views file of the run and change nothing."""

from pathlib import Path
from types import SimpleNamespace

from logos_contract.artifacts import (
    ANSWER_KEPT,
    PROJECT_VIEWS,
    EarlierAnswer,
    KeptAnswer,
    ProjectRecordView,
    ProjectViews,
)

from logos_engine.harness import (
    PROJECT_TOOL_NAMES,
    bound_tools,
    current_tools,
    earlier_answers_of,
    keep_answer,
    same_question,
    where_answered,
)
from logos_engine.harness.loop import BUILTIN_TOOLS, _builtins
from logos_engine.harness.project import PAGE, RecordsArgs, project_tools

from .conftest import FakeCtx
from .toy_engine import TOY

SNAP_A, SNAP_B = "a" * 64, "b" * 64


class ViewsCtx(FakeCtx):
    """A context whose input is the views file at ``path`` (or none)."""

    def __init__(self, path: Path | None = None):
        super().__init__()
        self.path = path

    def input(self, schema_id: str):
        if self.path is None or schema_id != PROJECT_VIEWS:
            return None
        return SimpleNamespace(path=self.path)


def _record(n: int, claim: str, snapshot: str, hypothesis: str = "H1") -> ProjectRecordView:
    return ProjectRecordView(
        record_id=f"r{n}",
        kind="test",
        run_id="run1",
        claim_key=claim,
        hypothesis_ids=[hypothesis],
        snapshot_sha256=snapshot,
        recorded_at="2026-11-02T00:00:00+00:00",
        verdict="supported" if snapshot == SNAP_B else None,
    )


def _file(tmp_path: Path, views: ProjectViews) -> Path:
    path = tmp_path / "views.json"
    path.write_text(views.model_dump_json(by_alias=True), encoding="utf-8")
    return path


def _tool(name: str):
    return next(t for t in project_tools() if t.name == name)


def test_the_brief_comes_from_the_file_and_says_what_was_cut(tmp_path):
    views = ProjectViews(run_id="run2", brief="Research case: x", brief_cut=3, gaps=["g"])
    ctx = ViewsCtx(_file(tmp_path, views))

    answer = _tool("project_brief").run(ctx, SimpleNamespace())

    assert answer["brief"] == "Research case: x" and answer["items_cut"] == 3
    assert answer["gaps"] == ["g"] and "project_records" in answer["next"]


def test_a_run_without_views_or_with_a_broken_file_is_told_there_are_none(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    for ctx in (ViewsCtx(), ViewsCtx(broken)):
        assert _tool("project_brief").run(ctx, SimpleNamespace())["available"] is False
        assert _tool("project_records").run(ctx, RecordsArgs())["available"] is False


def test_records_are_filtered_by_claim_key_hypothesis_and_snapshot(tmp_path):
    views = ProjectViews(
        run_id="run2",
        records=[
            _record(1, "a|b|>0", SNAP_A),
            _record(2, "a|b|>0", SNAP_B, hypothesis="H2"),
            _record(3, "c|d|<0", SNAP_B),
        ],
    )
    ctx = ViewsCtx(_file(tmp_path, views))
    records = _tool("project_records")

    def ids(**filters):
        found = records.run(ctx, RecordsArgs(**filters))["records"]
        return [r["record_id"] for r in found]

    assert ids() == ["r1", "r2", "r3"]
    assert ids(claim_key="a|b|>0") == ["r1", "r2"]
    assert ids(hypothesis_id="H2") == ["r2"]
    assert ids(snapshot_sha256=SNAP_B) == ["r2", "r3"]
    assert ids(claim_key="a|b|>0", snapshot_sha256=SNAP_B, hypothesis_id="H1") == []
    # the verdict word is exactly what the file holds: absent on the snapshot that hides it
    shown = records.run(ctx, RecordsArgs())["records"]
    assert "verdict" not in shown[0] and shown[1]["verdict"] == "supported"


def test_records_come_in_pages(tmp_path):
    views = ProjectViews(
        run_id="run2", records=[_record(n, "a|b|>0", SNAP_A) for n in range(PAGE + 5)]
    )
    ctx = ViewsCtx(_file(tmp_path, views))
    records = _tool("project_records")

    first = records.run(ctx, RecordsArgs())
    rest = records.run(ctx, RecordsArgs(offset=first["next_offset"]))

    assert first["total"] == PAGE + 5 and len(first["records"]) == PAGE
    assert len(rest["records"]) == 5 and "next_offset" not in rest


def test_the_tools_are_reserved_names_of_every_repair_task_and_every_agent_task(ctx, ws, pipeline):
    assert set(PROJECT_TOOL_NAMES) <= set(BUILTIN_TOOLS)
    repair = {t.name for t in _builtins(TOY, ws, [])}
    assert set(PROJECT_TOOL_NAMES) <= repair
    with bound_tools(TOY, pipeline):
        assert set(PROJECT_TOOL_NAMES) <= {t.name for t in current_tools()}


def _earlier(run_id: str) -> EarlierAnswer:
    return EarlierAnswer(
        topic="margin", column="x|y", word="2", run_id=run_id, record_id="r1", question="q"
    )


def test_an_earlier_answer_says_whether_it_was_given_in_this_run_or_an_earlier_one(tmp_path):
    views = ProjectViews(run_id="run2", earlier_answers=[_earlier("run2"), _earlier("run1")])
    ctx = ViewsCtx(_file(tmp_path, views))
    assert where_answered(ctx, _earlier("run2")) == "earlier in this run"
    assert where_answered(ctx, _earlier("run1abcdefgh")).endswith("(run run1abcd)")
    # one answer per column: the newest the views list for the topic
    assert set(earlier_answers_of(ctx, "margin")) == {"x|y"}
    assert earlier_answers_of(ctx, "timing") == {} and earlier_answers_of(ViewsCtx(), "x") == {}


def test_a_kept_answer_is_one_event_the_platform_reads(tmp_path):
    ctx = ViewsCtx()
    keep_answer(ctx, "outcome", "outcome", "income", "Choose the outcome column.")
    ((kind, payload),) = ctx.emitted
    assert kind == f"toy.{ANSWER_KEPT}"
    assert KeptAnswer.model_validate(payload) == KeptAnswer(
        topic="outcome", column="outcome", word="income", question="Choose the outcome column."
    )


def test_an_earlier_question_is_the_same_when_its_words_or_their_cut_start_match():
    asked = "Could RemoteWork have changed each of these columns? " + "x" * 300
    assert same_question(asked, asked)
    assert same_question(asked[:197] + "...", asked), "the Platform keeps 200 characters"
    # positive controls: other words, a cut of other words, and no question at all are not it
    assert not same_question("Could AISelect have changed each of these columns?", asked)
    assert not same_question("Could AISelect...", asked)
    assert not same_question(None, asked) and not same_question("", asked)
