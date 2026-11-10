"""The dogfood table counts a planted case and ignores a run without it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logos_eval.dogfood import build_report, main


def write_run(
    root: Path, name: str, *, objects: dict[str, Any], events: list[dict[str, Any]] | None = None
) -> None:
    folder = root / name
    (folder / "objects").mkdir(parents=True)
    lines = [json.dumps(e) for e in events or [{"type": "run.cost", "iteration": 1, "payload": {}}]]
    (folder / "events.jsonl").write_text("\n".join(lines), encoding="utf-8")
    for filename, body in objects.items():
        (folder / "objects" / filename).write_text(json.dumps(body), encoding="utf-8")


def verdict(hypothesis: str, **extra: Any) -> dict[str, Any]:
    return {
        "experiment_id": f"{hypothesis}-main",
        "hypothesis_id": hypothesis,
        "verdict": "supported",
        "next_step": "replicate",
        "flags": [],
        **extra,
    }


def problem_run(root: Path) -> None:
    """A table of 2000 rows left unsplit, a person-confirmed label, a verdict lowered by a
    dataset_fitness step with no decision, and a claim key."""
    write_run(
        root,
        "planted",
        objects={
            "dataset.snapshot.v1.json": {
                "split": {"kind": "none", "n_rows": 2000, "n_complete": 0},
                "dictionary": [
                    {
                        "column": "a",
                        "time_axis": "before",
                        "source_marks": {"time_axis": "researcher"},
                    },
                    {"column": "b", "time_axis": "unknown", "source_marks": {"time_axis": "model"}},
                    {"column": "c", "time_axis": None, "source_marks": {}},
                ],
            },
            "execution.bundle.v1.json": {
                "verdicts": [
                    verdict("H1", not_fresh={"claim_key": "x|y|>0", "earlier_runs": 1}),
                    verdict("H1-extra", experiment_id="H1-fork-1"),
                ],
                "grade": {
                    "H1": {"grade": "D", "failed_musts": [{"kind": "dataset_fitness"}]},
                },
            },
        },
    )


def clean_run(root: Path) -> None:
    write_run(
        root,
        "clean",
        objects={
            "dataset.snapshot.v1.json": {
                "split": {"kind": "two_way", "n_rows": 2000, "n_complete": 1900},
                "dictionary": [
                    {"column": "a", "time_axis": "before", "source_marks": {"time_axis": "model"}},
                ],
            },
            "execution.bundle.v1.json": {
                "verdicts": [verdict("H1")],
                "grade": {"H1": {"grade": "B", "failed_musts": []}},
            },
        },
    )


def row(report: Any, key: str) -> Any:
    return next(r for r in report.rows if r.key == key)


def test_each_row_counts_the_planted_case_and_ignores_the_clean_run(tmp_path: Path) -> None:
    problem_run(tmp_path)
    clean_run(tmp_path)
    report = build_report(tmp_path)

    assert report.runs_read == 2
    assert (row(report, "L1_split_none_large").count, row(report, "L1_split_none_large").total) == (
        1,
        2,
    )
    confirmed = row(report, "L5_timing_confirmed")
    assert (confirmed.count, confirmed.total) == (
        1,
        3,
    )  # the null label and the clean run's model label do not count
    lowered = row(report, "L6_grade_lowered_no_decision")
    assert (lowered.count, lowered.total) == (1, 2)  # only main verdicts are counted
    claim = row(report, "L0_claim_key")
    assert (claim.count, claim.total) == (1, 2)
    assert row(report, "L6_signals_handled").count == 0


def test_a_written_gate_answer_removes_the_verdict_from_the_undecided_count(tmp_path: Path) -> None:
    problem_run(tmp_path)
    answer = {
        "type": "decision.recorded",
        "iteration": 1,
        "payload": {"action": "answer_gate", "option_id": "other", "text": "keep both columns"},
    }
    (tmp_path / "planted" / "events.jsonl").write_text(json.dumps(answer), encoding="utf-8")
    report = build_report(tmp_path)
    lowered = row(report, "L6_grade_lowered_no_decision")
    assert (lowered.count, lowered.total) == (0, 1)
    assert "1 verdicts were lowered" in lowered.note


def test_a_small_table_without_a_split_is_not_counted(tmp_path: Path) -> None:
    write_run(
        tmp_path,
        "small",
        objects={"dataset.snapshot.v1.json": {"split": {"kind": "none", "n_rows": 800}}},
    )
    report = build_report(tmp_path)
    assert (row(report, "L1_split_none_large").count, row(report, "L1_split_none_large").total) == (
        0,
        1,
    )


def test_a_run_that_cannot_be_read_is_listed_and_not_counted(tmp_path: Path) -> None:
    clean_run(tmp_path)
    write_run(tmp_path, "broken", objects={})
    (tmp_path / "broken" / "events.jsonl").write_text("{not json", encoding="utf-8")
    report = build_report(tmp_path)
    assert report.runs_read == 1
    assert len(report.unreadable) == 1


def test_findings_and_json_output(tmp_path: Path, capsys: Any) -> None:
    problem_run(tmp_path)
    out = tmp_path / "out.json"
    assert main([str(tmp_path), "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "Runs read: 1" in printed
    assert "L2 problems found before lock / all problems: not measurable" in printed
    assert "L1 fishing-agent G1: measured by a bench" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    f3 = next(f for f in data["findings"] if f["key"] == "F3")
    assert (f3["count"], f3["total"], f3["share"]) == (1, 1, 1.0)
    f5 = next(f for f in data["findings"] if f["key"] == "F5")
    assert f5["count"] == 0  # the reason is not the too-few-complete-rows one


def events_only(root: Path, name: str, events: list[dict[str, Any]]) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "events.jsonl").write_text(
        chr(10).join(json.dumps(e) for e in events), encoding="utf-8"
    )


def test_the_ending_row_counts_healed_and_stably_ended_runs_but_not_a_stopped_one(
    tmp_path: Path,
) -> None:
    failed = {"type": "run.failed", "payload": {"code": "PLATFORM_ERROR"}}
    published = {"type": "run.published", "payload": {}}
    events_only(tmp_path, "clean", [{"type": "run.cost"}, published])
    events_only(tmp_path, "healed", [failed, {"type": "stage.healing"}, published])
    gave_up = {"type": "stage.heal_exhausted", "payload": {"code": "STAGE_INPUT_MISSING"}}
    events_only(tmp_path, "stable", [failed, gave_up])
    stuck = {"type": "stage.heal_exhausted", "payload": {"code": "PLATFORM_ERROR"}}
    events_only(tmp_path, "stuck", [failed, stuck])  # positive control: this one does not end
    events_only(tmp_path, "failed", [failed])

    ending = row(build_report(tmp_path), "L6_runs_end")

    assert (ending.count, ending.total) == (3, 5)


def test_the_signal_row_counts_handled_signals_and_their_median_tokens(tmp_path: Path) -> None:
    def closed(status: str, tokens: int = 0) -> dict[str, Any]:
        return {"type": "signal.closed", "payload": {"status": status, "tokens": tokens}}

    events_only(tmp_path, "a", [closed("handled", 100), closed("handled", 300), closed("assumed")])
    events_only(tmp_path, "b", [closed("accepted"), {"type": "run.cost"}])

    signals = row(build_report(tmp_path), "ME9_signal_tokens")

    assert (signals.count, signals.total) == (2, 4)
    assert "median loop tokens per handled signal 200" in signals.note
