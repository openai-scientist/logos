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
                "dictionary": [{"column": "a"}, {"column": "b"}, {"column": "c"}],
                "timeline": {
                    "tiers": ["before", "after"],
                    "columns": {
                        "a": {"value": "before", "source": "researcher", "status": "confirmed"},
                        "b": {"source": "model", "status": "unknown"},
                        "c": {"source": "code", "status": "unknown"},
                    },
                },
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
                "dictionary": [{"column": "a"}],
                "timeline": {
                    "tiers": ["before", "after"],
                    "columns": {"a": {"value": "before", "source": "model", "status": "proposed"}},
                },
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
    assert (row(report, "split_none_large").count, row(report, "split_none_large").total) == (
        1,
        2,
    )
    confirmed = row(report, "timing_confirmed")
    assert (confirmed.count, confirmed.total) == (
        1,
        3,
    )  # a column with no claim is not a label; the model's two claims are not confirmed by a person
    lowered = row(report, "grade_lowered_no_decision")
    assert (lowered.count, lowered.total) == (1, 2)  # only main verdicts are counted
    claim = row(report, "claim_key")
    assert (claim.count, claim.total) == (1, 2)
    assert row(report, "signals_handled").count == 0


def test_a_written_gate_answer_removes_the_verdict_from_the_undecided_count(tmp_path: Path) -> None:
    problem_run(tmp_path)
    answer = {
        "type": "decision.recorded",
        "iteration": 1,
        "payload": {"action": "answer_gate", "option_id": "other", "text": "keep both columns"},
    }
    (tmp_path / "planted" / "events.jsonl").write_text(json.dumps(answer), encoding="utf-8")
    report = build_report(tmp_path)
    lowered = row(report, "grade_lowered_no_decision")
    assert (lowered.count, lowered.total) == (0, 1)
    assert "1 verdicts were lowered" in lowered.note


def test_a_small_table_without_a_split_is_not_counted(tmp_path: Path) -> None:
    write_run(
        tmp_path,
        "small",
        objects={"dataset.snapshot.v1.json": {"split": {"kind": "none", "n_rows": 800}}},
    )
    report = build_report(tmp_path)
    assert (row(report, "split_none_large").count, row(report, "split_none_large").total) == (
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
    assert "problems found before lock / all problems: not measurable" in printed
    assert "fishing-agent null tables with a false claim: measured by a bench" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    failed = next(f for f in data["findings"] if f["key"] == "failed_fitness_step")
    assert (failed["count"], failed["total"], failed["share"]) == (1, 1, 1.0)
    no_rows = next(f for f in data["findings"] if f["key"] == "split_none_no_complete_rows")
    assert no_rows["count"] == 0  # the reason is not the too-few-complete-rows one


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

    ending = row(build_report(tmp_path), "runs_end")

    assert (ending.count, ending.total) == (3, 5)


def test_the_signal_row_counts_handled_signals_and_their_median_tokens(tmp_path: Path) -> None:
    def closed(status: str, tokens: int = 0) -> dict[str, Any]:
        return {"type": "signal.closed", "payload": {"status": status, "tokens": tokens}}

    events_only(tmp_path, "a", [closed("handled", 100), closed("handled", 300), closed("assumed")])
    events_only(tmp_path, "b", [closed("accepted"), {"type": "run.cost"}])

    signals = row(build_report(tmp_path), "ME9_signal_tokens")

    assert (signals.count, signals.total) == (2, 4)
    assert "median loop tokens per handled signal 200" in signals.note


def fitness_fixture(root: Path) -> None:
    """Three runs with known causes, shares and grades, and a fourth run with no bundle."""

    def must(grade: str) -> dict[str, Any]:
        return {"grade": grade, "failed_musts": [{"kind": "dataset_fitness"}]}

    def hypothesis(name: str, *columns: str) -> dict[str, Any]:
        return {"id": name, "program": {"exposure": list(columns), "outcome": ["out"]}}

    def events(day: str) -> list[dict[str, Any]]:
        return [{"type": "run.cost", "iteration": 1, "ts": f"2026-01-{day}T00:00:00Z"}]

    findings = [
        {"check_id": "measure_assumed", "columns": ["x"]},
        {"check_id": "near_copy", "columns": ["y", "z"]},
        {"check_id": "extreme_values", "columns": ["x"]},
    ]
    write_run(
        root,
        "a",
        events=events("01"),
        objects={
            "dataset.snapshot.v1.json": {
                "findings": findings,
                # a descriptive pair that no hypothesis reads, and a pair that holds an association
                "pair_fitness": [
                    {"exposure": "w", "outcome": "out", "claim_ceiling": "descriptive"},
                    {"exposure": "x", "outcome": "out", "claim_ceiling": "association"},
                ],
            },
            "experiment_design.plan.v1.json": {
                "hypotheses": [hypothesis("H1", "x"), hypothesis("H2", "x", "y")]
            },
            "execution.bundle.v1.json": {
                "verdicts": [verdict("H1"), verdict("H2", verdict="refuted")],
                "grade": {"H1": must("C"), "H2": must("D")},
                "robustness": [{"kind": "confounding_evalue", "hypothesis_id": "H1"}],
            },
        },
    )
    write_run(
        root,
        "b",
        events=events("02"),
        objects={
            "dataset.snapshot.v1.json": {
                "pair_fitness": [
                    {"exposure": "x", "outcome": "out", "claim_ceiling": "descriptive"},
                ],
            },
            "experiment_design.plan.v1.json": {"hypotheses": [hypothesis("H1", "x")]},
            "execution.bundle.v1.json": {
                "verdicts": [verdict("H1")],
                "grade": {"H1": must("D")},
                "robustness": [{"kind": "fork", "hypothesis_id": "H1"}],
            },
        },
    )
    write_run(
        root,
        "c",
        events=events("03"),
        objects={
            "execution.bundle.v1.json": {
                "verdicts": [verdict("H1", verdict="refuted")],
                "grade": {"H1": must("D")},
            },
        },
    )
    write_run(root, "d", objects={"dataset.snapshot.v1.json": {"findings": []}})


def test_dogfood_rows_have_known_answers_on_a_small_fixture(tmp_path: Path) -> None:
    fitness_fixture(tmp_path)
    report = build_report(tmp_path)
    by_key = {r.key: r for r in report.findings}

    assert (by_key["runs_without_bundle"].count, by_key["runs_without_bundle"].total) == (
        1,
        4,
    )
    causes = {
        k.removeprefix("failed_fitness_cause_"): r.count
        for k, r in by_key.items()
        if "failed_fitness_cause_" in k
    }
    # H1 of a reads only x, H2 of a reads x and y, b reads a pair that can only be described, and c
    # has no snapshot to read
    assert causes == {"measure_assumed": 2, "near_copy": 1, "descriptive_pair": 1, "unknown": 1}
    only = by_key["failed_fitness_only_measure_assumed"]
    assert (only.count, only.total) == (1, 4)
    assert "'measure_assumed:x': 2" in only.note
    assert "'near_copy:y': 1" in only.note

    grades = {
        k.removeprefix("grade_"): r.count for k, r in by_key.items() if k.startswith("grade_")
    }
    assert grades == {"C": 1, "D": 3}
    # one source for the grade counts
    assert by_key["failed_fitness_step"].note.endswith("{'C': 1, 'D': 3}")

    assert [(s["run"], s["share"]) for s in report.run_shares] == [
        ("a", 0.5),
        ("b", 1.0),
        ("c", 0.0),
    ]
    assert by_key["supported_median"].value == "50.0%"
    assert by_key["supported_largest_jump"].value == "100.0%"

    ident = by_key["identification"]
    assert (ident.count, ident.total) == (1, 4)  # a fork entry and a sesoi check do not count


def test_identification_counts_each_word_of_the_main_verdicts(tmp_path: Path) -> None:
    def word(status: str) -> dict[str, Any]:
        return {"status": status, "reason": f"{status}: as strong as age"}

    write_run(
        tmp_path,
        "a",
        objects={
            "execution.bundle.v1.json": {
                "verdicts": [
                    verdict("H1", identification=word("fragile")),
                    verdict("H2", identification=word("robust")),
                    verdict("H3", identification=word("fragile")),
                    # a fork is not a main verdict, so its word does not count
                    verdict("H1-fork", experiment_id="H1-fork-1", identification=word("robust")),
                ],
            },
        },
    )
    write_run(
        tmp_path,
        "b",
        objects={"execution.bundle.v1.json": {"verdicts": [verdict("H1")]}},
    )

    by_key = {r.key: r for r in build_report(tmp_path).findings}
    words = {
        k.removeprefix("identification_"): (r.count, r.total)
        for k, r in by_key.items()
        if k.startswith("identification_")
    }
    assert words == {"absent": (1, 4), "fragile": (2, 4), "robust": (1, 4)}
    assert by_key["identification"].count == 3  # the word counts as an identification field


def test_dogfood_text_lists_each_run_share(tmp_path: Path, capsys: Any) -> None:
    fitness_fixture(tmp_path)
    assert main([str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert "median supported share per run: 50.0%" in printed
    assert "2026-01-02T00:00:00Z b: 1 / 1 (100.0%)" in printed


def agentic_events() -> list[dict[str, Any]]:
    def event(
        kind: str, stage_run: str, stage: str = "hypothesis", **payload: Any
    ) -> dict[str, Any]:
        return {"type": kind, "stage_key": stage, "stage_run_id": stage_run, "payload": payload}

    def asked(key: str, reason: str, stage_run: str = "s1") -> dict[str, Any]:
        return event("hypothesis.item", stage_run, key=key, state="needs_you", reason=reason)

    def review(object_: str, round_: int, blocking: int) -> dict[str, Any]:
        return event("hypothesis.review", "s1", object=object_, round=round_, blocking=blocking)

    def done(stopped: str) -> dict[str, Any]:
        return event("hypothesis.agent.done", "s1", stopped=stopped)

    return [
        event("hypothesis.item", "s1", key="screening", state="green", reason=""),
        event("hypothesis.item", "s2", key="stopping", state="green", reason=""),
        asked("search_log", "Semantic Scholar returned HTTP 429 and the circuit breaker opened"),
        asked("search_log", "Semantic Scholar returned HTTP 429 again"),  # same item: counted once
        asked("screening", "no available tool can raise the kappa"),
        asked("stopping", "the search reached its round limit"),
        asked("dictionary", "no time axis for: sleep_hours"),
        done("finished"),
        done("turns"),
        done("turns"),
        done("finished"),
        review("plan", 1, 2),  # fixed: a later round has fewer blocking findings
        review("plan", 2, 0),
        review("set", 1, 1),  # not fixed: still blocking in its last round
        review("set", 2, 1),
        review("clean", 1, 0),
        event(
            "artifact.delivered",
            "s3",
            "experiment_design",
            schema="experiment_design.lock/v1",
            version=1,
        ),
        event(
            "artifact.delivered",
            "s3",
            "experiment_design",
            schema="experiment_design.plan/v1",
            version=3,
        ),
    ]


def test_agentic_rows_count_each_planted_measure(tmp_path: Path) -> None:
    events_only(tmp_path, "a", agentic_events())
    reopened = {"schema": "experiment_design.lock/v1", "version": 2}
    events_only(
        tmp_path,
        "b",
        [{"type": "artifact.delivered", "stage_key": "experiment_design", "payload": reopened}],
    )
    by_key = {r.key: r for r in build_report(tmp_path).findings}

    asked = by_key["A1_needs_you"]
    assert (asked.count, asked.total) == (1, 2)  # stage run s1 of the two that have items
    assert "4 items" in asked.note
    assert {
        k: by_key[f"A2_reason_{k}"].count
        for k in ("external_source", "missing_tool", "dead_end", "other")
    } == {
        "external_source": 1,
        "missing_tool": 1,
        "dead_end": 1,
        "other": 1,
    }
    assert "no time axis for: sleep_hours" in by_key["A2_reason_other"].note
    turns = by_key["A3_tasks_ended_by_turns"]
    assert (turns.count, turns.total) == (2, 4)
    fixed = by_key["A4_blocking_findings_fixed"]
    assert (fixed.count, fixed.total) == (1, 2)
    assert "1 still blocking in their last round" in fixed.note
    lock = by_key["A6_lock_reopens"]
    assert (lock.count, lock.total) == (1, 2)  # the plan version 3 is not a lock
    assert "version 2" in lock.note
    assert by_key["A5_obligations_controlled"].value == "not recorded"
    assert "pi.obligation_status_changed" in by_key["A5_obligations_controlled"].note
    assert by_key["A7_next_research_used"].value.startswith("not measurable yet")


def test_agentic_rows_are_zero_on_a_run_without_the_events(tmp_path: Path) -> None:
    events_only(tmp_path, "quiet", [{"type": "run.cost", "payload": {}}])
    by_key = {r.key: r for r in build_report(tmp_path).findings}

    assert (by_key["A1_needs_you"].count, by_key["A1_needs_you"].total) == (0, 0)
    assert by_key["A3_tasks_ended_by_turns"].count == 0
    assert by_key["A4_blocking_findings_fixed"].count == 0
    assert by_key["A6_lock_reopens"].count == 0
