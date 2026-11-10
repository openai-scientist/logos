"""The arms of the dataset bench: the disposition score on snapshots written by hand, the one-call
arm on a scripted model and the resumable run. No test calls a real model."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from logos_eval.dataset_bench import arms
from logos_eval.dataset_bench.arms import (
    ArmRun,
    run_arms,
    single_dispositions,
    single_runner,
    summary,
)
from logos_eval.dataset_bench.dispositions import (
    CAUSE,
    LABELS,
    aggregate_dispositions,
    constant_baseline,
    score_dispositions,
)
from logos_eval.dataset_bench.tables import CLEAN, CONTROLS, DEFECTS, SE, TableSpec, build


def table(kind: str, level: str = "clear", seed: int = 0, n: int = 200):
    return build(TableSpec("se", kind, level, seed), n=n)


def finding(id: str, check: str, *columns: str) -> dict:
    return {"id": id, "check_id": check, "category": "plausibility", "columns": list(columns)}


def disposition(id: str, label: str, evidence: bool = True) -> dict:
    proof = [{"quote": "q", "locator": "l"}] if evidence else []
    return {"finding_id": id, "label": label, "evidence": proof}


def snapshot(findings=(), dispositions=()) -> dict:
    return {"findings": list(findings), "dispositions": list(dispositions)}


# -- the cause of each defect and the score of a disposition -------------------------------------


def test_every_planted_kind_has_one_of_the_four_labels():
    assert set(CAUSE) == {*DEFECTS, *CONTROLS}
    assert set(CAUSE.values()) <= set(LABELS) - {"unknown"}


def test_a_label_that_is_the_cause_with_evidence_is_correct_and_resolved():
    truth = table("suspect_code").truth  # a code in a column: a mistake
    found = [finding("f1", "suspect_code", SE.noise)]
    got = score_dispositions(snapshot(found, [disposition("f1", "error")]), truth)
    assert got["defects"] == got["labelled"] == got["supported"] == 1
    assert got["correct"] == got["resolved"] == 1 and got["wrong"] == 0


def test_a_wrong_label_is_wrong_and_unknown_is_not_a_label():
    truth = table("suspect_code").truth
    found = [finding("f1", "suspect_code", SE.noise)]
    wrong = score_dispositions(snapshot(found, [disposition("f1", "real")]), truth)
    assert (wrong["labelled"], wrong["wrong"], wrong["correct"], wrong["resolved"]) == (1, 1, 0, 0)
    unknown = score_dispositions(snapshot(found, [disposition("f1", "unknown")]), truth)
    assert (unknown["defects"], unknown["labelled"], unknown["wrong"]) == (1, 0, 0)
    assert score_dispositions(snapshot(found), truth)["labelled"] == 0  # no disposition at all


def test_a_correct_label_without_evidence_is_correct_but_not_resolved():
    truth = table("suspect_code").truth
    found = [finding("f1", "suspect_code", SE.noise)]
    got = score_dispositions(snapshot(found, [disposition("f1", "error", evidence=False)]), truth)
    assert got["correct"] == 1 and got["supported"] == 0 and got["resolved"] == 0


def test_a_defect_the_snapshot_did_not_report_has_no_finding_to_explain():
    truth = table("suspect_code").truth
    assert score_dispositions(snapshot([], [disposition("f1", "error")]), truth)["defects"] == 0
    # positive control: the same disposition counts once the finding is there
    found = [finding("f1", "suspect_code", SE.noise)]
    assert score_dispositions(snapshot(found, [disposition("f1", "error")]), truth)["defects"] == 1


def test_a_label_on_a_finding_away_from_the_plant_is_a_false_label():
    truth = table("suspect_code").truth
    far = finding("g1", "rounding", SE.category)
    got = score_dispositions(snapshot([far], [disposition("g1", "error")]), truth)
    assert got["false_labels"] == 1
    clean = score_dispositions(snapshot([far], [disposition("g1", "unknown")]), truth)
    assert clean["false_labels"] == 0


def test_the_rates_are_none_over_nothing_and_efficiency_is_none_without_a_question():
    empty = score_dispositions(snapshot(), table("suspect_code").truth)
    total = aggregate_dispositions([empty], [0])
    assert total["accuracy"] is None and total["evidence_quality"] is None
    assert total["resolved_per_question"] is None
    found = [finding("f1", "suspect_code", SE.noise)]
    one = score_dispositions(
        snapshot(found, [disposition("f1", "error")]), table("suspect_code").truth
    )
    with_none = aggregate_dispositions([one], [0])
    assert with_none["accuracy"] == 1.0 and with_none["resolved_per_question"] is None
    assert aggregate_dispositions([one], [4])["resolved_per_question"] == 0.25


def test_the_constant_rule_is_the_most_common_cause():
    truths = [table(k).truth for k in ("suspect_code", "near_copy", "drift", "ceiling")]
    got = constant_baseline(truths)
    assert got == {"label": "structural", "accuracy": 0.75}
    assert constant_baseline([table(CLEAN, CLEAN).truth]) == {"label": None, "accuracy": None}


# -- the one-call arm ----------------------------------------------------------------------------


def test_the_one_call_arm_keeps_only_known_ids_and_labels_and_gives_no_evidence():
    base = snapshot([finding("f1", "a", "x"), finding("f2", "b", "y")])

    def chat(system, user):
        assert [f["id"] for f in json.loads(user)["findings"]] == ["f1", "f2"]
        return {
            "dispositions": [
                {"finding_id": "f1", "label": "real"},
                {"finding_id": "nope", "label": "error"},  # not a finding of the snapshot
                {"finding_id": "f2", "label": "guess"},  # not a label
                {"finding_id": "f1", "label": "error"},  # a second label for one finding
            ]
        }, 40

    got, tokens = single_dispositions(base, chat)
    assert got["dispositions"] == [{"finding_id": "f1", "label": "real", "evidence": []}]
    assert tokens == 40


def test_the_one_call_arm_makes_no_call_when_there_is_nothing_to_explain():
    def chat(system, user):
        raise AssertionError("a call with no finding")

    assert single_dispositions(snapshot(), chat) == (snapshot(), 0)


def test_the_one_call_arm_on_a_real_snapshot_labels_what_code_found_and_cites_nothing():
    seen: list[str] = []

    def chat(system, user):
        shown = json.loads(user)["findings"]
        seen.extend(f["id"] for f in shown)
        return {"dispositions": [{"finding_id": f["id"], "label": "structural"} for f in shown]}, 9

    run = single_runner(chat)(table("suspect_code", n=2000))
    held = run.snapshot["findings"]
    assert seen == [f["id"] for f in held] and seen  # code found something to explain
    assert [d["finding_id"] for d in run.snapshot["dispositions"]] == seen
    assert all(d["evidence"] == [] for d in run.snapshot["dispositions"])
    assert (run.tokens, run.calls, run.questions) == (9, 1, 0)


# -- the engine arms -----------------------------------------------------------------------------


class _Stopped(Exception):
    pass


def test_each_arm_runs_in_a_folder_of_its_own(monkeypatch, tmp_path):
    folders: list[Path] = []

    class Harness:
        def __init__(self, spec, folder, **kwargs):
            folders.append(folder)
            raise _Stopped

    monkeypatch.setattr(arms, "EngineHarness", Harness)
    for arm in ("old_agent", "another_arm"):
        with pytest.raises(_Stopped):
            asyncio.run(arms.run_engine(table("suspect_code"), None, arm, tmp_path))  # type: ignore[arg-type]
    assert len(set(folders)) == 2
    assert all(f.parent.parent.name in ("old_agent", "another_arm") for f in folders)


class _Platform:
    def add_input(self, schema_id, content, artifact_id):
        return {"artifact_id": artifact_id}


class _PausedHarness:
    """A harness whose runtime hands back a run that an earlier process left interrupted: it
    answers its id, and its phase never moves."""

    folders: list[Path] = []

    def __init__(self, spec, folder, **kwargs):
        type(self).folders.append(folder)
        self.platform = _Platform()
        self.runs_root = folder

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def create(self, mode, **kwargs):
        return "run-left-over"

    async def state(self, run_id):
        return {"phase": "paused", "pause_reason": "interrupted"}


class _Model:
    def as_request(self):
        return {"model": "m"}


def test_a_run_that_is_paused_ends_with_an_error_at_once_and_does_not_wait(monkeypatch, tmp_path):
    monkeypatch.setattr(arms, "EngineHarness", _PausedHarness)
    monkeypatch.setattr(arms, "RUN_TIMEOUT_SEC", 3600.0)
    env = SimpleNamespace(stage=_Model(), review=_Model(), integrations={})
    with pytest.raises(RuntimeError, match="paused.*interrupted"):
        asyncio.run(
            asyncio.wait_for(
                arms.run_engine(table("suspect_code"), env, "old_agent", tmp_path),  # type: ignore[arg-type]
                timeout=20,
            )
        )


def test_every_run_has_a_folder_that_holds_no_run_of_an_earlier_one(monkeypatch, tmp_path):
    seen: list[Path] = []

    class Harness:
        def __init__(self, spec, folder, **kwargs):
            seen.append(folder)
            raise _Stopped

    monkeypatch.setattr(arms, "EngineHarness", Harness)
    left = tmp_path / "old_agent" / table("suspect_code").truth.table_id / "attempt-1" / "run-x"
    left.mkdir(parents=True)  # a run an earlier process left behind
    for _ in range(2):
        with pytest.raises(_Stopped):
            asyncio.run(arms.run_engine(table("suspect_code"), None, "old_agent", tmp_path))  # type: ignore[arg-type]
    assert len(set(seen)) == 2 and left.parent not in seen
    assert not any(list(f.iterdir()) for f in seen)  # no folder holds a run


# -- the run -------------------------------------------------------------------------------------


def specs():
    return [TableSpec("se", "suspect_code", "clear", 0), TableSpec("se", CLEAN, CLEAN, 0)]


def test_a_stopped_run_resumes_without_running_a_finished_table_again(tmp_path, monkeypatch):
    monkeypatch.setattr(arms, "build", lambda spec: build(spec, n=200))
    calls: list[str] = []

    def runner(t):
        calls.append(t.truth.table_id)
        return ArmRun(snapshot(), tokens=3, calls=1)

    rows, _ = run_arms(specs(), ["code"], {"code": runner}, tmp_path)
    assert len(rows) == 2 and len(calls) == 2
    again, _ = run_arms(specs(), ["code"], {"code": runner}, tmp_path)
    assert len(again) == 2 and len(calls) == 2  # nothing ran again
    assert len((tmp_path / "rows.jsonl").read_text().splitlines()) == 2


def test_a_table_that_fails_is_a_row_with_its_error_and_the_next_table_still_runs(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(arms, "build", lambda spec: build(spec, n=200))

    def runner(t):
        if t.truth.kind == "suspect_code":
            raise RuntimeError("the run failed")
        return ArmRun(snapshot(), tokens=3, calls=1, questions=2)

    rows, tables = run_arms(specs(), ["code"], {"code": runner}, tmp_path)
    bad, good = rows
    assert bad["error"] == "RuntimeError: the run failed" and "score" not in bad
    assert good["error"] is None and good["questions"] == 2
    text = summary(arms.report_of(rows, tables))
    assert "| code | 2 | 1 |" in text


def test_a_failed_row_is_run_again_on_resume_and_leaves_no_stale_error(tmp_path, monkeypatch):
    monkeypatch.setattr(arms, "build", lambda spec: build(spec, n=200))
    ran: list[str] = []

    def flaky(t):
        raise RuntimeError("the run failed")

    def steady(t):
        ran.append(t.truth.table_id)
        return ArmRun(snapshot(), tokens=3, calls=1)

    run_arms(specs(), ["code"], {"code": flaky}, tmp_path)
    rows, _ = run_arms(specs(), ["code"], {"code": steady}, tmp_path)
    assert len(ran) == 2 and all(r["error"] is None for r in rows)
    kept = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert len(kept) == 2 and all(r["error"] is None for r in kept)
