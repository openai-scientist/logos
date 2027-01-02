"""The editor in a whole run: what it sends back, holds or sends on, and what that costs."""

import json

from logos_writing.steps.contracts import DISCUSSION_STRATEGIES

from .support.author import Script
from .support.data import erp_silent_bytes, erp_with
from .test_engine import _artifacts, _create, _drive, _published, _settle, _start

LEAK = [{"step": "standardization of the numeric columns", "fitted_on": "the full dataset"}]
#: A reason any draft of the test author earns: the Discussion lacks what an editor demands.
MISSING = {
    "criterion": "completeness_judgement",
    "severity": "fatal",
    "problem_kind": "missing",
    "evidence": [{"locator": "discussion", "quote": "absent"}],
    "issue": "The Discussion never says who the findings apply to",
    "fix_at": "contracts",
}


def _letter(files) -> list[dict]:
    return json.loads(files["DeskLetter.json"][1])["rounds"]


def _kinds(script: Script, kind: str) -> list[dict]:
    return [t for t in script.tasks if t["kind"] == kind]


def _of(script: Script, kind: str, section: str) -> int:
    return sum(t["section"]["section_id"] == section for t in _kinds(script, kind))


async def test_the_editor_reads_the_draft_once_and_the_reviewers_get_its_notes(tmp_path):
    script = Script(review_blocking=1)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        rounds = _letter(files)
        assert [r["outcome"] for r in rounds] == ["send"]
        assert len(_kinds(script, "desk")) == 1  # not again after the revision
        reviews = _kinds(script, "rubric")
        assert reviews and all("editor_notes" in t for t in reviews)
        specialists = [t for t in reviews if t["reviewer"] in ("method", "evidence")]
        assert specialists and all("design_checks" in t for t in specialists)
        assert "DeskLetter.md" in files
    finally:
        await h.stop()


async def test_a_send_back_to_the_plan_redoes_only_the_section_the_editor_named(tmp_path):
    script = Script(desk=[[MISSING]])
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        rounds = _letter(files)
        assert [r["outcome"] for r in rounds] == ["return", "send"]
        assert rounds[0]["target"] == "contracts"
        # The Discussion is planned and written twice, each time with its options; the Results
        # once.
        assert _of(script, "contracts", "results") == 1
        assert _of(script, "contracts", "discussion") == 2 * (1 + len(DISCUSSION_STRATEGIES))
        assert _of(script, "section", "discussion") == 2 * _of(script, "section", "results")
        again = [t for t in _kinds(script, "contracts") if "editor_comments" in t]
        assert again and all(t["section"]["section_id"] == "discussion" for t in again)
        # The reviewers read the paper only after the editor sent it.
        order = [t["kind"] for t in script.tasks if t["kind"] in ("desk", "rubric")]
        assert order[:2] == ["desk", "desk"] and "rubric" in order[2:]
    finally:
        await h.stop()


async def test_two_send_backs_to_one_stage_both_run_and_the_third_reading_decides(tmp_path):
    script = Script(desk=[[MISSING], [MISSING], [MISSING]])
    h = await _start(tmp_path, script, desk_returns=2)
    try:
        files = await _published(h, await _create(h, "auto"))
        rounds = _letter(files)
        assert [r["outcome"] for r in rounds] == ["return", "return", "stopped_fatal"]
        assert not _kinds(script, "rubric")  # never skipped unseen: stopped, and said so
        assert "desk-fatal-unresolved" in files["OpenIssues.md"][1].decode()
    finally:
        await h.stop()


async def test_with_no_send_back_left_auto_stops_review_and_finishes_a_draft(tmp_path):
    script = Script(desk=[[MISSING]])
    h = await _start(tmp_path, script, desk_returns=0)
    try:
        files = await _published(h, await _create(h, "auto"))
        rounds = _letter(files)
        assert [r["outcome"] for r in rounds] == ["stopped_fatal"]
        assert rounds[0]["questions"][0]["stop"] == "K14-final"
        assert not _kinds(script, "rubric") and not _kinds(script, "revise")
        verification = json.loads(files["verification.json"][1])
        assert verification["status"] == "draft"
        assert any(r["gate"] == "editor" for r in verification["reasons"])
    finally:
        await h.stop()


async def test_a_record_that_lacks_what_reviewers_need_stops_review_for_its_owner(tmp_path):
    script = Script()
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto", erp_silent_bytes()))
        rounds = _letter(files)
        assert rounds[0]["outcome"] == "stopped_record"
        assert rounds[0]["questions"][0]["stop"] == "K14-hold"
        assert not _kinds(script, "rubric")
        issues = files["OpenIssues.md"][1].decode()
        assert "For the owner of the experiment record" in issues
        assert "protocol.specification.tuning" in issues
        assert "protocol.specification.preprocessing" in issues
        assert "record-incomplete" in issues
    finally:
        await h.stop()


async def test_diagnostic_mode_sends_what_an_editor_would_hold_and_marks_the_run(tmp_path):
    script = Script()
    h = await _start(tmp_path, script, desk_diagnostic_review=True)
    try:
        files = await _published(h, await _create(h, "auto", erp_silent_bytes()))
        rounds = _letter(files)
        assert rounds[0]["outcome"] == "send" and rounds[0]["diagnostic"]
        assert _kinds(script, "rubric")
        assert "Diagnostic review" in files["DeskLetter.md"][1].decode()
        verification = json.loads(files["verification.json"][1])
        assert verification["status"] == "draft"
        assert any("diagnostic-review" in r["message"] for r in verification["reasons"])
    finally:
        await h.stop()


async def test_a_leak_the_record_confirms_stops_review_for_the_experiment_owner(tmp_path):
    flag = {
        "criterion": "soundness",
        "severity": "flag",
        "problem_kind": "incorrect",
        "topic": "fit_on_test",
        "evidence": [{"locator": "methods", "quote": "was fitted on the full dataset"}],
        "issue": "A preprocessing step is fitted on data that include the test set",
    }
    script = Script(desk=[[flag]])
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto", erp_with(preprocessing=LEAK)))
        rounds = _letter(files)
        assert rounds[0]["outcome"] == "stopped_design"
        concern = next(r for r in rounds[0]["reasons"] if r.get("topic") == "fit_on_test")
        assert concern["erp_check"] == "design_flawed"
        assert "the full dataset" in concern["erp_fact"]
        assert not _kinds(script, "rubric")
        assert "design-flaw" in files["OpenIssues.md"][1].decode()
    finally:
        await h.stop()


async def test_a_concern_the_record_rejects_on_words_the_paper_never_wrote_changes_nothing(
    tmp_path,
):
    flag = {
        "criterion": "soundness",
        "severity": "flag",
        "problem_kind": "incorrect",
        "topic": "fit_on_test",
        "evidence": [{"locator": "methods", "quote": "standardized on the full dataset"}],
        "issue": "A preprocessing step is fitted on the full dataset",
    }
    script = Script(desk=[[flag]])
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        rounds = _letter(files)
        assert [r["outcome"] for r in rounds] == ["send"]
        concern = next(r for r in rounds[0]["reasons"] if r.get("topic") == "fit_on_test")
        assert (concern["erp_check"], concern["evidence_status"]) == ("design_ok", "contradicted")
        assert not any(r["criterion"] == "record_mismatch" for r in rounds[0]["reasons"])
    finally:
        await h.stop()


async def test_with_the_screen_off_the_paper_goes_straight_to_the_reviewers(tmp_path):
    script = Script(desk=[[MISSING]])
    h = await _start(tmp_path, script, desk_screen=False)
    try:
        files = await _published(h, await _create(h, "auto"))
        assert [r["outcome"] for r in _letter(files)] == ["skipped"]
        assert not _kinds(script, "desk") and _kinds(script, "rubric")
    finally:
        await h.stop()


async def test_in_light_mode_the_researcher_may_send_a_returned_paper_on(tmp_path):
    script = Script(desk=[[MISSING]])
    h = await _start(tmp_path, script)
    try:
        run = await _create(h, "light")

        def decide(gate: dict) -> dict:
            if gate["kind"] == "question" and gate["prompt"].startswith("The editor returns"):
                return {"action": "answer", "option_id": "send"}
            if gate["kind"] == "question":
                return {"action": "answer", "option_id": gate["default_option_id"]}
            return {"action": "approve"}

        await _drive(h, run, decide)
        files = _artifacts(h)
        rounds = _letter(files)
        assert [r["outcome"] for r in rounds] == ["send_by_researcher"]
        assert rounds[0]["questions"][0]["by"] == "researcher"
        assert _kinds(script, "rubric")
        issues = json.loads(files["IssueBacklog.json"][1])["issues"]
        editor = [i for i in issues if i["reviewer"] == "editor"]
        assert editor and all(
            i["severity"] == "critical" and i["route"] == "editor" for i in editor
        )
        state = await _settle(h, run)
        assert state["phase"] == "published"
    finally:
        await h.stop()
