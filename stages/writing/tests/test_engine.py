"""The whole engine through its HTTP app, with a model double and fake reference sources."""

import asyncio
import io
import json
import re
import zipfile

import pytest
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_engine.testing import EngineHarness
from logos_engine.testing.backoff import Backoff

from logos_writing.engine import build_spec
from logos_writing.steps.common import STAGE_OF

from .support.author import AuthorFactory, Script
from .support.data import FakeSources, case_dict, erp_above_ceiling_bytes, erp_bytes

pytestmark = pytest.mark.slow

STAGE_ARTIFACTS = [
    "IntakeChecks.json",
    "IntakeIssues.json",
    "WritingFrame.json",
    "DataReport.json",
    "ClaimCeiling.json",
    "LinkChain.json",
    "EvidenceLedger.json",
    "ReadinessReport.md",
    "StatementRegistry.json",
    "LifecycleLinks.json",
    "DebateRecord.json",
    "Rulings.json",
    "ToulminCards.json",
    "ArgumentGraph.json",
    "GraphEvidenceMap.json",
    "EvaluationLabels.json",
    "FrozenGraph_v1.json",
    "JoinReport.json",
    "JournalWritingContract.json",
    "PlacementMap.json",
    "ManuscriptBlueprint.json",
    "SectionContracts.json",
    "ManuscriptTree.json",
    "Draft_1.md",
    "SentenceProvenance.json",
    "GraphDelta.json",
    "VerifiedDraft.md",
    "JournalFitReport.json",
    "AdaptedDraft.md",
    "ReviewerReports.json",
    "IssueBacklog.json",
    "Draft_2.md",
    "ChangeLog.json",
    "SubmissionPackage.zip",
    "ApprovalLedger.json",
    "DisclosureDraft.md",
    "paper.md",
    "verification.json",
    "OpenIssues.md",
    "VerificationSheet.json",
]


async def _start(tmp_path, script: Script | None = None, **settings) -> EngineHarness:
    spec = build_spec(tmp_path / "runs", fetch_factory=lambda ctx: FakeSources())
    harness = EngineHarness(
        spec, tmp_path / "runs", client_factory=AuthorFactory(script), settings=settings or None
    )
    await harness.start()
    return harness


async def _create(harness, mode: str, erp: bytes | None = None) -> str:
    ref = harness.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp or erp_bytes(), "erp-1")
    return await harness.create(mode, inputs={"artifacts": [ref], "params": {"case": case_dict()}})


def _artifacts(harness) -> dict[str, tuple]:
    out = {}
    for meta, body in harness.platform.artifacts.values():
        out[meta.filename] = (meta, body)  # the latest upload of each name wins
    return out


async def _published(h, run_id: str) -> dict:
    state = await _settle(h, run_id)
    assert state["phase"] == "published", state.get("failure")
    await h.wait_delivered(run_id)
    return _artifacts(h)


def _shared_run(
    tmp_path_factory, name: str, erp: bytes | None = None, **settings
) -> tuple[dict, EngineHarness]:
    """One published auto run with the default script, for tests that only read its outputs:
    its artifacts, and the stopped harness whose platform holds its events and uploads."""

    async def run() -> tuple[dict, EngineHarness]:
        h = await _start(tmp_path_factory.mktemp(name), **settings)
        try:
            return await _published(h, await _create(h, "auto", erp)), h
        finally:
            await h.stop()

    return asyncio.run(run())


@pytest.fixture(scope="module")
def auto_run(tmp_path_factory) -> tuple[dict, EngineHarness]:
    # The package as first built, with the ceiling run t18 passes: the run reads it as a source
    # conflict, which the tests on this run check.
    return _shared_run(tmp_path_factory, "auto", erp_above_ceiling_bytes())


@pytest.fixture(scope="module")
def contracts_run(tmp_path_factory) -> tuple[dict, EngineHarness]:
    return _shared_run(tmp_path_factory, "contracts", stop_after="contracts")


async def _settle(h, run_id: str, timeout: float = 120) -> dict:
    """Until the run is published, fails or waits for the researcher."""
    pause = Backoff()
    async with asyncio.timeout(timeout):
        while True:
            state = await h.state(run_id)
            if state["phase"] in ("published", "failed", "cancelled", "awaiting_researcher"):
                return state
            await pause()


async def _drive(h, run_id: str, decide) -> list[dict]:
    """Answer every gate with ``decide(gate)`` until the run ends; return the gates seen."""
    seen = []
    while True:
        state = await _settle(h, run_id)
        if state["phase"] != "awaiting_researcher":
            assert state["phase"] == "published", state.get("failure")
            return seen
        gate = state["open_gate"]
        seen.append(gate)
        assert (await h.answer(run_id, gate["gate_id"], **decide(gate))).status_code == 200
        pause = Backoff()
        async with asyncio.timeout(30):
            while ((await h.state(run_id)).get("open_gate") or {}).get("gate_id") == gate[
                "gate_id"
            ]:
                await pause()


def _recommended(gate: dict) -> dict:
    if gate["kind"] == "question":
        return {"action": "answer", "option_id": gate["default_option_id"]}
    return {"action": "approve"}


async def test_auto_runs_all_seventeen_stages_and_every_value_and_citation_traces(auto_run):
    files, h = auto_run
    assert [n for n in STAGE_ARTIFACTS if n not in files] == []
    conflicts = json.loads(files["IntakeIssues.json"][1])["issues"]
    assert [i["id"] for i in conflicts if i["kind"] == "source_data_conflict"] == [
        "t18.recall_at_20"
    ]
    issues = files["OpenIssues.md"][1].decode()
    assert "above the ceiling" in issues
    # The package carries the planned paper with its sources, bindings and approvals.
    with zipfile.ZipFile(io.BytesIO(files["SubmissionPackage.zip"][1])) as z:
        manifest = json.loads(z.read("ManuscriptSkeleton.json"))
    assert manifest["source"]["erp"].startswith("ERP-25CD v")
    assert manifest["tree"]["sections"] and manifest["provenance"]
    assert {k: v["status"] for k, v in manifest["approvals"].items() if k.startswith("P")} == {
        k: "approved" for k in ("P1", "P2", "P3", "P4", "P5")
    }
    # The writing frame and its join with the argument are checkpoints of their own.
    assert manifest["approvals"]["F"]["status"] == "approved"
    assert manifest["approvals"]["J"]["status"] == "approved"
    frame = json.loads(files["WritingFrame.json"][1])
    assert frame["profile"]["generic"] and frame["values"]["structure"] == "telegraphed OCAR"
    join = json.loads(files["JoinReport.json"][1])
    assert join["coverage"]["failed_hard"] == 0
    # No cards reached this run: the join says the comparison is left to the authors.
    assert any(f["rule"] == "comparison-has-sources" and not f["passed"] for f in join["findings"])
    assert any(e["action"] == "approve" for e in manifest["ledger"])
    # No literature cards reached the run: the authors write what prior studies report, and
    # the sources the run could not read are listed for them, never cited.
    assert "Candidate sources (verified to exist, content not checked)" in issues
    paper = files["paper.md"][1].decode()
    assert "[[To be completed by the authors: what prior studies report on" in paper
    assert "[[To be completed by the authors: comparison with prior studies on" in paper
    # A ceiling a run passes bounds nothing, so the paper says nothing about it.
    registry = {
        s["statement_id"]: s for s in json.loads(files["StatementRegistry.json"][1])["statements"]
    }
    assert not {"N-ceiling", "LIM-ceiling"} & set(registry)
    lock = files["ClaimsToLock.md"][1].decode()
    assert "As the paper will state it: These results suggest that" in lock
    assert "Its opposite: It is not the case that" in lock and "8.2.2" in lock
    # The revision runs its four passes from the whole to the word, then the cold read.
    fit = json.loads(files["JournalFitReport.json"][1])
    assert set(fit["passes"]) == {
        "reverse outline",
        "flow and terms",
        "concision and the sentence",
        "consistency across sections",
    }
    assert fit["cold_read"]["paraphrase"] and fit["reverse_outline"]
    meta, body = files["paper.md"]
    assert meta.primary and meta.schema_id == "writing.paper/v1"
    paper = body.decode()
    assert "+0.111 [0.092, 0.129]" in paper and "was supported" in paper
    assert "{{" not in paper and "[@" not in paper and "⟦" not in paper
    assert "## References" in paper and "doi.org/10.3390/data7110146" in paper
    assert "904817" not in paper  # the planted reference is never cited
    assert "## Data\n" in paper and "## Conclusion\n" in paper
    assert "## Use of AI" in paper and "[[To be completed by the authors: funding]]" in paper
    assert paper.startswith("# ")  # what is open stands in the verification, not in the paper
    assert "The authors have not yet approved the wording of the text." in paper
    report = json.loads(files["verification.json"][1])
    assert report["passed"], report["problems"]
    assert report["status"] == "draft"
    reasons = {r["gate"] for r in report["reasons"]}
    assert {
        "signature",
        "placeholders",
        "cards",
    } <= reasons and "verified_sentences" not in reasons
    assert "| signature | paper | the researcher |" in files["OpenIssues.md"][1].decode()
    rows = json.loads(files["VerificationSheet.json"][1])["rows"]
    assert rows[0]["sid"] == "title" and all(r["check"] for r in rows)
    assert all(o["met"] is not False for o in report["obligations"])
    assert report["not_cited"][0]["status"] == "quarantined"
    stages = {
        e.payload.get("stage")
        for e in h.platform.events
        if e.type.startswith("writing.") and isinstance(e.payload, dict)
    }
    assert set(STAGE_OF.values()) <= stages
    assert "run.gate_opened" not in h.platform.types()


async def test_the_package_a_run_leaves_before_its_final_checks_carries_its_figures(auto_run):
    """The draft step delivers its package at once; the run publishes it if it stops there."""
    _, h = auto_run
    drafts = [
        zipfile.ZipFile(io.BytesIO(b))
        for m, b in h.platform.artifacts.values()
        if m.filename == "SubmissionPackage.zip"
    ]
    with drafts[0] as z:  # the first upload is the draft step's
        paper = z.read("paper.md").decode()
        assert paper.startswith("> **Draft — not checked")
        images = re.findall(r"!\[[^\]]*\]\((figures/[^)]+\.png)\)", paper)
        assert images and set(images) <= set(z.namelist())
        assert all(z.read(name)[1:4] == b"PNG" for name in images)


async def test_the_data_report_sets_the_ceiling_from_the_frame(auto_run):
    files, h = auto_run
    report = json.loads(files["DataReport.json"][1])
    assert report["profile"]["groups"] == "course"
    assert report["profile"]["uncertainty"] == "group"
    rules = {r["code"] for r in report["rules"]}
    assert {"groups-checked", "deviation"} <= rules
    # The record states the shared courses itself, with its course-level check: the
    # paper says that limit once, in the record's words.
    said = {s["statement_id"] for s in json.loads(files["StatementRegistry.json"][1])["statements"]}
    assert "LIM-independence" in said and "LIM-groups-checked" not in said
    assert "LIM-time-split" in said
    ceiling = json.loads(files["ClaimCeiling.json"][1])["ceiling"]
    assert ceiling["strength"] == "indicate" and ceiling["significant"] == "never"
    assert ceiling["confirmatory"] is True
    # The readiness (and the question to start writing, which says the same) counts a
    # warned field as present and a partial one only as partial; each line is a sentence.
    status = [f["status"] for f in report["fields"]]
    assert "warn" in status
    present = status.count("ok") + status.count("warn")
    lines = files["ReadinessReport.md"][1].decode().splitlines()
    assert (
        f"- **ok** {present} of {len(status)} data report fields present, "
        f"{status.count('partial')} partial"
    ) in lines
    told = [line.split("** ", 1)[1] for line in lines if line.startswith("- **")]
    assert any(t.startswith("Not argued") for t in told)
    assert all(t[0].isupper() or t[0].isdigit() for t in told), told


async def test_the_debate_answers_from_the_record_what_the_record_answers(auto_run):
    files, h = auto_run
    exchanges = {
        x["exchange_id"]: x for x in json.loads(files["DebateRecord.json"][1])["exchanges"]
    }
    assert exchanges["F1.prespecified"]["by"] == "record"
    assert exchanges["F1.independence"]["outcome"] == "closed_from_record"
    independence = exchanges["F1.independence"]
    assert "{{" not in independence["ruling"] and "A1-course" in independence["reply_grounds"]
    assert exchanges["F2.power"]["outcome"] == "conceded"
    framing = exchanges["F2.framing"]["ruling"]
    assert "no clear difference" in framing and "read-back" not in framing
    assert exchanges["F2.power"]["qualifier"] == "differences up to {{A2.hi}} cannot be ruled out"
    labels = json.loads(files["EvaluationLabels.json"][1])
    assert {r["statement_id"]: r["strength"] for r in labels["labels"]}["F1"] == "indicate"
    assert {r["statement_id"]: r["strength"] for r in labels["labels"]}["C1"] == "suggest"
    blocked = {d["statement_id"]: d["why"] for d in labels["not_written"]}
    assert "one site" in blocked["C2"]  # a claim beyond the one polytechnic is never written


async def test_a_revision_that_breaks_a_rule_is_not_taken(tmp_path):
    script = Script(review_blocking=1, revision_breaks=True)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        assert "0.1113" not in files["paper.md"][1].decode()
        log = json.loads(files["ChangeLog.json"][1])["rounds"]
        outcome = log[0]["issues"][0]
        assert outcome["outcome"] == "not_fixed", outcome
    finally:
        await h.stop()


async def test_a_revision_that_breaks_what_the_paper_kept_is_not_taken(tmp_path):
    script = Script(review_blocking=1, revision_interprets=True)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        assert any(t["kind"] == "revise" and t["section_id"] == "results" for t in script.tasks)
        assert "Taken together, these results suggest" not in files["paper.md"][1].decode()
        gates = {g["gate"]: g for g in json.loads(files["verification.json"][1])["gates"]}
        for gate in ("structure", "moves", "claim_strength", "said_once", "obligations"):
            assert gates[gate]["status"] != "failed", (gate, gates[gate]["problems"])
    finally:
        await h.stop()


async def test_a_blocking_review_is_patched_then_reviewed_again(tmp_path):
    script = Script(review_blocking=1)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        assert h.platform.types().count("review.completed") == 2
        names = {m.schema_id for m, _ in h.platform.artifacts.values()}
        assert {"review.findings/v1", "revision.diff/v1", "revision.response/v1"} <= names
        log = json.loads(files["ChangeLog.json"][1])["rounds"]
        assert log[0]["issues"][0]["outcome"] == "fixed"
    finally:
        await h.stop()


async def test_a_typed_result_goes_back_to_the_writer_with_the_problem(tmp_path):
    script = Script(typed_number=True)
    h = await _start(tmp_path, script)
    try:
        await _published(h, await _create(h, "auto"))
        first = next(i for i, t in enumerate(script.tasks) if t["kind"] == "section")
        retried = [
            t
            for t in script.tasks[first + 1 :]
            if t["kind"] == "section"
            and t["section"]["section_id"] == script.tasks[first]["section"]["section_id"]
        ]
        assert retried, "the section is asked again after the typed number"
    finally:
        await h.stop()


async def test_a_new_claim_found_by_the_read_back_is_rewritten_from_its_contract(tmp_path):
    script = Script(readback_new=True)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        delta = json.loads(files["GraphDelta.json"][1])
        assert len(delta["new"]) == 1 and delta["rewritten"]
        assert [c["sentence_id"] for c in delta["record"]] == ["results-1.s1"]  # kept as written
        # each section holding a sentence the model wrote is read by its own call
        progress = h.platform.of_type("writing.step_progress")
        read = {e.payload["task"] for e in progress if e.payload["task"].startswith("readback-")}
        # (a long one by a call a part of it: "readback-discussion-1")
        assert {"discussion", "results"} <= {name.split("-")[1] for name in read}
        assert "stage:rewrite" in script.calls
    finally:
        await h.stop()


async def test_reviewers_who_disagree_are_settled_and_the_other_comment_kept(tmp_path):
    script = Script(conflict=True)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        issues = json.loads(files["IssueBacklog.json"][1])["issues"]
        # Settled by the researcher's choice, not resolved by a revision.
        settled = [i for i in issues if i["settled"] and i.get("status") != "resolved"]
        assert len(settled) == 1 and settled[0]["reviewer"] == "evidence"
        ledger = json.loads(files["ApprovalLedger.json"][1])
        assert any(d["stop"] == "K14" for d in ledger["decisions"])
    finally:
        await h.stop()


async def test_light_asks_the_researcher_and_opens_the_lock_and_sign_gates(tmp_path):
    # The method reviewer asks every round for an analysis the record does not hold: a major
    # issue still open at sign-off, where the researcher decides it.
    h = await _start(tmp_path, Script(open_major=True), light_policy_approval=False)
    try:
        run_id = await _create(h, "light")

        def sign(gate: dict) -> dict:
            answer = _recommended(gate)
            if gate["kind"] == "artifact_review" and gate["step_key"] == "signoff":
                # Every open major issue is decided at sign-off, even to leave it open; the
                # prompt lists each one.
                listed = gate["prompt"].split("Decide each open major review issue", 1)
                ids = re.findall(r"^- (\S+) at ", listed[-1], re.M) if len(listed) > 1 else []
                answer["params"] = {"issues": {i: {"decision": "open"} for i in ids}}
            return answer

        seen = await _drive(h, run_id, sign)
        prompts = [g["prompt"].split("\n")[0] for g in seen]
        assert any(p.startswith("Start writing from this record?") for p in prompts)
        assert (
            "Decide each open major review issue"
            in [g for g in seen if g["kind"] == "artifact_review"][-1]["prompt"]
        )
        assert any(p.startswith("How strongly should the findings be worded?") for p in prompts)
        # the analysis added after the lock is put to the researcher as exploratory or left out
        kept = [g for g in seen if {"keep", "leave"} <= {o["option_id"] for o in g["options"]}]
        assert [(g["step_key"], g["default_option_id"]) for g in kept] == [("data_report", "keep")]
        reviews = [g for g in seen if g["kind"] == "artifact_review"]
        assert [g["step_key"] for g in reviews] == ["evaluate", "signoff"]
        assert "Still open besides your signature" in reviews[-1]["prompt"]
        files = _artifacts(h)
        paper = files["paper.md"][1].decode()
        assert "The researcher reviewed and locked the claims on " in paper
        assert "The authors approved the wording of the text on " in paper
        assert "final text" not in paper  # the draft has open items: its text is not final
        report = json.loads(files["verification.json"][1])
        signature = next(g for g in report["gates"] if g["gate"] == "signature")
        assert signature["status"] == "passed"
        assert report["status"] == "draft"  # the declarations are still to complete
        ledger = json.loads(files["ApprovalLedger.json"][1])
        assert [g["gate"] for g in ledger["gates"] if g["gate"].startswith("G")] == ["G1", "G3"]
        assert all(g["actor"] == "user" and g["at"] for g in ledger["gates"])
        # The story and the sections are checkpoints the researcher approves in the run.
        assert any(
            p.startswith(
                "Which claim should the paper argue, and in what order should its reasons come?"
            )
            for p in prompts
        )
        approved = {g["gate"] for g in ledger["gates"] if g["action"] == "approve"}
        assert {"F", "J", "P2", "P3", "P4", "P5"} <= approved
        assert any(
            p.startswith("Is this the frame the paper should be written in") for p in prompts
        )
        # Each section is the researcher's to keep; a writing that breaks a hard rule is taken
        # but not approved, so the paper cannot be ready on it.
        decided = {g["gate"]: g["action"] for g in ledger["gates"] if g.get("by") == "researcher"}
        sections = {f"S:{x}" for x in ("results", "discussion", "introduction", "front")}
        assert sections <= set(decided)
        assert {decided[k] for k in sections} <= {"approve", "take"}
        state = json.loads(files["GateState.json"][1])
        assert all(
            state[k]["status"] == "approved" for k in ("F", "P1", "J", "P2", "P3", "P4", "P5")
        )
    finally:
        await h.stop()


async def test_a_comment_at_the_lock_sends_the_claims_back_to_be_labelled(tmp_path):
    script = Script()
    h = await _start(tmp_path, script)
    commented = []

    def decide(gate: dict) -> dict:
        if gate["kind"] == "artifact_review" and gate["step_key"] == "evaluate" and not commented:
            commented.append(gate["gate_id"])
            return {
                "action": "comment",
                "findings": [
                    {
                        "finding_id": "u1",
                        "anchor": {"locator": "C1"},
                        "severity": "major",
                        "issue": "Narrow the conclusion to the students of this record.",
                        "author": "researcher",
                    }
                ],
            }
        return _recommended(gate)

    try:
        await _drive(h, await _create(h, "light"), decide)
        asked = [t for t in script.tasks if t["kind"] == "statements"]
        assert len(asked) == 2
        assert asked[1]["researcher_comments"][0]["issue"].startswith("Narrow the conclusion")
        # The claims came back in the same words on the same record: their rulings are kept,
        # and no critic argues them a second time.
        critics = [t["critic"] for t in script.tasks if t["kind"] == "critic"]
        assert critics and len(critics) == len(set(critics))
    finally:
        await h.stop()


async def test_a_comment_after_the_last_send_back_is_kept_and_shown_at_the_lock_and_sign_off(
    tmp_path,
):
    script = Script()
    h = await _start(tmp_path, script)
    locks: list[dict] = []

    def decide(gate: dict) -> dict:
        if gate["kind"] == "artifact_review" and gate["step_key"] == "evaluate":
            locks.append(gate)
            if len(locks) <= 3:
                return {
                    "action": "comment",
                    "findings": [
                        {
                            "finding_id": f"u{len(locks)}",
                            "anchor": {"locator": "F1"},
                            "severity": "blocking",
                            "issue": f"finding number {len(locks)} of the researcher",
                            "author": "researcher",
                        }
                    ],
                }
        return _recommended(gate)

    try:
        seen = await _drive(h, await _create(h, "light"), decide)
        asked = [t for t in script.tasks if t["kind"] == "statements"]
        # two send-backs reach the claims; the third comment finds none left
        assert len(asked) == 3
        assert "No send-back to the claims is left" not in locks[1]["prompt"]
        assert "No send-back to the claims is left" in locks[2]["prompt"]
        # the third comment asks the lock again, with the finding kept; the lock is approved then
        assert len(locks) == 4
        assert "F1: finding number 3 of the researcher" in locks[3]["prompt"]
        sign = [g for g in seen if g["kind"] == "artifact_review" and g["step_key"] == "signoff"]
        assert sign, "the run reaches the sign-off"
        shown = sign[-1]["prompt"]
        assert "Your findings at the claims lock that no send-back was left for" in shown
        assert "F1: finding number 3 of the researcher" in shown
        assert "finding number 2 of the researcher" not in shown  # that one was sent back
    finally:
        await h.stop()


async def test_a_paper_sent_back_at_sign_off_is_revised_from_the_words_read_there(tmp_path):
    h = await _start(tmp_path, Script())
    read: list[bytes] = []

    def decide(gate: dict) -> dict:
        answer = _recommended(gate)
        if gate["kind"] == "artifact_review" and gate["step_key"] == "signoff":
            if not read:
                read.append(next(tmp_path.rglob("*-signoff/paper.json")).read_bytes())
                finding = {
                    "finding_id": "u1",
                    "anchor": {"locator": "discussion-1"},
                    "severity": "blocking",
                    "issue": "say what the result means for the reader",
                    "author": "researcher",
                }
                return {"action": "comment", "findings": [finding]}
            listed = gate["prompt"].split("Decide each open major review issue", 1)
            ids = re.findall(r"^- (\S+) at ", listed[-1], re.M) if len(listed) > 1 else []
            answer["params"] = {"issues": {i: {"decision": "open"} for i in ids}}
        return answer

    try:
        await _drive(h, await _create(h, "light"), decide)
        last = json.loads(next(tmp_path.rglob("writing/last.json")).read_text())
        assert read and last["signed"]["sections"] == json.loads(read[0])["sections"]
    finally:
        await h.stop()


async def test_decisions_on_the_argument_plan_are_applied_and_shown_before_the_lock(tmp_path):
    h = await _start(tmp_path)
    decided = []

    def decide(gate: dict) -> dict:
        if gate["kind"] == "artifact_review" and gate["step_key"] == "evaluate" and not decided:
            decided.append(gate["gate_id"])
            plan = {
                "contribution:IMP1": {"drop": True},
                "reason:F1": {"drop": True},
                "claim:C1": {"text": "These results show that first-semester records matter."},
            }
            return {"action": "approve", "params": {"plan": plan}}
        return _recommended(gate)

    try:
        seen = await _drive(h, await _create(h, "light"), decide)
        locks = [g for g in seen if g["kind"] == "artifact_review" and g["step_key"] == "evaluate"]
        assert len(locks) == 2  # shown again with the decisions applied, then locked
        files = _artifacts(h)
        plan = json.loads(files["ArgumentPlan.json"][1])
        assert plan["version"] == 2
        status = {i["item_id"]: i["status"] for i in plan["items"]}
        # The implication goes with its warrant and the objections raised against it.
        assert status["contribution:IMP1"] == status["warrant:IMP1"] == "dropped"
        assert {s for k, s in status.items() if k.startswith("objection:IMP1.")} == {"dropped"}
        # The record's finding stays; a rewording that breaks the claim's rules is refused.
        assert status["reason:F1"] == "proposed" and status["claim:C1"] == "proposed"
        refused = " ".join(plan["refused"])
        assert "reason:F1: the record states it" in refused
        assert "stronger than this claim may be worded" in refused
        frozen = json.loads(files["FrozenGraph_v1.json"][1])
        assert "IMP1" not in {x["statement_id"] for x in frozen["statements"]}
        lock = files["ClaimsToLock.md"][1].decode()
        assert "**IMP1** (implication): dropped by the researcher at the lock" in lock
        # With no implication left to bound, the model's intended use is said as a limit.
        placement = json.loads(files["PlacementMap.json"][1])["placement"]
        assert placement["LIB-use-1"] == placement["LIB-harm-1"] == "limitations"
        assert "### Your changes that were not applied" in lock
        # and the gate itself says so, where the researcher answers it
        assert "Your decisions the plan did not take" in locks[1]["prompt"]
        assert "stronger than this claim may be worded" in locks[1]["prompt"]
        assert "Your decisions the plan did not take" not in locks[0]["prompt"]
        # The decisions correctness overrode are listed with the rule that won.
        issues = files["OpenIssues.md"][1].decode()
        assert "## Rule conflicts settled" in issues
        assert "correctness wins: reason:F1: the record states it" in issues
    finally:
        await h.stop()


async def test_a_claim_reworded_at_the_lock_is_argued_again_in_its_new_words(tmp_path):
    """I16 run 5: C1, reworded at the lock, kept the debate held on its old words, and the
    replies written for them became the hedges of three sections. A rewording the plan takes
    sends the claim back to the debate once before it is locked."""
    h = await _start(tmp_path)
    words = (
        "The findings suggest that first-semester records add to early warning at this "
        "polytechnic within the population the data cover, mainly through second-semester grades."
    )
    decided = []

    def decide(gate: dict) -> dict:
        if gate["kind"] == "artifact_review" and gate["step_key"] == "evaluate" and not decided:
            decided.append(gate["gate_id"])
            return {"action": "approve", "params": {"plan": {"claim:C1": {"text": words}}}}
        return _recommended(gate)

    try:
        seen = await _drive(h, await _create(h, "light"), decide)
        locks = [g for g in seen if g["kind"] == "artifact_review" and g["step_key"] == "evaluate"]
        files = _artifacts(h)
        plan = json.loads(files["ArgumentPlan.json"][1])
        status = {i["item_id"]: i["status"] for i in plan["items"]}
        assert status["claim:C1"] == "edited", plan["refused"]
        # argued again at once, then shown with the rewording and locked
        assert len(locks) == 2 and words in locks[1]["prompt"]
        debate = json.loads(files["DebateRecord.json"][1])
        assert debate["argued"]["C1"] == words
        frozen = json.loads(files["FrozenGraph_v1.json"][1])
        c1 = next(x for x in frozen["statements"] if x["statement_id"] == "C1")
        assert c1["text"] == c1["approved_text"] == words
    finally:
        await h.stop()


async def test_words_the_researcher_gave_stand_when_the_new_debate_adds_a_qualifier(tmp_path):
    """COIL run 31aa998e: C1, reworded at the lock and taken, was argued again; the debate then
    conceded another qualifier, the words were refused for not saying it, and the claim was
    locked in its old wording, which said the opposite of a finding."""
    words = (
        "The findings suggest that first-semester records add to early warning at this "
        "polytechnic within the population the data cover, mainly through second-semester grades."
    )

    def qualifier(claim: dict) -> str:
        if claim["text"] == words:
            return "assuming enrolment rules stay unchanged"
        return "within the population the data cover"

    h = await _start(tmp_path, Script(qualifier_of=qualifier))
    decided = []

    def decide(gate: dict) -> dict:
        if gate["kind"] == "artifact_review" and gate["step_key"] == "evaluate" and not decided:
            decided.append(gate["gate_id"])
            return {"action": "approve", "params": {"plan": {"claim:C1": {"text": words}}}}
        return _recommended(gate)

    try:
        await _drive(h, await _create(h, "light"), decide)
        files = _artifacts(h)
        plan = json.loads(files["ArgumentPlan.json"][1])
        assert plan["refused"] == []
        frozen = json.loads(files["FrozenGraph_v1.json"][1])
        c1 = next(x for x in frozen["statements"] if x["statement_id"] == "C1")
        assert c1["approved_text"] == words and c1["approved_by"] == "researcher"
        card = next(x for x in frozen["cards"] if x["claim_id"] == "C1")
        assert card["main_qualifier"] == "within the population the data cover"
    finally:
        await h.stop()


async def test_a_broken_package_ends_the_run_with_what_broke(tmp_path):
    doc = json.loads(erp_bytes())
    doc["results"]["comparisons"][0]["analysis_id"] = "A9"
    h = await _start(tmp_path)
    try:
        run_id = await _create(h, "auto", json.dumps(doc).encode())
        state = await h.wait_phase(run_id, "failed", timeout=30)
        assert "comparison A1 names unknown analysis: A9" in state["failure"]["message"]
    finally:
        await h.stop()


async def test_the_verifier_checks_every_model_sentence_and_rejects_every_planted_one(auto_run):
    files, h = auto_run
    report = json.loads(files["VerifierReport.json"][1])
    assert report["canaries"] >= 12 and report["canaries_passed"] == []
    assert report["ablation"] >= 5 and not report["unreliable"]
    gate = next(
        g
        for g in json.loads(files["verification.json"][1])["gates"]
        if g["gate"] == "verified_sentences"
    )
    assert gate["status"] == "passed", gate["problems"]
    rows = json.loads(files["VerificationSheet.json"][1])["rows"]
    body = [r for r in rows if r["section"] == "results"]
    # The report of each planned result is code's core sentence; the rest are checked.
    assert body and all(
        r["check"] == ("code" if r["origin"] == "code" else "entailed") for r in body
    )
    assert any(r["origin"] == "code" for r in body)
    assert all(r["check"] == "code" for r in rows if r["section"] == "methods")


async def test_a_verifier_that_passes_a_planted_false_sentence_makes_the_run_unreliable(tmp_path):
    h = await _start(tmp_path, Script(lenient_verifier=True))
    try:
        files = await _published(h, await _create(h, "auto"))
        report = json.loads(files["VerifierReport.json"][1])
        assert report["unreliable"] and report["canaries_passed"]
        open_items = files["OpenIssues.md"][1].decode()
        assert "verifier unreliable" in open_items
    finally:
        await h.stop()


async def test_an_unsupported_sentence_is_rewritten_until_it_follows(tmp_path):
    # Planted in a sentence the writer writes: the result's own sentence is code's, which the
    # verifier trusts and never asks to fix. The verifier reads the sentence as it is printed.
    script = Script(unsupported=("analysis gives +0.004",))
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        assert script.calls.count("stage:fix_sentences") == 1  # one call for the whole batch
        paper = files["paper.md"][1].decode()
        assert "analysis now gives" in paper
        report = json.loads(files["VerifierReport.json"][1])
        assert not [c for c in report["checks"].values() if c["check"] == "failed"]
    finally:
        await h.stop()


async def test_a_rewrite_that_still_prints_a_new_value_after_its_last_try_is_not_taken(tmp_path):
    script = Script(unsupported=("analysis gives +0.004",), fix_adds=" ({{A2}})")
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        assert script.calls.count("stage:fix_sentences") >= 2  # asked again in the next attempt
        assert "analysis now gives" not in files["paper.md"][1].decode()
        report = json.loads(files["VerifierReport.json"][1])
        held = [c for c in report["checks"].values() if "still broke a rule" in " ".join(c["why"])]
        assert held, report["checks"]
    finally:
        await h.stop()


async def test_with_literature_cards_the_discussion_compares_with_what_their_papers_state(
    tmp_path,
):
    from logos_contract.artifacts import HYPOTHESIS_EVIDENCE

    from .support.data import cards_bytes

    h = await _start(tmp_path)
    try:
        erp = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        cards = h.platform.add_input(HYPOTHESIS_EVIDENCE, cards_bytes(), "ev-1")
        run_id = await h.create(
            "auto", inputs={"artifacts": [erp, cards], "params": {"case": case_dict()}}
        )
        files = await _published(h, run_id)
        paper = files["paper.md"][1].decode()
        discussion = paper.split("## Discussion", 1)[1].split("\n## ", 1)[0]
        assert "Kemper" in discussion  # the card whose paper states its findings is compared
        # The Introduction says what the prior studies report before its gap.
        introduction = paper.split("## Introduction", 1)[1].split("\n## ", 1)[0]
        assert "Kemper" in introduction
        assert "comparison with prior studies" not in discussion  # no placeholder for it
        references = paper.split("## References", 1)[1]
        assert "Kemper" in references and "Tinto" not in references  # a card no quote bears
        bundle = zipfile.ZipFile(io.BytesIO(files["SubmissionPackage.zip"][1]))
        supplementary = bundle.read("Supplementary.md").decode()
        assert "Prior studies compared with this study" in supplementary
        assert "| This study |" in supplementary
    finally:
        await h.stop()


async def test_a_run_set_to_stop_after_the_contracts_publishes_the_manuscript_tree(tmp_path):
    from logos_contract.artifacts import HYPOTHESIS_EVIDENCE

    from .support.data import cards_bytes

    h = await _start(tmp_path, stop_after="contracts")
    try:
        erp = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        cards = h.platform.add_input(HYPOTHESIS_EVIDENCE, cards_bytes(), "ev-1")
        run_id = await h.create(
            "auto", inputs={"artifacts": [erp, cards], "params": {"case": case_dict()}}
        )
        files = await _published(h, run_id)
        primary = [meta for meta, _ in h.platform.artifacts.values() if meta.primary]
        assert [m.schema_id for m in primary] == ["writing.manuscript_tree/v1"]
        assert "ManuscriptTree.json" in files and "SynthesisPlan.json" in files
        # Nothing is written: no section, no draft, no paper.
        assert not {"Draft_1.md", "paper.md", "Section.json"} & set(files)
        told = h.platform.of_type("writing.outline_published")
        assert len(told) == 1 and told[0].payload["paragraphs"] > 0
        assert set(told[0].payload["checkpoints"]) >= {"P1", "P2", "P3", "P4", "P5"}
        # Every model call is seen to start and to finish, with a label a person reads.
        progress = h.platform.of_type("writing.step_progress")
        started = [e.payload["task"] for e in progress if e.payload["state"] == "started"]
        done = [e.payload["task"] for e in progress if e.payload["state"] == "done"]
        assert started and sorted(started) == sorted(done)
        assert all(e.payload["label"][:1].isupper() for e in progress)
        # Each call names the agent its prompt makes of the model, in the prompt's words.
        agents = {e.payload["task"]: e.payload["agent"] for e in progress}
        labels = {e.payload["task"]: e.payload["label"] for e in progress}
        assert agents["data-report-1"] == "Data Steward" and agents["toulmin"] == "Graph Builder"
        assert agents["contracts-introduction"] == "Planner" and agents["approve"] is None
        assert labels["contracts-introduction"] == "Paragraph plan: Introduction"
        steps = {e.step_key for e in h.platform.of_type("run.step_changed")}
        assert "contracts" in steps and not any(s.startswith("draft") for s in steps)
    finally:
        await h.stop()


async def test_a_run_set_to_stop_after_the_draft_publishes_it_unchecked(tmp_path):
    from logos_writing.steps.draft import SECTION_STRATEGIES

    h = await _start(tmp_path, stop_after="draft")
    try:
        files = await _published(h, await _create(h, "auto"))
        primary = [meta for meta, _ in h.platform.artifacts.values() if meta.primary]
        assert [m.schema_id for m in primary] == ["writing.paper/v1"]
        assert "Draft_1.md" in files and "SentenceProvenance.json" in files
        # The tables and figures a reader of the draft sees, from the record, before any section.
        shown = json.loads(files["Exhibits.json"][1])
        assert {t["key"] for t in shown["tables"]} == {"tab:main", "tab:models"}
        assert all(t["header"] and t["rows"] for t in shown["tables"])
        assert shown["figures"] and all(f["png"] and f["caption"] for f in shown["figures"])
        # Nothing reads the draft back: the run ends before the read-back and the review.
        steps = {e.step_key for e in h.platform.of_type("run.step_changed")}
        assert "draft" in steps and not steps & {"readback", "journal_fit", "review"}
        told = h.platform.of_type("writing.draft_published")
        assert len(told) == 1 and told[0].payload["paragraphs"] > 0
        assert {"S:results", "S:front"} <= set(told[0].payload["checkpoints"])
        # Each writing of a section goes up as it is written, the earlier ones kept beside it.
        drafts = _drafts(h, "SectionDraft.json")
        assert [m.version for m, _ in drafts] == list(range(1, len(drafts) + 1))
        assert not any(m.primary for m, _ in drafts)
        results = [d for _, d in drafts if d["section_id"] == "results"]
        assert [len(d["versions"]) for d in results] == list(range(1, len(SECTION_STRATEGIES) + 2))
        assert [v["option_id"] for v in results[-1]["versions"]] == ["built", "A", "B"]
        assert all(d["planned"] == len(SECTION_STRATEGIES) + 1 for d in results)
        assert all(v["paragraphs"] for v in results[-1]["versions"])
        sections = {d["section_id"] for _, d in drafts}
        written = {
            json.loads(b)["section_id"]
            for m, b in h.platform.artifacts.values()
            if m.filename == "Section.json"
        }
        assert sections <= written
        # A writing a hard rule of which fails is not offered, and the options say which and why.
        opts = json.loads(files["Options_S-results.json"][1])
        offered = {o["option_id"] for o in opts["options"]}
        withheld = {o["option_id"] for o in opts["withheld"]}
        assert offered | withheld == {"built", "A", "B"} and not offered & withheld
        assert all(o["scorecard"]["h_failed"] for o in opts["withheld"])
        # The title and abstract go up the same way, and the paper as an object beside its text.
        fronts = [d for _, d in _drafts(h, "FrontDraft.json")]
        assert [len(d["versions"]) for d in fronts] == [1, 2]
        assert all(v["title"] and v["abstract"] for v in fronts[-1]["versions"])
        paper = json.loads(files["paper.json"][1])
        assert paper["title"] in {v["title"] for v in fronts[-1]["versions"]}
        # Each source comes with its entry of the reference list, as the printed paper writes it.
        refs = json.loads(files["EvidenceLedger.json"][1])["references"]
        assert refs and all(
            f"({r['cited_as'].rsplit(', ', 1)[-1]})" in r["reference"] for r in refs
        )
        assert {"results", "discussion"} <= {s["section_id"] for s in paper["sections"]}
    finally:
        await h.stop()


def _drafts(h, name: str) -> list[tuple]:
    return [(m, json.loads(b)) for m, b in h.platform.artifacts.values() if m.filename == name]


def _calls_and_drafts(h, prefixes: tuple[str, ...], schema: str) -> list[str]:
    """The model calls of ``prefixes`` and the uploads of ``schema``, in the order they happened."""
    seen = []
    for e in h.platform.events:
        if e.type == "writing.step_progress" and e.payload["task"].startswith(prefixes):
            seen.append(f"{e.payload['state']} {e.payload['task']}")
        elif e.type == "artifact.delivered" and e.payload["schema"] == schema:
            seen.append("draft")
    return seen


async def test_the_debate_goes_up_as_each_agent_speaks(contracts_run):
    files, h = contracts_run
    final = json.loads(files["DebateRecord.json"][1])
    drafts = _drafts(h, "DebateRecordDraft.json")
    assert [m.version for m, _ in drafts] == list(range(1, len(drafts) + 1))
    assert not any(m.primary or d["done"] for m, d in drafts)
    # What the record settles goes up first; then each call, once it is done. The critics run
    # at once, so their drafts go up in the critics' order, each once it and those before it
    # are done; the replies and the rulings wait for every critic. The exchanges of a round are
    # dealt out by claim: its draft goes up once every claim's part is done.
    calls = ("critic-", "reply-", "judge-")
    seen = _calls_and_drafts(h, calls, "writing.debate_record_draft/v1")
    done = [x.removeprefix("done ") for x in seen if x.startswith("done ")]
    through = [d["through"] for _, d in drafts]
    critics = [t for t in through if t.startswith("critic-")]
    order = ("critic-method", "critic-statistics", "critic-scope", "critic-sources")
    assert critics == [c for c in order if c in critics]

    def calls_of(phase: str) -> list[str]:
        """The calls a draft waited for: a critic's own, or a round's one a claim."""
        return [d for d in done if d == phase or d.startswith(f"{phase}-")]

    assert through[0] == "record"
    assert sorted(done) == sorted(x for t in through[1:] for x in calls_of(t))
    asked = {x["claim_id"] for x in final["exchanges"] if x["by"] == "judge" and x["reply"]}
    assert {x.removeprefix("reply-1-") for x in calls_of("reply-1")} == asked and len(asked) > 1
    ups = [i for i, x in enumerate(seen) if x == "draft"]
    assert ups[0] == 0 and len(ups) == len(through)
    assert all(
        seen.index(f"done {x}") < i
        for i, t in zip(ups[1:], through[1:], strict=True)
        for x in calls_of(t)
    )
    last_critic = max(seen.index(f"done {c}") for c in critics)
    assert all(
        seen.index(f"started {x}") > last_critic
        for t in through
        if t.startswith(calls[1:])
        for x in calls_of(t)
    )
    assert [d["round"] for _, d in drafts] == [
        int(t.split("-")[1]) if t.startswith(("reply-", "judge-")) else 0 for t in through
    ]
    # The same claims and exchange keys as the record; the last draft holds every exchange.
    last = drafts[-1][1]
    assert last["claims"] == final["claims"]
    assert {tuple(sorted(x)) for _, d in drafts for x in d["exchanges"]} == {
        tuple(sorted(final["exchanges"][0]))
    }
    assert [x["exchange_id"] for x in last["exchanges"]] == [
        x["exchange_id"] for x in final["exchanges"]
    ]
    # One exchange as it is argued: challenged, answered, then ruled.
    argued = next(x for x in final["exchanges"] if x["by"] == "judge" and x["reply"])
    phases = {
        d["through"]: next(x for x in d["exchanges"] if x["exchange_id"] == argued["exchange_id"])
        for _, d in drafts
        if any(x["exchange_id"] == argued["exchange_id"] for x in d["exchanges"])
    }
    challenged = phases[f"critic-{argued['critic']}"]
    assert challenged["challenge"] and not challenged["reply"]
    assert challenged["outcome"] is None and challenged["by"] is None
    replied = phases["reply-1"]
    assert replied["reply"] and replied["outcome"] is None
    ruled = phases["judge-1"]
    assert ruled["outcome"] == argued["outcome"] and ruled["ruling"] == argued["ruling"]


async def test_the_story_and_its_options_go_up_as_each_is_planned(tmp_path):
    h = await _start(tmp_path, Script(story_options=True), stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        plan = json.loads(files["StoryPlan.json"][1])
        drafts = _drafts(h, "StoryPlanDraft.json")
        assert [m.version for m, _ in drafts] == list(range(1, len(drafts) + 1))
        seen = _calls_and_drafts(h, ("story",), "writing.story_plan_draft/v1")
        # The options are planned at once, each from the same story; their drafts go up in order.
        options = ["story-option-1", "story-option-2"]
        assert seen[:3] == ["started story", "done story", "draft"]
        assert sorted(seen[3:5]) == [f"started {x}" for x in options]
        assert sorted(x for x in seen[5:] if x != "draft") == [f"done {x}" for x in options]
        assert [d["through"] for _, d in drafts] == ["story", *options]
        # The story as StoryPlan.json holds it, with each option beside it in the same shape.
        assert [sorted(d["options"]) for _, d in drafts] == [[], ["A"], ["A", "B"]]
        last = drafts[-1][1]
        assert set(last) == set(plan) | {"options", "through", "done"}
        assert not last["done"]
        assert all(set(o) == set(plan) | {"label"} for o in last["options"].values())
        assert last["options"]["A"]["key_terms"] == plan["key_terms"][::-1]
    finally:
        await h.stop()


async def test_the_paragraph_plan_goes_up_section_by_section_before_it_is_checked(contracts_run):
    files, h = contracts_run
    tree = json.loads(files["ManuscriptTree.json"][1])
    planned = [s["template"] for s in tree["sections"] if s["written_by"] == "model"]
    drafts = [
        (meta, json.loads(body))
        for meta, body in h.platform.artifacts.values()
        if meta.filename == "ManuscriptTreeDraft.json"
    ]
    assert [meta.version for meta, _ in drafts] == list(range(1, len(drafts) + 1))
    assert not any(meta.primary or draft["checked"] for meta, draft in drafts)
    # One draft per section, holding the sections planned so far, then one per option of
    # the Discussion beside them.
    main = [draft for _, draft in drafts if not draft["options"]]
    assert [d["planned"] for d in main] == [planned[:n] for n in range(1, len(planned) + 1)]
    assert all([s["template"] for s in d["sections"]] == d["planned"] for d in main)
    options = [draft["options"] for _, draft in drafts if draft["options"]]
    assert [sorted(o) for o in options] == [["A"], ["A", "B"]]
    assert [s["template"] for s in options[-1]["B"]["sections"]] == ["discussion"]
    # The same section, paragraph and sentence objects as the tree's, so one view draws both.
    first = main[-1]["sections"][0]
    mine = next(s for s in tree["sections"] if s["template"] == first["template"])
    assert set(first) == set(mine)
    assert set(first["paragraphs"][0]) == set(mine["paragraphs"][0])
    assert set(first["paragraphs"][0]["sentences"][0]) == set(mine["paragraphs"][0]["sentences"][0])
    # Each draft goes up once its section's model call is done. The sections are planned at
    # once, so their drafts go up in the sections' order, each once it and those before it are
    # done; so do the two other Discussions.
    seen = []
    for e in h.platform.events:
        if e.type == "writing.step_progress" and e.payload["task"].startswith("contracts-"):
            seen.append(f"{e.payload['state']} {e.payload['task']}")
        elif e.type == "artifact.delivered" and e.payload["schema"] == (
            "writing.manuscript_tree_draft/v1"
        ):
            seen.append("draft")
    calls = [f"contracts-{s}" for s in planned] + [
        f"contracts-discussion-option-{n}" for n in (1, 2)
    ]
    ups = [i for i, x in enumerate(seen) if x == "draft"]
    assert len(ups) == len(calls) and sorted(x for x in seen if x != "draft") == sorted(
        x for call in calls for x in (f"started {call}", f"done {call}")
    )
    assert all(seen.index(f"done {c}") < i for i, c in zip(ups, calls, strict=True))


async def test_the_limitations_take_one_paragraph_per_threat_ordered_by_the_main_point(
    contracts_run,
):
    files, h = contracts_run
    tree = json.loads(files["ManuscriptTree.json"][1])
    limits = next(s for s in tree["sections"] if s["template"] == "limitations")
    told = [
        (p["slot"], {x for s in p["sentences"] for x in s["statements"]})
        for p in limits["paragraphs"]
    ]
    slots = [slot for slot, _ in told]
    # The scope of every claim first. The questions the plan put off are no threat of the
    # Limitations: the Methods say why each waited, the Conclusion asks each again (v128 told
    # them again in a paragraph of their own).
    assert slots[0] == "limit scope" and "limit deferred" not in slots, slots
    assert not any(x.startswith("LIM-H") for _, said in told for x in said)
    # A deviation rerun as planned with every verdict unchanged bounds no claim: the Methods say
    # it, the Limitations do not.
    assert not any(x == "LIM-D1" for _, said in told for x in said)
    # Each threat is a paragraph of its own; two that bound one claim may share one, never three.
    together = {slot: said for slot, said in told}
    assert {"LIM-independence", "LIM-independence-A3"} <= together["limit independence"]
    assert not {"LIM-independence", "LIM-time-split"} <= together["limit scope"]
    assert len(slots) == len(set(slots))


async def test_the_model_s_intended_use_bounds_the_implication_in_the_discussion(contracts_run):
    files, h = contracts_run
    tree = json.loads(files["ManuscriptTree.json"][1])
    where = {
        x: (sec["template"], p.get("slot"))
        for sec in tree["sections"]
        for p in sec["paragraphs"]
        for s in p["sentences"]
        for x in s["statements"]
    }
    for sid in ("LIB-use-1", "LIB-use-2", "LIB-harm-1"):
        assert where[sid] == ("discussion", "implications"), sid
    assert where["LIB-fair-1"][0] == "limitations"


async def test_a_limitation_given_as_a_claim_s_data_goes_back_to_the_graph_builder(tmp_path):
    script = Script(limitation_as_data=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        asked = [t for t in script.tasks if t["kind"] == "toulmin"]
        limits = {s["statement_id"] for s in asked[0]["statements"] if s["type"] == "limitation"}
        assert limits, "the record gives the run a limitation"
        assert script.calls.count("stage:toulmin") == 2
        cards = json.loads(files["ToulminCards.json"][1])["cards"]
        assert cards and not any(set(c["data"]) & limits for c in cards)
    finally:
        await h.stop()


async def test_each_paragraph_is_planned_with_a_key_term_and_the_writer_is_given_it(tmp_path):
    from logos_writing.tree import fitting_term

    script = Script()
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        tree = json.loads(files["ManuscriptTree.json"][1])
        planned = [p for s in tree["sections"] for p in s["paragraphs"] if p["state"] == "planned"]
        # A paragraph has the key term its statements belong to, and none when they say no key
        # term whole.
        story = json.loads(files["StoryPlan.json"][1])
        texts = {
            s["statement_id"]: s["text"]
            for s in json.loads(files["StatementRegistry.json"][1])["statements"]
        }
        keys = story.get("key_terms") or []
        keyed = [p for p in planned if p["key_term"]]
        assert keyed and all(p["key_term"] in keys for p in keyed)
        for p in planned:
            if p["key_term"] is None:
                said = " ".join(texts.get(x, "") for s in p["sentences"] for x in s["statements"])
                assert fitting_term(said, keys, None) is None, p["paragraph_id"]
        p5 = json.loads(files["Scorecard_P5.json"][1])
        link = next(r for r in p5["rows"] if r["rule"] == "link-in")
        assert link["passed"] and link["threshold"] is None and link["measure"] is not None
        written = [t for t in script.tasks if t["kind"] == "section"]
        # Threads go to each writer of a section with a term or a link to give; a section none of
        # whose paragraphs says a key term whole has none (the Limitations here).
        assert written and any(t["threads"] for t in written)
        for t in written:
            ids = {c["paragraph_id"] for c in t["contracts"]}
            assert set(t["threads"]) <= ids
        # A key term the paragraph's statements say apart is reminded where the plan put it,
        # never opened on.
        reminded = [x["remind"] for t in written for x in t["threads"].values() if "remind" in x]
        assert all(x["sentence"] > 1 and x["term"] for x in reminded)
        # Each acknowledgment opens with the words code chose from its level, none twice in a row.
        acked = [
            [x["acknowledge_with"] for x in t["threads"].values() if "acknowledge_with" in x]
            for t in written
        ]
        # An objection a limitation answers with its own check is said there, not in the
        # Discussion as well: openers go with the objections the Discussion keeps.
        if any(a["place"] == "discussion" for a in story["acknowledgments"]):
            assert any(acked)
        assert all(a != b for one in acked for a, b in zip(one, one[1:], strict=False))
    finally:
        await h.stop()


async def test_the_data_report_never_calls_the_record_s_tuning_unstated(tmp_path):
    script = Script(unstated_tuning=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        asked = [t for t in script.tasks if t["kind"] == "data_report"]
        protocol = asked[0]["study"]["protocol"]
        assert protocol["tuning"]["selection_metric"] == "recall at 20% flagged"
        assert [s["fitted_on"] for s in protocol["preprocessing"]]
        report = json.loads(files["DataReport.json"][1])
        fields = {f["field_id"]: f["value"] for f in report["fields"]}
        # The data steward calls both unstated until the check says the record states them.
        assert "Not stated" not in fields["D.3"] and "Not stated" not in fields["E.1"]
    finally:
        await h.stop()


async def test_a_data_report_mark_that_names_no_key_is_shown_untraced_and_the_field_partial(
    tmp_path,
):
    h = await _start(tmp_path, Script(invented_mark=True), stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        report = json.loads(files["DataReport.json"][1])
        field = next(f for f in report["fields"] if f["field_id"] == "A.2")
        assert "{{" not in field["value"] and "⟦unresolved: UCI-697.license⟧" in field["value"]
        assert field["status"] == "partial"
    finally:
        await h.stop()


async def test_the_planner_is_told_a_paragraph_does_nothing_and_the_checkpoint_passes(tmp_path):
    script = Script(idle_paragraph=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        tree = json.loads(files["ManuscriptTree.json"][1])
        roles = [p["argument_role"] for s in tree["sections"] for p in s["paragraphs"]]
        assert None not in roles
        card = json.loads(files["Scorecard_P4.json"][1])
        assert all(r["passed"] for r in card["rows"] if r["rule"] == "argument-role")
    finally:
        await h.stop()


async def test_a_plan_that_still_breaks_a_hard_rule_is_sent_back_to_the_planner(tmp_path):
    h = await _start(tmp_path, Script(stubborn_plan=True), stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        card = json.loads(files["Scorecard_P4.json"][1])
        assert card["h_failed"] == 0
        tree = json.loads(files["ManuscriptTree.json"][1])
        jobs = [p["job"] for s in tree["sections"] for p in s["paragraphs"]]
        assert "Say what the ranking means for the tutoring team." not in jobs
    finally:
        await h.stop()


async def test_a_statement_prints_a_verdict_by_its_mark_never_typed(tmp_path):
    h = await _start(tmp_path, Script(conclusion_verdict=True), stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        c1 = next(s for s in registry if s["statement_id"] == "C1")
        assert "{{H1.verdict}}" in c1["text"] and "was supported" not in c1["text"]
    finally:
        await h.stop()


async def test_a_conclusion_is_one_sentence_so_it_can_be_approved(tmp_path):
    h = await _start(tmp_path, Script(two_sentence_conclusion=True), stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        c1 = next(s for s in registry if s["statement_id"] == "C1")
        assert "every split" not in c1["text"]
    finally:
        await h.stop()


async def test_an_implication_that_leaves_a_question_open_is_reworded(tmp_path):
    h = await _start(tmp_path, Script(open_implication=True), stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        imp = next(s for s in registry if s["statement_id"] == "IMP1")
        assert "remains untested" not in imp["text"]
    finally:
        await h.stop()


async def test_a_gap_worded_from_a_deferred_hypothesis_is_reworded_from_the_question(tmp_path):
    from logos_contract.artifacts import HYPOTHESIS_EVIDENCE

    from .support.data import cards_bytes

    h = await _start(tmp_path, Script(deferred_gap=True), stop_after="contracts")
    try:
        erp = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        cards = h.platform.add_input(HYPOTHESIS_EVIDENCE, cards_bytes(), "ev-1")
        run_id = await h.create(
            "auto", inputs={"artifacts": [erp, cards], "params": {"case": case_dict()}}
        )
        files = await _published(h, run_id)
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        gap = next(s for s in registry if s["statement_id"] == "GAP1")
        assert "cohorts" not in gap["text"]
    finally:
        await h.stop()


async def test_the_gap_is_worded_from_the_gaps_the_hypothesis_stage_found(tmp_path):
    from logos_contract.artifacts import HYPOTHESIS_EVIDENCE

    from .support.data import cards_bytes

    script = Script(unrooted_gap=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        erp = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        cards = h.platform.add_input(HYPOTHESIS_EVIDENCE, cards_bytes(gaps=True), "ev-1")
        run_id = await h.create(
            "auto", inputs={"artifacts": [erp, cards], "params": {"case": case_dict()}}
        )
        files = await _published(h, run_id)
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        gap = next(s for s in registry if s["statement_id"] == "GAP1")
        # Told to name the gap it is worded from, it does; a second reader holds it to that gap.
        assert gap["from_gaps"] == ["G2"]
        asked = [t for t in script.tasks if t["kind"] == "statements"]
        assert [g["gap_id"] for g in asked[0]["research_gaps"]] == ["G2"]
        pairs = [p for t in script.tasks if t["kind"] == "source_check" for p in t["pairs"]]
        assert any(p["span_id"] == "GAP:G2" and p["statement_id"] == "GAP1" for p in pairs)
    finally:
        await h.stop()


async def test_the_data_report_prints_a_verdict_by_its_mark_never_typed(tmp_path):
    script = Script(typed_verdict=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        report = json.loads(files["DataReport.json"][1])
        field = next(f for f in report["fields"] if f["field_id"] == "B.4")
        assert field["value"] == "H1 was {{H1.verdict}}."
    finally:
        await h.stop()


async def test_a_hypothesis_given_as_its_finding_s_data_never_reaches_the_graph(tmp_path):
    script = Script(hypothesis_as_data=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        hypotheses = {
            s["statement_id"]
            for s in [t for t in script.tasks if t["kind"] == "toulmin"][0]["statements"]
            if s["type"] == "hypothesis"
        }
        assert hypotheses, "the record gives the run hypotheses"
        cards = json.loads(files["ToulminCards.json"][1])["cards"]
        assert cards and not any(set(c["data"]) & hypotheses for c in cards)
        labels = json.loads(files["EvaluationLabels.json"][1])["labels"]
        findings = [x for x in labels if x["type"] == "finding"]
        assert findings and all(x["label"] == "IN" for x in findings)
    finally:
        await h.stop()


async def test_a_fact_the_record_lacks_goes_to_the_authors_and_the_section_is_still_written(
    tmp_path,
):
    h = await _start(tmp_path, Script(needs={"conclusion": ["the next step the team plans"]}))
    try:
        files = await _published(h, await _create(h, "auto"))
        assert "## Conclusion" in files["paper.md"][1].decode()
        assert "conclusion-1: the next step the team plans" in files["OpenIssues.md"][1].decode()
    finally:
        await h.stop()


def test_a_writing_run_has_no_stage_cap_unless_one_is_set(tmp_path):
    settings = build_spec(tmp_path / "runs").parse_settings({})
    assert settings.stage_max_tokens == 0
    assert (
        build_spec(tmp_path / "runs").parse_settings({"stage_max_tokens": 9}).stage_max_tokens == 9
    )


async def test_a_check_that_breaks_holds_its_sentences_and_the_run_still_publishes(
    tmp_path, monkeypatch
):
    def broken(text, frame):
        raise KeyError("H2")

    monkeypatch.setattr("logos_writing.verify.swapped_labels", broken)
    h = await _start(tmp_path, Script())
    try:
        files = await _published(h, await _create(h, "auto"))
        report = json.loads(files["VerifierReport.json"][1])
        held = [c for c in report["checks"].values() if c["check"] == "pending"]
        assert held and "a check failed on it" in held[0]["why"][0]
        assert json.loads(files["verification.json"][1])["status"] == "draft"
    finally:
        await h.stop()


async def _with_cards(h) -> str:
    from logos_contract.artifacts import HYPOTHESIS_EVIDENCE

    from .support.data import cards_bytes

    erp = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
    cards = h.platform.add_input(HYPOTHESIS_EVIDENCE, cards_bytes(), "ev-1")
    return await h.create(
        "auto", inputs={"artifacts": [erp, cards], "params": {"case": case_dict()}}
    )


async def test_a_gap_rests_on_the_sentences_of_the_study_it_cites(tmp_path):
    script = Script(ungrounded_gap=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        files = await _published(h, await _with_cards(h))
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        gap = next(s for s in registry if s["statement_id"] == "GAP1")
        # Told it said what is not known without what the study found, it opens on that finding
        # and names the sentence it rests on.
        assert gap["text"].startswith("Prior studies found that")
        assert gap["spans"] and all(x.startswith(gap["sources"][0] + "#") for x in gap["spans"])
        background = next(s for s in registry if s["statement_id"] == "BG1")
        assert {x.split("#")[0] for x in background["spans"]} == set(background["sources"])
        # The ledger lists the very sentences the statements name, card sentences included.
        listed = {x["span_id"] for x in json.loads(files["EvidenceLedger.json"][1])["spans"]}
        named = [x for s in registry for x in s["spans"]]
        assert any("#states." in x for x in named) and set(named) <= listed
        # The critics read what each source states, to hold a gap to its sentences.
        critics = [t for t in script.tasks if t["kind"] == "critic"]
        assert critics and all(t["source_sentences"] for t in critics)
    finally:
        await h.stop()


async def test_a_gap_a_second_reader_finds_already_answered_is_narrowed(tmp_path):
    script = Script(known_gap=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        files = await _published(h, await _with_cards(h))
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        gap = next(s for s in registry if s["statement_id"] == "GAP1")
        assert "a fifth of students" in gap["text"]  # narrowed to what its sentence leaves open
        assert set(gap["span_checks"].values()) == {"supported"}
        assert script.calls.count("review:source_check") == 2
        assert any("GAP1" in f for t in script.tasks for f in t.get("source_findings", []))
    finally:
        await h.stop()


async def test_a_change_to_the_paper_is_checked_again_on_the_rules_of_its_section(tmp_path):
    h = await _start(tmp_path, stop_after="draft")
    try:
        # The package as first built, with the ceiling run t18 passes: the line names it.
        run_id = await _create(h, "auto", erp_above_ceiling_bytes())
        files = await _published(h, run_id)
        paper = json.loads(files["paper.json"][1])
        results = next(s for s in paper["sections"] if s["section_id"] == "results")

        async def check(section):
            r = await h.client.post(
                f"/runs/{run_id}/tools/check_document",
                json={"sections": [section]},
                headers=h.headers,
            )
            assert r.status_code == 200, r.text
            return r.json()["sections"][0]["rows"]

        as_kept = await check(results)
        assert not [r for r in as_kept if r["kind"] == "H"]
        # A value typed in by hand, not printed from the ledger, breaks a hard rule where it is.
        edited = json.loads(json.dumps(results))
        first = edited["paragraphs"][0]["sentences"][0]
        first["text"] = first["text"].rstrip(".") + ", or 0.777 of them."
        first["origin"] = "user"
        rows = await check(edited)
        where = f"{edited['paragraphs'][0]['paragraph_id']}.s1"
        assert any(r["kind"] == "H" and r["locator"].startswith(where) for r in rows), rows
        # The page shows the words as the paper prints them, and the line the draft opens with.
        shown = await h.client.post(
            f"/runs/{run_id}/tools/print_view",
            json={"texts": ["The enrolment data covered five splits."]},
            headers=h.headers,
        )
        view = shown.json()
        assert view["texts"] == ["The enrollment data covered 5 splits."], view
        # The record contradicts itself (a run above the ceiling it states): the line names it,
        # for the experiment to resolve.
        assert view["banner"].startswith("Draft — not checked"), view
        assert "1 critical issue: run t18 records" in view["banner"], view
        # The printed draft opens on the same line.
        assert files["paper.md"][1].decode().startswith(f"> **{view['banner']}**"), view
        # Paragraphs moved out of the plan's order are named, and nothing refuses the change.
        if len(results["paragraphs"]) > 1:
            moved = json.loads(json.dumps(results))
            moved["paragraphs"] = moved["paragraphs"][::-1]
            rows = await check(moved)
            assert any("out of its order" in r["note"] for r in rows), rows
    finally:
        await h.stop()


async def test_a_paper_moved_about_is_told_what_its_new_order_breaks(tmp_path):
    h = await _start(tmp_path, stop_after="draft")
    try:
        run_id = await _create(h, "auto")
        files = await _published(h, run_id)
        paper = json.loads(files["paper.json"][1])
        body = paper["sections"]
        ids = [s["section_id"] for s in body]

        async def order(sections):
            r = await h.client.post(
                f"/runs/{run_id}/tools/check_document",
                json={"sections": [], "paper": sections},
                headers=h.headers,
            )
            assert r.status_code == 200, r.text
            return r.json()["order"]

        # As written, the order holds.
        assert await order(body) == []
        # Results put before Methods: the venue's order is named, and nothing is refused.
        moved = [s for s in body if s["section_id"] != "results"]
        moved.insert(ids.index("methods"), next(s for s in body if s["section_id"] == "results"))
        rows = await order(moved)
        assert any(r["rule"] == "section-order" and r["kind"] == "H" for r in rows), rows
        # A Discussion paragraph moved into Results: the Discussion no longer makes its move, and
        # Results holds a paragraph that makes none of its own.
        again = json.loads(json.dumps(body))
        discussion = next(s for s in again if s["section_id"] == "discussion")
        results = next(s for s in again if s["section_id"] == "results")
        gone = next(
            p for p in discussion["paragraphs"] if p["paragraph_id"].startswith("discussion")
        )
        discussion["paragraphs"].remove(gone)
        results["paragraphs"].append(gone)
        rows = await order(again)
        assert any(r["rule"] == "moves" and r["section_id"] == "results" for r in rows), rows
        # A sentence that names a section by its number, once that number names another.
        intro = next(s for s in again if s["section_id"] == "introduction")
        last = intro["paragraphs"][-1]["sentences"][-1]
        n = ids.index("results") + 1
        last["text"] = f"Section {n} reports the results."
        rows = await order([*again[: n - 2], again[n - 1], again[n - 2], *again[n:]])
        assert any(r["rule"] == "roadmap" for r in rows), rows
        # An opener that answered the paragraph before it, once another stands there.
        lim = next(s for s in json.loads(json.dumps(body)) if s["section_id"] == "limitations")
        if len(lim["paragraphs"]) > 2:
            lim["paragraphs"][2]["sentences"][0]["text"] = (
                "However, " + lim["paragraphs"][2]["sentences"][0]["text"]
            )
            lim["paragraphs"].insert(0, lim["paragraphs"].pop(2))
            rows = await order([lim if s["section_id"] == "limitations" else s for s in body])
            assert any(r["rule"] == "opener" for r in rows), rows
        # A paragraph that builds to its point, moved to the middle of Results, where the story
        # neither opens, turns nor resolves: it must open with its point there.
        tree = json.loads(files["ManuscriptTree.json"][1])
        built = [
            p["paragraph_id"]
            for s in tree["sections"]
            for p in s["paragraphs"]
            if p["shape"] in ("LDR", "OCAR") and p["pattern"] != "PP12-W"
        ]
        assert built, "the run plans a paragraph that builds to its point"
        third = json.loads(json.dumps(body))
        home = next(s for s in third if built[0] in [p["paragraph_id"] for p in s["paragraphs"]])
        results = next(s for s in third if s["section_id"] == "results")
        para = next(p for p in home["paragraphs"] if p["paragraph_id"] == built[0])
        home["paragraphs"].remove(para)
        results["paragraphs"].insert(1, para)
        rows = await order(third)
        assert any(
            r["rule"] == "point-last" and r["kind"] == "H" and r["locator"] == built[0]
            for r in rows
        ), rows
    finally:
        await h.stop()


async def test_the_paper_is_read_whole_beside_its_title_and_both_are_verified_after(tmp_path):
    reads: list[tuple[str, tuple[str, ...]]] = []

    def found(task):
        reads.append((task["paper"], tuple(task["report_on"])))
        if task["paper"] != reads[0][0]:
            return []  # the second reading
        out = []
        for line in task["paper"].splitlines():
            m = re.match(r"<((results-\d+)\.s[2-9])> (\S+ \S+ \S+)", line)
            if m and m[2] in task["report_on"]:
                out.append(
                    {
                        "sentence_id": m[1],
                        "fault": "restates",
                        "words": m[3],
                        "why": "It says again what the paragraph said.",
                        "action": "cut",
                    }
                )
        return out

    script = Script(whole_findings=found)
    h = await _start(tmp_path, script, stop_after="draft")
    try:
        files = await _published(h, await _create(h, "auto"))
        calls = script.calls
        # The body is read whole while the title and abstract are written, at once and not one
        # after the other; what was mended in the body, and then the title and abstract, are
        # each verified after their last change.
        follows = [i for i, c in enumerate(calls) if c.endswith(":verify_follows")]
        whole_reads = [i for i, c in enumerate(calls) if c == "review:whole_read"]
        fronts = [i for i, c in enumerate(calls) if c.endswith(":front")]
        assert fronts and max(follows) > max(whole_reads + fronts)
        assert len([i for i in follows if i > min(whole_reads)]) > 1
        whole = json.loads(files["WholeRead.json"][1])
        assert whole["rounds"][0] and {r["done"] for r in whole["rounds"][0]} <= {
            "cut",
            "rewritten",
            "kept",
        }
        assert "cut" in {r["done"] for r in whole["rounds"][0]}
        # The first reading has one reader a section, each given the whole paper; the second saw
        # the paper as it stood after the first was acted on, and read only what it changed.
        first = [on for paper, on in reads if paper == reads[0][0]]
        second = [(paper, on) for paper, on in reads if paper != reads[0][0]]
        assert len(first) > 1 and all(len({p.rsplit("-", 1)[0] for p in on}) == 1 for on in first)
        changed = {
            r["paragraph_id"] for r in whole["rounds"][0] if r["done"] in ("cut", "rewritten")
        }
        assert len({paper for paper, _ in second}) == 1
        # with what the edit for the reader, made beside the first reading, changed elsewhere
        edited = {r["paragraph_id"] for r in whole["reader_edit"] if r["done"] == "edited"}
        again = {p for _, on in second for p in on}
        assert changed <= again and again - changed <= edited
        # The works the methods are taken from are cited in the paper and listed at its end.
        paper = json.loads(files["paper.json"][1])
        methods = " ".join(
            s["text"]
            for sec in paper["sections"]
            if sec["section_id"] == "methods"
            for p in sec["paragraphs"]
            for s in p["sentences"]
        )
        assert "[@pedregosa2011]" in methods and "[@efron1994]" in methods
        assert "Pedregosa" in files["Draft_1.md"][1].decode().split("## References")[1]
    finally:
        await h.stop()


async def test_a_gap_that_keeps_printing_a_value_the_ledger_lacks_is_blocked_and_the_run_goes_on(
    tmp_path,
):
    script = Script(gap_invents_mark=True)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        # A gap is written only from the literature cards.
        files = await _published(h, await _with_cards(h))
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        gap = next(s for s in registry if s["type"] == "gap")
        assert gap["status"] == "blocked" and "kemper-recall" in gap["blocked_reason"]
        assert "{{kemper-recall}}" not in gap["text"]
        # The writer was asked afresh, told what it could not mend, before the statement was held.
        asked = [t for t in script.tasks if t.get("kind") == "statements"]
        assert any("is not a ledger key" in " ".join(t.get("source_findings", [])) for t in asked)
    finally:
        await h.stop()


async def test_the_whole_plan_is_read_and_a_paragraph_that_adds_nothing_is_planned_again(tmp_path):
    rounds: list[list[dict]] = []

    def found(task):
        rounds.append(task["paragraphs"])
        if len(rounds) > 1:
            return []
        pid = next(
            p["paragraph_id"] for p in task["paragraphs"] if p["paragraph_id"] == "discussion-1"
        )
        return [
            {
                "paragraph_id": pid,
                "fault": "only_repeats_results",
                "other": None,
                "why": "Say what the result means for the question.",
            }
        ]

    script = Script(outline_findings=found)
    h = await _start(tmp_path, script, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        assert all(p["adds"] for p in rounds[0])
        told = [t for t in script.tasks if t.get("kind") == "contracts" and t.get("problems")]
        assert [t["section"]["section_id"] for t in told] == ["discussion"]
        assert "only_repeats_results" in told[0]["problems"][0] and told[0]["revise"]["paragraphs"]
        read = json.loads(files["OutlineRead.json"][1])
        assert read["rounds"][0]["planned_again"] == ["discussion"]
    finally:
        await h.stop()


REVIEW_TITLES = (
    "What the experiment handed over",
    "The study described and its evidence",
    "Every statement labelled",
    "The claims argued and drawn",
)


async def test_a_guided_run_reviews_each_group_of_stages_and_hands_a_note_on(tmp_path):
    script = Script()
    h = await _start(tmp_path, script, stage_reviews=True)
    note = "Look closely at the week-level robustness check before labelling."

    def decide(gate: dict) -> dict:
        prompt = gate["prompt"]
        if prompt.startswith(REVIEW_TITLES[1]):
            return {"action": "answer", "option_id": "other", "text": note}
        if prompt.startswith("The critics have spoken"):
            draft = json.loads(_artifacts(h)["DebateRecordDraft.json"][1])
            x = draft["exchanges"][-1]
            objections = [
                {
                    "claim_id": x["claim_id"],
                    "cq_id": x["cq_id"],
                    "text": "Another cohort of students may not show the same gain.",
                },
                {"claim_id": "NOPE", "cq_id": "x", "text": "Not a claim of this debate at all."},
            ]
            return {"action": "answer", "option_id": "add", "params": {"objections": objections}}
        if "no source states" in prompt:
            return {"action": "answer", "option_id": "endorse"}
        return _recommended(gate)

    try:
        seen = await _drive(h, await _create(h, "light"), decide)
        prompts = [g["prompt"].split("\n")[0] for g in seen]
        for title in REVIEW_TITLES:
            assert any(p.startswith(title) for p in prompts), title
        files = _artifacts(h)
        record = json.loads(files["StageReview_record.json"][1])
        assert record["note"] == note and record["handed_to"][0] == "axis"
        assert record["did"] and record["becomes"]
        # The note reaches the model steps after the review, and no step before it.
        labelled = [t for t in script.tasks if t["kind"] == "statements"]
        assert labelled[0]["researcher_notes"] == [{"after": "S01–S02", "note": note}]
        assert not any("researcher_notes" in t for t in script.tasks if t["kind"] == "data_report")
        # The researcher's objection is argued like a critic's; the bad one is refused with why.
        debate = json.loads(files["DebateRecord.json"][1])
        mine = [x for x in debate["exchanges"] if x["critic"] == "researcher"]
        assert len(mine) == 1 and mine[0]["reply"] and mine[0]["by"] == "judge"
        assert any("NOPE" in r for r in debate["refused_objections"])
        cards = json.loads(files["ToulminCards.json"][1])["cards"]
        assert all(c["endorsed"] for c in cards if c["reconstructed"])
    finally:
        await h.stop()


async def test_a_guided_run_stops_only_at_decisions_once_asked_to(tmp_path):
    h = await _start(tmp_path, stage_reviews=True)

    def decide(gate: dict) -> dict:
        if gate["prompt"].startswith(REVIEW_TITLES[0]):
            return {"action": "answer", "option_id": "fade"}
        return _recommended(gate)

    try:
        seen = await _drive(h, await _create(h, "light"), decide)
        prompts = [g["prompt"].split("\n")[0] for g in seen]
        assert sum(any(p.startswith(t) for t in REVIEW_TITLES) for p in prompts) == 1
    finally:
        await h.stop()


async def test_a_light_run_without_reviews_never_stops_for_one(tmp_path):
    h = await _start(tmp_path)
    try:
        seen = await _drive(h, await _create(h, "light"), _recommended)
        prompts = [g["prompt"].split("\n")[0] for g in seen]
        assert not any(p.startswith(t) for p in prompts for t in REVIEW_TITLES)
        assert not any(p.startswith("The critics have spoken") for p in prompts)
    finally:
        await h.stop()


async def test_a_writer_that_sends_only_what_it_worded_keeps_every_fixed_statement(tmp_path):
    from .support.author import Script

    script = Script(only_changed=True)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto", erp_bytes()))
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        fixed = [t for t in script.tasks if t["kind"] == "statements"][0]["fixed"]
        held = {s["statement_id"] for s in registry}
        assert {s["statement_id"] for s in fixed} <= held
    finally:
        await h.stop()


def test_calls_run_side_by_side_give_the_paper_calls_run_one_by_one_give(
    tmp_path_factory, monkeypatch
):
    # The independent calls of a step (the plans of the sections, the ways of writing one, the
    # critics, the verifier's passes and batches) run at once; each is given what it is given
    # one by one, and their answers are taken in the same order, so the run is the same.
    from .support import author

    def same(body: bytes) -> str:
        # The model double numbers its filler and plain sentences and picks its unsettled clauses
        # from counters, in the order it is called: those words are the double's, not the run's,
        # and are read as one.
        text = re.sub(r"Each step \([a-z]+\)", "Each step (n)", body.decode())
        text = PLAIN.sub("(plain)", text)
        for clause in UNSETTLED:
            text = text.replace(clause, "; (unsettled).")
        return text

    import logos_writing.parallel as parallel

    def one_of(words):
        return "(?:" + "|".join(map(re.escape, words)) + ")"

    PLAIN = re.compile(
        f"{one_of(author.SUBJECTS)} {one_of(author.PREDICATES + author.LATER_PREDICATES)}, [a-j]+ "
        f"{one_of(author.TAILS)}(?:, {one_of(author.FURTHER)})?",
        re.I,
    )
    pools = []

    class Counted(parallel.ThreadPoolExecutor):
        def __init__(self, max_workers):
            pools.append(max_workers)
            super().__init__(max_workers=max_workers)

    monkeypatch.setattr(parallel, "ThreadPoolExecutor", Counted)
    UNSETTLED = [author._UNSETTLED.__next__() for _ in range(6)]
    one, _ = _shared_run(tmp_path_factory, "one-by-one", parallel_calls=1)
    assert pools == []
    many, _ = _shared_run(tmp_path_factory, "side-by-side", parallel_calls=4)
    assert len(pools) > 10 and max(pools) == 4
    for name in (
        "StatementRegistry.json",
        "DebateRecord.json",
        "ManuscriptTree.json",
        "Draft_1.md",
        "VerifiedDraft.md",
        "Draft_2.md",
        "paper.md",
        # The reviewers' readings of the parts run at once, each part's two readings too.
        "ReviewerReports.json",
        "IssueBacklog.json",
    ):
        assert same(one[name][1]) == same(many[name][1]), name
