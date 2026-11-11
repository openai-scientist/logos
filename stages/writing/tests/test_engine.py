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
from .support.data import FakeSources, case_dict, erp_bytes

pytestmark = pytest.mark.slow

STAGE_ARTIFACTS = [
    "IntakeChecks.json",
    "IntakeIssues.json",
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


async def test_auto_runs_all_seventeen_stages_and_every_value_and_citation_traces(tmp_path):
    h = await _start(tmp_path)
    try:
        files = await _published(h, await _create(h, "auto"))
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
        assert any(e["action"] == "approve" for e in manifest["ledger"])
        # No literature cards reached the run: the authors write what prior studies report, and
        # the sources the run could not read are listed for them, never cited.
        assert "Candidate sources (verified to exist, content not checked)" in issues
        paper = files["paper.md"][1].decode()
        assert "[[To be completed by the authors: what prior studies report on" in paper
        assert "[[To be completed by the authors: comparison with prior studies on" in paper
        # A ceiling a run passes bounds nothing, so the paper says nothing about it.
        registry = {
            s["statement_id"]: s
            for s in json.loads(files["StatementRegistry.json"][1])["statements"]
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
        assert paper.startswith("> **Draft — not ready for submission: ")
        assert "The authors have not yet approved the final text." in paper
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
    finally:
        await h.stop()


async def test_the_data_report_sets_the_ceiling_from_the_frame(tmp_path):
    h = await _start(tmp_path)
    try:
        files = await _published(h, await _create(h, "auto"))
        report = json.loads(files["DataReport.json"][1])
        assert report["profile"]["groups"] == "course"
        assert report["profile"]["uncertainty"] == "group"
        rules = {r["code"] for r in report["rules"]}
        assert {"groups-checked", "deviation"} <= rules
        # The record states the shared courses itself, with its course-level check: the
        # paper says that limit once, in the record's words.
        said = {
            s["statement_id"] for s in json.loads(files["StatementRegistry.json"][1])["statements"]
        }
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
    finally:
        await h.stop()


async def test_the_debate_answers_from_the_record_what_the_record_answers(tmp_path):
    h = await _start(tmp_path)
    try:
        files = await _published(h, await _create(h, "auto"))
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
        assert (
            exchanges["F2.power"]["qualifier"] == "differences up to {{A2.hi}} cannot be ruled out"
        )
        labels = json.loads(files["EvaluationLabels.json"][1])
        assert {r["statement_id"]: r["strength"] for r in labels["labels"]}["F1"] == "indicate"
        assert {r["statement_id"]: r["strength"] for r in labels["labels"]}["C1"] == "suggest"
        blocked = {d["statement_id"]: d["why"] for d in labels["not_written"]}
        assert "one site" in blocked["C2"]  # a claim beyond the one polytechnic is never written
    finally:
        await h.stop()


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
        assert [c["sentence_id"] for c in delta["record"]] == ["methods-1.s1"]  # kept as written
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
    h = await _start(tmp_path)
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
        assert any(p.startswith("A5 was not in the plan") for p in prompts)
        reviews = [g for g in seen if g["kind"] == "artifact_review"]
        assert [g["step_key"] for g in reviews] == ["evaluate", "signoff"]
        assert "Still open besides your signature" in reviews[-1]["prompt"]
        files = _artifacts(h)
        paper = files["paper.md"][1].decode()
        assert "The researcher reviewed and locked the claims on " in paper
        assert "The authors approved the final text on " in paper
        report = json.loads(files["verification.json"][1])
        signature = next(g for g in report["gates"] if g["gate"] == "signature")
        assert signature["status"] == "passed"
        assert report["status"] == "draft"  # the declarations are still to complete
        ledger = json.loads(files["ApprovalLedger.json"][1])
        assert [g["gate"] for g in ledger["gates"] if g["gate"].startswith("G")] == ["G1", "G3"]
        assert all(g["actor"] == "user" and g["at"] for g in ledger["gates"])
        # The story and the sections are checkpoints the researcher approves in the run.
        assert any(p.startswith("Which story should the paper tell?") for p in prompts)
        approved = {g["gate"] for g in ledger["gates"] if g["action"] == "approve"}
        assert {"P2", "P3", "P4", "P5"} <= approved
        # Each section is the researcher's to keep; a writing that breaks a hard rule is taken
        # but not approved, so the paper cannot be ready on it.
        decided = {g["gate"]: g["action"] for g in ledger["gates"] if g.get("by") == "researcher"}
        sections = {f"S:{x}" for x in ("results", "discussion", "introduction", "front")}
        assert sections <= set(decided)
        assert {decided[k] for k in sections} <= {"approve", "take"}
        state = json.loads(files["GateState.json"][1])
        assert all(state[k]["status"] == "approved" for k in ("P1", "P2", "P3", "P4", "P5"))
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
        assert "### Decisions not applied" in lock
        # The decisions correctness overrode are listed with the rule that won.
        issues = files["OpenIssues.md"][1].decode()
        assert "## Rule conflicts settled" in issues
        assert "correctness wins: reason:F1: the record states it" in issues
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


async def test_the_verifier_checks_every_model_sentence_and_rejects_every_planted_one(tmp_path):
    h = await _start(tmp_path)
    try:
        files = await _published(h, await _create(h, "auto"))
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
        assert body and all(r["check"] == "entailed" for r in body)
        assert all(r["check"] == "code" for r in rows if r["section"] == "methods")
    finally:
        await h.stop()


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
    script = Script(unsupported=("The analysis gives {{A1}}",))
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        assert script.calls.count("stage:fix_sentences") == 1  # one call for the whole batch
        paper = files["paper.md"][1].decode()
        assert "The study reports" in paper
        report = json.loads(files["VerifierReport.json"][1])
        assert not [c for c in report["checks"].values() if c["check"] == "failed"]
    finally:
        await h.stop()


async def test_a_rewrite_that_still_prints_a_new_value_after_its_last_try_is_not_taken(tmp_path):
    script = Script(unsupported=("The analysis gives {{A1}}",), fix_adds=" ({{A2}})")
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        assert script.calls.count("stage:fix_sentences") >= 2  # asked again in the next attempt
        assert "The study reports" not in files["paper.md"][1].decode()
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
        assert agents["data-report"] == "Data Steward" and agents["toulmin"] == "Graph Builder"
        assert agents["contracts-introduction"] == "Planner" and agents["approve"] is None
        assert labels["contracts-introduction"] == "Paragraph plan: Introduction"
        steps = {e.step_key for e in h.platform.of_type("run.step_changed")}
        assert "contracts" in steps and not any(s.startswith("draft") for s in steps)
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


async def test_the_debate_goes_up_as_each_agent_speaks(tmp_path):
    h = await _start(tmp_path, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        final = json.loads(files["DebateRecord.json"][1])
        drafts = _drafts(h, "DebateRecordDraft.json")
        assert [m.version for m, _ in drafts] == list(range(1, len(drafts) + 1))
        assert not any(m.primary or d["done"] for m, d in drafts)
        # What the record settles goes up first; then each call, once it is done, before the
        # next one starts.
        calls = ("critic-", "reply-", "judge-")
        seen = _calls_and_drafts(h, calls, "writing.debate_record_draft/v1")
        done = [x.removeprefix("done ") for x in seen if x.startswith("done ")]
        assert [d["through"] for _, d in drafts] == ["record", *done]
        assert seen == ["draft"] + [x for c in done for x in (f"started {c}", f"done {c}", "draft")]
        assert [d["round"] for _, d in drafts] == [
            int(t.split("-")[1]) if t.startswith(("reply-", "judge-")) else 0
            for t in ["record", *done]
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
            d["through"]: next(
                x for x in d["exchanges"] if x["exchange_id"] == argued["exchange_id"]
            )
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
    finally:
        await h.stop()


async def test_the_story_and_its_options_go_up_as_each_is_planned(tmp_path):
    h = await _start(tmp_path, Script(story_options=True), stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        plan = json.loads(files["StoryPlan.json"][1])
        drafts = _drafts(h, "StoryPlanDraft.json")
        assert [m.version for m, _ in drafts] == list(range(1, len(drafts) + 1))
        seen = _calls_and_drafts(h, ("story",), "writing.story_plan_draft/v1")
        done = [x.removeprefix("done ") for x in seen if x.startswith("done ")]
        assert done == ["story", "story-option-1", "story-option-2"]
        assert [d["through"] for _, d in drafts] == done
        assert seen == [x for c in done for x in (f"started {c}", f"done {c}", "draft")]
        # The story as StoryPlan.json holds it, with each option beside it in the same shape.
        assert [sorted(d["options"]) for _, d in drafts] == [[], ["A"], ["A", "B"]]
        last = drafts[-1][1]
        assert set(last) == set(plan) | {"options", "through", "done"}
        assert not last["done"]
        assert all(set(o) == set(plan) | {"label"} for o in last["options"].values())
        assert last["options"]["A"]["key_terms"] == plan["key_terms"][::-1]
    finally:
        await h.stop()


async def test_the_paragraph_plan_goes_up_section_by_section_before_it_is_checked(tmp_path):
    h = await _start(tmp_path, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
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
        assert set(first["paragraphs"][0]["sentences"][0]) == set(
            mine["paragraphs"][0]["sentences"][0]
        )
        # Each draft goes up once its section's model call is done, before the next one starts.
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
        assert seen == [x for call in calls for x in (f"started {call}", f"done {call}", "draft")]
    finally:
        await h.stop()


async def test_the_limitations_take_one_paragraph_per_threat_ordered_by_the_main_point(tmp_path):
    h = await _start(tmp_path, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        tree = json.loads(files["ManuscriptTree.json"][1])
        limits = next(s for s in tree["sections"] if s["template"] == "limitations")
        told = [
            (p["slot"], {x for s in p["sentences"] for x in s["statements"]})
            for p in limits["paragraphs"]
        ]
        slots = [slot for slot, _ in told]
        # The scope of every claim first, the questions the plan put off last.
        assert slots[0] == "limit scope" and slots[-1] == "limit deferred", slots
        assert slots.index("limit independence") < slots.index("limit deviation")
        together = {slot: said for slot, said in told}
        assert {"LIM-independence", "LIM-independence-A3"} <= together["limit independence"]
        assert {"LIM-H3", "LIM-H5", "LIM-H6"} <= together["limit deferred"]
        assert len(slots) == len(set(slots))
    finally:
        await h.stop()


async def test_the_model_s_intended_use_bounds_the_implication_in_the_discussion(tmp_path):
    h = await _start(tmp_path, stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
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
    finally:
        await h.stop()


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
    script = Script()
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create(h, "auto"))
        tree = json.loads(files["ManuscriptTree.json"][1])
        planned = [p for s in tree["sections"] for p in s["paragraphs"] if p["state"] == "planned"]
        assert planned and all(p["key_term"] for p in planned)
        p5 = json.loads(files["Scorecard_P5.json"][1])
        link = next(r for r in p5["rows"] if r["rule"] == "link-in")
        assert link["passed"] and link["threshold"] is None and link["measure"] is not None
        written = [t for t in script.tasks if t["kind"] == "section"]
        assert written and all(t["threads"] for t in written)
        for t in written:
            ids = {c["paragraph_id"] for c in t["contracts"]}
            assert set(t["threads"]) <= ids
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


async def test_a_statement_prints_a_verdict_by_its_mark_never_typed(tmp_path):
    h = await _start(tmp_path, Script(conclusion_verdict=True), stop_after="contracts")
    try:
        files = await _published(h, await _create(h, "auto"))
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        c1 = next(s for s in registry if s["statement_id"] == "C1")
        assert "{{H1.verdict}}" in c1["text"] and "was supported" not in c1["text"]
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


def test_a_writing_run_may_use_more_tokens_than_the_engines_common_default(tmp_path):
    settings = build_spec(tmp_path / "runs").parse_settings({})
    assert settings.stage_max_tokens == 20_000_000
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
