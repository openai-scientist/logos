"""A whole run written from a Writing Bank snapshot (logos spec 11): the venue's frame, and each
locked claim read against the bank's matrix at the lock."""

import json
from collections import Counter

import pytest
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts.writing_bank import PLATFORM_WRITING_BANK_FRAME

from .support.author import Script
from .support.data import case_dict, erp_bytes
from .test_bank_frame import frame_doc
from .test_engine import _published, _start

pytestmark = pytest.mark.slow


async def _create_with_frame(h, context_id: str, mode: str = "auto") -> str:
    erp = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
    snapshot = json.dumps(frame_doc(context_id)).encode()
    wbf = h.platform.add_input(PLATFORM_WRITING_BANK_FRAME, snapshot, "wbf-1")
    return await h.create(mode, inputs={"artifacts": [erp, wbf], "params": {"case": case_dict()}})


async def test_an_auto_run_from_a_snapshot_reads_each_locked_claim_against_the_matrix(tmp_path):
    script = Script()
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create_with_frame(h, "pt.neurips.empirical"))
        read = json.loads(files["BankClaims.json"][1])
        assert read["release"] == "2026.11.13" and read["discipline"] == "computer-science"
        assert [d["design"] for d in read["designs"]] == ["rd.benchmark-evaluation"]
        by = {c["statement_id"]: c for c in read["claims"]}
        assert read["open"] == [], read["open"]
        main = next(c for c in by.values() if c["role"] == "main")
        assert main["claim_type"] == {
            "value": "ct.predictive",
            "source": "code",
            "where": "protocol.specification.claim_kind",
            "reason": "the protocol's claim kind is predictive",
            "options": [],
        }
        for c in by.values():
            order = ["none", "suggest", "indicate", "show"]
            assert order.index(c["final_strength"]) <= order.index(c["logos_strength"])
            assert c["advisory"] is True
            proposed = [m for m in c["modifiers"] if m["source"] == "proposed"]
            assert {m["decided_by"] for m in proposed} <= {"agent"}
        assert "stage:bank_claims" in script.calls
        view = files["ClaimsToLock.md"][1].decode()
        assert "## Writing Bank: claim strength (release 2026.11.13" in view
        assert "Advice:" in view
        # The plan's convergence checks: nothing blocks this run's plan, and what logos's
        # decisions settle is told with why (Q-B16, Q-B18).
        checks = json.loads(files["BankChecks.json"][1])["convergence"]["checks"]
        assert not [c for c in checks if c["verdict"] == "block" and c["state"] == "found"]
        assert {c["check"] for c in checks} >= {"obligatory-moves", "limitations-discussed"}
        card = json.loads(files["Scorecard_P4.json"][1])
        assert any(r["rule"].startswith("bank-") for r in card["rows"])
        assert not [r for r in card["rows"] if r["rule"].startswith("bank-") and r["kind"] == "H"]
        # The writing reviewer reads the bank's rules of its part.
        reviews = [t for t in script.tasks if t["kind"] == "rubric" and t.get("bank")]
        assert reviews and all(t["reviewer"] == "writing" for t in reviews)
        assert all(t["bank"]["paper_rules"] for t in reviews)
        # The paragraph planner takes the paragraph and section rules, and the paper's plan rules.
        plans = [t for t in script.tasks if t["kind"] == "contracts"]
        assert plans and all(t["bank_plan"]["paper"] for t in plans)
        assert all(
            r["level"] in ("paragraph", "section") for t in plans for r in t["bank_plan"]["section"]
        )
    finally:
        await h.stop()


async def test_a_lowering_answer_a_second_reader_refuses_is_asked_again_then_left_open(tmp_path):
    """The reader who never wrote them reads each "yes" that lowers a claim; what it does not
    find borne out goes back once, and what the writer still says is left open, never taken."""
    script = Script(
        bank_yes=("mod.indirectness", "mod.small-sample"),
        bank_refused=("mod.indirectness",),
        bank_insists=True,
    )
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create_with_frame(h, "pt.neurips.empirical"))
        read = json.loads(files["BankClaims.json"][1])
        # Each claim is read on its own, by its writer and by a second reader; one whose "yes" is
        # refused goes back to its writer once, and never a second time.
        written = [t for t in script.tasks if t["kind"] == "bank_claims"]
        assert all(len(t["claims"]) == 1 for t in written)
        times = Counter(t["claims"][0]["statement_id"] for t in written)
        again = {
            t["claims"][0]["statement_id"]: t["reader_findings"]
            for t in written
            if t.get("reader_findings")
        }
        assert again and {sid for sid, n in times.items() if n > 1} == set(again)
        assert max(times.values()) == 2
        assert all("mod.indirectness" in f for told in again.values() for f in told)
        checked = script.calls.count("review:bank_claims_check")
        assert checked >= 2 * len(again)
        by = {c["statement_id"]: c for c in read["claims"]}
        for c in by.values():
            mods = {m["modifier"]: m for m in c["modifiers"]}
            if c["type"] == "finding":
                assert mods["mod.indirectness"]["source"] == "code"
                assert mods["mod.indirectness"]["applies"] is False
            else:
                assert "mod.indirectness" not in mods
        assert read["reader"] and all("mod.indirectness left open" in r for r in read["reader"])
        # The reader found the other "yes" borne out: it is taken.
        assert any(
            m["modifier"] == "mod.small-sample" and m["applies"]
            for c in by.values()
            for m in c["modifiers"]
        )
    finally:
        await h.stop()


async def test_a_writer_told_what_the_reader_found_answers_again_and_is_taken(tmp_path):
    script = Script(bank_yes=("mod.indirectness",), bank_refused=("mod.indirectness",))
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create_with_frame(h, "pt.neurips.empirical"))
        read = json.loads(files["BankClaims.json"][1])
        assert read["reader"] == [] and read["open"] == []
        mods = [
            m for c in read["claims"] for m in c["modifiers"] if m["modifier"] == "mod.indirectness"
        ]
        assert mods and not any(m["applies"] for m in mods)
    finally:
        await h.stop()


async def test_a_run_without_a_snapshot_asks_nothing_of_the_bank(tmp_path):
    script = Script()
    h = await _start(tmp_path, script)
    try:
        erp = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        run = await h.create("auto", inputs={"artifacts": [erp], "params": {"case": case_dict()}})
        files = await _published(h, run)
        assert "BankClaims.json" not in files
        assert not [c for c in script.calls if c.endswith(":bank_claims")]
    finally:
        await h.stop()


async def test_answers_that_name_no_field_leave_the_claims_open_and_the_run_goes_on(tmp_path):
    script = Script(bank_no_field=True)
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create_with_frame(h, "pt.nature.empirical"))
        read = json.loads(files["BankClaims.json"][1])
        assert read["open"], "no answer was taken, so the modifiers stay open"
        assert all(c["bank_strength"] is None for c in read["claims"])
        card = json.loads(files["Scorecard_P1.json"][1])
        row = next(r for r in card["rows"] if r["rule"] == "bank-claims-complete")
        assert row["kind"] == "M" and row["passed"] is False
    finally:
        await h.stop()


async def test_each_sentence_the_model_wrote_carries_its_bank_trace(tmp_path):
    script = Script()
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create_with_frame(h, "pt.nature.empirical"))
        trace = json.loads(files["BankTrace.json"][1])
        assert trace["release"] == "2026.11.13" and trace["bank_commit"]
        assert trace["paper_rules"] and trace["section_rules"]
        model = [t for t in trace["sentences"] if t["source"] == "model"]
        assert model and trace["untraced"] == []
        assert all(t["step"] and t["move"] for t in model)
        assert {t["section"] for t in trace["sentences"] if t["source"] == "record"} >= {"methods"}
        carried = [c for t in model for c in t["claims"]]
        assert carried and all(c["claim_type"]["value"] for c in carried)
        # Each section's writer was given its bank steps, and the paper's rules once.
        tasks = [t for t in script.tasks if t["kind"] == "section"]
        assert tasks and all(t["bank"]["release"] == "2026.11.13" for t in tasks)
        assert all(t["bank_paper"]["rules"] for t in tasks)
        fronts = [t for t in script.tasks if t["kind"] == "front"]
        assert fronts and all(t["bank_front"]["abstract"] for t in fronts)
    finally:
        await h.stop()


async def test_the_plan_chooses_the_venues_steps_and_the_trace_keeps_every_step(tmp_path):
    script = Script()
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create_with_frame(h, "pt.ieee-access.empirical"))
        trace = json.loads(files["BankTrace.json"][1])
        # Each planner was given the venue's steps of its section, with what the genre expects.
        plans = [t for t in script.tasks if t["kind"] == "contracts" and t.get("venue_steps")]
        assert plans and all(v["expectation"] for t in plans for v in t["venue_steps"])
        # Every step that is not obligatory has a choice and a reason, kept with the trace.
        assert trace["step_plan"]
        for sid, choices in trace["step_plan"].items():
            asked = next(t for t in plans if t["section"]["section_id"] == sid)["venue_steps"]
            open_steps = {v["step"] for v in asked if v["expectation"] != "obligatory"}
            assert {c["step"] for c in choices} == open_steps
            assert all(c["reason"] for c in choices)
        # The sentences code writes do the steps of their move.
        record = [t for t in trace["sentences"] if t["source"] == "record"]
        assert record and all(t["steps"] for t in record if t["section"] == "methods")
        # The abstract is written along the venue's moves, one step per sentence.
        fronts = [t for t in script.tasks if t["kind"] == "front"]
        assert fronts and all(t["abstract_moves"] for t in fronts)
        assert trace["abstract"] and all(a["step"] for a in trace["abstract"])
    finally:
        await h.stop()


async def test_a_threat_that_applies_with_no_check_is_a_limitation_and_the_critics_read_it(
    tmp_path,
):
    script = Script(threats_apply=("vt.confounding",))
    h = await _start(tmp_path, script)
    try:
        files = await _published(h, await _create_with_frame(h, "pt.ieee-access.empirical"))
        reads = [t for t in script.tasks if t["kind"] == "threat_read"]
        assert "vt.confounding" in {x["id"] for t in reads for x in t["threats"]}
        registry = json.loads(files["StatementRegistry.json"][1])["statements"]
        assert "LIM-threat-confounding" in {s["statement_id"] for s in registry}
        critics = [t for t in script.tasks if t.get("threats") and t["kind"] != "threat_read"]
        given = [x for t in critics for x in t["threats"] if x.get("threat") == "vt.confounding"]
        assert given and given[0]["applies"] == "yes"
    finally:
        await h.stop()
