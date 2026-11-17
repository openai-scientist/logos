"""The PI on the harness core: proposals are checked against computed facts, refusals reach the
agent and the journal, and a replay of recorded replies gives the same decision."""

import json

import pytest
from logos_contract.actions import Level
from logos_contract.artifacts import ClaimView, ProjectRecordView, ProjectViews
from logos_contract.handoff import DatasetSnapshot, EvidenceBundle, NextStepKind
from logos_engine import AskOption

from logos_oversight.deliberation import deliberate
from logos_oversight.harness import PI_ACTIONS, PiHarness
from logos_oversight.host import ConsultationHost, PiCannotAsk
from logos_oversight.tools import Session
from logos_oversight.workspace import Workspace
from tests.helpers import (
    FINDINGS_BLOCKED,
    KEY,
    FakePlatform,
    FakeWeb,
    ScriptedLLM,
    blob,
    call,
    decision,
    job_meter,
    ref,
    request,
    say,
)

SUPPORTED = "remote_work|job_satisfaction|>0"
WEAK = "remote_work|burnout|<0"
RECORD = "rec-1"
NO_FINDINGS = say(json.dumps({"findings": []}))


def _views():
    return ProjectViews(
        run_id="run-1",
        claims=[
            ClaimView(claim_key=SUPPORTED, status="supported", tests=1),
            ClaimView(claim_key=WEAK, status="not_supported", tests=1),
        ],
        records=[ProjectRecordView(record_id=RECORD, kind="test", run_id="run-0", recorded_at="t")],
    )


def _snapshot(validation: str | None):
    sources = [{"id": "primary", "role": "primary", "sha256": "a" * 64}]
    if validation:
        sources.append({"id": "validation", "role": "validation", "sha256": validation})
    return DatasetSnapshot(id="d1", version=1, fitness="fit", sources=sources)


def _world(
    *, validation="b" * 64, step=NextStepKind.write_paper, review=False, records=None, **overrides
):
    """A stage outcome of the execution stage with a views file, a bundle and a snapshot."""
    parts = {
        "v1": (
            "platform.project_views/v1",
            "other",
            _views().model_dump(mode="json", by_alias=True),
        ),
        "b1": (
            "execution.bundle/v1",
            "primary",
            EvidenceBundle(id="b1", version=1, next_step=step).model_dump(mode="json"),
        ),
        "d1": ("dataset.snapshot/v1", "input", _snapshot(validation).model_dump(mode="json")),
    }
    if records:
        parts["e1"] = ("evidence.records/v1", "other", {"records": records})
    if review:
        parts["r1"] = ("review.findings/v1", "review", FINDINGS_BLOCKED)
    contents = {name: blob(doc) for name, (_, _, doc) in parts.items()}
    refs = [ref(n, contents[n], schema=s, role=r) for n, (s, r, _) in parts.items()]
    allowed = [{"action": "accept"}]
    req = request(artifacts=refs, allowed=allowed, **overrides)
    return req, contents


def _accept(**fields):
    return decision("accept", **fields)


async def _run(req, replies, artifacts, folder, *, lead=None):
    platform = FakePlatform(artifacts)
    meter = job_meter(req.token_budget)
    session = Session(
        req=req,
        ws=Workspace(req.artifacts, KEY, transport=platform.transport),
        meter=meter,
        transport=FakeWeb().transport,
        folder=folder,
    )
    lead = lead or ScriptedLLM(replies, role="lead", meter=meter)
    return await deliberate(req, session, lead=lead), lead, session


def _propose(keys=(SUPPORTED,), step="write_paper", **fields):
    return call("propose_next_step", claim_keys=list(keys), next_step=step, **fields)


async def test_replicate_for_a_claim_with_no_supported_verdict_is_refused_and_journaled(tmp_path):
    req, contents = _world()
    replies = [
        _propose([WEAK], "replicate", reason="Try again."),
        _propose([SUPPORTED], "replicate", reason="Replicate on the validation source."),
        NO_FINDINGS,
        call("decide", **_accept()),
    ]
    result, lead, session = await _run(req, replies, contents, tmp_path)
    refusal = lead.observations()[0]
    assert "replicate needs a claim with a supported verdict" in refusal
    assert result.proposal.next_step is NextStepKind.replicate
    entries = session.harness.entries()
    assert [(e.action, e.outcome.value) for e in entries[:2]] == [
        ("oversight.propose_next_step", "refused"),
        ("oversight.propose_next_step", "done"),
    ]
    assert "supported verdict" in entries[0].reason
    saved = json.loads((tmp_path / "harness.state.json").read_text(encoding="utf-8"))
    assert saved["entries"][0]["outcome"] == "refused"
    events = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert "oversight.action" in events


async def test_replicate_needs_an_independent_snapshot_too(tmp_path):
    req, contents = _world(validation=None)
    replies = [
        _propose([SUPPORTED], "replicate", reason="Replicate it."),
        _propose([SUPPORTED], "write_paper", reason="Nothing independent exists."),
        NO_FINDINGS,
        call("decide", **_accept()),
    ]
    _, lead, _ = await _run(req, replies, contents, tmp_path)
    assert "needs an independent snapshot" in lead.observations()[0]


async def test_a_validation_source_with_the_main_files_hash_is_not_independent(tmp_path):
    req, contents = _world(validation="a" * 64)
    replies = [
        _propose([SUPPORTED], "replicate", reason="Replicate it."),
        _propose([SUPPORTED], "write_paper", reason="The same file."),
        NO_FINDINGS,
        call("decide", **_accept()),
    ]
    _, lead, _ = await _run(req, replies, contents, tmp_path)
    assert "needs an independent snapshot" in lead.observations()[0]


async def test_an_open_blocking_gap_must_be_a_known_risk_and_reaches_the_handoff(tmp_path):
    req, contents = _world(review=True)
    risk = "F2: leakage on H1; the next stage checks the split before it fits."
    replies = [
        _propose(known_risks=[]),
        NO_FINDINGS,
        call("decide", **_accept(handoff=[risk])),
        _propose(known_risks=[risk]),
        NO_FINDINGS,
        call("decide", **_accept(handoff=["F2: the split is checked first."])),
    ]
    result, lead, session = await _run(req, replies, contents, tmp_path)
    assert "open blocking findings ['F2'] are not listed in `known_risks`" in lead.observations()[1]
    assert result.proposal.known_risks == [risk]
    assert risk in result.handoff
    assert session.facts.blocking_gaps == ("F2",)


async def test_a_note_with_a_digit_outside_a_token_is_refused(tmp_path):
    req, contents = _world()
    token = "{{claim:" + SUPPORTED + "}}"
    replies = [
        call("write_note", kind="lesson", text="The effect was 0.4 in the sample."),
        call("write_note", kind="lesson", text="See {{record:missing}} for the dead end."),
        call(
            "write_note", kind="lesson", text=f"The claim {token} and {{{{record:{RECORD}}}}} fit."
        ),
        _propose(),
        NO_FINDINGS,
        call("decide", **(_accept() | {"notebook": []})),
    ]
    result, lead, _ = await _run(req, replies, contents, tmp_path)
    seen = lead.observations()
    assert "digit outside a reference" in seen[0]
    assert "do not exist" in seen[1]
    assert seen[2] == "noted"  # positive control: the same validator passes a clean note
    assert [n.text for n in result.notebook][0].startswith("The claim {{claim:")


def test_no_action_of_the_pi_asks_the_researcher():
    harness = PiHarness.__new__(PiHarness)
    assert {harness.level(action) for action in PI_ACTIONS} == {Level.auto}
    assert {a.name for a in PI_ACTIONS} == {
        "oversight.propose_next_step",
        "oversight.write_note",
        "oversight.read_views",
        "oversight.decide",
        "oversight.rank_next_research",
    }


async def test_the_host_opens_no_gate_and_only_emits_its_own_events(tmp_path):
    host = ConsultationHost(tmp_path)
    with pytest.raises(PiCannotAsk):
        await host.ask_async(
            "Allow it?", [AskOption(id="approve", label="Approve")], "approve", "x"
        )
    with pytest.raises(ValueError, match="oversight"):
        host.emit("execution.action", {})
    host.emit("oversight.action", {"a": 1}, "summary")
    line = json.loads((tmp_path / "events.jsonl").read_text(encoding="utf-8"))
    assert line["type"] == "oversight.action"
