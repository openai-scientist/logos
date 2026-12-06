"""The closing report: claims are checked against stored records and cards."""

import tempfile
from pathlib import Path

import pytest

from logos_oversight.deliberation import DeliberationError, deliberate
from logos_oversight.tools import Session
from logos_oversight.workspace import Workspace
from tests.helpers import (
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
)

ABSTRACT = "We find that misleading passages\nraise the error of small models by 6 points."


async def _run(req, pi_replies, artifacts):
    with tempfile.TemporaryDirectory() as folder:
        platform, web = FakePlatform(artifacts), FakeWeb()
        meter = job_meter(req.token_budget)
        session = Session(
            req=req,
            ws=Workspace(req.artifacts, KEY, transport=platform.transport),
            meter=meter,
            transport=web.transport,
            folder=Path(folder),
        )
        lead = ScriptedLLM(pi_replies, role="lead", meter=meter)
        return await deliberate(req, session, lead=lead), lead


def _row(record_id, *, role="primary", grade="B", verdict="supported", hypotheses=("H1",), n=1):
    return {
        "record_id": record_id,
        "analysis_id": record_id.split("/")[1],
        "round": n,
        "hypothesis_ids": list(hypotheses),
        "role": role,
        "verdict": verdict,
        "grade": grade,
        "confirmatory": role == "primary",
        "deviations": [],
    }


def _doc(engine_run_id, rows, attempts=()):
    return {
        "schema": "evidence.records/v1",
        "engine_run_id": engine_run_id,
        "records": rows,
        "attempts": list(attempts),
    }


CARDS = {"cards": [{"card_id": "K1", "abstract": ABSTRACT, "quotes": {}}]}


def _close(*docs, cards=False, handoffs=()):
    """A close request listing each records document (later ones are newer), the cards and the
    hand-off objects given as (artifact id, schema, document)."""
    artifacts, blobs = [], {}
    for artifact_id, schema, doc in handoffs:
        content = blob(doc)
        artifacts.append(ref(artifact_id, content, schema=schema, role="primary"))
        blobs[artifact_id] = content
    for i, doc in enumerate(docs, 1):
        content = blob(doc)
        each = ref(f"e{i}", content, schema="evidence.records/v1", role="primary", version=i)
        each["stage_key"] = "execution"
        artifacts.append(each)
        blobs[f"e{i}"] = content
    if cards:
        content = blob(CARDS)
        artifacts.append(ref("h1", content, schema="hypothesis.evidence/v1", role="other"))
        blobs["h1"] = content
    req = request(kind="close", allowed=[{"action": "report"}], artifacts=artifacts)
    situation = req.situation.model_copy(update={"stage_key": "execution"})
    return req.model_copy(update={"situation": situation}), blobs


def _report(claims, note="The run is closed."):
    return decision("report", note=note, claims=claims)


def _result(claim_id, *record_ids, kind="empirical"):
    sources = [{"kind": "result", "id": i} for i in record_ids]
    return {"claim_id": claim_id, "text": f"{claim_id} holds.", "kind": kind, "sources": sources}


async def _refused(req, blobs, bad, good):
    result, lead = await _run(req, [call("decide", **bad), call("decide", **good)], blobs)
    return result, lead.observations()[0]


async def test_an_unknown_record_is_refused():
    req, blobs = _close(_doc("e1", [_row("e1/X1")]))
    result, seen = await _refused(
        req, blobs, _report([_result("C1", "e1/NOPE")]), _report([_result("C1", "e1/X1")])
    )
    assert "claim C1 cites an unknown record e1/NOPE" in seen
    assert result.report.claims[0].status == "sourced"


async def test_a_primary_record_nobody_cites_is_refused():
    req, blobs = _close(_doc("e1", [_row("e1/X1"), _row("e1/X2"), _row("e1/X3", role="secondary")]))
    _, seen = await _refused(
        req,
        blobs,
        _report([_result("C1", "e1/X1")]),
        _report([_result("C1", "e1/X1"), _result("C2", "e1/X2")]),
    )
    assert "make a claim about every primary result; missing ['e1/X2']" in seen


def _literature(quote, card="K1"):
    source = {"kind": "ref", "id": card, "quote": quote}
    return {
        "claim_id": "L1",
        "text": "Prior work agrees.",
        "kind": "literature",
        "sources": [source],
    }


async def test_a_quote_that_is_not_in_the_abstract_is_refused():
    req, blobs = _close(cards=True)
    _, seen = await _refused(
        req,
        blobs,
        _report([_literature("large models are unaffected")]),
        _report([_literature("error of small models")]),
    )
    assert "claim L1: the quote is not in the abstract of K1" in seen


async def test_an_empirical_claim_without_a_result_is_refused():
    req, blobs = _close(_doc("e1", [_row("e1/X1")]))
    bare = {"claim_id": "C1", "text": "It works.", "kind": "empirical", "sources": []}
    _, seen = await _refused(req, blobs, _report([bare]), _report([_result("C1", "e1/X1")]))
    assert "empirical claim C1 must cite a result:<record_id>" in seen


async def test_the_grade_is_the_weakest_cited_grade_and_the_model_cannot_set_it():
    rows = [_row("e1/X1", grade="A"), _row("e1/X2", grade="C"), _row("e1/X3", grade="B")]
    req, blobs = _close(_doc("e1", rows))
    claim = _result("C1", "e1/X1", "e1/X2", "e1/X3") | {"grade": "A", "status": "unsourced"}
    single = _result("C2", "e1/X1") | {"grade": "D"}
    result, _ = await _run(req, [call("decide", **_report([claim, single]))], blobs)
    assert [(c.grade, c.status) for c in result.report.claims] == [
        ("C", "sourced"),
        ("A", "sourced"),
    ]


async def test_a_claim_carries_the_e_product_of_its_claim_key_across_rounds():
    first = _row("e1/X1") | {
        "claim_key": "a|b|up",
        "e_value": 8.0,
        "evidence_rows": "confirmatory:d1",
    }
    second = _row("e2/X1") | {
        "claim_key": "a|b|up",
        "e_value": 3.0,
        "evidence_rows": "confirmatory:d2",
    }
    req, blobs = _close(_doc("e1", [first]), _doc("e2", [second]))
    result, _ = await _run(req, [call("decide", **_report([_result("C1", "e2/X1")]))], blobs)
    claim = result.report.claims[0]
    assert (claim.e_product, claim.promoted) == (24.0, True)


async def test_an_unreadable_earlier_records_artifact_leaves_no_claim_promoted():
    first = _row("e1/X1") | {"claim_key": "a|b|up", "e_value": 8.0, "evidence_rows": "reserve:d1"}
    second = _row("e2/X1") | {
        "claim_key": "a|b|up",
        "e_value": 9.0,
        "evidence_rows": "confirmatory:d2",
    }
    req, blobs = _close(_doc("e1", [first]), _doc("e2", [second]))
    cite = [call("decide", **_report([_result("C1", "e2/X1")]))]
    readable, _ = await _run(req, cite, blobs)
    assert (readable.report.claims[0].e_product, readable.report.claims[0].promoted) == (72.0, True)
    del blobs["e1"]  # the first run may own rows this one used; its records cannot be read
    result, _ = await _run(req, cite, blobs)
    claim = result.report.claims[0]
    assert (claim.e_product, claim.promoted) == (None, False)


async def test_the_counts_come_from_the_latest_records():
    rows = [
        _row("e1/X1", hypotheses=("H1",)),
        _row("e1/X2", role="secondary", verdict="not_tested", hypotheses=("H1", "H2")),
        _row("e1/X3", role="secondary", verdict="not_tested", hypotheses=("H2",)),
    ]
    attempts = [
        {"status": "done"},
        {"status": "failed"},
        {"status": "failed"},
        {"status": "abandoned"},
    ]
    req, blobs = _close(_doc("e1", rows, attempts))
    result, _ = await _run(req, [call("decide", **_report([_result("C1", "e1/X1")]))], blobs)
    report = result.report
    assert {(a.hypothesis_id, a.analyses, a.not_tested) for a in report.attempts} == {
        ("H1", 2, 1),
        ("H2", 2, 2),
    }
    assert (report.job_attempts, report.failed_job_attempts) == (4, 2)
    assert [r.record_id for r in report.records] == ["e1/X1", "e1/X2", "e1/X3"]


def _sources(included, open_orders=("famsup", "schoolsup")):
    plan = {
        "id": "plan",
        "version": 1,
        "hypotheses": [
            {"id": "H1", "exposure": ["famsup"], "outcome": ["G3"], "covariates": ["Fedu", "sex"]}
        ],
        "robustness": {"H1": {"timing_unconfirmed": list(open_orders)}},
    }
    literature = {"id": "lit", "version": 1, "prisma_flow": {"included": included}}
    return (
        ("pl", "experiment_design.plan/v1", plan),
        ("lb", "hypothesis.literature_base/v1", literature),
    )


@pytest.mark.parametrize(
    ("included", "note", "refused"),
    [
        (0, "A literature-informed hypothesis was tested.", True),
        (2, "A literature-informed hypothesis was tested.", False),
        (0, "The order of Fedu is unconfirmed.", True),
        (0, "The order of famsup is unconfirmed.", False),
    ],
)
async def test_a_close_note_that_the_records_contradict_is_refused(included, note, refused):
    req, blobs = _close(_doc("e1", [_row("e1/X1")]), handoffs=_sources(included))
    good = _report([_result("C1", "e1/X1")], note="The run is closed.")
    bad = _report([_result("C1", "e1/X1")], note=note)
    result, _ = await _run(req, [call("decide", **bad), call("decide", **good)], blobs)
    # the published note is the refused draft only when the records allow it
    assert (note in result.report.text) is not refused
    assert result.report.summary_available
    assert (result.report.literature_included, result.report.open_orders) == (
        included,
        ["famsup", "schoolsup"],
    )


async def test_a_note_that_keeps_failing_the_source_check_is_dropped_and_the_close_completes():
    req, blobs = _close(_doc("e1", [_row("e1/X1")]), handoffs=_sources(0))
    bad = _report([_result("C1", "e1/X1")], note="A literature-based hypothesis was tested.")
    result, _ = await _run(req, [call("decide", **bad)] * 3, blobs)
    assert result.status == "decided"
    assert (result.report.summary_available, result.report.text) == (False, "")
    assert result.report.literature_included == 0
    assert [c.claim_id for c in result.report.claims] == ["C1"]


async def test_an_unreadable_records_artifact_fails_the_close_instead_of_reporting_zero_attempts():
    req, blobs = _close(_doc("e1", [_row("e1/X1")]))
    del blobs["e1"]  # the Platform no longer serves it
    claim = {"claim_id": "I1", "text": "Nothing could be read.", "kind": "interpretation"}
    with pytest.raises(DeliberationError) as error:
        await _run(req, [call("decide", **_report([claim]))], blobs)
    assert error.value.code == "report_failed"
