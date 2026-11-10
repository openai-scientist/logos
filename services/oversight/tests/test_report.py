"""The closing report: claims are checked against stored records and cards."""

import tempfile
from pathlib import Path

import pytest
from logos_contract import ResearchProposal

from logos_oversight.deliberation import DeliberationError, deliberate, prompt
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


def _close(*docs, cards=False):
    """A close request listing each records document (later ones are newer) and the cards."""
    artifacts, blobs = [], {}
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


async def test_a_run_without_records_closes_with_no_claims():
    req, blobs = _close()
    result, _ = await _run(req, [call("decide", **_report([]))], blobs)
    assert result.report.claims == []
    assert result.report.records == []
    assert result.report.text == "The run is closed."
    assert result.report.platform_run_id == "run-1"


async def test_an_unknown_record_is_refused():
    req, blobs = _close(_doc("e1", [_row("e1/X1")]))
    result, seen = await _refused(
        req, blobs, _report([_result("C1", "e1/NOPE")]), _report([_result("C1", "e1/X1")])
    )
    assert "claim C1 cites an unknown record e1/NOPE" in seen
    assert result.report.claims[0].status == "sourced"


async def test_a_record_of_an_earlier_round_is_valid_but_only_the_latest_primaries_must_be_cited():
    old = _doc("e1", [_row("e1/OLD", n=1)])
    new = _doc("e2", [_row("e2/NEW", n=2)])
    req, blobs = _close(old, new)
    claims = [_result("C1", "e1/OLD", "e2/NEW")]
    result, _ = await _run(req, [call("decide", **_report(claims))], blobs)
    assert [r.record_id for r in result.report.records] == ["e2/NEW"]

    only_old = _report([_result("C1", "e1/OLD")])
    both = _report(claims)
    _, seen = await _refused(req, blobs, only_old, both)
    assert "missing ['e2/NEW']" in seen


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


async def test_a_quote_that_differs_in_whitespace_and_case_still_matches():
    req, blobs = _close(cards=True)
    quote = "MISLEADING passages raise   the error of small models"
    result, _ = await _run(req, [call("decide", **_report([_literature(quote)]))], blobs)
    assert result.report.claims[0].status == "sourced"
    assert result.report.claims[0].grade is None


async def test_a_quote_that_is_not_in_the_abstract_is_refused():
    req, blobs = _close(cards=True)
    _, seen = await _refused(
        req,
        blobs,
        _report([_literature("large models are unaffected")]),
        _report([_literature("error of small models")]),
    )
    assert "claim L1: the quote is not in the abstract of K1" in seen


async def test_an_unknown_card_is_refused():
    req, blobs = _close(cards=True)
    _, seen = await _refused(
        req,
        blobs,
        _report([_literature("error of small models", card="K9")]),
        _report([_literature("error of small models")]),
    )
    assert "claim L1 cites an unknown card K9" in seen


async def test_an_empirical_claim_without_a_result_is_refused():
    req, blobs = _close(_doc("e1", [_row("e1/X1")]))
    bare = {"claim_id": "C1", "text": "It works.", "kind": "empirical", "sources": []}
    _, seen = await _refused(req, blobs, _report([bare]), _report([_result("C1", "e1/X1")]))
    assert "empirical claim C1 must cite a result:<record_id>" in seen


async def test_a_literature_claim_without_a_ref_is_refused():
    req, blobs = _close(cards=True)
    bare = {"claim_id": "L1", "text": "Prior work agrees.", "kind": "literature", "sources": []}
    _, seen = await _refused(
        req, blobs, _report([bare]), _report([_literature("error of small models")])
    )
    assert "literature claim L1 must cite a ref:<card_id>" in seen


async def test_an_interpretation_without_sources_is_kept_as_unsourced():
    req, blobs = _close()
    claim = {"claim_id": "I1", "text": "This suggests more work.", "kind": "interpretation"}
    result, _ = await _run(req, [call("decide", **_report([claim]))], blobs)
    kept = result.report.claims[0]
    assert (kept.claim_id, kept.status, kept.grade, kept.sources) == ("I1", "unsourced", None, [])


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


async def test_a_quote_shorter_than_four_words_is_refused():
    req, blobs = _close(cards=True)
    _, seen = await _refused(
        req,
        blobs,
        _report([_literature("small models")]),
        _report([_literature("error of small models")]),
    )
    assert "a quote needs at least 4 words" in seen


async def test_a_quote_with_curly_marks_and_dashes_matches_the_plain_abstract():
    req, blobs = _close(cards=True)
    curly = "“Misleading passages raise the error”"
    result, _ = await _run(req, [call("decide", **_report([_literature(curly)]))], blobs)
    assert result.report.claims[0].status == "sourced"


async def test_a_quote_on_a_result_source_is_refused():
    req, blobs = _close(_doc("e1", [_row("e1/X1")]))
    quoted = _result("C1", "e1/X1")
    quoted["sources"][0]["quote"] = "invented words in the report"
    _, seen = await _refused(req, blobs, _report([quoted]), _report([_result("C1", "e1/X1")]))
    assert "claim C1: only a ref source carries a quote" in seen


async def test_an_assumption_source_does_not_make_a_claim_sourced():
    req, blobs = _close()
    claim = {
        "claim_id": "I1",
        "text": "The sample is representative.",
        "kind": "interpretation",
        "sources": [{"kind": "assumption", "id": "A1"}],
    }
    result, _ = await _run(req, [call("decide", **_report([claim]))], blobs)
    assert result.report.claims[0].status == "unsourced"


async def test_an_unreadable_records_artifact_fails_the_close_instead_of_reporting_zero_attempts():
    req, blobs = _close(_doc("e1", [_row("e1/X1")]))
    del blobs["e1"]  # the Platform no longer serves it
    claim = {"claim_id": "I1", "text": "Nothing could be read.", "kind": "interpretation"}
    with pytest.raises(DeliberationError) as error:
        await _run(req, [call("decide", **_report([claim]))], blobs)
    assert error.value.code == "report_failed"


def test_the_close_prompt_states_every_claims_rule():
    text = " ".join(prompt("close").split())
    for rule in (
        "must exist in an `evidence.records` artifact",
        "a record of an earlier round is allowed",
        "The quote must be at least 4 words of that abstract, word for word",
        "Only a `ref` source carries a `quote`",
        "it does not make the claim sourced",
        "A quote that is not in the abstract is rejected",
        "An `empirical` claim must cite at least one `result`",
        "A `literature` claim must cite at least one `ref`",
        "the report then marks it as unsourced",
        "every primary record_id must be cited by some claim",
        "`claims` may be empty",
        "`claim_id` (unique in the report)",
        "code fills them from the records",
    ):
        assert rule in text, rule


PROPOSALS = [
    {"proposal_id": "P1", "text": "Write up the claim a|b|>0.", "source": "claim a|b|>0"},
    {"proposal_id": "P2", "text": "Test the candidate C1 on new data.", "source": "candidate C1"},
]


def _close_with_list():
    req, blobs = _close()
    listed = [ResearchProposal.model_validate(p) for p in PROPOSALS]
    return req.model_copy(update={"next_research": listed}), blobs


def _rank(*ids, reason="It answers the case best."):
    return call("rank_next_research", ranking=[{"proposal_id": i, "reason": reason} for i in ids])


async def test_the_pi_may_reorder_the_next_research_list_and_the_report_keeps_its_order():
    req, blobs = _close_with_list()
    result, lead = await _run(req, [_rank("P2", "P1"), call("decide", **_report([]))], blobs)

    assert lead.observations()[0] == "ranked"
    assert [p.proposal_id for p in result.report.next_research] == ["P2", "P1"]
    assert {p.reason for p in result.report.next_research} == {"It answers the case best."}
    assert result.report.next_research[0].text == PROPOSALS[1]["text"]


async def test_a_ranking_that_adds_or_removes_a_proposal_is_refused_and_a_reorder_passes():
    req, blobs = _close_with_list()
    replies = [
        _rank("P2", "P1", "P3"),
        _rank("P2"),
        _rank("P1", "P2", reason="Seen in 2 runs."),
        _rank("P2", "P1"),
        call("decide", **_report([])),
    ]
    result, lead = await _run(req, replies, blobs)

    added, removed, digit, reordered = lead.observations()[:4]
    assert "['P3'] are not on the list code built" in added and "never add" in added
    assert "['P1'] are missing" in removed and "never remove" in removed
    assert "holds a digit" in digit
    assert reordered == "ranked"  # positive control: the same list in another order passes
    assert [p.proposal_id for p in result.report.next_research] == ["P2", "P1"]


async def test_a_close_that_decides_without_ranking_keeps_the_code_order_and_its_report():
    req, blobs = _close_with_list()
    result, _ = await _run(req, [call("decide", **_report([]))], blobs)

    assert result.status == "decided" and result.report.text == "The run is closed."
    assert [p.proposal_id for p in result.report.next_research] == ["P1", "P2"]
    assert all(p.reason == "" for p in result.report.next_research)


async def test_a_close_without_a_list_offers_no_ranking_tool_and_reports_none():
    req, blobs = _close()
    result, lead = await _run(req, [call("decide", **_report([]))], blobs)

    assert "rank_next_research" not in lead.tool_names[0]
    assert result.report.next_research == []


def test_the_charter_and_close_prompts_say_the_list_is_proposals_the_researcher_picks():
    close = " ".join(prompt("close").split())
    charter = " ".join(prompt("charter").split())
    assert "you may not add or remove a proposal" in close
    assert "the researcher picks the next question, and no proposal is the researcher's" in close
    assert "Those are proposals from the last run; the researcher picks." in charter
    assert "Never treat a proposal as the researcher's question" in charter
