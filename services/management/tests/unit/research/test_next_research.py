"""Next research: code builds the proposals of a closed run; freshness is code's, and the close
report prints the list in the PI's order."""

from logos_contract import PIReport, ResearchProposal
from logos_contract.artifacts import Signal, SignalKind, SignalSeverity, SignalStatus
from logos_contract.handoff import ConfirmationTier, EvidenceBundle, LaneCandidate

from management.research.next_research import build_proposals, to_wire
from management.research.pi.report import render_report

CLAIM = "remote_work|job_satisfaction|>0"


def verdict(step, eid="E1", **more):
    return {
        "experiment_id": eid,
        "hypothesis_id": "H1",
        "claim_key": CLAIM,
        "verdict": "supported",
        "gate": "primary",
        "next_step": step,
        **more,
    }


def bundle(*verdicts, candidates=()):
    return EvidenceBundle(
        id="b",
        version=1,
        confirmatory_results=[{"experiment_id": v["experiment_id"]} for v in verdicts],
        verdicts=list(verdicts),
        candidates=list(candidates),
    )


def test_a_replicate_or_not_fresh_step_asks_for_new_data_and_never_for_the_same_rows():
    replicate = build_proposals(bundle(verdict("replicate")), [])
    seen = build_proposals(bundle(verdict("write_paper", not_fresh={"earlier_runs": 2})), [])
    fresh = build_proposals(bundle(verdict("write_paper")), [])

    assert "again on new data" in replicate[0].text
    assert "again on new data" in seen[0].text and "same rows" in seen[0].text
    # positive control: a fresh write_paper step does not ask for new data
    assert "new data" not in fresh[0].text and "Write up" in fresh[0].text


def test_each_source_gives_one_proposal_in_a_fixed_order_and_none_gives_none():
    candidate = LaneCandidate(
        claim_key="a|b|>0", confirmation_tier=ConfirmationTier.unsealed_touched, details={}
    )
    signal = Signal(
        kind=SignalKind.inconclusive,
        layer="L1",
        severity=SignalSeverity.major,
        stage="execution",
        info_tier="I1",
        status=SignalStatus.assumed,
        detail="the primary result is inconclusive",
    )
    found = build_proposals(bundle(verdict("collect_more_data"), candidates=[candidate]), [signal])

    assert [p.source for p in found] == [
        f"claim {CLAIM}",
        "candidate a|b|>0",
        f"signal {signal.id}",
    ]
    assert [p.proposal_id for p in to_wire(found)] == ["P1", "P2", "P3"]
    assert build_proposals(None, []) == []
    assert build_proposals(bundle(), []) == []


def test_the_close_report_prints_the_list_in_the_pis_order_with_its_reasons():
    report = PIReport(
        platform_run_id="r",
        text="Closed.",
        next_research=[
            ResearchProposal(
                proposal_id="P2", text="Second.", source="candidate C1", reason="Why."
            ),
            ResearchProposal(proposal_id="P1", text="First.", source=f"claim {CLAIM}"),
        ],
    )
    text = render_report(report)

    assert "## Next research" in text and "you pick the next question" in text
    assert text.index("Second.") < text.index("First.")
    assert "(from candidate C1) PI: Why." in text
    assert "the PI put them in order" in text and "did not rank" not in text
    assert "## Next research" not in render_report(PIReport(platform_run_id="r", text="Closed."))


def test_an_unranked_list_is_printed_in_code_order_with_a_line_that_says_so():
    report = PIReport(
        platform_run_id="r",
        text="Closed.",
        next_research=[
            ResearchProposal(proposal_id="P1", text="First.", source=f"claim {CLAIM}"),
            ResearchProposal(proposal_id="P2", text="Second.", source="candidate C1"),
        ],
    )
    text = render_report(report)

    assert "the PI did not rank the list, so it is in the order code built" in text
    assert text.index("First.") < text.index("Second.") and " PI: " not in text
