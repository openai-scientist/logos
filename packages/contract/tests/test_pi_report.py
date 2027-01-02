from logos_contract import PI_REPORT, PIReport


def _report() -> dict:
    return {
        "schema": PI_REPORT,
        "platform_run_id": "run-1",
        "text": "Retrieval noise raises the error rate.",
        "claims": [
            {
                "claim_id": "C1",
                "text": "Noise raises the error rate.",
                "kind": "empirical",
                "sources": [{"kind": "result", "id": "e1/E1"}],
                "grade": "B",
                "status": "sourced",
            },
            {
                "claim_id": "C2",
                "text": "Prior work saw the same.",
                "kind": "literature",
                "sources": [{"kind": "ref", "id": "card-P1", "quote": "error rose"}],
                "status": "sourced",
            },
            {
                "claim_id": "C3",
                "text": "It may hold elsewhere.",
                "kind": "interpretation",
                "status": "unsourced",
            },
        ],
        "records": [
            {
                "record_id": "e1/E1",
                "analysis_id": "E1",
                "hypothesis_ids": ["H1"],
                "role": "primary",
                "verdict": "supported",
                "grade": "B",
                "confirmatory": True,
                "deviations": ["fallback: not_converged"],
            }
        ],
        "attempts": [{"hypothesis_id": "H1", "analyses": 1, "not_tested": 0}],
        "job_attempts": 2,
        "failed_job_attempts": 1,
    }


def test_a_report_round_trips_with_every_field():
    report = PIReport.model_validate(_report())
    assert PIReport.model_validate(report.model_dump(mode="json", by_alias=True)) == report
    assert report.model_dump(mode="json", by_alias=True)["schema"] == "pi.report/v1"
    assert [c.status for c in report.claims] == ["sourced", "sourced", "unsourced"]
