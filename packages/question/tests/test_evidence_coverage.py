from logos_data.record import MemoryRecord
from logos_question import studies
from logos_question.literature import work
from logos_question.objects import FoundPaper, ScreeningDecision


def _record(*ids, staged=True, kind="scoping"):
    record = MemoryRecord()
    studies.write_protocol(
        record,
        include=["students"],
        exclude=["no grades"],
        by="person:test",
        staged=staged,
        kind=kind,
    )
    studies.log_search(
        record,
        queries=["students"],
        found=len(ids),
        errors=[],
        by="person:test",
        records=[FoundPaper(id=i, title=i, abstract="Working students") for i in ids],
    )
    return record


def test_unverifiable_exclusion_does_not_claim_protocol_exclusion_or_relevance():
    record = _record("paper")
    protocol = studies.protocol(record)
    record.append(
        ScreeningDecision(
            paper_id="paper",
            protocol_id=protocol.id,
            round="title",
            outcome="exclude",
            criterion="missing_rule",
            reason="Imported decision",
            by="person:test",
        )
    )
    counts = work.progress(record)["coverage"]["relevance"]
    assert counts["excluded_by_protocol"] == 0
    assert counts["unresolved"] == 1
