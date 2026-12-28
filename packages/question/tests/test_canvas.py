from logos_data.record import MemoryRecord
from logos_question import framing
from logos_question.canvas import canvas
from logos_question.cards import card
from logos_question.objects import Chain, Decision, FoundPaper, Gap, Hypothesis, Question

ABSTRACT = "Students who work long hours report lower grades in their first year."


def _study():
    record = MemoryRecord()
    paper = FoundPaper(id="p1", title="Work and grades", year=2020, doi="10.1/x",
                       abstract=ABSTRACT)  # fmt: skip
    kept = record.append(card(paper, included=True, reason="on topic", by="agent:q",
                              quote="lower grades"))  # fmt: skip
    gap = record.append(Gap(kind="context", text="No study of Vietnam.", proposed_by="agent:q",
                            based_on=[kept.id]))  # fmt: skip
    record.append(Decision(stop="gap", subject="gap", choice=gap.id, by="person:dat"))
    question = record.append(Question(
        text="Does work lower the GPA?", source="agent", kind="effect", family="effect",
        ceiling="association", ceiling_reasons=["observational data"], unit="student",
        population="first-year students", main=True, proposed_by="agent:q", chosen_by="person:dat",
    ))  # fmt: skip
    record.append(Hypothesis(
        question=question.id, form="effect", statement="More hours, lower GPA.",
        refuted_if="Inside the SESOI.", grounds=[kept.id], look="before", proposed_by="agent:q",
        chain=Chain(theory="Time allocation", theory_grounds=[kept.id],
                    mechanism="Work hours displace study hours"),
    ))  # fmt: skip
    return record, kept, gap, question


def test_the_record_is_drawn_as_the_run_screen_draws_a_run():
    record, kept, gap, question = _study()
    found = canvas(record, None)
    assert found["stage"] == "map"
    types = {n["id"]: n["type"] for n in found["nodes"]}
    assert types[kept.id] == "claim" and types[gap.id] == "gap"
    assert types[question.id] == "question"
    hypothesis = next(n for n in found["nodes"] if n["type"] == "hypothesis")
    relations = {(e["from"], e["to"], e["relation"], e["status"]) for e in found["edges"]}
    assert relations == {
        (kept.id, gap.id, "substantiates", "stated"),
        (gap.id, question.id, "motivates", "stated"),
        (hypothesis["id"], question.id, "proposes_answer_to", "stated"),
        (hypothesis["id"], gap.id, "addresses", "derived"),
        (kept.id, hypothesis["id"], "provides_rationale_for", "stated"),
    }
    ids = {n["id"] for n in found["nodes"]}
    assert all(e["from"] in ids and e["to"] in ids for e in found["edges"])


def test_the_nine_pieces_fill_from_the_record_and_wait_for_later_stages():
    record, _, gap, question = _study()
    pieces = {p["id"]: p for p in canvas(record, None)["pieces"]}
    assert list(pieces) == [
        "puzzle", "audience", "question", "theory", "setting", "design", "findings",
        "contributions", "boundaries",
    ]  # fmt: skip
    assert pieces["puzzle"]["items"][0]["refs"][0] == gap.id
    assert pieces["question"]["items"] == [{"text": question.text, "refs": [question.id]}]
    assert pieces["theory"]["status"] == "filled"
    assert pieces["design"]["status"] == pieces["findings"]["status"] == "pending"
    assert pieces["audience"]["status"] == "pending"  # no purpose stated yet
    framing.write_purpose(record, use="choose a support programme", if_a="fund it",
                          if_b="fund it", by="person:dat")  # fmt: skip
    pieces = {p["id"]: p for p in canvas(record, None)["pieces"]}
    assert pieces["audience"]["status"] == "filled"
    assert pieces["contributions"]["note"] == framing.SAME_ACTION


def test_an_empty_study_is_all_pending():
    found = canvas(MemoryRecord(), None)
    assert found["nodes"] == [] and found["edges"] == []
    assert {p["status"] for p in found["pieces"]} == {"pending"}
