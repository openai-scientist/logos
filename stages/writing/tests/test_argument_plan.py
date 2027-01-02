from logos_writing.argument import Exchange, Statement, ToulminCard, build_graph
from logos_writing.argument_plan import as_decided, build_plan, change_requests, plan_report


def _st(sid, type_, status, **kw) -> Statement:
    return Statement(statement_id=sid, type=type_, status=status, text=sid, **kw)


STATEMENTS = {
    s.statement_id: s
    for s in [
        _st("Q1", "question", "approved"),
        _st("H1", "hypothesis", "tested"),
        _st("F1", "finding", "supported", hypothesis_id="H1", keys=["A1"]),
        _st("C1", "conclusion", "proposed", links_from=["F1"], origin="model"),
        _st("BG1", "background", "proposed", origin="model"),
    ]
}
CARDS = [
    ToulminCard(claim_id="F1", claim="F1", data=["A1"], warrant="w", qualifier="q"),
    ToulminCard(claim_id="C1", claim="C1", data=["F1"], warrant="w", qualifier="q"),
]
LEDGER = {"A1", "A1.ci", "A1.hi"}


def _x(cq, outcome, **kw) -> Exchange:
    return Exchange(
        exchange_id=f"C1.{cq}",
        claim_id="C1",
        cq_id=cq,
        critic="scope",
        question=f"{cq}?",
        outcome=outcome,
        **kw,
    )


def _plan(exchanges=(), cards=CARDS, cards_reached=False, held_gaps=None):
    graph = build_graph(list(STATEMENTS.values()), cards, list(exchanges))
    known = set(STATEMENTS) | LEDGER | {"lock"}
    return build_plan(
        "AP-1",
        1,
        "ERP v1",
        STATEMENTS,
        cards,
        list(exchanges),
        graph,
        "C1",
        LEDGER,
        known,
        cards_reached,
        held_gaps=held_gaps,
    )


def _failed(plan) -> dict[str, str]:
    return {r.rule: r.kind for r in plan.report if not r.passed}


def test_the_plan_argues_the_main_claim_from_the_record_and_passes_its_checks():
    plan = _plan()
    assert _failed(plan) == {}
    assert plan.central == "claim:C1"
    assert plan.item("claim:C1").origin == "inferred"
    assert plan.item("reason:F1").origin == "record"
    # Evidence is a mark of the ledger, never words; background argues nothing.
    assert plan.item("evidence:A1").text == "{{A1}}"
    assert plan.item("context:BG1") is None
    kinds = {(r.kind, r.source, r.target) for r in plan.relations}
    assert ("supports", "reason:F1", "claim:C1") in kinds
    assert ("licenses", "warrant:C1", "claim:C1") in kinds
    assert ("answered_by", "question:Q1", "claim:C1") in kinds


def test_a_concession_answers_its_objection_by_narrowing_the_claim():
    plan = _plan(
        [
            _x("size", "conceded", ruling="r", qualifier="within one site", reply_grounds=["A1"]),
            _x("subgroups", "closed_from_record", ruling="the record answers it"),
        ]
    )
    assert plan.item("response:C1.size").text == "within one site"
    kinds = {(r.kind, r.source, r.target) for r in plan.relations}
    assert ("qualified_by", "claim:C1", "response:C1.size") in kinds
    # A question the record closed raised no objection.
    assert plan.item("objection:C1.subgroups") is None


def test_an_objection_left_open_is_shown_without_a_response():
    plan = _plan([_x("representative", "undecided", challenge="one polytechnic")])
    assert plan.item("objection:C1.representative").text == "one polytechnic"
    assert _failed(plan) == {"objection-response": "M"}


def test_a_claim_without_support_or_warrant_cannot_be_locked():
    plan = _plan()
    plan.item("reason:F1").status = "dropped"
    for r in plan.relations:
        if r.source == "reason:F1":
            r.status = "dropped"
    graph = build_graph(list(STATEMENTS.values()), CARDS, [])
    assert "claim-evidence" in _failed_of(plan_report(plan, graph, False, set(STATEMENTS)))
    no_card = _plan(cards=CARDS[:1])
    assert {"claim-evidence", "warrant-links"} <= set(_failed(no_card))


def test_a_gap_is_asked_for_only_when_literature_cards_reached_the_run():
    assert _failed(_plan(cards_reached=True)) == {"gap-question": "H"}
    assert "gap-question" not in _failed(_plan(cards_reached=False))
    # A gap held back after its repairs is a known risk the authors resolve, not a broken plan.
    held = _plan(cards_reached=True, held_gaps={"GAP1": "it prints a value the ledger lacks"})
    assert _failed(held) == {"gap-question": "M"}
    rule = next(r for r in held.report if r.rule == "gap-question")
    assert "GAP1" in rule.detail and "the authors" in rule.detail


def test_an_item_resting_on_an_id_outside_the_record_fails():
    plan = _plan()
    plan.item("warrant:C1").rests_on = ["C1", "made-up"]
    graph = build_graph(list(STATEMENTS.values()), CARDS, [])
    failed = _failed_of(plan_report(plan, graph, False, set(STATEMENTS) | LEDGER))
    assert failed == {"source-intact": "H"}


def _failed_of(report) -> dict[str, str]:
    return {r.rule: r.kind for r in report if not r.passed}


def test_a_claim_the_record_does_not_support_is_asked_of_the_experiment():
    assert change_requests(_plan()) == []
    (asked,) = change_requests(_plan(cards=CARDS[:1]))
    assert asked["id"] == "claim:C1" and asked["owner"] == "experiment"


def test_a_gap_that_cites_a_readable_study_says_what_it_found_before_what_is_open():
    def with_gap(text):
        gap = Statement(
            statement_id="GAP1",
            type="gap",
            status="established",
            text=text,
            sources=["feng2026"],
            origin="model",
        )
        statements = {**STATEMENTS, "GAP1": gap}
        graph = build_graph(list(statements.values()), CARDS, [])
        known = set(statements) | LEDGER | {"lock", "feng2026"}
        return build_plan(
            "AP-1",
            1,
            "ERP v1",
            statements,
            CARDS,
            [],
            graph,
            "C1",
            LEDGER,
            known,
            True,
            {"feng2026"},
        )

    silent = with_gap("It is not known whether first-semester records add to enrolment data.")
    assert _failed(silent).get("gap-known") == "H"
    said = with_gap(
        "Prior studies found that first-semester records raised ROC-AUC; it is not known "
        "whether they raise recall when only a fifth of students can be flagged."
    )
    assert "gap-known" not in _failed(said)


def test_an_answer_the_researcher_reworded_at_the_lock_is_the_one_the_paper_gives():
    """I16 run 6: the plan took a reworded answer, showed it as edited, and the paper kept the
    model's own; only a dropped objection reached the story."""
    exchanges = [
        _x(
            "size",
            "answered",
            reply="old",
            ruling="old",
            qualifier="possibly",
            reply_grounds=["L1"],
        ),
        _x("definition", "conceded", ruling="r", qualifier="old words", reply_grounds=["A1"]),
        _x("subgroups", "answered", reply="dropped with its objection"),
        _x("representative", "answered", reply="kept as it was", reply_grounds=["L1"]),
    ]
    plan = _plan(exchanges)
    said = "On the other rows the difference was {{A1}} (95% interval {{A1.ci}})."
    for item_id, text in (("response:C1.size", said), ("response:C1.definition", "within A1")):
        plan.item(item_id).text, plan.item(item_id).status = text, "edited"
    plan.item("objection:C1.subgroups").status = "dropped"
    size, definition, kept = as_decided(exchanges, plan)
    assert (size.reply, size.ruling, size.qualifier) == (said, said, "")
    assert size.reply_grounds == ["A1", "A1.ci"] and size.reworded
    # what a concession grants is said in the researcher's words
    assert definition.qualifier == "within A1" and definition.reply_grounds == ["A1"]
    assert kept == exchanges[3]
