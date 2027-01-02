"""The argument steps on the record of a dropout study (the claims, limitations and cards of a
stored run, worded as the run worded them): a concession says a limit no stated limitation says,
each limit is said once, a conclusion goes one step past its findings, a gap promises only what
the study tests, the backing comes from the record, a prior result is set beside a finding only
on the same measure, and an inconclusive result is read in the direction its estimate went."""

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import (
    Exchange,
    Statement,
    ToulminCard,
    build_graph,
    grounded_labels,
    questions_of,
)
from logos_writing.cards import CardAtom
from logos_writing.evidence import build_evidence
from logos_writing.journal import GENERIC
from logos_writing.paper import Frame, measure_only_problems, typed_numbers
from logos_writing.prompts import JUDGE, REPLY, STATEMENTS, SYNTHESIS, TOULMIN
from logos_writing.sources import Source
from logos_writing.steps.axis import (
    StatementOut,
    comparison_statement_problems,
    from_gap_problems,
    only_possible_problems,
    open_in_conclusion_problems,
    seed,
)
from logos_writing.steps.debate import JudgeOut, Ruling, check_rulings, record_answer
from logos_writing.steps.toulmin import (
    backing_of,
    drawn_from_problems,
    merge_concessions,
    repeated_warrant_problems,
)
from logos_writing.story import acknowledgments
from logos_writing.synthesis import (
    COMPARES,
    SETS_BESIDE,
    Attribute,
    Comparison,
    SynthesisPlan,
    brief,
    comparable_results,
    comparison_problems,
    locked_comparisons,
    plan_problems,
)

from .support.data import bank_metrics, erp_bytes

EVIDENCE = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
PKG = EVIDENCE.pkg

#: The claims and limitations as the stored dropout run worded them.
C1_TEXT = (
    "For recall at 20% flagged in these splits, adding first-semester results to enrolment "
    "inputs improved GB-ES1 over GB-E, and H1 was {{H1.verdict}}."
)
LIM_INSTITUTION = "The study evaluates data from one institution and has no external dataset."
LIM_SPLITS = (
    "The data span several years, but the test set is not later than the training set: the "
    "findings hold within these splits and do not show performance in later periods."
)
GAP1_TEXT = (
    "Prior studies report enrollment-only and first-semester performance results, but they do "
    "not provide a verified same-population comparison establishing added value in risk ranking "
    "with comparable discrimination and calibration; it is not known from those reports whether "
    "first-semester records improve risk ranking over enrolment inputs in a same-population "
    "comparison assessed on comparable discrimination and calibration measures."
)


def _st(sid: str, type_: str, text: str = "", **kw) -> Statement:
    return Statement(
        statement_id=sid, type=type_, status=kw.pop("status", "supported"), text=text, **kw
    )


STATEMENTS_OF_RUN = {
    "H1": _st("H1", "hypothesis", "GB-ES1 has higher recall than GB-E.", hypothesis_id="H1"),
    "F1": _st(
        "F1",
        "finding",
        "GB-ES1 had higher recall at 20% flagged than GB-E, a difference of {{A1}}.",
        keys=["H1.verdict", "A1", "A1.ci"],
        links_from=["H1"],
        hypothesis_id="H1",
        analysis_ids=["A1"],
    ),
    "F2": _st(
        "F2",
        "finding",
        "There was no clear difference between the gain below and above the median, {{A2}}.",
        status="inconclusive",
        keys=["H2.verdict", "A2", "A2.ci"],
        hypothesis_id="H2",
        analysis_ids=["A2"],
    ),
    "F3": _st(
        "F3",
        "finding",
        "GB-E's recall minus LR-E's was {{A3}}.",
        status="inconclusive",
        keys=["H4.verdict", "A3", "A3.ci"],
        hypothesis_id="H4",
        analysis_ids=["A3"],
    ),
    "C1": _st("C1", "conclusion", C1_TEXT, status="proposed", links_from=["F1"]),
    "IMP1": _st(
        "IMP1",
        "implication",
        "Within this institution, the tutoring team can use first-semester results to rank risk.",
        status="proposed",
        links_from=["C1"],
    ),
    "LIM-condition-1": _st("LIM-condition-1", "limitation", LIM_INSTITUTION, status="bounded"),
    "LIM-time-split": _st("LIM-time-split", "limitation", LIM_SPLITS, status="bounded"),
}


def _frame(**more) -> Frame:
    frame = Frame(
        EVIDENCE,
        GENERIC,
        [],
        set(),
        typed_numbers(EVIDENCE),
        {**STATEMENTS_OF_RUN, **more},
    )
    return frame


def _x(claim: str, cq: str, outcome: str = "undecided", **kw) -> Exchange:
    return Exchange(
        exchange_id=f"{claim}.{cq}",
        claim_id=claim,
        cq_id=cq,
        critic="scope",
        question="?",
        challenge=kw.pop("challenge", "Is the sample like the population?"),
        outcome=outcome,
        **kw,
    )


# ---------- a concession says what no stated limitation says ----------
def test_a_concession_that_says_only_a_stated_limitation_is_sent_back_to_be_answered_by_it():
    frame = _frame()
    x = _x("C1", "representative", challenge_grounds=["LIM-condition-1", "LIM-time-split"])
    open_ = [x]
    # The stored run conceded it with a qualifier both limitations already state.
    restated = JudgeOut(
        rulings=[
            Ruling(
                exchange_id=x.exchange_id,
                outcome="conceded",
                reason="One institution and these splits.",
                qualifier="within this institution and the evaluated splits",
            )
        ]
    )
    (told,) = check_rulings(restated, open_, {x.exchange_id: x}, frame)
    assert "LIM-condition-1" in told and "rule it answered" in told
    # A qualifier with a limit of its own stands.
    new = restated.model_copy(
        update={
            "rulings": [
                restated.rulings[0].model_copy(
                    update={"qualifier": "for students who sat a first-semester evaluation"}
                )
            ]
        }
    )
    assert check_rulings(new, open_, {x.exchange_id: x}, frame) == []
    # Answered by the limitation that states it, the claim takes no qualifier.
    answered = JudgeOut(
        rulings=[
            Ruling(
                exchange_id=x.exchange_id,
                outcome="answered",
                reason="LIM-condition-1 states it.",
                grounds=["LIM-condition-1"],
            )
        ]
    )
    assert check_rulings(answered, open_, {x.exchange_id: x}, frame) == []


def test_a_concession_that_repeats_an_earlier_one_on_the_same_claim_is_sent_back():
    frame = _frame()
    first, second = _x("F1", "measure"), _x("F1", "alternative")
    earlier = _x(
        "F1", "power", "conceded", qualifier="for students with a recorded first-semester grade"
    )
    known = {x.exchange_id: x for x in (first, second, earlier)}
    rulings = JudgeOut(
        rulings=[
            Ruling(
                exchange_id=first.exchange_id,
                outcome="conceded",
                reason="It holds for the reported implementations.",
                qualifier="across the reported implementations",
            ),
            Ruling(
                exchange_id=second.exchange_id,
                outcome="conceded",
                reason="Same limit.",
                qualifier="across the implementations reported",
            ),
        ]
    )
    told = check_rulings(rulings, [first, second], known, frame)
    assert (
        len(told) == 1 and told[0].startswith("F1.alternative") and "claim's own scope" in told[0]
    )
    # A concession the record made already counts as an earlier one.
    again = JudgeOut(
        rulings=[
            Ruling(
                exchange_id=first.exchange_id,
                outcome="conceded",
                reason="As before.",
                qualifier="for students with a first-semester grade recorded",
            ),
            Ruling(exchange_id=second.exchange_id, outcome="answered", reason="The record."),
        ]
    )
    (told,) = check_rulings(again, [first, second], known, frame)
    assert told.startswith("F1.measure")


def test_an_answered_challenge_adds_no_qualifier():
    frame = _frame()
    x = _x("C1", "size")
    told = check_rulings(
        JudgeOut(
            rulings=[
                Ruling(
                    exchange_id=x.exchange_id,
                    outcome="answered",
                    reason="The record answers it.",
                    qualifier="within these splits",
                )
            ]
        ),
        [x],
        {x.exchange_id: x},
        frame,
    )
    assert any("adds no qualifier" in p for p in told)


def test_the_proponent_and_the_judge_answer_from_a_stated_limitation_before_they_concede():
    assert "concede what the record supports" not in REPLY
    for prompt in (REPLY, JUDGE):
        assert "limitation" in prompt and "checked by code" in prompt
    assert 'in "grounds"' in JUDGE and "give no qualifier" in JUDGE


# ---------- each limit once ----------
def test_concessions_that_say_the_same_limit_are_merged_and_the_card_keeps_its_own_scope():
    # The concessions the stored run stacked on C1, in the order the debate made them.
    conceded = [
        _x(
            "C1",
            "representative",
            "conceded",
            qualifier="within this institution and the evaluated splits",
        ),
        _x(
            "C1",
            "subgroups",
            "conceded",
            qualifier="as an aggregate result across the evaluated splits",
        ),
        _x("C1", "size", "conceded", qualifier="within the evaluated splits at this institution"),
        _x(
            "C1",
            "warrant_competing",
            "conceded",
            qualifier="within these splits at this institution",
        ),
        _x("C1", "warrant_reasonable", "conceded", qualifier="within these splits"),
    ]
    concessions, qualifier = merge_concessions(C1_TEXT, "within the evaluated splits", conceded)
    heads = {c.exchange_id: c.merged for c in concessions}
    assert heads == {
        "C1.representative": ["C1.size", "C1.warrant_competing", "C1.warrant_reasonable"],
        "C1.subgroups": [],
    }
    # The card prints its own scope, then each limit it does not carry, once.
    assert qualifier.split("; ") == [
        "within the evaluated splits",
        "within this institution and the evaluated splits",
        "as an aggregate result across the evaluated splits",
    ]


def test_a_conceded_objection_the_claims_own_scope_does_not_carry_reaches_the_paper():
    statements = {k: v for k, v in STATEMENTS_OF_RUN.items()}
    representative = _x(
        "C1",
        "representative",
        "conceded",
        qualifier="within this institution and the evaluated splits",
    )
    size = _x("C1", "size", "conceded", qualifier="within the evaluated splits at this institution")
    covered = _x("C1", "definition", "conceded", qualifier="within these splits")
    acks, omitted = acknowledgments(
        [representative, size, covered],
        statements,
        "C1",
        [],
        set(),
        {"C1": "within the evaluated splits"},
        merged={"C1.size": "C1.representative"},
    )
    (ack,) = acks
    # The concession the claim's sentence does not carry is acknowledged, with the one that says
    # the same limit merged into it; the one its own words carry is said where the claim is.
    assert ack.exchange_id == "C1.representative" and ack.merged == ["C1.size"]
    assert {o.item: o.reason for o in omitted} == {
        "C1.size": "same-threat",
        "C1.definition": "said-elsewhere",
    }


def test_a_qualifier_that_only_names_the_measure_is_refused():
    frame = _frame()
    (told,) = measure_only_problems("card F3", "for recall at 20% flagged", frame)
    assert "only names the measure" in told
    assert (
        measure_only_problems("card F1", "for recall at 20% flagged in these splits", frame) == []
    )
    assert measure_only_problems("card F1", "within the evaluated splits", frame) == []
    for prompt in (REPLY, JUDGE, TOULMIN):
        assert "name alone" in prompt and "checked by code" in prompt


# ---------- a conclusion goes one step past its findings ----------
def test_a_conclusion_rests_on_the_findings_it_is_drawn_from_and_the_graph_draws_that_step():
    c1 = STATEMENTS_OF_RUN["C1"]
    # The stored run gave C1 the values of F1 as its data.
    (told,) = drawn_from_problems("card C1", c1, ["A1", "A1.ci", "H1.verdict"], EVIDENCE.ledger)
    assert "drawn from (F1)" in told and "A1" in told
    assert drawn_from_problems("card C1", c1, ["F1"], EVIDENCE.ledger) == []
    cards = [
        ToulminCard(claim_id="F1", claim="", data=["A1"], warrant="w", qualifier="q"),
        ToulminCard(claim_id="C1", claim="", data=["F1"], warrant="w", qualifier="q"),
    ]
    graph = build_graph([STATEMENTS_OF_RUN["F1"], c1], cards, [])
    assert "F1" in graph.into("RA:C1") and grounded_labels(graph)["C1"] == "IN"


def test_a_conclusion_whose_warrant_repeats_its_findings_warrant_is_sent_back():
    # The warrants of the stored run's F1 and C1.
    f1 = (
        "When two conditions are compared on the same outcome measure and split, a positive "
        "difference with an interval above zero supports a higher measured outcome for the "
        "condition with the positive difference."
    )
    c1 = (
        "When a comparison uses the same split and outcome measure, and its estimated difference "
        "and interval are positive, the condition with the positive difference has higher "
        "observed performance on that measure in those splits."
    )
    (told,) = repeated_warrant_problems("card C1", c1, ["F1"], {"F1": f1})
    assert "one step past its findings" in told
    lifted = (
        "When an input known at the decision point raises how many at-risk students a fixed "
        "capacity reaches, the team that holds that capacity can act on it earlier."
    )
    assert repeated_warrant_problems("card C1", lifted, ["F1"], {"F1": f1}) == []
    assert "which model or input did better on the measure, or that no clear" not in STATEMENTS
    assert "never their ledger keys" in TOULMIN


# ---------- a gap promises only what the study tests ----------
def test_a_gap_that_names_a_measure_no_tested_hypothesis_reports_is_sent_back():
    def gap(text: str) -> StatementOut:
        return StatementOut(statement_id="GAP1", type="gap", status="established", text=text)

    # The stored run's gap named calibration and discrimination; its tested hypotheses are
    # judged on recall at 20% flagged alone.
    metrics = bank_metrics()
    (told,) = from_gap_problems(gap(GAP1_TEXT), {}, PKG, metrics)
    assert "“discrimination”" in told and "“calibration”" in told
    asked = "It is not known whether first-semester records raise recall at 20% flagged."
    assert from_gap_problems(gap(asked), {}, PKG, metrics) == []
    # A metric the protocol names only for an exploratory analysis is not promised either.
    (told,) = from_gap_problems(gap("It is not known whether they raise the AUROC."), {}, PKG)
    assert "“AUROC”" in told
    # The aspects are the bank's: without its metric entries no aspect word is read.
    assert from_gap_problems(gap("It is not known how well calibrated they are."), {}, PKG) == []
    (told,) = from_gap_problems(gap("Their errors are unknown."), {}, PKG, metrics)
    assert "“error”" in told
    assert "calibration for the Brier score or ECE" in STATEMENTS


# ---------- backing from the record ----------
EFRON = Source(
    key="efron1994",
    citation="Efron, B.; Tibshirani, R. J. (1993). An Introduction to the Bootstrap.",
    note="",
    status="verified",
    title="An Introduction to the Bootstrap",
    authors=["Efron, Bradley", "Tibshirani, R. J."],
    year=1994,
)


def test_a_claim_is_backed_by_the_lock_its_met_checks_and_its_methods_verified_source():
    st = STATEMENTS_OF_RUN
    f1 = backing_of(st["F1"], st, PKG, [EFRON], {})
    assert f1 == {"lock": "lock", "same-split": "check", "efron1994": "method"}
    # A check met for another analysis backs nothing of this one.
    assert backing_of(st["F2"], st, PKG, [EFRON], {}) == {"lock": "lock", "efron1994": "method"}
    # A conclusion and an implication take the backing of the findings they are drawn from.
    assert backing_of(st["C1"], st, PKG, [EFRON], {}) == f1
    assert backing_of(st["IMP1"], st, PKG, [EFRON], {}) == f1
    # A gap keeps the verified sources it was given.
    gap = _st("GAP1", "gap", "It is not known.", status="established")
    assert backing_of(gap, st, PKG, [EFRON], {"kemper2020": "source"}) == {"kemper2020": "source"}
    assert '"lock"' in TOULMIN and "a method" in TOULMIN


# ---------- a prior result is compared only on the same measure ----------
def _atom(card: str, key: str, n: int, quote: str, kind: str = "finding") -> CardAtom:
    return CardAtom(f"CARD:{card}.{kind}{n}", card, key, kind, quote, quote)


#: Findings of the stored run's cards: one on recall; one on F1 only and one on feature
#: importance, both of one study.
RECALL = _atom(
    "card-andika",
    "andikaputra2025",
    1,
    "Enrollment-only Logistic Regression achieves recall = 0.697; incorporating first-semester "
    "features improves performance to recall = 0.792.",
)
F1_SCORE = _atom(
    "card-chow",
    "chow2024",
    1,
    "Admission-stage F1 was 0.68, and the best performance, F1 = 0.85, came from incorporating "
    "2nd semester academic results.",
)
IMPORTANCE = _atom(
    "card-chow",
    "chow2024",
    2,
    "Recent academic performance features at each stage surpassed other features in importance.",
)


#: A result on a measure the bank relates to neither recall at k nor a neighbour of it.
ERROR = _atom("card-lee", "lee2022", 1, "The RMSE of the predicted grade fell to 0.31.")


def test_a_prior_result_is_comparable_only_on_the_metric_of_a_finding():
    metrics = bank_metrics()
    pairs = comparable_results(
        [RECALL, F1_SCORE, IMPORTANCE, ERROR], STATEMENTS_OF_RUN, PKG, metrics
    )
    # Recall is related to recall at k; the F1 score is another measure of the same performance
    # (the bank relates both to recall): each compares in direction. A result that names no
    # measure, or one on an unrelated measure, is not compared.
    assert {(p["finding"], p["source"]) for p in pairs} == {
        (f, key) for f in ("F1", "F2", "F3") for key in ("andikaputra2025", "chow2024")
    }
    assert {p["comparability"] for p in pairs} == {"direction"}
    other = next(p for p in pairs if p["source"] == "chow2024")
    assert "different measures the bank relates to Recall" in other["reason"]
    assert "never set against each other" in other["reason"]
    # Recall for the dropout class beside recall at 20% flagged: a related measure at another
    # point, so the two are compared in direction only (the bank's entry for recall).
    assert {p["comparability"] for p in pairs} == {"direction"}
    # A card's own words that the study read, not its other atoms, decide it.
    unquoted = CardAtom("CARD:card-x.finding1", "card-x", "x2020", "finding", "recall rose", "")
    assert comparable_results([unquoted], STATEMENTS_OF_RUN, PKG, metrics) == []


def test_a_comparison_statement_cites_one_source_on_the_metric_of_its_finding():
    pairs = comparable_results([RECALL, IMPORTANCE], STATEMENTS_OF_RUN, PKG, bank_metrics())
    given = {"F1": StatementOut(statement_id="F1", type="finding", status="supported", text="F1.")}

    def cmp(sources: list[str], text: str = "") -> StatementOut:
        return StatementOut(
            statement_id="CMP1",
            type="comparison",
            status="proposed",
            text=text
            or "Andika Putra et al. (2025) reported a higher recall with first-semester "
            "features; this study found a gain in recall at 20% flagged.",
            sources=sources,
            links_from=["F1"],
        )

    assert comparison_statement_problems(cmp(["andikaputra2025"]), given, pairs) == []
    # How the two stand is read later from both results: the stored runs joined two results that
    # ran the same way with "whereas", and a ranking of models with an input's gain with "while".
    for joined in (
        "Andika Putra et al. (2025) reported improved recall after adding first-semester "
        "features, whereas this study found a gain in recall at 20% flagged.",
        "Xin (2026) reported that tree models had the lowest error, while this study found a "
        "gain from the added inputs.",
        "Andika Putra et al. (2025) reported a higher recall with first-semester features; so did "
        "this one.",
    ):
        (told,) = comparison_statement_problems(cmp(["andikaputra2025"], joined), given, pairs)
        assert "no word on how the two stand" in told
    # The stored run set the feature-importance study beside the gain in recall.
    (told,) = comparison_statement_problems(cmp(["chow2024"]), given, pairs)
    assert "reports no result on the metric of F1" in told
    (told,) = comparison_statement_problems(cmp(["andikaputra2025", "chow2024"]), given, pairs)
    assert "the one prior study" in told
    assert "comparable_results" in STATEMENTS


def test_a_comparison_is_argued_on_its_measure_population_and_setting_and_rests_on_both_sides():
    cmp = _st(
        "CMP1",
        "comparison",
        "A prior study reported a higher recall with first-semester features.",
        status="proposed",
        sources=["andikaputra2025"],
        links_from=["F1"],
    )
    assert [q.cq_id for q in questions_of(cmp)] == [
        "same_measure",
        "same_population",
        "same_setting",
    ]
    cards = [
        ToulminCard(claim_id="F1", claim="", data=["A1"], warrant="w", qualifier="q"),
        ToulminCard(claim_id="CMP1", claim="", data=["F1"], warrant="w", qualifier="q"),
    ]
    graph = build_graph([STATEMENTS_OF_RUN["F1"], cmp], cards, [])
    assert set(graph.into("RA:CMP1")) == {"F1", "S:andikaputra2025"}
    assert grounded_labels(graph)["CMP1"] == "IN"


def _entry(**more) -> Comparison:
    base = {
        "card_id": "card-chow",
        "hypothesis_id": "H1",
        # The stored run's plan: the same population, nothing else the two share.
        "attributes": [
            Attribute(attribute="population", atom_id="CARD:card-chow.data1", same=True),
            Attribute(attribute="metric", atom_id="n/r", same=False),
        ],
        "finding": "CARD:card-chow.finding1",
        "direction": "same",
        "relation": "additional_support",
    }
    return Comparison(**(base | more))


def test_a_plan_entry_sharing_only_the_population_or_unlocked_is_never_compared():
    on_metric = [Attribute(attribute="metric", atom_id="CARD:card-chow.finding1", same=True)]
    assert not _entry().comparable
    assert not _entry(statement_id="CMP1").comparable
    assert not _entry(attributes=on_metric).comparable
    assert _entry(attributes=on_metric, statement_id="CMP1").comparable
    # Code holds the plan to the comparisons the argument locked.
    keys = {"card-chow": "chow2024"}
    atoms = [F1_SCORE]
    (told,) = plan_problems(
        SynthesisPlan(
            comparisons=[_entry(finding="CARD:card-chow.finding1", attributes=on_metric)]
        ),
        atoms,
        keys,
        {"H1"},
        {},
    )
    assert "no locked comparison" in told
    locked = {("card-chow", "H1"): "CMP1"}
    assert (
        plan_problems(
            SynthesisPlan(comparisons=[_entry(attributes=on_metric)]), atoms, keys, {"H1"}, locked
        )
        == []
    )
    assert "locked_comparisons" in SYNTHESIS


def test_only_locked_comparisons_reach_the_plan_and_the_writer_is_given_their_words():
    cmp = _st(
        "CMP1",
        "comparison",
        "Andika Putra et al. reported a higher recall once first-semester features were added.",
        status="proposed",
        sources=["andikaputra2025"],
        links_from=["F1"],
        approved_text="Andika Putra et al. reported a higher recall once first-semester features "
        "were added [@andikaputra2025].",
    )
    blocked = cmp.model_copy(update={"statement_id": "CMP2", "status": "blocked"})
    statements = {**STATEMENTS_OF_RUN, "CMP1": cmp, "CMP2": blocked}
    keys = {"card-andika": "andikaputra2025"}
    assert locked_comparisons(statements, keys) == {("card-andika", "H1"): "CMP1"}
    on_metric = [Attribute(attribute="metric", atom_id=RECALL.atom_id, same=True)]
    entry = _entry(
        card_id="card-andika", finding=RECALL.atom_id, attributes=on_metric, statement_id="CMP1"
    )
    (planned,) = brief(SynthesisPlan(comparisons=[entry]), [RECALL], keys, statements)
    assert planned["comparison"] == {"statement": "CMP1", "text": cmp.approved_text}


def test_saying_two_results_run_the_same_way_sets_them_side_by_side():
    said = "This runs in the same direction as Chow's result [@chow2024]."
    assert SETS_BESIDE.search(said) and COMPARES.search(said)
    # The stored run's plan held the source as context: the sentence may not set it beside.
    plan = SynthesisPlan(
        comparisons=[_entry(card_id="card-chow", finding="CARD:card-chow.finding2")]
    )
    told = comparison_problems(
        [("discussion-3.s4", "comparison", said)], plan, [IMPORTANCE], {"card-chow": "chow2024"}
    )
    assert any("not compared" in p and "same direction" in p for p in told)


# ---------- an inconclusive result is read in its direction ----------
def test_an_inconclusive_result_is_read_in_the_direction_its_estimate_went():
    frame = _frame()
    x = Exchange(
        exchange_id="F2.framing",
        claim_id="F2",
        cq_id="framing",
        critic="scope",
        question="?",
    )
    answer = record_answer(x, STATEMENTS_OF_RUN["F2"], frame)
    # The gain was larger above the median than below it, against what H2 predicted.
    assert answer.outcome == "closed_from_record"
    assert answer.ruling.startswith("The estimate {{A2}} went against the direction H2 predicted")
    assert "the gain below" in answer.ruling and "{{A2-below}}" in answer.ruling
    assert "{{A2-above}}" in answer.ruling
    # v120: "the interval includes zero" alone answered nothing. The answer says that such an
    # interval is no evidence of no difference, and how large a difference the way the
    # hypothesis predicted it leaves open: the end of the interval on that side.
    assert "its interval includes zero but reaches {{A2.hi}}" in answer.ruling
    assert "cannot be ruled out" in answer.ruling
    assert "no clear difference, not evidence of none" in answer.ruling
    assert set(answer.reply_grounds) == {"A2", "A2-below", "A2-above", "A2.hi"}
    toward = record_answer(x.model_copy(update={"claim_id": "F3"}), STATEMENTS_OF_RUN["F3"], frame)
    assert "{{A3}} went in the direction H4 predicted" in toward.ruling
    assert "reaches {{A3.hi}}" in toward.ruling
    # The Discussion's words name what each estimate compares: two results read in one paragraph
    # are two sentences, not one said twice under another label (the stored run).
    assert answer.reply.startswith("The estimate of the gain below")
    assert toward.reply.startswith("The estimate of GB-E − LR-E went in the direction H4")
    assert answer.reply.split(" went ")[0] != toward.reply.split(" went ")[0]


def test_a_finding_keeps_the_keys_of_the_parts_its_difference_is_taken_between():
    findings = {s.hypothesis_id: s for s in seed(EVIDENCE, []) if s.type == "finding"}
    assert {"A2-below", "A2-above"} <= set(findings["H2"].keys)
    assert not {k for k in findings["H1"].keys if k.startswith("A2")}


def test_every_inconclusive_framing_is_read_in_the_discussion_beyond_the_three_acknowledgments():
    statements = dict(STATEMENTS_OF_RUN)
    conceded = [
        _x("C1", cq, "conceded", qualifier=q)
        for cq, q in (
            ("representative", "for students who sat a first-semester evaluation"),
            ("subgroups", "as an aggregate result across the cohorts"),
            ("size", "with differences of a few dropouts still possible"),
        )
    ]
    framing = [
        _x(f, "framing", "closed_from_record", ruling=f"The estimate of {f}.", challenge="")
        for f in ("F2", "F3")
    ]
    acks, omitted = acknowledgments([*conceded, *framing], statements, "C1", [], set(), {})
    places = {a.exchange_id: a.place for a in acks}
    assert places["F2.framing"] == places["F3.framing"] == "discussion"
    assert sum(p == "discussion" for p in places.values()) == 5
    assert not {o.item for o in omitted} & {"F2.framing", "F3.framing"}


def test_an_implication_drawn_only_from_a_blocked_conclusion_is_drawn_from_those_that_stand():
    from logos_writing.argument import Statement
    from logos_writing.steps.axis import reanchored

    def st(sid, kind, status="proposed", links=()):
        return Statement(
            statement_id=sid, type=kind, status=status, text=sid, links_from=list(links)
        )

    registry = {
        "F1": st("F1", "finding", "supported"),
        "C1": st("C1", "conclusion", links=["F1"]),
        "C2": st("C2", "conclusion", "blocked", ["F1"]),
        "IMP1": st("IMP1", "implication", links=["C2"]),
        "IMP2": st("IMP2", "implication", links=["C1", "C2"]),
    }
    out = reanchored(registry)
    assert out["IMP1"].links_from == ["C1"]
    assert out["IMP2"].links_from == ["C1"]
    assert out["C2"].links_from == ["F1"]


def test_a_conclusion_says_what_the_findings_answer_not_what_they_leave_open():
    # The stored runs: every sentence that stated the main point carried its open part again.
    for said in (
        "First-semester information can improve the risk ranking, while evidence does not "
        "resolve whether its benefit varies by admission-grade group.",
        "First-semester records add useful information, while the results do not establish a "
        "larger gain for the below-median group.",
        "First-semester information adds value, while subgroup variation in that gain was not "
        "demonstrated; H1 was {{H1.verdict}}.",
    ):
        (told,) = open_in_conclusion_problems(said)
        assert "not what they leave open" in told
    assert (
        open_in_conclusion_problems(
            "In these data, first-semester results add to what enrolment data tell about which "
            "students drop out; H1 was {{H1.verdict}}."
        )
        == []
    )


def test_a_conclusion_gives_the_answer_and_a_comparison_names_its_source():
    from logos_writing.steps.axis import ANONYMOUS

    # The stored runs: "…, answering affirmatively whether it adds to enrolment information".
    for said in (
        "The first-semester record adds useful information, answering affirmatively whether it "
        "adds to enrolment information.",
        "The findings answer that first-semester information adds predictive value.",
    ):
        assert any("says the answer" in p for p in open_in_conclusion_problems(said))
    assert ANONYMOUS.search("The source reported that performance improved; this study found …")
    assert not ANONYMOUS.search("Andika Putra et al. (2025) reported that performance improved.")


def test_what_three_or_more_reviewed_studies_show_together_is_a_locked_background():
    from types import SimpleNamespace as NS

    from logos_writing.steps.axis import reviewed_together_problems

    reviewed = ["a2020", "b2021", "c2022"]
    one_each = [NS(type="background", status="established", sources=["a2020"])]
    assert reviewed_together_problems(one_each, reviewed)
    together = [NS(type="background", status="established", sources=["a2020", "c2022"])]
    assert reviewed_together_problems(together, reviewed) == []
    # What they show together is one claim about them all, never two findings set side by side
    # (v128: "One study reported …, while another reported …", which the writer split in two).
    listed = [
        NS(
            statement_id="BG2",
            type="background",
            status="established",
            sources=["a2020", "c2022"],
            text="One study reported higher recall with semester grades, while another reported "
            "that the area under the curve rose across semesters.",
        )
    ]
    assert "side by side" in reviewed_together_problems(listed, reviewed)[0]
    shared = [
        NS(
            statement_id="BG2",
            type="background",
            status="established",
            sources=["a2020", "c2022"],
            text="Studies of this record report that semester grades improve dropout prediction, "
            "and none reports recall at a fixed contact capacity.",
        )
    ]
    assert reviewed_together_problems(shared, reviewed) == []
    # A blocked one is not locked; with two studies each is said on its own.
    blocked = [NS(type="background", status="blocked", sources=["a2020", "c2022"])]
    assert reviewed_together_problems(blocked, reviewed)
    assert reviewed_together_problems(one_each, reviewed[:2]) == []
    assert "how they stand together" in STATEMENTS


def test_a_conclusion_drawn_only_from_exploratory_results_is_sent_back():
    from logos_writing.steps.axis import exploratory_claim_problems

    statements = {
        "FX": Statement(
            statement_id="FX", type="finding", status="tested", text="x", keys=["X1-gain"]
        ),
        "F1": Statement(
            statement_id="F1", type="finding", status="tested", text="y", keys=["H1-main"]
        ),
        "C2": Statement(
            statement_id="C2", type="conclusion", status="proposed", text="z", links_from=["FX"]
        ),
        "C1": Statement(
            statement_id="C1",
            type="conclusion",
            status="proposed",
            text="w",
            keys=["H1.verdict"],
            links_from=["F1", "FX"],
        ),
    }
    (told,) = exploratory_claim_problems("C2", statements, {"X1-gain"})
    assert "rests only on exploratory analyses (X1-gain)" in told
    # one confirmatory finding under it is enough; a verdict alone is no result
    assert exploratory_claim_problems("C1", statements, {"X1-gain"}) == []


def test_a_conclusion_that_draws_on_another_s_findings_says_its_point_again():
    """v139: C1 was drawn from F1, F2 and F3 and ended on what C2 concluded from F2 and F3.
    Conclusions drawn from findings of their own stand, and so do two drawn from the same
    findings, which may claim different things."""
    from types import SimpleNamespace as St

    from logos_writing.steps.axis import twin_conclusion_problems

    def given(**links):
        made = {
            f: St(statement_id=f, type="finding", status="supported", links_from=[])
            for f in ("F1", "F2", "F3")
        }
        for sid, drawn in links.items():
            made[sid] = St(
                statement_id=sid, type="conclusion", status="supported", links_from=drawn
            )
        return made

    (told,) = twin_conclusion_problems(given(C1=["F1", "F2", "F3"], C2=["F2", "F3"]))
    assert told.startswith("statement C1: it is drawn from F2, F3, which C2 concludes from")
    for apart in (
        {"C1": ["F1"], "C2": ["F2", "F3"]},
        {"C1": ["F1", "F2"], "C2": ["F2", "F3"]},
        {"C1": ["F1"], "C2": ["F1"]},
    ):
        assert twin_conclusion_problems(given(**apart)) == []


def test_each_line_of_prior_work_the_evidence_gives_is_reviewed():
    """v139: the evidence gave four lines of prior work and the paper reviewed two, so its
    Related work was two short paragraphs. A line with two readable studies or more is said in
    a gap or a background that cites at least two of them."""
    from types import SimpleNamespace as St

    from logos_writing.paper import ResearchGap
    from logos_writing.steps.axis import unreviewed_work_problems

    research = {
        "G1": ResearchGap("G1", "what the first semester adds", ["feng2026", "putra2025"]),
        "G2": ResearchGap("G2", "leakage", ["kaufman2012", "kapoor2023", "feng2026"]),
        "G3": ResearchGap("G3", "one study", ["glandorf2024"]),
    }

    def given(*cited):
        return {
            f"BG{n}": St(type="background", status="supported", sources=list(keys))
            for n, keys in enumerate(cited, 1)
        }

    (told,) = unreviewed_work_problems(given(["feng2026", "putra2025"]), research, set())
    assert told.startswith("no gap or background says how the studies of G2 stand together")
    reviewed = given(["feng2026", "putra2025"], ["kaufman2012", "kapoor2023"])
    assert unreviewed_work_problems(reviewed, research, set()) == []
    # A study whose content could not be read is no study to review.
    assert (
        unreviewed_work_problems(
            given(["feng2026", "putra2025"]), research, {"kapoor2023", "kaufman2012"}
        )
        == []
    )


def test_every_study_of_a_gap_the_paper_words_its_own_from_is_cited_by_a_statement():
    """v141: the record's gap rested on six studies, one of which already reported triage under
    limited capacity; the paper's gap left that study out, and the Introduction cited it for
    what it never said."""
    from types import SimpleNamespace as St

    from logos_writing.paper import ResearchGap
    from logos_writing.steps.axis import left_out_study_problems

    research = {
        "G1": ResearchGap("G1", "the gain at a fixed share", ["feng2026", "putra2025", "wiji2026"]),
        "G2": ResearchGap("G2", "leakage", ["kaufman2012", "kapoor2023"]),
    }
    gap = St(type="gap", status="established", sources=["feng2026", "putra2025"], from_gaps=["G1"])
    (told,) = left_out_study_problems({"GAP1": gap}, research, set())
    assert told.startswith("G1 rests on 3 studies and no gap or background cites wiji2026")
    # A background that says what the study reports answers it; so does leaving it unreadable.
    said = St(type="background", status="established", sources=["wiji2026"], from_gaps=[])
    assert left_out_study_problems({"GAP1": gap, "BG7": said}, research, set()) == []
    assert left_out_study_problems({"GAP1": gap}, research, {"wiji2026"}) == []
    # A gap of the record the paper's gap is not worded from is held to nothing here.
    assert not any("G2" in p for p in left_out_study_problems({"GAP1": gap}, research, set()))


def test_a_source_whose_sentence_does_not_bear_a_statement_out_is_not_cited_for_it():
    """v139: the gap cited six studies; the reader found the sentences of three did not say
    what the gap said of them, and the paper cited all six. A sentence read as off its source
    is dropped, and its source with it when no other sentence of that source bears the
    statement out."""
    from logos_writing.steps.axis import borne_out

    spans = {
        "feng#1": {"source": "feng"},
        "feng#2": {"source": "feng"},
        "putra#1": {"source": "putra"},
        "behr#1": {"source": "behr"},
    }
    sources, rests = ["feng", "putra", "behr"], ["feng#1", "feng#2", "putra#1", "behr#1"]
    labels = {"feng#1": "unsupported", "feng#2": "supported", "putra#1": "supported"}
    # One sentence of a source is off, another bears it out: the source stays on that one.
    assert borne_out(sources, rests, labels, spans) == (sources, ["feng#2", "putra#1", "behr#1"])
    labels["behr#1"] = "contradicted"
    assert borne_out(sources, rests, labels, spans) == (["feng", "putra"], ["feng#2", "putra#1"])
    # Nothing bears it out: it keeps what it was given, and the finding stays an open issue.
    none = dict.fromkeys(rests, "unsupported")
    assert borne_out(sources, rests, none, spans) == (sources, rests)


def test_the_reader_of_a_citation_reads_the_source_sentence_in_its_abstract(monkeypatch):
    """v139: "The ROC-AUC values were 0.836, 0.917 and 0.935, respectively." was read alone and
    found to say nothing of first-semester records; the sentences before it say which model
    each value is of. The reader is given the abstract the sentence stands in."""
    from types import SimpleNamespace as St

    from logos_writing.steps import axis

    asked = {}

    def ask(ctx, name, *, role, system, task, schema, check):
        asked.update(task)
        return schema(checks=[]), []

    monkeypatch.setattr(axis, "ask", ask)
    sentence = "The ROC-AUC values were 0.836, 0.917 and 0.935, respectively."
    abstract = "Model E used enrolment data. Model S1 added the first semester. " + sentence
    gap = St(
        statement_id="GAP1", type="gap", status="open", text="t", spans=["feng#1"], from_gaps=[]
    )
    spans = {"feng#1": {"source": "feng", "text": sentence}}
    axis.source_checks(None, "source-check-0", [gap], spans, {}, {"feng": abstract})
    (pair,) = asked["pairs"]
    assert pair["source_sentence"] == sentence and pair["source_context"] == abstract
    assert "read the sentence in it" in axis.SOURCE_CHECK


def test_a_finding_with_prior_results_beside_it_is_compared_or_the_writer_says_why_not():
    """v139: three findings had prior results beside them and the paper compared one. A finding
    the task gives prior results for is set beside one of them, or named with why none of them
    is on its own question; a finding with no prior result beside it needs neither."""
    from types import SimpleNamespace as St

    from logos_writing.steps.axis import left_uncompared, uncompared_problems

    pairs = [
        {"finding": "F1", "source": "putra2025"},
        {"finding": "F2", "source": "feng2026"},
        {"finding": "F2", "source": "behr2020"},
        {"finding": "F2", "source": "feng2026"},
    ]
    given = {
        "F1": St(type="finding", status="supported", links_from=[]),
        "F2": St(type="finding", status="supported", links_from=[]),
        "F3": St(type="finding", status="supported", links_from=[]),
        "CMP1": St(type="comparison", status="proposed", links_from=["F1"]),
    }
    assert left_uncompared(given, pairs) == {"F2": ["feng2026", "behr2020"]}
    (told,) = uncompared_problems(given, pairs, {})
    assert told.startswith("finding F2: comparable_results give prior results beside it (feng2026")
    assert uncompared_problems(given, pairs, {"F2": " "}) == [told]
    assert uncompared_problems(given, pairs, {"F2": "they score single models"}) == []
    given["CMP2"] = St(type="comparison", status="proposed", links_from=["F2"])
    assert uncompared_problems(given, pairs, {}) == []
    # A blocked comparison compares nothing.
    given["CMP2"].status = "blocked"
    assert uncompared_problems(given, pairs, {}) == [told]


def test_a_conclusion_says_what_was_shown_never_only_what_can_be():
    """COIL runs c8ae194c and 8e6e2995 proposed these two as the paper's main claim."""
    for said in (
        "The findings suggest that probability accuracy and ranking can respond differently to "
        "class weighting on COIL 2000, as the hypothesized shift predicts.",
        "The findings suggest that the consequences of balanced weighting can be addressed by a "
        "correction without refitting the model; H1 was {{H1.verdict}}.",
        "The results suggest that, on these rows, the two measures may differ.",
    ):
        (told,) = only_possible_problems(said)
        assert "not what can be" in told
    assert not only_possible_problems(
        "The results suggest that, on the evaluated rows, balanced class weights worsened the "
        "probability accuracy of the model and left its ranking within the margin, whereas a "
        "correction that anyone can apply brought the score back; H1 was {{H1.verdict}}."
    )


def test_code_rules_a_concession_that_says_nothing_new_answered():
    """COIL run 52a0fa62: told of two such rulings, the judge wrote all nine again to say what it
    had been told to, 47 seconds."""
    from logos_writing.steps.debate import answer_restated

    frame = _frame()
    x = _x("C1", "representative", challenge_grounds=["LIM-condition-1", "LIM-time-split"])
    y = _x("C1", "size")
    known = {e.exchange_id: e for e in (x, y)}

    def ruled(first: str, second: str) -> JudgeOut:
        return JudgeOut(
            rulings=[
                Ruling(exchange_id=e.exchange_id, outcome="conceded", reason="r", qualifier=q)
                for e, q in ((x, first), (y, second))
            ]
        )

    own = "for students who sat a first-semester evaluation"
    out = answer_restated(
        ruled("within this institution and the evaluated splits", own), [x, y], known, frame
    )
    first, second = out.rulings
    assert (first.outcome, first.qualifier) == ("answered", "")
    assert first.grounds == ["LIM-condition-1", "LIM-time-split"]
    # One that says a limit of its own stands, and a later one that repeats it is answered.
    assert (second.outcome, second.qualifier) == ("conceded", own)
    assert check_rulings(out, [x, y], known, frame) == []
    out = answer_restated(ruled(own, own), [x, y], known, frame)
    assert [r.outcome for r in out.rulings] == ["conceded", "answered"]


def test_a_threat_that_does_not_apply_is_named_to_the_critics_with_its_reason_alone():
    from logos_writing.steps.debate import threats_brief

    read = {"mechanism": "m", "mitigation": "x", "ground": "g", "refs": ["protocol"], "why": ""}
    applies = {"threat": "a", "name": "A", "applies": "yes", **read}
    apart = {"threat": "b", "name": "B", "applies": "no", "second_reader": "agree", **read}
    doubted = {**apart, "threat": "c", "second_reader": "disagree"}
    told = {t["threat"]: t for t in threats_brief([applies, apart, doubted])}
    assert "mechanism" in told["a"] and "why" not in told["a"]
    assert "mechanism" not in told["b"] and told["b"]["ground"] == "g"
    assert "mechanism" in told["c"]
