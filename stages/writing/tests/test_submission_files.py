"""The files that go with a paper read as the paper does. The package of COIL run 1356f196 printed
raw marks in its cover letter, the platform's addresses in its datasheet, "not_fixed" in its answer
to the reviewers, a checklist that called a reported thing not applicable, and each limit of the
study twice, while the paper itself was right."""

import json
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.document import cross_checks
from logos_writing.edits import paired
from logos_writing.evidence import build_evidence, said_by_flag
from logos_writing.exhibits import main_table
from logos_writing.package import letters, reporting, supplement
from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
from logos_writing.steps.axis import record_key_problems, seed
from logos_writing.steps.export import limits_said
from logos_writing.steps.revision import Response, checked, response_letter
from logos_writing.threat_reading import stating
from logos_writing.verbalize import SUPPLEMENTARY, supplementary_of
from logos_writing.verify import recorded

from .support.data import erp_bytes
from .test_desk import _frame, _paper
from .test_record_words import _evidence


def _changed(change) -> bytes:
    doc = json.loads(erp_bytes())
    change(doc)
    return json.dumps(doc).encode()


def _with(paper: Paper, section_id: str, *texts: str) -> Paper:
    """The paper with one section of these sentences, one paragraph each, in the paper's order."""
    order = ("introduction", "data", "methods", "results", "discussion", "limitations")
    section = WrittenSection(
        section_id=section_id,
        heading=section_id.title(),
        paragraphs=[
            DraftParagraph(paragraph_id=f"{section_id}-{100 + n}", sentences=[Sentence(text=t)])
            for n, t in enumerate(texts, start=1)
        ],
    )
    kept = [s for s in paper.sections if s.section_id != section_id]
    return paper.model_copy(
        update={"sections": sorted([*kept, section], key=lambda s: order.index(s.section_id))}
    )


def _row(paper: Paper, frame, standard: str, item: str, matter=()) -> reporting.Row:
    rows = reporting.checklist(paper, frame, list(matter))
    return next(r for r in rows if (r.item.standard, r.item.item_id) == (standard, item))


# ---------- the answer to the reviewers ----------
def _issue(key: str, **more) -> dict:
    return {
        "issue_id": key, "reviewer": "method", "severity": "major", "locator": "methods-1.s1",
        "issue": "The split is not said.", **more,
    }  # fmt: skip


def test_the_answer_to_the_reviewers_says_what_the_researcher_decided_and_why():
    log = [
        {
            "round": 1,
            "issues": [
                _issue("m-1", outcome="fixed"),
                _issue("m-2", outcome="not_fixed", note="No revised part answered it."),
                _issue("m-3", outcome="not_fixed", note="No revised part answered it."),
            ],
            "diff": [{"sentence_id": "methods-1.s1"}],
        },
        {"round": 2, "issues": []},
    ]
    decided = {
        "m-2": {"decision": "override", "reason": "The Methods give it.", "by": "0000-aa"},
        "m-4": {"decision": "open", "reason": "True: the record does not say.", "by": "0000-aa"},
    }
    backlog = [
        {"comment_id": k, "reviewer": "evidence", "severity": "minor", "issue": f"Issue {k}."}
        for k in ("m-1", "m-4", "m-5")
    ]
    said = response_letter(log, decided, backlog)
    assert "Response: Changed. In methods-1.s1." in said
    # the researcher's own reason answers an issue the text did not change for
    assert "Response: Not changed. The Methods give it." in said
    assert "Response: Not changed. No revised part answered it." in said
    # an issue decided at sign-off that no revision was asked for is answered too, and only it
    assert "## Decided at sign-off, without a revision" in said
    assert "Issue m-4." in said and "Left open. True: the record does not say." in said
    assert "m-5" not in said and "0000-aa" not in said and "not_fixed" not in said
    # with nothing decided the letter is the rounds alone
    assert "Decided at sign-off" not in response_letter(log)


def test_what_the_researcher_leaves_open_of_a_changed_text_is_said():
    log = [
        {
            "round": 1,
            "issues": [
                _issue("m-1", outcome="fixed"),
                _issue("m-2", outcome="fixed"),
            ],
            "diff": [{"sentence_id": "methods-1.s10"}],
        }
    ]
    decided = {
        "m-1": {"decision": "open", "reason": "True: the split is not in the Methods."},
        "m-2": {"decision": "override", "reason": "The Methods now give it."},
    }
    said = response_letter(log, decided)
    left = "Response: Changed. In methods-1.s10. Left open. True: the split is not in the Methods."
    assert left in said
    assert "Response: Changed. In methods-1.s10. The Methods now give it." in said


def test_a_sentence_that_only_moved_did_not_change():
    split = paired(["a b", "c d", "e f"], ["a", "b", "c d", "e f g"])
    assert [x for x in split if None not in x][1:] == [(1, 2), (2, 3)] and len(split) == 4
    assert paired(["a", "b"], ["b"]) == [(0, None), (1, 0)]
    before = _paper()
    doc = json.loads(before.model_dump_json())
    part = next(x for x in doc["sections"] if len(x["paragraphs"][0]["sentences"]) > 1)
    first = part["paragraphs"][0]
    moved = f"{first['paragraph_id']}.s2"
    first["sentences"].insert(0, first["sentences"][0] | {"text": "One sentence came first."})
    after = Paper.model_validate(doc)
    said = letters.changes_since(before, after, {})
    assert "0 changed, 1 added, 0 removed." in said and "One sentence came first." in said
    issues = [{"comment_id": "m-1", "locator": moved, "reviewer": "method"}]
    answered = [Response(issue_id="m-1", outcome="fixed")]
    assert checked(answered, issues, before, after)[0].outcome == "not_fixed"


def test_the_changes_between_versions_print_values_as_the_paper_does():
    before = _paper()
    after = Paper.model_validate_json(
        before.model_dump_json().replace("a large gain", "a gain of {{A1}}")
    )
    said = letters.changes_since(before, after, {}, lambda t: t.replace("{{A1}}", "0.116"))
    assert "after: The gain was a gain of 0.116." in said and "{{" not in said


# ---------- the reporting checklist ----------
def _copies(doc) -> None:
    """A record whose check for copied rows failed, with no analysis that repeats a result."""
    doc["results"]["checks"] = [
        {
            "check_id": "H1-L4", "analysis_id": "A2", "status": "violated",
            "assumption": "No row of the scoring fold is a copy of a training row.",
            "evidence": "127 of the 6,875 scoring rows have the values of a training row. If "
            "they are one unit, ask for 2 columns.",
        }
    ]  # fmt: skip
    doc["results"]["comparisons"] = [
        c for c in doc["results"]["comparisons"] if c["role"] != "robustness"
    ]
    for u in doc["protocol"]["specification"]["units"]:
        u["nested_in"] = None


def test_copied_rows_the_paper_counts_are_reported_and_no_cluster_is_not_applicable():
    frame = _frame(_changed(_copies))
    told = "Of the 6,875 scoring rows, 127 copy a training row."
    found = _row(_with(_paper(), "methods", "We split the rows.", told), frame, "REFORMS", "6b")
    assert (found.state, found.where) == ("reported", "methods-102.s1")
    assert found.place == "Methods, paragraph 2, sentence 1"
    # a paper that never gives the count leaves it out, though the record holds it
    silent = _row(_with(_paper(), "methods", "We split 6,875 rows."), frame, "REFORMS", "6b")
    assert (silent.state, silent.record) == ("missing", True)
    for item in ("12d", "23b"):
        apart = _row(_paper(), frame, "TRIPOD+AI", item)
        assert apart.state == "not_applicable" and "no cluster" in apart.note


def test_a_year_in_the_name_of_the_data_is_no_date_they_cover():
    def named(doc) -> None:
        doc["provenance"]["data"][0]["name"] = "Ward Benchmark (WARDS 2000)"
        doc["protocol"]["specification"]["population"] = "patients in the WARDS 2000 data"

    frame = _frame(_changed(named))
    data = "We used the Ward Benchmark (WARDS 2000), the WARDS 2000 data."
    asked = _row(_with(_paper(), "data", data), frame, "TRIPOD+AI", "5b")
    assert (asked.state, asked.record) == ("placeholder", False)
    dated = _row(
        _with(_paper(), "data", data, "The stays date from 1998."), frame, "TRIPOD+AI", "5b"
    )
    assert (dated.state, dated.where) == ("reported", "data-102.s1")

    # a period the record's population gives and the paper leaves out is the paper's to say
    def period(doc) -> None:
        named(doc)
        doc["protocol"]["specification"]["population"] = "patients admitted in 1998"

    left = _row(_with(_paper(), "data", data), _frame(_changed(period)), "TRIPOD+AI", "5b")
    assert (left.state, left.record) == ("missing", True)


def test_the_checklist_looks_where_an_item_is_told_before_anywhere_else():
    code = WrittenSection(
        section_id="code_availability",
        heading="Code availability",
        paragraphs=[
            DraftParagraph(
                paragraph_id="code-1",
                sentences=[Sentence(text="The analysis is reproduced by one command.")],
            )
        ],
    )
    paper = _with(
        _paper(), "methods", "An attempt failed and the code was run again.", "We tried resampling."
    )
    frame = _frame()
    found = _row(paper, frame, "REFORMS", "2e", [code])
    assert found.where == "code-1.s1" and found.place == "Code availability, sentence 1"
    # a way of resampling the classes is no uncertainty of a result
    assert _row(paper, frame, "REFORMS", "7b").state == "missing"


def test_each_declaration_the_authors_owe_stands_at_its_own_place():
    owed = "[[To be completed by the authors: {}]]"
    declarations = WrittenSection(
        section_id="declarations",
        heading="Declarations",
        paragraphs=[
            DraftParagraph(paragraph_id=f"decl-{n}", sentences=[Sentence(text=t)])
            for n, t in enumerate(
                (
                    f"Funding: {owed.format('funding')}",
                    f"Competing interests: {owed.format('competing interests')}",
                ),
                start=1,
            )
        ],
    )
    rows = [_row(_paper(), _frame(), "TRIPOD+AI", i, [declarations]) for i in ("18a", "18b")]
    assert [(r.state, r.where) for r in rows] == [
        ("placeholder", "decl-1.s1"),
        ("placeholder", "decl-2.s1"),
    ]
    given = declarations.model_copy(deep=True)
    given.paragraphs[0].sentences[0].text = "Funding: none."
    assert _row(_paper(), _frame(), "TRIPOD+AI", "18a", [given]).state == "reported"


# ---------- the tables ----------
def test_a_hypothesis_of_equivalence_reads_supported_in_the_table_as_in_the_text():
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    for j in evidence.judgements:
        if j.hypothesis_id == "H1":
            object.__setattr__(j, "verdict", "equivalent")
    table = main_table(evidence)
    cell = table.header.index("Verdict")
    assert next(r[cell] for r in table.rows if r[0] == "A1") == "supported (equivalent)"


def test_the_table_says_which_exploratory_rows_have_another_unit_of_analysis():
    def folds(doc) -> None:
        for a in doc["protocol"]["specification"]["analyses"]:
            a["unit_of_analysis"] = "fold" if a["analysis_id"] == "SA" else "row, resampled by unit"

    assert "The unit of analysis of SA is the fold." in main_table(_evidence(folds)).caption
    # rows of the planned ones' unit need no word on it, nor does an analysis with no row (A4)
    assert "The unit of analysis of" not in main_table(_evidence(lambda doc: None)).caption


def test_a_mean_of_the_main_table_is_held_to_the_runs_the_supplement_lists():
    frame = _frame()
    asked = "a mean of the main table is not the mean of its runs"
    metric = frame.evidence.pkg.protocol.specification.metrics[0].name
    listed = (
        "## Supplementary Table S1: Runs\n\n"
        "| Run | Treatment | Seed | Split | Metric | Value | Status |\n"
        "|---|---|---|---|---|---|---|\n"
        f"| r1 | LR-E | 1 | s | {metric} | 0.4012 | ok |\n"
        f"| r2 | LR-E | 2 | s | {metric} | 0.4030 | ok |\n"
        f"| r3 | GB-E | 1 | s | {metric} | −0.0005 | ok |\n"
    )
    body = (
        "# T\n\n## Methods\n\nx\n\n## Results\n\n"
        f"| Id | Treatment | {metric} | Runs |\n|---|---|---|---|\n"
        "| LR-E | Logistic | {} | 2 |\n| GB-E | Boosting | −0.0005 | 1 |\n\n## References\n"
    )
    assert cross_checks(frame, body.format("0.402"), listed, "")[asked] == []
    wrong = cross_checks(frame, body.format("0.413"), listed, "")[asked]
    assert len(wrong) == 1 and "table 0.413, runs 0.402" in wrong[0]


def test_a_table_of_runs_is_named_for_the_values_it_holds():
    pkg = ExperimentResultPackage.model_validate_json(erp_bytes())
    assert supplementary_of(pkg) == SUPPLEMENTARY  # every run has its values

    def sealed_only(doc) -> None:
        keep = doc["results"]["observations"][0]["run_id"]
        doc["results"]["observations"] = [
            o for o in doc["results"]["observations"] if o["run_id"] == keep
        ]

    some = ExperimentResultPackage.model_validate_json(_changed(sealed_only))
    assert supplementary_of(some)["S1"] != SUPPLEMENTARY["S1"]
    text = "\n".join(supplement.s1(some))
    assert "The 1 runs above" in text and "enter the paper through the analyses" in text
    assert "enter the paper through" not in "\n".join(supplement.s1(pkg))


# ---------- the datasheet and the model card ----------
#: A file of the platform's own, as its record gives it.
PLATFORM = "dataset-version:0d7332d7-0000-4000-8000-000000000000"


def test_the_datasheet_prints_no_address_of_the_platform_and_asks_the_authors_for_the_rest():
    def bare(doc) -> None:
        d = doc["provenance"]["data"][0]
        d |= {"uri": PLATFORM, "license": None, "citation": None}
        d |= {"classes": {}, "facts": {"positive_rate": 0.059661983302789656, "rows_kept": 9822}}

    sheet = supplement.datasheet(_evidence(bare))
    assert "dataset-version" not in sheet and "None" not in sheet
    assert "classes before exclusions" not in sheet
    assert "0.059661983302789656" not in sheet and "9,822" in sheet
    assert "licence: [[To be completed by the authors:" in sheet
    kept = supplement.datasheet(_evidence(lambda doc: None))
    assert "file " in kept and "classes before exclusions: " in kept


def test_the_model_card_rounds_as_the_paper_does_and_says_each_limit_once():
    evidence = _evidence(lambda doc: None)
    card = supplement.model_card(evidence, [], [])
    table = {r[0]: r for r in main_table(evidence).rows}
    estimate = main_table(evidence).header.index("Estimate")
    for c in evidence.pkg.results.comparisons:
        if c.role == "primary":
            line = next(x for x in card.split("\n") if x.startswith(f"- {c.comparison_id} ("))
            assert table[c.comparison_id][estimate] in line


# ---------- one limit, stated once ----------
SHARED = "Extreme values of the wage are kept as they are: they are genuine."


def _twice(doc) -> None:
    """A record that gives one limit as a flag on a result and again as a condition."""
    doc["results"]["flags"] = [
        {"flag_id": "L1", "affected_ids": ["A1"], "severity": "warning", "rationale": SHARED}
    ]
    doc["quality"]["assurance"]["conditions"] = ["The file holds one institution.", SHARED]


def test_a_limit_the_record_gives_as_a_flag_and_as_a_condition_is_one_statement():
    evidence = _evidence(_twice)
    assert said_by_flag(evidence.pkg, evidence.obligations) == {"condition-2": "L1"}
    limits = {s.statement_id: s for s in seed(evidence, []) if s.type == "limitation"}
    assert limits["LIM-L1"].obligations == ["flag-L1", "condition-2"]
    assert "LIM-condition-1" in limits and "LIM-condition-2" not in limits
    # its words are the record's, once; the condition's place still leads to it
    frame = _frame(_changed(_twice))
    assert recorded(limits["LIM-L1"], frame).count("Extreme values") == 1
    carrying = {o: sid for sid, s in limits.items() for o in s.obligations}
    assert stating(["assurance.conditions.1"], set(limits), carrying) == ["LIM-L1"]
    assert stating(["assurance.conditions.0"], set(limits), carrying) == ["LIM-condition-1"]
    # a flag may be worded with what it measured, as before it carried the condition
    worded = limits["LIM-L1"].model_copy(update={"text": "The wage held for {{A1}} and {{A2}}."})
    assert record_key_problems(worded, limits, evidence) == []


def test_a_flag_that_carries_its_condition_is_the_limitations_to_state():
    from logos_writing.journal import stated_as_limit

    limits = {s.statement_id: s for s in seed(_evidence(_twice), []) if s.type == "limitation"}
    assert "LIM-L1" in stated_as_limit(limits)

    def once(doc) -> None:
        _twice(doc)
        doc["quality"]["assurance"]["conditions"] = ["The file holds one institution."]

    alone = {s.statement_id: s for s in seed(_evidence(once), []) if s.type == "limitation"}
    assert "LIM-L1" not in stated_as_limit(alone)


def test_a_flag_that_carries_its_condition_keeps_the_place_of_that_condition():
    from logos_writing.blueprint import limitation_slots

    def slot_of(change) -> object:
        frame = _frame(_changed(change))
        mine = [s for s in seed(frame.evidence, []) if s.type == "limitation"]
        frame.statements |= {s.statement_id: s for s in mine}
        slots = limitation_slots(mine, frame, ["scope", "data", "design", "conditions"])
        return next(s for s in slots if "LIM-L1" in s.statements)

    def once(doc) -> None:
        _twice(doc)
        doc["quality"]["assurance"]["conditions"] = []

    assert (slot_of(_twice).moves, slot_of(once).moves) == (["scope"], ["data"])


def test_the_model_card_s_limits_are_the_record_s_words_each_once():
    frame = _frame(_changed(_twice))
    frame.statements |= {
        s.statement_id: s for s in seed(frame.evidence, []) if s.type == "limitation"
    }
    said = limits_said(frame)
    assert len(said) == len(set(said)) and sum("Extreme values" in x for x in said) == 1
    assert not any(x.startswith("warning:") or "say it as a possibility" in x for x in said)


def test_all_that_a_locked_secondary_analysis_found_may_be_said():
    def many(doc) -> None:
        spec = doc["protocol"]["specification"]
        base = dict(spec["analyses"][0])
        spec["analyses"].append(
            {**base, "analysis_id": "P1", "analysis_class": "exploratory", "secondary": True}
        )
        doc["results"]["descriptives"] += [
            {
                "descriptive_id": f"P1-{n}", "analysis_id": "P1", "metric_id": None,
                "label": f"value {n}", "value": 0.1 * n, "n": None, "unit": "share",
                "run_ids": [], "basis": "computed on the sealed rows",
            }
            for n in range(1, 20)
        ]  # fmt: skip

    notes = {s.statement_id: s for s in seed(_evidence(many), []) if s.type == "note"}
    assert len(notes["N-P1"].keys) == 19


def test_a_statement_with_no_words_of_its_own_is_told_by_its_premise():
    from logos_writing.free import said_by_statement

    frame = _frame()
    assert said_by_statement("C1", frame) == ("The first-semester record improves early warning.")
    note = next(s for s in seed(frame.evidence, []) if s.type == "note" and s.keys)
    frame.statements[note.statement_id] = note
    assert not (note.approved_text or note.text) or said_by_statement(note.statement_id, frame)
    bare = note.model_copy(update={"text": "", "approved_text": None})
    frame.statements[note.statement_id] = bare
    assert said_by_statement(note.statement_id, frame).strip()


def test_words_a_sentence_quotes_from_its_own_approved_statement_follow_from_it():
    from logos_writing.verify import Item, said_by_its_own

    frame = SimpleNamespace(statements={"C1": object()})
    item = Item("discussion-1.s1", "x", ["C1"], "discussion")
    item.own = {
        "S:C1": "Weights shift the logit by a constant that preserves the ranking of the rows, "
        "so the correction restores the score."
    }
    quoted = "a constant that preserves the ranking of the rows"
    assert said_by_its_own(quoted, item, frame)
    # fewer words, words of its own making, or a statement it does not carry are still judged
    assert not said_by_its_own("preserves the ranking", item, frame)
    assert not said_by_its_own(f"{quoted}, which proves the mechanism", item, frame)
    assert not said_by_its_own(quoted, Item("d.s2", "x", [], "discussion"), frame)
