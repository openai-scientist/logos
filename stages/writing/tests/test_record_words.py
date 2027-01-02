"""Code's sentences and captions say the record in a reader's words, and a study the literature
review kept is citable from what its abstract says. C01's second paper printed "The 1 split held
559 records", "one run on each of 1 splits", "rows nested in col0s" and "(group F)", and cited 2 of
the 10 kept studies, because 8 cards held the reviewer's note or a full-text quote, not a sentence
of the abstract."""

import json

from logos_contract.artifacts import EvidenceArtifact, ExperimentResultPackage

from logos_writing.cards import card_atoms
from logos_writing.evidence import build_evidence
from logos_writing.exhibits import models_table
from logos_writing.package import reporting
from logos_writing.sources import Source
from logos_writing.steps.signoff import back_matter
from logos_writing.tokens import render
from logos_writing.verbalize import code_sections

from .support.data import erp_bytes


def _evidence(change) -> object:
    doc = json.loads(erp_bytes())
    change(doc)
    return build_evidence(ExperimentResultPackage.model_validate(doc))


def _section(evidence, section_id: str) -> str:
    sec = code_sections(evidence, [], {})[section_id]
    return render(" ".join(p.text for p in sec.paragraphs), evidence.ledger, {}, lambda k: "")


def _one_split(doc):
    splits = doc["design"]["randomization"]["splits"]
    del splits[1:]
    for c in doc["results"]["comparisons"]:
        c["per_seed"] = None


def test_one_split_is_the_split_never_each_of_the_1_splits():
    evidence = _evidence(_one_split)
    methods = _section(evidence, "methods")
    assert "Each of the 1 splits" not in methods
    assert " The split (" in methods
    table = models_table(evidence)
    assert "on each of 1 splits" not in table.caption


def test_a_unit_is_nested_in_another_unit_by_its_name_never_its_id():
    def nested(doc):
        spec = doc["protocol"]["specification"]
        spec["units"] = [
            {"unit_id": "row", "name": "Row", "definition": "one row", "nested_in": "col0"},
            {"unit_id": "col0", "name": "Sample code number", "definition": "a code",
             "nested_in": None},
        ]  # fmt: skip

    data = _section(_evidence(nested), "data")
    assert "rows are nested in sample code numbers" in data
    assert "col0s" not in data


def test_one_input_group_is_named_by_what_it_holds_without_its_id():
    def one_group(doc):
        spec = doc["protocol"]["specification"]
        spec["inputs"] = spec["inputs"][:1]
        for t in spec["treatments"]:
            t["inputs"] = [spec["inputs"][0]["group_id"]]

    data = _section(_evidence(one_group), "data")
    assert "group E" not in data and "(group" not in data


def test_a_prediction_study_leaves_its_ethics_statement_to_the_authors():
    doc = json.loads(erp_bytes())
    for d in doc["provenance"]["data"]:
        d["personal_data"] = False  # public, de-identified records: no personal data
    pkg = ExperimentResultPackage.model_validate(doc)
    assert "TRIPOD+AI" in reporting.standards_for(pkg.protocol.specification)
    sections, placeholders = back_matter(pkg, "ai")
    text = " ".join(p.text for s in sections for p in s.paragraphs)
    assert "Ethics: " in text
    assert any("ethics" in x for x in placeholders)


def test_a_kept_study_whose_card_the_abstract_does_not_hold_is_cited_by_its_abstract_results():
    abstract = (
        "Abstract We audit fourteen pipelines. Of 699 records, 236 are exact duplicates. "
        "Well-behaved pipelines reach an AUC of 0.987 to 0.994, and none differs from logistic "
        "regression."
    )
    cards = EvidenceArtifact.model_validate(
        {
            "cards": [
                {
                    "card_id": "card-paper-1",
                    "title": "T",
                    "doi": "10.1/x",
                    "findings": "Training on batch 1 (367 records) gave AUROC 0.997 to 0.999.",
                },
            ],  # fmt: skip
            "gaps": [],
            "findings": [],
        }
    ).cards
    source = Source(
        key="divya2026", citation="x", note="", status="verified", doi="10.1/x",
        abstract=abstract, card_id="card-paper-1",
    )  # fmt: skip
    atoms = [a for a in card_atoms(cards, [source]) if a.quoted]
    assert [a.quote for a in atoms] == [
        "Of 699 records, 236 are exact duplicates.",
        "Well-behaved pipelines reach an AUC of 0.987 to 0.994, and none differs from logistic "
        "regression.",
    ]
    assert all(a.quote in abstract and a.kind == "finding" for a in atoms)
    # a card the abstract holds keeps its own sentences only
    held = cards[0].model_copy(update={"findings": "Of 699 records, 236 are exact duplicates."})
    assert [a.atom_id for a in card_atoms([held], [source]) if a.quoted] == [
        "CARD:card-paper-1.finding1"
    ]


def test_each_writer_is_shown_the_rubric_its_section_is_reviewed_by():
    from logos_writing.free import reviewed_by

    limits = reviewed_by("limitations")
    assert limits[0]["block"] == "Threats to Validity and Limitations"
    assert {c["checks"] for c in limits[0]["criteria"]} >= {
        "Each threat explains how inference might fail",
        "Remaining uncertainty and claim effect disclosed",
    }
    assert limits[0]["fails_if"]
    assert len(reviewed_by("methods")) == 2  # the methodology and the experimental design
    assert reviewed_by("abstract")[0]["block"]
    assert reviewed_by("declarations_unknown") == []


def test_a_source_named_in_korean_asks_for_a_font_that_holds_it():
    from logos_writing.paper import Paper
    from logos_writing.render import CJK, needs_cjk
    from logos_writing.sources import Source

    paper = Paper(title="T", abstract="A", keywords=[], sections=[])

    def source(key, author):
        return Source.model_construct(key=key, title="T", authors=[author], venue="")

    assert needs_cjk(paper, [source("lim2013", "임진수")]) and "xeCJK" in CJK
    assert not needs_cjk(paper, [source("a", "Smith, J.")])


def test_the_writer_is_told_where_the_main_point_and_the_limits_may_be_said():
    from types import SimpleNamespace

    from logos_writing.free import said_once

    frame = SimpleNamespace(
        story=SimpleNamespace(message="C1"),
        statements={"LIM-1": SimpleNamespace(type="limitation"),
                    "F1": SimpleNamespace(type="finding")},
    )  # fmt: skip
    assert said_once("limitations", frame)["limits_here"].startswith("each once")
    discussion = said_once("discussion", frame)
    assert discussion["limits"] == ["LIM-1"] and discussion["limits_here"].startswith("none")
    assert "first paragraph" in discussion["main_point_here"]
    assert "nowhere" in said_once("results", frame)["main_point_here"]
    # the Limitations' close says what of the main point stands, in words of its own: it is
    # shown the main point's words so it can avoid them (I05 copied them three times)
    frame.statements["C1"] = SimpleNamespace(
        type="conclusion", approved_text="Weights left the ranking unchanged.", text=""
    )
    closing = said_once("limitations", frame)
    assert closing["main_point_words"] == "Weights left the ranking unchanged."
    assert "never the main point's own words" in closing["main_point_here"]
    assert "main_point_words" not in said_once("discussion", frame)
    for later in ("introduction", "conclusion"):
        told = said_once(later, frame)
        assert told["main_point_words"] == "Weights left the ranking unchanged."
        assert "never the main point's own words" in told["main_point_here"]


def test_a_value_the_record_counts_prints_whole_whatever_format_is_asked():
    """C01 v5 printed "67.000" of 67 rows: a descriptive whose unit is a count is a whole number,
    and a format with decimals, asked by the writer, does not make it a measure."""
    from logos_writing.evidence import Entry
    from logos_writing.tokens import render_value

    rows = Entry("E1-1", 67.0, "number", "rows that match", "E1-1", unit="count")
    assert render_value(rows, "d3") == "67" and render_value(rows, None) == "67"
    score = Entry("D-LR", 0.9966, "number", "mean ROC AUC", "D-LR", unit="origin")
    assert render_value(score, "d3") == "0.997"


def test_the_captions_say_the_rows_taken_over_and_why_a_cell_is_empty():
    """COIL run c8ae194c: Table 1 did not say its means are of the sealed rows, a constant
    prediction's empty calibration cells looked left out, and so did the verdicts of the rows
    that decide nothing."""
    from logos_writing.exhibits import main_table

    evidence = _evidence(lambda doc: None)
    models, main = models_table(evidence), main_table(evidence)
    splits = evidence.pkg.design.randomization.splits
    assert f"{splits[0].n_test:,} test records" in models.caption
    assert ("An empty cell" in models.caption) == any(c == "" for r in models.rows for c in r)
    verdict = main.header.index("Verdict")
    empty = any(r[verdict] == "" for r in main.rows)
    assert ("Only the comparisons that decide a hypothesis have a verdict" in main.caption) == empty


def test_a_quantity_best_at_a_value_is_a_column_of_the_models_table():
    """An outside review of I05: a paper on the accuracy of probabilities printed no calibration,
    though the record held each model's calibration slope."""

    def calibrated(doc):
        doc["results"]["descriptives"] += [
            {"descriptive_id": f"D-{t}-calibration_slope", "analysis_id": None, "metric_id": None,
             "label": f"Calibration slope of {t}", "value": v, "n": None,
             "unit": "calibration slope", "run_ids": [], "basis": "best at 1",
             "treatment_id": t, "quantity": "calibration slope", "best_at": 1.0,
             "part": "development"}
            for t, v in (("LR-E", 0.95), ("GB-E", 1.12))
        ]  # fmt: skip

    table = models_table(_evidence(calibrated))
    assert "Calibration slope" in table.header
    col = table.header.index("Calibration slope")
    by = {r[0]: r[col] for r in table.rows}
    assert by["LR-E"] == "0.950" and by["GB-E"] == "1.120" and by["GB-ES1"] == ""
    assert "calibration slope: best at 1" in table.caption
    assert "D-LR-E-calibration_slope" in table.keys


def test_the_comparisons_table_prints_the_adjusted_p_a_verdict_is_read_by():
    from logos_writing.exhibits import main_table, p_cell

    assert p_cell(6e-34) == "<0.001"  # printed 0.000000

    def adjusted(doc):
        doc["results"]["descriptives"].append(
            {"descriptive_id": "A1-p", "analysis_id": "A1", "metric_id": None,
             "label": "Holm-adjusted p-value of H1", "value": 0.012, "n": None,
             "unit": "p-value", "run_ids": [], "basis": "adjusted"}
        )  # fmt: skip

    table = main_table(_evidence(adjusted))
    col = table.header.index("Adjusted p")
    by = {r[0]: r[col] for r in table.rows}
    assert by["A1"] == "0.012" and by["A2"] == ""
    assert "Adjusted p is the p-value of the test the verdict is read by" in table.caption
    assert "Adjusted p" not in main_table(_evidence(lambda doc: None)).header


def test_the_caption_says_the_scale_of_the_adjusted_p_as_the_record_does():
    # 0.032 beside "one-sided tests at the 2.5% level" read as a wrong verdict (run 4d857d45)
    from logos_writing.exhibits import main_table

    def scaled(*said):
        def change(doc):
            doc["results"]["descriptives"] += [
                {"descriptive_id": f"A{n}-p", "analysis_id": f"A{n}", "metric_id": None,
                 "label": f"Holm-adjusted p-value of H{n}", "value": 0.012, "n": None,
                 "unit": "p-value", "run_ids": [], "basis": f"adjusted{x}"}
                for n, x in enumerate(said, 1)
            ]  # fmt: skip

        return main_table(_evidence(change)).caption

    two = "; on the two-sided scale, so a test passes below 0.05"
    assert "confirmatory hypotheses; it is on the two-sided scale" in scaled(two, two)
    assert "scale" not in scaled("", "") and "two-sided" not in scaled(two, "; one-sided")


def test_a_paper_s_first_sentence_points_back_to_nothing_inside_its_first_clause():
    from logos_writing.craft import back_reference

    assert back_reference("We tested this proposed trade-off among bank applicants.")
    assert back_reference("Lenders that use such models need calibrated probabilities.")
    assert back_reference("This study tests whether weights change the Brier score.") is None
    assert back_reference("In this study, we tested whether weights change it.") is None
    assert back_reference("Weights are common, and this choice changes probabilities.") is None


def test_a_value_that_rounds_to_zero_prints_no_sign():
    from logos_writing.evidence import Entry
    from logos_writing.exhibits import _num
    from logos_writing.tokens import render_value

    # never "−0.000": a small value prints with the digits that show it, a zero with no sign
    assert render_value(Entry("E7-2", -0.0003, "number", "d", "E7-2"), "d3") == "−0.00030"
    assert render_value(Entry("E7-3", 0.0, "number", "d", "E7-3"), "d3") == "0.000"
    assert _num(-0.0004, signed=True) == "−0.00040" and _num(-0.0123) == "−0.012"


def test_a_tuned_model_says_what_its_search_chose():
    from types import SimpleNamespace

    from logos_writing.verbalize import _tuned

    t = SimpleNamespace(
        treatment_id="LR-NONE", grid={"C": [0.1, 1.0]},
        model_extra={"chosen": {"sealed": {"C": 0.1},
                                "development": {"fits": 25,
                                                "counts": {"C": {"0.1": 20, "1.0": 5}}}}},
    )  # fmt: skip
    said = _tuned(t, [])
    assert said.startswith(", tuned over C ∈ {0.1, 1.0} (the model scored on the sealed rows used ")
    assert "C = 0.1; over the 25 development fits the search chose C = 0.1 (20), 1.0 (5))" in said


def test_the_exploratory_estimates_with_an_interval_are_the_leads():
    """An outside review of I05: the recalibrated model's Brier score, the most useful result,
    stayed in one sentence of the Results; the abstract, Discussion and Conclusion are given it."""
    from types import SimpleNamespace

    from logos_writing.free import leads_of, section_printable

    def added(doc):
        doc["results"]["added_analyses"] = [
            {**doc["protocol"]["specification"]["analyses"][0], "analysis_id": "E7",
             "analysis_class": "exploratory", "added_at": "2026-12-21T00:00:00Z",
             "reason": "Recalibrate"}
        ]  # fmt: skip
        doc["results"]["descriptives"] += [
            {"descriptive_id": "E7-2", "analysis_id": "E7", "metric_id": None,
             "label": "prior minus LR-NONE Brier", "value": -0.0003, "n": 299, "unit": "value",
             "run_ids": [], "basis": "sealed", "ci_low": -0.002, "ci_high": 0.0013},
            {"descriptive_id": "E7-1", "analysis_id": "E7", "metric_id": None,
             "label": "share of bad credits", "value": 0.3, "n": 299, "unit": "value",
             "run_ids": [], "basis": "sealed"},
        ]  # fmt: skip

    evidence = _evidence(added)
    frame = SimpleNamespace(evidence=evidence)
    assert leads_of(frame) == [{"key": "E7-2", "label": "prior minus LR-NONE Brier"}]
    assert section_printable is not None


def test_a_small_difference_prints_with_the_digits_that_show_it():
    """I16: 0.00034 [0.00015, 0.00052] printed as "+0.000 [0.000, 0.001]", in the abstract."""
    from logos_writing.evidence import Entry
    from logos_writing.exhibits import _num
    from logos_writing.tokens import render_value

    est = Entry(key="A6", value=0.00034, kind="estimate", label="d", source="t")
    ci = Entry(key="A6.ci", value=(0.00015, 0.00052), kind="interval", label="d", source="t")
    assert render_value(est, None) == "+0.00034"
    assert render_value(ci, None) == "[0.00015, 0.00052]"
    big = Entry(key="A3", value=-0.02509, kind="estimate", label="d", source="t")
    assert render_value(big, None) == "−0.025"
    assert _num(0.0) == "0.000" and _num(-0.0000392, signed=True) == "−0.000039"


def test_a_secondary_analysis_locked_with_the_plan_is_never_said_to_be_exploratory():
    """COIL: the share of the harm a constant removes was locked before the seal; the paper says
    planned secondary, gives it as a lead, and lets no claim rest on it alone."""
    from types import SimpleNamespace

    from logos_writing.free import leads_of
    from logos_writing.package.supplement import s2, s4
    from logos_writing.paper import exploratory_keys
    from logos_writing.steps.common import ledger_lines
    from logos_writing.verbalize import methods_section

    def locked(doc):
        doc["protocol"]["specification"]["analyses"].append(
            {**doc["protocol"]["specification"]["analyses"][0], "analysis_id": "P1",
             "analysis_class": "exploratory", "secondary": True, "decision": None,
             "estimand": "Share of the harm a constant removes",
             "method": "The gain of the correction over the harm of the weights"}
        )  # fmt: skip
        doc["results"]["descriptives"].append(
            {"descriptive_id": "P1-1", "analysis_id": "P1", "metric_id": None,
             "label": "share removed", "value": 0.97, "n": 299, "unit": "share or mean",
             "run_ids": [], "basis": "sealed", "ci_low": 0.9, "ci_high": 1.02}
        )  # fmt: skip

    evidence = _evidence(locked)
    frame = SimpleNamespace(evidence=evidence)
    assert not {k for k in exploratory_keys(evidence) if k.startswith("P1")}
    assert "P1-1" in exploratory_keys(evidence, secondary=True)
    assert leads_of(frame) == [{"key": "P1-1", "label": "share removed", "planned": True}]
    [line] = [x for x in ledger_lines(evidence) if x.startswith("P1-1 =")]
    assert "planned secondary analysis" in line and "exploratory" not in line
    assert (
        next(r for r in s2(evidence.pkg) if "share removed" in r).rstrip(" |").endswith("planned")
    )
    plan = "\n".join(s4(evidence.pkg))
    # What an analysis is stands in one cell, and a table of the plan has five columns: with ten,
    # its rows took a turned page for every two.
    assert "| P1 | secondary" in plan
    heads = [x for x in plan.split("\n") if x.startswith("| Analysis |")]
    assert heads and all(x.count("|") == 6 for x in heads)
    said = " ".join(s.text for p in methods_section(evidence) for s in p.sentences)
    # Its topic sentence says these decide no hypothesis, or the hypotheses' tests stand beside it.
    assert "The plan also locked one secondary analysis: P1" in said


def test_the_exploratory_analyses_of_one_quantity_say_it_once_with_the_pairs_after_it():
    from types import SimpleNamespace as NS

    from logos_writing.verbalize import exploratory_sentences

    # One model's name opens another's: the longer one is read whole.
    spec = NS(treatments=[NS(name=n) for n in ("Ridge", "Ridge, corrected", "Boosting")])
    folds = "over the 25 development folds"
    analyses = [
        NS(
            analysis_id="A1",
            estimand=f"Mean difference in error between Ridge and Boosting {folds}",
        ),
        NS(
            analysis_id="A2",
            estimand=f"Mean difference in error between Ridge, corrected and Ridge {folds}",
        ),
        NS(analysis_id="A4", estimand="Difference in error between Boosting and Ridge on the rows"),
        NS(analysis_id="A5", estimand="Share of rows left out"),
    ]
    assert exploratory_sentences(analyses, spec) == [
        "The exploratory analysis was A5 (share of rows left out)",
        f"A1 and A2 estimated the mean difference in error {folds} between Ridge and Boosting "
        "(A1); and between Ridge, corrected and Ridge (A2)",
        "A4 estimated the difference in error on the rows between Boosting and Ridge",
    ]
    assert exploratory_sentences(analyses[:2], spec)[0].startswith(
        "A1 and A2, as exploratory analyses, estimated the mean difference in error"
    )
    assert exploratory_sentences(analyses[2:3], spec)[0].startswith(
        "A4, as an exploratory analysis, estimated the difference in error"
    )
    assert exploratory_sentences([], spec) == []


def test_the_same_analyses_rechecked_several_ways_are_named_once():
    from types import SimpleNamespace as NS

    from logos_writing.verbalize import robustness_sentences

    def check(of, ending, method, **extra):
        return NS(comparison_id=f"{of}-{ending}", analysis_id=of, role="robustness", method=method,
                  model_extra=extra)  # fmt: skip

    ways = [("R1", "A rerun with new seeds"), ("R2", "the main analysis without x1")]
    both = [check(a, r, m) for r, m in ways for a in ("A3", "A6")]
    pkg = NS(results=NS(comparisons=both))
    assert robustness_sentences(pkg) == [
        "As robustness checks, each of A3 and A6 was repeated in two ways, each check named by its "
        "analysis and how it was made (A3-R1): a rerun with new seeds (R1); the main analysis "
        "without x1 (R2)"
    ]
    # A check of one analysis alone stays a sentence of its own.
    pkg.results.comparisons = [*both, check("A3", "R3", "bootstrap over courses")]
    assert robustness_sentences(pkg)[1:] == [
        "As a robustness check, A3-R3 repeated A3 by bootstrap over courses"
    ]


def test_what_a_plan_will_do_is_told_in_the_past_by_the_paper_that_reports_it():
    from logos_writing.verbalize import as_planned

    assert as_planned("We will conclude harm only if the test reads one.") == (
        "We would conclude harm only if the test reads one."
    )
    assert as_planned("We plan a rerun; then we will also read it.") == (
        "We planned a rerun; then we would also read it."
    )
    assert as_planned("The analysis plan was locked.") == "The analysis plan was locked."
    assert as_planned("H1 states it. I will conclude it, and I will say so.") == (
        "H1 states it. We would conclude it, and we would say so."
    )
    assert as_planned("A rerun is planned as a check.") == "A rerun was planned as a check."


def test_a_split_the_quoted_rule_describes_is_not_described_again():
    from logos_writing.verbalize import says_again

    rule = (
        "5 development folds, repeated 5 times; then 2,947 rows drawn at random, sealed before any "
        "look at the outcome, a random 30% of the rows drawn within each outcome class"
    )
    assert says_again(
        "sealed part (random): 2,947 rows kept aside before any look at the outcome, a random 30% "
        "of the rows drawn within each outcome class",
        rule,
    )
    assert not says_again("sealed part (random): 1,000 rows drawn at random", rule)
    assert not says_again("course splits by year of entry", rule)


def test_two_models_of_one_kind_are_told_apart_by_their_names():
    """COIL's Methods said of the weighted model and of the unweighted one that each "is
    logistic regression"."""

    def twins(doc):
        a, b = doc["protocol"]["specification"]["treatments"][:2]
        a.update(name="Logistic regression with class weights", model="logistic regression")
        b.update(name="Logistic regression without class weights", model="logistic regression")

    methods = _section(_evidence(twins), "methods")
    assert "LR-E (baseline) is logistic regression with class weights" in methods
    assert "GB-E (baseline) is logistic regression without class weights" in methods
    # one of its kind is named by its kind, as it was
    assert "with class weights" not in _section(_evidence(lambda doc: None), "methods")


def test_the_methods_and_the_model_card_say_what_the_answer_is_for():
    from logos_writing.package import supplement

    use = "A methods study for analysts who act on predicted probabilities; not a model to deploy."

    def purpose(doc):
        doc["protocol"]["specification"].update(intended_use=use, intended_users="Lenders.")

    evidence = _evidence(purpose)
    methods = _section(evidence, "methods")
    assert (
        "Its intended use, as recorded with the question: a methods study for analysts who act on "
        "predicted probabilities; not a model to deploy." in methods
    )
    assert "Its intended users, as recorded with the question: lenders." in methods
    card = supplement.model_card(evidence, [], [])
    assert f"- Purpose: {use}" in card and "- Users: Lenders." in card
    assert "Its intended use" not in _section(_evidence(lambda doc: None), "methods")


def test_the_comparisons_that_decide_a_hypothesis_are_read_first():
    """COIL's three planned comparisons stood third, sixth and ninth of 34 rows, and the
    rechecks of one analysis apart from each other."""
    from logos_writing.exhibits import main_table

    def shuffled(doc):
        rows = doc["results"]["comparisons"]
        rows.sort(key=lambda c: c["role"] == "primary")
        next(c for c in rows if c["comparison_id"] == "A1-course")["label"] = "A1, by course"

    table = main_table(_evidence(shuffled))
    kinds = [row[3] for row in table.rows]
    assert kinds == sorted(kinds, key=("planned", "component", "robustness", "exploratory").index)
    assert [row[0] for row in table.rows[:3]] == ["A1", "A2", "A3"]
    # each kind starts at a line of its own, and a recheck's id says which analysis it repeats
    assert [kinds[n] for n in table.parts] == ["component", "robustness", "exploratory"]
    assert next(row[1] for row in table.rows if row[0] == "A1-course").startswith("by course")


def test_an_analysis_and_its_rechecks_are_printed_at_the_same_decimals():
    """COIL's rechecks of one difference read +0.000600, +0.00062, +0.00057 and +0.000622 under
    one another, and the difference itself +0.00060."""
    from types import SimpleNamespace

    from logos_writing.evidence import Entry, shared_places
    from logos_writing.tokens import printed

    def c(cid, analysis, role, estimate, low, high):
        return SimpleNamespace(
            comparison_id=cid,
            analysis_id=analysis,
            role=role,
            estimate=estimate,
            ci_low=low,
            ci_high=high,
        )

    places = shared_places(
        [
            c("A6", "A6", "primary", 0.0006, -0.000106, 0.001331),
            c("A6-R1", "A6", "robustness", 0.0006, -0.000049, 0.001301),
            c("A6-R4", "A6", "robustness", 0.000622, -0.000084, 0.00136),
            # a value that would print as zero takes the decimals it needs
            c("A6-R5", "A6", "robustness", 0.0000021, -0.00016, 0.00018),
            c("A3", "A3", "primary", -0.1415, -0.1507, -0.1326),
            c("A3-R1", "A3", "robustness", -0.1416, -0.151, -0.132),
            c("X1", None, "primary", 0.2, None, None),
        ]
    )
    assert places == {"A6": 5, "A6-R1": 5, "A6-R4": 5, "A6-R5": 6, "A3": 3, "A3-R1": 3, "X1": 3}
    ledger = {
        "A6-R1": Entry("A6-R1", 0.0006, "estimate", "x", "A6-R1", places=5),
        "A6-R1.ci": Entry("A6-R1.ci", (-0.000049, 0.001301), "interval", "x", "A6-R1", places=5),
    }
    assert printed(ledger, "A6-R1") == "+0.00060"
    assert printed(ledger, "A6-R1.ci") == "[−0.00005, 0.00130]"
    # a form a sentence asks for still holds
    assert printed(ledger, "A6-R1", "d3") == "+0.001"


def test_a_study_that_compares_known_ways_proposes_none_of_them():
    """COIL's paper called the class weights whose harm it tests "the proposed model"."""
    from logos_contract.artifacts.experiment_result import Treatment

    from logos_writing.evidence import role_said

    given = {"treatment_id": "LR", "name": "x", "model": "x", "inputs": [], "grid": {}}
    assert role_said(Treatment(role="proposed", **given)) == "proposed"
    assert role_said(Treatment(role="proposed", role_said="compared", **given)) == "compared"


def test_a_data_report_that_came_back_gives_only_the_fields_it_changes():
    from logos_writing.steps.data_report import ReportOut, rest_kept

    def out(values, na=()):
        return ReportOut(
            values=[{"field_id": k, "value": v} for k, v in values],
            na=[{"field_id": k, "reason": "none"} for k in na],
            time=False,
            time_reason="none",
        )

    before = out([("A.1", "one"), ("A.2", "two")], ["A.3"])
    again = out([("A.2", "two, mended")])
    assert rest_kept(again, before) == [] and rest_kept(out([]), None) == []
    assert {v.field_id: v.value for v in again.values} == {"A.1": "one", "A.2": "two, mended"}
    assert [n.field_id for n in again.na] == ["A.3"]
    # a field moved to "does not apply" is not given twice
    moved = out([], ["A.1"])
    rest_kept(moved, before)
    assert [v.field_id for v in moved.values] == ["A.2"]
    assert sorted(n.field_id for n in moved.na) == ["A.1", "A.3"]
