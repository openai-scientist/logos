import json
import re

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.exhibits import shown
from logos_writing.journal import PROFILES
from logos_writing.paper import Frame, Sentence, typed_numbers
from logos_writing.tokens import render
from logos_writing.verbalize import (
    code_sections,
    core_problems,
    data_section,
    methods_section,
    result_sentence,
    without_ids,
)

from .support.data import erp_bytes, erp_silent_bytes, erp_with

EVIDENCE = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
SECTIONS = code_sections(EVIDENCE, [], {})


def _text(section_id: str) -> str:
    sec = SECTIONS[section_id]
    return render(" ".join(p.text for p in sec.paragraphs), EVIDENCE.ledger, {}, lambda k: "")


def test_methods_states_what_the_package_holds_and_leaves_the_rest_to_the_authors():
    methods = _text("methods")
    assert "LR-E (baseline) is LogisticRegression (L2) on group E, tuned over C ∈ {0.1, 1, 10}" in (
        methods
    )
    assert (
        "Hyperparameters were selected by grid search with five-fold cross-validation on the "
        "training part of each split, by recall at 20% flagged" in methods
    )
    assert "These steps were fitted on the training part" in methods
    assert "one-hot encoding of the categorical columns" in methods.lower()
    assert "[[To be completed by the authors: whether" not in methods
    assert (
        "locked on 27 October 2026 at 10:50 Coordinated Universal Time, before the first run"
        in methods
    )
    assert "unchanged, so the verdicts are decided from the runs as first made" in methods
    # The rerun's values are results: Methods names the table that holds them.
    assert "+0.115" not in methods and "Supplementary Table S5 gives the rerun's results" in methods
    # The plan's step and the deviation from it are said together.
    assert (
        "In the runs as first made, gradient boosting used the model's own categorical" in methods
    )
    assert "H1 states that GB-ES1 has higher recall at 20% flagged than GB-E" in methods
    assert "Secure Hash Algorithm 256 checksums" in methods  # said once: written out
    # The checksums themselves are the supplement's (S6); the Methods says where they are.
    assert "a37d93bca804" not in methods and "Supplementary Table S6 lists each" in methods
    assert "record does not" not in methods.lower()
    assert "the area under the receiver operating characteristic curve on the test set (AUROC)" in (
        methods
    )
    assert " UTC" not in methods and " CPU" not in methods


def test_every_methods_paragraph_opens_on_what_it_was_for_and_no_sentence_runs_long():
    for p in SECTIONS["methods"].paragraphs:
        assert p.sentences[0].text.startswith("To "), p.paragraph_id
        for s in p.sentences:
            assert len(s.text.split()) <= 60, s.text


def _methods_of(erp: bytes) -> str:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp))
    sec = code_sections(evidence, [], {})["methods"]
    return render(" ".join(p.text for p in sec.paragraphs), evidence.ledger, {}, lambda k: "")


def test_a_record_silent_on_tuning_and_preprocessing_leaves_both_to_the_authors():
    methods = _methods_of(erp_silent_bytes())
    # The models carry grids, so tuning happened; how is the authors' to say.
    assert "Hyperparameters were selected by [[To be completed by the authors:" in methods
    # Whether any step learned from the data is unknown: never written as done.
    assert (
        "[[To be completed by the authors: whether any preprocessing step was learned from the "
        "data" in methods
    )
    assert "Each preprocessing step was fitted" not in methods


def test_a_record_that_says_none_is_written_as_none():
    methods = _methods_of(erp_with(preprocessing=[]))
    assert "No preprocessing step was learned from the data" in methods


def test_data_prints_counts_from_the_ledger_with_their_nouns():
    data = _text("data")
    assert "4,424 rows and 37 columns" in data
    assert "2,209 Graduate rows, 1,421 Dropout rows and 794 Enrolled rows" in data
    assert "This left 3,630 records for analysis, with a dropout rate of 39.1%" in data
    assert all(s.origin == "code" for p in SECTIONS["data"].paragraphs for s in p.sentences)


def test_the_deviation_obligation_is_met_by_naming_the_rerun_the_supplement_prints():
    # The rerun's values are results: Methods says what the rerun changed and the supplementary
    # table of deviations prints them, so no section prints them outside the Results.
    keys = " ".join(p.text for p in SECTIONS["methods"].paragraphs)
    assert "{{D1." not in keys
    from logos_writing.paper import met, obligation_brief

    from .test_paper import _frame

    frame = _frame()
    deviation = frame.obligations["deviation-D1"]
    assert obligation_brief(deviation, frame)["requires"] == []
    assert met(
        deviation, "The rerun left every verdict unchanged.", frame.ledger, frame.code_printed
    )


def test_a_changed_or_moved_code_sentence_is_caught():
    assert core_problems(list(SECTIONS.values()), SECTIONS) == []
    methods = SECTIONS["methods"]
    first = methods.paragraphs[0]
    edited = first.model_copy(
        update={"sentences": [first.sentences[0].model_copy(update={"text": "We predicted."})]}
    )
    broken = methods.model_copy(update={"paragraphs": [edited, *methods.paragraphs[1:]]})
    assert core_problems([SECTIONS["data"], broken], SECTIONS) == [
        "methods: a code-written sentence was changed (methods-1)"
    ]


def test_a_model_cannot_skip_the_checks_by_calling_its_sentence_code():
    frame = Frame(
        evidence=EVIDENCE,
        profile=PROFILES["generic"],
        sources=[],
        labels=set(),
        allowed=typed_numbers(EVIDENCE),
        shown=shown(EVIDENCE),
        core={s.text for sec in SECTIONS.values() for p in sec.paragraphs for s in p.sentences},
    )
    forged = Sentence(text="Recall rose by 0.111 in 12 courses.", origin="code")
    assert frame.sentence_problems("results-1.s1", forged)
    real = SECTIONS["data"].paragraphs[0].sentences[0]
    assert frame.sentence_problems("data-1.s1", real) == []


def test_methods_taken_from_others_are_cited_where_they_are_used_or_left_to_the_authors():
    methods = _text("methods")
    assert (
        "LogisticRegression and HistGradientBoostingClassifier are cited as [[To be completed "
        "by the authors: the publication or software reference of LogisticRegression and "
        "HistGradientBoostingClassifier]]."
    ) in methods
    assert (
        "The paired bootstrap and the percentile interval are cited as [[To be completed by the "
        "authors: the publication of the paired bootstrap and the percentile interval]]."
    ) in methods


def test_the_data_name_the_outcome_classes_and_the_columns_of_each_input_group():
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    text = " ".join(p.text for p in data_section(evidence, []))
    assert "each row records one of three outcome classes: Graduate, Dropout and Enrolled" in text
    # The two classes left add up to the analysed records; the one with a count of its own is
    # the outcome.
    assert "The outcome analysed is dropout against graduate." in text
    # A count of none prints as words.
    assert "no impossible rows" in render(text, evidence.ledger, {}, lambda k: "")
    # The package names the columns of each group the models drew on: the Data says where, and
    # the supplementary table of the inputs lists them, never a sentence of twenty names.
    from logos_writing.package.supplement import s3

    assert "Supplementary Table S3 names the columns of each group." in text
    assert "Marital status" not in text
    listed = "\n".join(s3(evidence.pkg))
    assert "Column names" in listed and "Curricular units 1st sem (credited)" in listed
    assert "Marital status, Application mode" in listed
    # A package that only counts them leaves the list to the authors.
    doc = json.loads(erp_bytes())
    for g in doc["protocol"]["specification"]["inputs"]:
        g["column_names"] = []
    bare = build_evidence(ExperimentResultPackage.model_validate(doc))
    told = " ".join(p.text for p in data_section(bare, []))
    assert (
        "[[To be completed by the authors: the names of the columns of each input group]]" in told
    )


def test_the_methods_cite_the_works_the_package_names_for_its_models_and_methods():
    from logos_writing.sources import Source

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    sources = [
        Source(
            key="pedregosa2011",
            citation="",
            note="",
            status="verified",
            authors=["Pedregosa, Fabian"],
            year=2011,
        ),
        # Crossref dates the reprint 1994; the researcher cites the edition of 1993.
        Source(
            key="efron1994",
            citation="Efron et al. (1993). An Introduction to the Bootstrap.",
            note="",
            status="verified",
            authors=["Efron, Bradley"],
            year=1994,
        ),
    ]
    text = " ".join(
        s.text
        for p in code_sections(evidence, sources, {})["methods"].paragraphs
        for s in p.sentences
    )
    assert "HistGradientBoostingClassifier were used as published [@pedregosa2011]" in text
    assert "percentile interval were used as published [@efron1994]" in text
    assert "To be completed by the authors: the publication" not in text


def test_a_robustness_check_is_reported_as_the_check_with_no_second_verdict():
    from logos_writing.verbalize import result_sentence

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    checks = [c for c in evidence.pkg.results.comparisons if c.role == "robustness"]
    assert checks
    for c in checks:
        text = result_sentence(evidence, c.comparison_id, False)
        # v93: the course-level check repeated the planned sentence word for word, verdict and
        # all, so the paper said "H1 was supported" of a robustness check.
        assert text.startswith("Under the robustness check")
        assert ".verdict" not in text


def test_two_supporting_metrics_are_told_apart_in_the_methods():
    paragraphs = code_sections(
        build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes())), [], {}
    )["methods"].paragraphs
    text = " ".join(s.text for p in paragraphs for s in p.sentences)
    # v93: "The supporting metric is … The supporting metric is …" in two sentences in a row.
    assert text.count("The supporting metric is") <= 1
    assert "The first supporting metric is" in text and "The second supporting metric is" in text


def test_methods_say_why_a_metric_has_a_ceiling():
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    text = " ".join(p.text for p in methods_section(evidence))
    assert "Recall at 20% flagged has a ceiling set by the data: only 20% of a test set" in text
    assert "not for one course" in text


def test_an_estimate_of_a_metric_with_a_unit_is_said_with_it():
    from types import SimpleNamespace as S

    from logos_writing.verbalize import unit_after

    def pkg(unit):
        metric = S(metric_id="m", unit=unit)
        return S(protocol=S(specification=S(metrics=[metric])))

    assert unit_after(pkg("rentals per hour"), "m") == " rentals per hour"
    # A share or a probability says itself: no unit after the number.
    assert unit_after(pkg("share of dropouts"), "m") == ""
    assert unit_after(pkg("probability"), "m") == ""
    assert unit_after(pkg(""), "m") == ""


def test_a_deviation_is_tied_to_the_preprocessing_step_it_names_by_a_word_of_its_own():
    # v102: "the day bootstrap of A1 …" was tied to the one-hot step by its article "the".
    import re

    from logos_writing.verbalize import _step_word

    assert _step_word("the day bootstrap of A1 over the wet hours") == "day"
    assert _step_word("one-hot categories") == "one-hot"
    step = "One-hot encoding of the hour, weekday, month and season for Poisson regression"
    assert not re.search(rf"\b{_step_word('the day bootstrap')}\b", step, re.I)


def test_a_metric_whose_definition_opens_on_its_name_is_named_once_as_it_reads_in_a_sentence():
    doc = json.loads(erp_bytes())
    for m in doc["protocol"]["specification"]["metrics"]:
        if m["metric_id"] == "brier":
            m["name"] = "Mean Poisson deviance"
            m["definition"] = "Mean Poisson deviance of the predicted count on the test set"
    methods = _methods_of(json.dumps(doc).encode())
    assert "supporting metric is mean Poisson deviance of the predicted count" in methods
    assert "Mean Poisson deviance: mean Poisson deviance" not in methods


def test_a_phrase_of_the_package_names_an_analysis_by_what_it_compares_outside_methods():
    pkg = EVIDENCE.pkg
    assert (
        without_ids("Gain of A1 below the median admission grade", pkg)
        == "Gain of GB-ES1 − GB-E below the median admission grade"
    )
    assert without_ids("A1 with a course-level bootstrap", pkg) == (
        "GB-ES1 − GB-E with a course-level bootstrap"
    )
    # The code sentence of a result outside Methods names no analysis id.
    said = result_sentence(EVIDENCE, "A2", scale=False)
    assert said is not None and "A1" not in said and "GB-ES1 − GB-E" in said


def test_a_grid_an_earlier_model_was_tuned_over_is_named_not_printed_again():
    from types import SimpleNamespace

    from logos_writing.verbalize import _tuned

    grid = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]}
    first = SimpleNamespace(treatment_id="GB-C", grid=grid)
    again = SimpleNamespace(treatment_id="GB-CW", grid=dict(grid))
    other = SimpleNamespace(treatment_id="PR-C", grid={"alpha": [0.01, 0.1]})
    assert _tuned(first, [other]).startswith(", tuned over learning rate ∈ {0.05, 0.1}")
    # v113: the same grid printed in full for three models.
    assert _tuned(again, [other, first]) == ", tuned over the same grid as GB-C"
    assert _tuned(SimpleNamespace(treatment_id="X", grid={}), [first]) == ""


def test_the_methods_introduce_every_hypothesis_of_the_protocol_and_say_a_deviation_once():
    methods = [s.text for p in SECTIONS["methods"].paragraphs for s in p.sentences]
    # The deferred ones too, by the record's own ids, with why they were put off: v118 named H3,
    # H5 and H6 in its Limitations by what each said, three sentences of one shape. The Methods
    # is where a deferred one is reported, so it prints its verdict from its mark (v128 told
    # them again in a Limitations paragraph of their own).
    assert (
        "H3 states that the gain of H1 holds when earlier cohorts train and later cohorts test; "
        "it was {{H3.verdict}} because the data has no entry year, only the yearly macro values "
        "that stand for it."
    ) in methods
    assert (
        "H5 states that GB-ES1 is equally well calibrated for women and men; it was "
        "{{H5.verdict}} in the plan."
    ) in methods
    order = [t.split(" ", 1)[0] for t in methods if re.match(r"H\d+ states that", t)]
    assert order == ["H1", "H2", "H4", "H3", "H5", "H6"]
    # v118 said deviation D1 twice in the Methods: at the step it changed, and again where it
    # was found. Said at its step, it is only named where it was found.
    described = [t for t in methods if "categorical handling" in t]
    assert described == [
        "In the runs as first made, gradient boosting used the model's own categorical "
        "handling, not one-hot codes (deviation D1)."
    ]
    assert "At review of the code, after the first full run, we found deviation D1." in methods


def test_the_results_print_every_part_of_a_difference_and_how_far_an_unsettled_one_reaches():
    # v128's sentence for the parts of H2's difference printed the gain below the median and
    # left out the gain above it; the writer read the unsettled result as "its interval
    # extended to the upper end" and printed no value.
    from logos_writing.verbalize import components_sentence, reach_sentence, result_sentences

    parts = [c.comparison_id for c in EVIDENCE.pkg.results.comparisons if c.role == "component"]
    both = components_sentence(EVIDENCE, parts)
    assert all(f"{{{{{p}}}}}" in both and f"{{{{{p}.ci}}}}" in both for p in parts)
    assert both.count(" and the ") == 1 and both in result_sentences(EVIDENCE)
    assert components_sentence(EVIDENCE, parts[:1]) is None
    unsettled = {
        c for j in EVIDENCE.judgements if j.verdict == "not_shown" for c in j.comparison_ids
    }
    said = {
        k: reach_sentence(EVIDENCE, k)
        for c in EVIDENCE.pkg.results.comparisons
        for k in (f"{c.comparison_id}.hi", f"{c.comparison_id}.lo")
        if reach_sentence(EVIDENCE, k)
    }
    # Only an unsettled planned result, on the side its hypothesis predicted, by its name.
    assert said and {k.rsplit(".", 1)[0] for k in said} <= unsettled
    assert all(not t.startswith("Its ") and "cannot be ruled out" in t for t in said.values())
    assert set(said.values()) <= result_sentences(EVIDENCE)


def test_an_estimand_recorded_with_its_article_is_said_with_one():
    # v138's package records "the log odds ratio …": the core sentence of the result and the
    # Methods once said "The the log odds ratio" and "estimated the the log odds ratio".
    doc = json.loads(erp_bytes())
    for a in doc["protocol"]["specification"]["analyses"]:
        if a["analysis_class"] == "confirmatory":
            a["estimand"] = "the " + a["estimand"][:1].lower() + a["estimand"][1:]
    evidence = build_evidence(ExperimentResultPackage.model_validate(doc))
    said = [
        t
        for c in evidence.pkg.results.comparisons
        if (t := result_sentence(evidence, c.comparison_id, False))
    ]
    methods = " ".join(p.text for p in methods_section(evidence))
    assert said and all(not re.search(r"\bthe the\b", t, re.I) for t in [*said, methods])
    assert all(t.startswith(("The ", "Under ")) for t in said)


def test_a_phrase_that_opens_on_an_identifier_keeps_its_case_inside_a_sentence():
    from logos_writing.verbalize import _lower

    assert _lower("A1 with its interval corrected") == "A1 with its interval corrected"
    assert _lower("AUROC on the test set") == "AUROC on the test set"
    assert _lower("Mean gain in recall") == "mean gain in recall"
    assert _lower("A flag can only be early") == "a flag can only be early"


def _with(change) -> dict:
    data = json.loads(erp_bytes())
    change(data)
    return data


def _said(section, data: dict) -> str:
    ev = build_evidence(ExperimentResultPackage.model_validate(data))
    return render(" ".join(p.text for p in section(ev, [])), ev.ledger, {}, lambda k: "")


def test_the_data_say_what_the_outcome_is_and_how_many_rows_are_positive():
    def change(data):
        data["protocol"]["specification"]["outcome"] = {
            "column": "caravan",
            "meaning": "Holds a caravan policy",
            "positive_class": "1",
            "positive_word": "class 1",
            "definition": "Holds a caravan policy (column caravan).",
        }
        data["provenance"]["data"][0]["facts"] |= {"positive_rows": 586, "positive_rate": 0.0597}

    said = _said(data_section, _with(change))
    assert (
        "The outcome was caravan, which the data dictionary defines as “Holds a caravan policy”, "
        "with class 1 counted as the positive class." in said
    )
    assert "Of these rows, 6.0% are in the positive class (586 positive rows)." in said
    # said once: not again among the other counts and shares
    assert said.count("586") == 1 and "positive rate" not in said


def test_a_letter_in_the_outcome_s_name_keeps_the_case_of_the_dictionary():
    from types import SimpleNamespace

    from logos_writing.verbalize import outcome_sentence

    def said(column, meaning):
        named = {"column": column, "meaning": meaning, "definition": meaning}
        return outcome_sentence(SimpleNamespace(outcome=named))

    assert said("letter_z", "Whether the image is a Z").startswith("The outcome was letter Z,")
    assert said("seven_rings", "1 when it has 7").startswith("The outcome was seven_rings,")


def test_a_record_that_defines_no_outcome_says_nothing_of_it():
    assert "The outcome was" not in _text("data")


def test_methods_tell_the_order_of_the_lock_and_the_first_run_as_the_record_has_it():
    late = _with(lambda d: d["protocol"]["lock"].update(frozen_at="2027-01-01T05:47:00+00:00"))
    said = _said(methods_section, late)
    assert "after the first run on" in said and "before the first run" not in said


def test_methods_tell_a_plan_locked_again_after_the_first_run():
    again = {"hypothesis_id": "H2", "at": "2027-01-01T05:47:00+00:00", "before_seal": True}
    said = _said(methods_section, _with(lambda d: d["protocol"]["lock"].update(relocked=[again])))
    assert "before the first run" in said
    assert (
        "The plan of H2 was locked again after the first run, on 1 January 2027, before the "
        "sealed rows were opened." in said
    )


def test_a_second_lock_is_said_next_to_what_it_changed():
    """COIL run c8ae194c: ten lines of what the team knew at the first lock stood between the
    second lock and the deviation that tells what it changed."""

    def change(data):
        data["protocol"]["lock"]["relocked"] = [
            {"hypothesis_id": "H2", "at": "2027-01-01T05:47:00+00:00", "before_seal": True}
        ]
        data["protocol"]["specification"]["prior_knowledge"] = ["a pilot was run on the same rows"]

    said = _said(methods_section, _with(change))
    known, again = (
        said.index("The plan recorded what was known when it was locked"),
        said.index("was locked again after"),
    )
    assert known < again < said.index("we found deviation")
    assert "we found deviation" not in said[:again]


def test_methods_say_a_check_of_the_design_for_leakage_that_was_not_met():
    """Said once for the hypotheses that share it, without the advice the check gives the
    researcher; an assumption of a test that failed is a result, not said in Methods."""

    def change(data):
        analysis = data["results"]["checks"][0]["analysis_id"]
        data["results"]["checks"] += [
            {
                "check_id": f"{h}-L4",
                "analysis_id": analysis,
                "concerns": "leakage",
                "assumption": "No row of the scoring fold is a copy of a training row.",
                "status": "violated",
                "evidence": "1,277 of the 6,875 scoring rows have the same values as a training "
                "row. If they are the same unit measured again, ask the data stage.",
            }
            for h in ("H1", "H2")
        ]

    said = _said(methods_section, _with(change))
    assert (
        said.count(
            "One check of the design for leakage was not met, that no row of the scoring fold is a "
            "copy of a training row: 1,277 of the 6,875 scoring rows have the same values as a "
            "training row."
        )
        == 1
    )
    assert "ask the data stage" not in said
    assert "check of the design for leakage" not in _said(methods_section, _with(lambda d: None))


def test_an_estimand_names_its_models_by_the_ids_methods_gave_them():
    from types import SimpleNamespace as N

    from logos_writing.verbalize import by_id

    models = [
        N(name="Logistic regression", treatment_id="LR"),
        N(name="Logistic regression, probabilities corrected", treatment_id="LR-PC"),
        N(name="A bare number", treatment_id="T1"),
    ]
    assert (
        by_id(
            "the difference between Logistic regression, probabilities corrected and logistic "
            "regression, beside a bare number",
            models,
        )
        == "the difference between LR-PC and LR, beside a bare number"
    )


def test_methods_say_what_was_not_tuned_and_the_plan_s_reason():
    def change(data):
        spec = data["protocol"]["specification"]
        spec["tuning"], spec["tuning_reason"] = "none", "All models use one fixed penalty (C = 1)."
        for t in spec["treatments"]:
            t["grid"] = {}

    said = _said(methods_section, _with(change))
    assert (
        "No hyperparameters were tuned in the main comparisons. All models use one fixed penalty "
        "(C = 1)." in said
    )


def test_a_difference_prints_at_the_decimals_its_interval_needs_wherever_it_stands():
    # COIL: "+0.00060" beside its interval, "+0.001" in the table and for each recheck
    from logos_writing.evidence import Entry
    from logos_writing.tokens import printed

    ledger = {
        "A6": Entry("A6", 0.000597, "estimate", "difference", "A6"),
        "A6.ci": Entry("A6.ci", (-0.00011, 0.00133), "interval", "interval", "A6"),
        "A3": Entry("A3", -0.1415, "estimate", "difference", "A3"),
        "A3.ci": Entry("A3.ci", (-0.1507, -0.1326), "interval", "interval", "A3"),
    }
    assert render("{{A6}}", ledger, {}, lambda k: "") == "+0.00060"
    assert printed(ledger, "A6") == "+0.00060" and printed(ledger, "A3") == "−0.141"
