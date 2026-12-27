"""The writing bridge fills the record's fields the paper prints from code (Methods, Data, Code
availability) with what the research package says, never with a placeholder word: C01's paper
printed "None, cited as None", "Python unknown", one rerun command five times, an objective that
was the reporting instruction, and "rolling origin grouped" as the split rule."""

from management.workspace.writing.bridge import (
    _case,
    _curves,
    _drawn,
    _group_name,
    _objective,
    _pinned,
    _positive_rows,
    _runtime,
    _serves,
    _split_rule,
)


def test_the_objective_is_why_the_answer_matters_in_the_question_s_own_words():
    """Its first verb was once reworded to follow "To …", which made "Analysts need …" read
    "analyst need": the record's words are given as they are."""
    q = {"why_it_matters": "Supports a research-only choice between two models.",
         "done_when": "Report it."}  # fmt: skip
    assert _objective(q) == "Supports a research-only choice between two models."
    said = _objective({"why_it_matters": "Analysts need reliable probabilities."})
    assert said == "Analysts need reliable probabilities."
    assert _objective({"done_when": "Report it."}) == ""


def test_the_case_and_the_record_say_what_the_answer_is_for_and_who_uses_it():
    """COIL's ``why_it_matters`` said how the question is judged, and its Introduction opened
    with no word on who needs the answer, which the question's purpose held."""
    use = "A methods study for analysts who act on predicted probabilities; not a model to deploy."
    question = {
        "state": "delivered",
        "question": {"text": "How do they compare?", "why_it_matters": "Brier is the main aim."},
        "purpose": {"use": use, "users": "Analysts who act on predicted probabilities."},
    }
    # the users the use already names are not said again
    assert _serves(question) == {"use": use}
    assert _serves({**question, "purpose": {"use": "A test.", "users": "Lenders."}}) == {
        "use": "A test.",
        "users": "Lenders.",
    }
    contents = {"question": question, "data": {"rows": 9822}, "designs": [{}]}
    case = _case(contents, {})
    assert case["intent"]["text"] == use
    assert case["context"] == f"{use} The data: 9,822 rows"
    # without a recorded purpose, why the answer matters still opens the case
    case = _case({**contents, "question": {**question, "purpose": None}}, {})
    assert case["intent"]["text"] == "Brier is the main aim."


def test_the_split_rule_says_the_development_scheme_its_unit_and_the_sealed_block():
    rule = _split_rule(
        {"scheme": "rolling_origin_grouped", "origins": 5, "unit": ["col0"]},
        {"rows": 140},
    )
    assert rule.startswith("5 development origins (rolling origin grouped)")
    assert "each col0 kept on one side" in rule
    assert "the last 140 rows" in rule and "scored once" in rule
    # folds drawn at random are folds, and a part sealed at random is no "last" block (I05)
    random = _split_rule(
        {"scheme": "repeated_kfold", "folds": 5, "repeats": 5}, {"rows": 299, "method": "random"}
    )
    assert random.startswith("5 development folds, repeated 5 times (repeated kfold)")
    assert "then 299 rows drawn at random, sealed before any look" in random


def test_the_runtime_and_the_pinned_packages_come_from_the_package():
    readme = "Package versions: numpy 2.5.3, python 3.12.16"
    assert _runtime(readme, "9a936d3dca573f62") == "Python 3.12.16"
    assert _runtime("", {}) == "Python (version not recorded)"
    assert _pinned("numpy==2.5.3\npandas==3.0.6\npyarrow  # not recorded\n") == 2


def test_the_predictors_are_named_by_what_their_meanings_share():
    data = {
        "dictionary": [
            {"column": "a", "meaning": "Cytology score, 1 to 10."},
            {"column": "b", "meaning": "Bare nuclei cytology score, 1 to 10; '?' is missing."},
        ]
    }
    assert _group_name(data, ["a", "b"]) == "Cytology scores"
    data["dictionary"].append({"column": "c", "meaning": "Age in years."})
    assert _group_name(data, ["a", "c"]) == "Predictors"


def test_a_random_seal_says_how_it_drew_its_rows_and_a_singleton_group_is_a_row():
    """I16: the paper never said how its 14,652 sealed rows were chosen, and called person_id,
    the row position, a unit the rows were nested in."""
    from management.workspace.writing.bridge import _seal_draw

    data = {"rows": 48839, "outcome_kind": "binary", "limitations": []}
    seal = {"method": "by_group", "rows": 14652}
    rule = _split_rule(
        {"scheme": "group_kfold", "folds": 5, "unit": ["person_id"]}, seal, data, True
    )
    assert "kept on one side" not in rule
    assert "a random 30% of the rows drawn within each outcome class" in rule
    assert "seed taken from the checksum of the data file" in rule
    assert "each person_id holds one row, so the folds and the resampling are by row" in rule
    # groups of several rows: the draw is of groups, the groups stay whole
    grouped = _split_rule({"scheme": "group_kfold", "folds": 5, "unit": ["site"]}, seal, data)
    assert "each site kept on one side" in grouped and "30% of the site groups" in grouped
    # a class too small to sit on both sides: not drawn within each class
    data["limitations"] = [{"kind": "seal_not_stratified", "text": "…"}]
    assert "within each outcome class" not in _seal_draw(data, seal, "site")
    assert _seal_draw(data, {"method": "tail_by_order", "rows": 10}, None) == ""


def test_a_data_limit_on_columns_no_model_read_says_they_were_left_out():
    """I16: "taken out as missing, with a flag beside each column" on three columns no model
    used became "we … used column flags"; a phase criterion of the data stage is its process."""
    from management.workspace.writing.bridge import _data_limit

    text = (
        "why the cells holding ? in workclass, occupation are missing is not known: taken out "
        "as missing, with a flag beside each column"
    )
    phase = "Explore: every pattern is assessed (not met when the study moved to Verify)"
    contents = {
        "designs": [{"features": ["age", "sex"]}],
        "data": {
            "columns": [{"name": n} for n in ("age", "sex", "workclass", "occupation")],
            "limitations": [
                {"kind": "code_meaning_unknown", "text": text},
                {"kind": "phase_exit_unmet", "text": phase},
            ],
        },
    }
    said = _data_limit(contents, text)
    assert said.startswith("The models did not use workclass and occupation; why the cells")
    assert "flag" not in said and "no known reason" in said
    assert _data_limit(contents, phase) == ""
    # a limit on a column a model read stays as the data stage said it
    contents["designs"][0]["features"].append("occupation")
    assert _data_limit(contents, text) == text


def test_the_counts_of_rows_of_a_design_check_are_printed_as_the_paper_prints_counts():
    from management.workspace.writing.bridge import _row_counts

    assert _row_counts("1277 of the 6875 scoring rows have the same values as a training row.") == (
        "1,277 of the 6,875 scoring rows have the same values as a training row."
    )
    # a number already printed so, a year and a column's name are left as they are
    kept = "1,277 of the 6,875 scoring rows, drawn in 2019, match on mink7512."
    assert _row_counts(kept) == kept


def test_a_column_whose_timing_is_open_is_not_told_as_checked():
    """COIL: the record said "no open timing question among the variables" of 72 columns whose
    time of measuring the data stage had left open, beside the limit that says so."""
    import json

    from management.workspace.writing.bridge import build

    def record(open_columns: list[str]) -> list[dict]:
        item = {
            "code": "L2",
            "status": "pass",
            "text": "Forbidden columns and columns measured after the outcome are left out.",
            "detail": "No forbidden column, no open timing question among the variables.",
        }
        design = {
            "design": "d1", "member": "m1", "level": "confirmation", "metric": "brier",
            "question": "Does the step change the score?", "statement": "The step changes it.",
            "rule": {"text": "Rule.", "smallest_difference": 0.01, "higher_is_better": False},
            "validation": {"origins": 2}, "features": ["wage", "age"], "leakage": [item],
            "configs": [
                {"id": "C1", "model": "logistic_regression", "role": "baseline",
                 "arm": "imbalance:none", "arm_label": "No handling"},
                {"id": "C2", "model": "logistic_regression", "role": "compared",
                 "arm": "imbalance:smote", "arm_label": "SMOTE (inside folds)"},
            ],
        }  # fmt: skip
        sealed = {
            "design": "d1", "member": "m1", "part": "sealed",
            "arms": [{"config": c, "metric": "brier", "value": v, "folds": 1}
                     for c, v in (("C1", 0.15), ("C2", 0.16))],
            "items": [{"key": "C2-C1", "kind": "comparison", "compared": "C2", "reference": "C1",
                       "evidence": {"method": "paired_bootstrap", "estimate": 0.01, "n": 50}}],
        }  # fmt: skip
        contents = {
            "title": "T", "designs": [design], "seal": {"reason": "once"},
            "data": {
                "rows": 100, "sealed": {"rows": 50, "method": "random"},
                "limitations": [{"kind": "timing_open", "text": "x", "columns": open_columns}],
            },
            "trace": {"family": {"members": [{"member": "m1"}]}},
            "reporting": [{"topic": "Leakage", "state": "held", "why": "checked"}],
        }  # fmt: skip
        read = {"key": "d1/sealed/C2-C1", "units": 50,
                "decision": {"conclusion": "inconclusive", "interval": [-0.01, 0.02]}}  # fmt: skip
        erp, _, _ = build({
            "contents.json": json.dumps(contents),
            "readings.json": json.dumps([read]),
            "results/d1-sealed.json": json.dumps(sealed),
        })  # fmt: skip
        return erp["results"]["checks"]

    (open_,) = record(["wage", "left_out"])
    assert open_["status"] == "not_checked"
    assert "It is not settled when 1 of them is measured" in open_["evidence"]
    assert "no open timing" not in open_["evidence"].lower()
    # a column no model reads leaves the check as it was
    (kept,) = record(["left_out"])
    assert kept["status"] == "met" and "no open timing question" in kept["evidence"]


def test_a_step_s_reason_and_its_alternative_each_end_with_one_full_stop():
    from management.workspace.data.tools import reasoned

    said = reasoned("Each subtype maps to one main type.", "keep both.", " it repeats one fact ")
    assert said == (
        "Each subtype maps to one main type. Alternative: keep both. Not chosen because: it "
        "repeats one fact."
    )


def test_matching_rows_under_a_one_row_unit_are_other_rows_with_the_same_values():
    """I16: the dry run's matching rows became "the check that no scoring row was a copy of a
    training row was violated", while every person_id held one row."""
    from management.workspace.writing.bridge import _flags

    contents = {
        "limitations": [
            {
                "source": "dry_run",
                "member": "m1",
                "code": "L1.4",
                "text": "No row of the scoring fold is a copy of a training row.",
                "detail": "16170 scoring rows have the same values as a training row. If they "
                "are the same unit measured again, ask the data stage for a unit column.",
            }
        ]
    }
    said = _flags(contents, {"m1": "H1"}, "person_id")[0]["rationale"]
    assert said.startswith("16,170 scoring rows have the same values as a training row.")
    assert "Each person_id holds one row and the split is by row" in said
    assert "Each" not in _flags(contents, {"m1": "H1"})[0]["rationale"]


def test_a_fact_the_critic_missed_in_the_handoff_is_told_as_the_documentation_states_it():
    """COIL's paper said it was not documented whether attributes 1-43 describe areas: the data
    stage had settled that they do, from the documentation, and only the critic's remark on the
    handoff's text came on."""
    from management.workspace.data.critic import OPEN_PREFIX, OPEN_SUFFIX
    from management.workspace.writing.bridge import SETTLED, _data_limit

    def limit(point: str, context: dict) -> str:
        text = f"{OPEN_PREFIX}{point}{OPEN_SUFFIX}"
        data = {"limitations": [{"kind": "critique", "text": text}], SETTLED: context}
        return _data_limit({"data": data, "designs": [{"features": ["ward"]}]}, text)

    context = {
        "understanding": [
            {
                "conclusion": "Stays, with ward staffing.",
                "implication": "Do not read ward staffing as a fact of one patient.",
                "evidence": [
                    {
                        "quote": "One row is one stay; the first 12 columns were taken from the "
                        "ward roster and are the same for every patient of a ward; keep them."
                    }
                ],
            },
            {"conclusion": "Rows", "implication": "", "evidence": [{"quote": "One row a stay."}]},
        ],
        "unknowns": [
            {"what": "Ward roster dates", "implication": "Stays cannot be split by ward."},
            {"what": "Funding", "implication": "Nothing is known of the funder."},
        ],
    }
    missed = (
        "The handoff does not explicitly record that columns 1–12 are taken from the ward roster, "
        "so a reading of them as facts of a patient would be unsupported."
    )
    assert limit(missed, context) == (
        "The data's documentation states: “the first 12 columns were taken from the ward roster "
        "and are the same for every patient of a ward”. Do not read ward staffing as a fact of "
        "one patient. Not known: ward roster dates. Stays cannot be split by ward."
    )
    # Nothing settled holds the point, or it is no remark on the handoff's text: it stays open.
    other = missed.replace("columns 1–12 are taken from the ward roster", "costs were estimated")
    for point, known in ((missed, {}), (other, context), ("Cap age at 90 before.", context)):
        assert limit(point, known).startswith("An open question about the data preparation")


def test_how_the_sealed_rows_were_drawn_is_held_apart_from_the_split_rule():
    data = {"rows": 1000, "outcome_kind": "binary"}
    assert _drawn(data, {"rows": 300, "method": "random"}, None) == (
        "a random 30% of the rows drawn within each outcome class, with the seed taken from the "
        "checksum of the data file"
    )
    grouped = {"rows": 300, "method": "by_group"}
    assert _drawn({"rows": 1000}, grouped, "clinic").startswith("a random 30% of the clinic groups")
    # a group of one row is a row, and a part cut by time was not drawn
    assert "groups" not in _drawn({"rows": 1000}, grouped, "person", singleton=True)
    assert _drawn(data, {"rows": 300, "method": "time"}, None) == ""


def _profiled(**statistics) -> dict:
    return {
        "data": {
            "positive_class": ">50K",
            "findings": [{"check": "outcome_profile", "part": "all", "statistics": statistics}],
        }
    }


def test_the_positive_rows_are_read_from_the_shares_when_the_class_was_named_later():
    held = _positive_rows(_profiled(shares={">50K": 0.25, "<=50K": 0.75}), 1000, 300)
    assert held == _positive_rows(_profiled(positive_share=0.25), 1000, 300)
    assert held["positive_rows"] == 250
    # no share of the positive class: no count is made up
    assert _positive_rows(_profiled(shares={"<=50K": 0.75}), 1000, 300) == {}


def test_a_curve_is_that_of_the_sealed_rows_once_for_each_model():
    def row(config: str, part: str, observed: float | None) -> dict:
        return {"config": config, "part": part, "predicted": 0.2, "observed": observed, "n": 30}

    figure = {
        "key": "calibration",
        "state": "delivered",
        "rows": [
            row("C1", "sealed", 0.1),
            row("C1", "development", 0.9),
            row("C1", "sealed", None),
        ],
    }
    contents = {"figures": [{**figure, "design": "d1"}, {**figure, "design": "d2"},
                            {**figure, "design": "d1", "state": "withheld"}]}  # fmt: skip
    held = _curves(contents, {("d1", "C1"): "LR", ("d2", "C1"): "LR"})
    assert held == [{"treatment_id": "LR", "rows": [{"predicted": 0.2, "observed": 0.1, "n": 30}]}]


def test_a_pointer_to_an_object_of_the_platform_does_not_reach_the_paper():
    from management.workspace.writing.bridge import _one_stop

    said = (
        "The heights of 0 are read as 0, a limitation (~d84c1d9e). "
        "Paths (R3~5a00a676; ~5a00a676) kept."
    )
    assert _one_stop([said]) == ["The heights of 0 are read as 0, a limitation. Paths kept."]
    # an id that is a value of its own, and brackets that say something, stay
    for kept in ("R3~5a00a676", "about (~12) rows", "small (~0.004)"):
        assert _one_stop(kept) == kept


def test_a_sentence_an_older_record_ended_twice_ends_once():
    from management.workspace.writing.bridge import _one_stop

    assert _one_stop({"why": ["Keep both.. Not chosen because: it repeats one fact.. "]}) == {
        "why": ["Keep both. Not chosen because: it repeats one fact. "]
    }
    # an ellipsis, a path and a range are no sentence's end
    for kept in ("and so on... Then", "../data/x.csv", "rows 1..5"):
        assert _one_stop(kept) == kept
