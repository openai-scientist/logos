"""The constant prediction Execution scores beside every design reaches the paper as a treatment
with its scores, and a comparison of two models that do not beat it answers no hypothesis (I08:
forward in time both models ranked at chance, the locked rule read their difference, and the
paper reported that reading with no constant to read it against)."""

import json

from management.workspace.writing.bridge import build


def _files(skill: list[dict] | None, conclusion: str = "equivalent") -> dict[str, str]:
    design = {
        "design": "d1", "member": "m1", "level": "exploration", "metric": "roc_auc",
        "question": "Does the step change the ranking of the model?",
        "statement": "The step changes the ROC AUC of the model by less than 0.02.",
        "rule": {"text": "Rule.", "smallest_difference": 0.02, "higher_is_better": True},
        "validation": {"origins": 3, "tuning": "none"}, "features": ["x"],
        "configs": [
            {"id": "C1", "model": "logistic_regression", "role": "baseline",
             "arm": "imbalance:none", "arm_label": "No handling"},
            {"id": "C2", "model": "logistic_regression", "role": "compared",
             "arm": "imbalance:smote", "arm_label": "SMOTE (inside folds)"},
        ],
    }  # fmt: skip
    ev = {"method": "corrected_resampled_t", "estimate": 0.004, "values": [0.01, -0.01, 0.012]}
    result = {
        "design": "d1", "member": "m1", "part": "development",
        "arms": [
            {"config": "C1", "metric": "roc_auc", "value": 0.51, "folds": 3,
             "by_fold": [0.53, 0.47, 0.53]},
            {"config": "C2", "metric": "roc_auc", "value": 0.514, "folds": 3,
             "by_fold": [0.54, 0.46, 0.542]},
        ],
        "items": [{"key": "C2-C1", "kind": "comparison", "compared": "C2", "reference": "C1",
                   "evidence": ev}],
    }  # fmt: skip
    reading = {"key": "d1/development/C2-C1",
               "decision": {"conclusion": conclusion, "interval": [-0.01, 0.018]}}  # fmt: skip
    if skill is not None:
        result["floor"] = [{"config": "floor", "metric": "roc_auc", "value": 0.5, "folds": 3,
                            "by_fold": [0.5, 0.5, 0.5]}]  # fmt: skip
        result["skill"] = skill
        reading["no_skill"] = not any(x["low"] > 0 for x in skill)
    contents = {
        "title": "T",
        "designs": [design],
        "data": {"rows": 100, "sealed": {"rows": 20, "method": "tail_by_order"}},
        "trace": {"family": {"members": [{"member": "m1"}]}},
        "reporting": [{"topic": "Leakage", "state": "held", "why": "checked"}],
    }
    return {
        "contents.json": json.dumps(contents),
        "readings.json": json.dumps([reading]),
        "results/d1-development.json": json.dumps(result),
    }


def _skill(config: str, value: float, low: float, better: int) -> dict:
    return {"config": config, "name": config, "metric": "roc_auc", "value": value, "floor": 0.5,
            "gain": value - 0.5, "low": low, "high": value - 0.5 + 0.05, "better": better,
            "folds": 3}  # fmt: skip


def test_the_constant_prediction_is_a_treatment_with_its_score_at_each_origin():
    flat = [_skill("C1", 0.51, -0.06, 2), _skill("C2", 0.514, -0.07, 2)]
    erp, _, _ = build(_files(flat))
    spec, res = erp["protocol"]["specification"], erp["results"]
    constant = next(t for t in spec["treatments"] if t["treatment_id"] == "CONST")
    assert constant["role"] == "baseline" and constant["inputs"] == []
    # what the plan only compares is not said to be proposed
    said = {t["treatment_id"]: t.get("role_said") for t in spec["treatments"]}
    assert said == {"LR-NONE": None, "LR-SMOTE": "compared", "CONST": None}
    mean = next(d for d in res["descriptives"] if d["descriptive_id"] == "D-CONST")
    assert mean["value"] == 0.5
    # its score at each origin is observed like any model's
    assert sum(1 for o in res["observations"] if "CONST" in o["run_id"]) == 3
    # and it is no side of a comparison: the plan compared the two models only
    assert [c["label"] for c in res["comparisons"]] == ["LR-SMOTE − LR-NONE"]


def test_two_models_that_do_not_beat_the_constant_answer_no_hypothesis():
    flat = [_skill("C1", 0.51, -0.06, 2), _skill("C2", 0.514, -0.07, 2)]
    erp, _, _ = build(_files(flat))
    res = erp["results"]
    (verdict,) = res["verdicts"]
    # the locked rule read "equivalent"; of two models that do not predict that shows nothing
    assert verdict["verdict"] == "not_shown"
    assert "neither model was shown to beat a constant prediction" in verdict["reason"]
    first = res["flags"][0]
    # the flag names the descriptives that hold the scores it states, so the paper may print them
    assert first["severity"] == "serious"
    assert first["affected_ids"] == ["H1", "D-CONST", "D-LR-SMOTE", "D-LR-NONE"]
    assert "_values" not in first
    said = first["rationale"]
    assert said.startswith(
        "Neither Logistic regression with SMOTE inside the training folds nor Logistic"
    )
    assert "scored 0.500" in said and "scored 0.514 and was better than it at 2 of 3" in said
    assert said.endswith("so H1 is not answered on these rows.")
    ids = [f["flag_id"] for f in res["flags"]]
    assert ids == [f"L{i}" for i in range(1, len(ids) + 1)]


def test_models_that_beat_the_constant_keep_the_rule_s_verdict():
    good = [_skill("C1", 0.71, 0.15, 3), _skill("C2", 0.714, 0.16, 3)]
    erp, _, _ = build(_files(good))
    res = erp["results"]
    assert [v["verdict"] for v in res["verdicts"]] == ["trivial"]
    assert not any(f.get("kind") == "no_skill" for f in res["flags"])
    assert any(t["treatment_id"] == "CONST" for t in erp["protocol"]["specification"]["treatments"])


def test_a_package_made_before_the_constant_was_scored_reads_as_before():
    erp, _, _ = build(_files(None))
    spec, res = erp["protocol"]["specification"], erp["results"]
    assert [t["treatment_id"] for t in spec["treatments"]] == ["LR-NONE", "LR-SMOTE"]
    assert [v["verdict"] for v in res["verdicts"]] == ["trivial"]


def test_the_power_a_limit_states_is_a_value_of_the_record():
    files = _files(None)
    contents = json.loads(files["contents.json"])
    contents["limitations"] = [
        {"source": "diagnosis", "member": "m1", "kind": "too_weak_for_its_margin",
         "power_at_the_margin": "0.12"}
    ]  # fmt: skip
    files["contents.json"] = json.dumps(contents)
    erp, _, _ = build(files)
    res = erp["results"]
    flag = next(f for f in res["flags"] if "12% power" in f["rationale"])
    power = next(d for d in res["descriptives"] if d["descriptive_id"] == f"P-{flag['flag_id']}")
    assert power["value"] == 0.12 and power["unit"] == "share"
    assert flag["affected_ids"] == ["H1", power["descriptive_id"]] and "_power" not in flag


def test_a_second_pair_of_a_design_on_the_sealed_rows_decides_nothing():
    """I05: each design compared the two ways of training in logistic regression and, beside it,
    in gradient boosting; both pairs ran on the sealed rows and the hypothesis got two verdicts."""
    files = _files(None)
    contents = json.loads(files["contents.json"])
    design = contents["designs"][0]
    design["level"] = "confirmation"
    design["configs"] += [
        {"id": "C3", "model": "gradient_boosting", "role": "reference",
         "arm": "imbalance:none", "arm_label": "No handling"},
        {"id": "C4", "model": "gradient_boosting", "role": "compared",
         "arm": "imbalance:smote", "arm_label": "SMOTE (inside folds)"},
    ]  # fmt: skip
    contents["seal"] = {"reason": "opened once"}
    # the question stage gave the hypothesis the form of an equivalence
    contents["question"] = {"hypotheses": [{"statement": design["question"],
                                            "form": "equivalence"}]}  # fmt: skip
    files["contents.json"] = json.dumps(contents)
    draws = {"method": "paired_bootstrap", "estimate": 0.001, "n": 20}
    sealed = {
        "design": "d1", "member": "m1", "part": "sealed",
        "arms": [{"config": c, "metric": "roc_auc", "value": v, "folds": 1}
                 for c, v in (("C1", 0.80), ("C2", 0.801), ("C3", 0.77), ("C4", 0.777))],
        "items": [
            {"key": "C2-C1", "kind": "comparison", "compared": "C2", "reference": "C1",
             "evidence": draws},
            {"key": "C4-C3", "kind": "comparison", "compared": "C4", "reference": "C3",
             "evidence": {**draws, "estimate": 0.007}},
        ],
    }  # fmt: skip
    files["results/d1-sealed.json"] = json.dumps(sealed)
    files["readings.json"] = json.dumps(
        json.loads(files["readings.json"])
        + [{"key": "d1/sealed/C2-C1", "units": 20,
            "decision": {"conclusion": "equivalent", "interval": [-0.006, 0.004]}},
           {"key": "d1/sealed/C4-C3", "units": 20,
            "decision": {"conclusion": "inconclusive", "interval": [-0.002, 0.017]}}]
    )  # fmt: skip
    erp, _, _ = build(files)
    spec, res = erp["protocol"]["specification"], erp["results"]
    assert [(v["hypothesis_id"], v["verdict"]) for v in res["verdicts"]] == [("H1", "equivalent")]
    # the analysis the hypothesis is decided by says it is read for equivalence, with its margin
    decided = next(a for a in spec["analyses"] if a["analysis_class"] == "confirmatory")
    assert decided["estimand"].endswith(
        "read as equivalent when the 95% interval of the difference lies wholly within ±0.02"
    )
    on_sealed = [a for a in spec["analyses"] if a["design_class"] == "confirmatory"]
    assert [a["analysis_class"] for a in on_sealed] == ["confirmatory", "exploratory"]
    assert "decides nothing" in on_sealed[1]["analysis_class_reason"]


def test_findings_of_one_kind_kept_on_several_columns_are_one_limit():
    from management.workspace.writing.bridge import _flags

    contents = {
        "designs": [{"member": "m1", "diagnosis": {"method": "twin_folds"}}],
        "limitations": [
            {"source": "data", "member": "m1",
             "text": "missing_word on a kept as it is: 'none' is a documented category."},
            {"source": "data", "member": "m1",
             "text": "missing_word on b kept as it is: 'none' means no plan."},
            {"source": "data", "member": "m1",
             "text": "exact_duplicates on c kept as it is: Researcher chose to keep them."},
            {"source": "diagnosis", "member": "m1", "kind": "too_weak_for_its_margin",
             "power_at_the_margin": 0.24},
        ],
    }  # fmt: skip
    said = [f["rationale"] for f in _flags(contents, {"m1": "H1"})]
    assert said == [
        "Missing word on a kept as it is: 'none' is a documented category. Missing word on b "
        "kept as it is: 'none' means no plan.",
        "Exact duplicates on c kept as it is: Researcher chose to keep them.",
        "Before the run, the design had about 24% power to show the smallest difference that "
        "matters (too weak for its margin), estimated on folds of the development rows with the "
        "outcome shuffled.",
    ]


def test_columns_kept_for_one_reason_are_named_together_with_what_they_are():
    """COIL's supplement gave one reason three times over, a line for each column, and no page
    of the paper said what "mgodrk" is."""
    from management.workspace.writing.bridge import _flags

    reason = "Genuine values; every row stays."
    contents = {
        "designs": [{"member": "m1", "diagnosis": {}}],
        "data": {
            "dictionary": [
                {"column": "mgodrk", "meaning": "Roman Catholic."},
                {"column": "age", "meaning": "Age."},
            ]
        },
        "limitations": [
            {"source": "data", "member": "m1",
             "text": f"extreme_values on {x} kept as it is: {reason}"}
            for x in ("mgodrk", "age", "q7")
        ],
    }  # fmt: skip
    # a meaning that only says the name again, or none documented, leaves the name alone
    assert [f["rationale"] for f in _flags(contents, {"m1": "H1"})] == [
        f"Extreme values on mgodrk (“Roman Catholic”), age and q7 kept as they are: {reason}"
    ]


def test_a_recheck_without_a_column_says_what_the_column_is():
    """COIL's Results gave "−0.141 without mgodrk", a name no page explained."""
    from management.workspace.writing.bridge import _as_method

    meanings = {"mgodrk": "Roman Catholic", "mberboer": "Farmer"}
    fork = {"change": "Repeat the main analysis without mgodrk."}
    assert _as_method("limit:1", fork, "", meanings) == (
        "the main analysis repeated without mgodrk (“Roman Catholic”)"
    )
    fork = {"change": "Repeat the main analysis without mgodrk, mberboer"}
    assert _as_method("limit:1", fork, "", meanings) == (
        "the main analysis repeated without mgodrk (“Roman Catholic”) and mberboer (“Farmer”)"
    )
    # no dictionary: the names stand alone; a change that names no column keeps its words
    assert _as_method("limit:1", fork, "", {}).endswith("without mgodrk and mberboer")
    fork = {"change": "Repeat the main analysis with the rows grouped"}
    assert _as_method("limit:1", fork, "", meanings).endswith("with the rows grouped")


def test_an_equivalence_whose_margin_holds_the_constant_says_so():
    """COIL: "practically equivalent" within 0.005 in Brier score, where a constant prediction
    lay 0.0018 from the reference model and would have met the same rule."""
    from management.workspace.writing.bridge import _margin_holds_constant

    res = {
        "skill": [
            {"config": "C1", "value": 0.0544, "floor": 0.0562, "gain": 0.0018},
            {"config": "C2", "value": 0.0550, "floor": 0.0562, "gain": 0.0012},
        ]
    }
    item = {"compared": "C2", "reference": "C1"}
    names = {"LR": {"name": "Logistic regression"}}
    said = _margin_holds_constant(res, item, names, "LR", "brier", 0.005, "H2")
    assert said and "0.0544" in said and "0.0562" in said and "margin of H2 (0.005" in said
    # a margin narrower than that distance tells a model from the constant; no floor, no claim
    assert _margin_holds_constant(res, item, names, "LR", "brier", 0.001, "H2") is None
    assert _margin_holds_constant({}, item, names, "LR", "brier", 0.005, "H2") is None


def test_planned_power_is_told_as_the_band_it_was_judged_on():
    """COIL: a design judged on 60% (the lower edge) was told "about 95% power ... too weak"."""
    from management.workspace.writing.bridge import _power_limit

    x = {"kind": "too_weak_for_its_margin", "power_at_the_margin": 0.9547}
    assert "about 95% power" in _power_limit(x)
    assert "about 60% to 95% power" in _power_limit({**x, "power_at_the_margin_low": 0.5981})


def _sealed_files(dev_conclusion: str, sealed_conclusion: str, form: str = "") -> dict:
    """One design confirmed on sealed rows, with its development reading beside it."""
    files = _files(None, conclusion=dev_conclusion)
    contents = json.loads(files["contents.json"])
    design = contents["designs"][0]
    design["level"] = "confirmation"
    contents["seal"] = {"reason": "opened once"}
    if form:
        contents["question"] = {"hypotheses": [{"statement": design["question"], "form": form}]}
    contents["data"]["sealed"] = {"rows": 20, "method": "random"}
    files["contents.json"] = json.dumps(contents)
    sealed = {
        "design": "d1", "member": "m1", "part": "sealed",
        "arms": [
            {"config": "C1", "metric": "roc_auc", "value": 0.80, "folds": 1},
            {"config": "C2", "metric": "roc_auc", "value": 0.81, "folds": 1},
            {"config": "C1", "metric": "calibration_slope", "value": 1.2, "folds": 1},
            {"config": "C2", "metric": "calibration_slope", "value": 0.9, "folds": 1},
        ],
        "items": [{"key": "C2-C1", "kind": "comparison", "compared": "C2", "reference": "C1",
                   "evidence": {"method": "paired_bootstrap", "estimate": 0.01, "n": 20}}],
    }  # fmt: skip
    files["results/d1-sealed.json"] = json.dumps(sealed)
    readings = json.loads(files["readings.json"])
    readings[0]["decision"]["conclusion"] = dev_conclusion
    readings.append({
        "key": "d1/sealed/C2-C1", "units": 20,
        "decision": {"conclusion": sealed_conclusion, "interval": [-0.005, 0.031]},
        "sensitivity": {"true_difference": 0.02, "power": 0.31},
    })  # fmt: skip
    files["readings.json"] = json.dumps(readings)
    return files


def test_a_hypothesis_not_shown_on_sealed_rows_says_the_development_rows_showed_it():
    """An outside review of I05: development −0.024 [−0.030, −0.017], sealed −0.015 [−0.030,
    0.001], reported as "not shown" with nothing about precision."""
    erp, _, _ = build(_sealed_files("better_meaningful", "inconclusive"))
    res = erp["results"]
    (flag,) = [f for f in res["flags"] if "half-width" in f["rationale"]]
    said = flag["rationale"]
    assert said.startswith("On the 20 sealed rows the 95% interval of H1's difference had a "
                           "half-width of 0.018, against a margin of 0.02")  # fmt: skip
    # no power computed after the run (an outside review of I05 v3 on "post-run power")
    assert "power" not in said
    assert "a lack of precision, not evidence that the difference is absent" in said
    held = {d["descriptive_id"]: d["value"] for d in res["descriptives"]}
    assert "Q-H1" not in held and abs(held["W-H1"] - 0.018) < 1e-9
    assert "W-H1" in flag["affected_ids"]


def test_an_equivalence_shown_on_sealed_rows_states_its_width_and_no_power():
    erp, _, _ = build(_sealed_files("equivalent", "equivalent", form="equivalence"))
    (flag,) = [f for f in erp["results"]["flags"] if "half-width" in f["rationale"]]
    assert "of the time" not in flag["rationale"] and "lack of precision" not in flag["rationale"]


def test_calibration_is_carried_beside_each_treatment_with_its_best_value():
    erp, _, _ = build(_sealed_files("equivalent", "equivalent"))
    slopes = {
        d["treatment_id"]: (d["value"], d["best_at"], d["part"])
        for d in erp["results"]["descriptives"]
        if d.get("quantity") == "calibration slope"
    }
    assert slopes == {"LR-NONE": (1.2, 1.0, "sealed"), "LR-SMOTE": (0.9, 1.0, "sealed")}


def test_a_column_marked_sensitive_and_used_is_a_limit():
    files = _files(None)
    contents = json.loads(files["contents.json"])
    contents["data"]["columns"] = [
        {"name": "x", "sensitive": True},
        {"name": "z", "sensitive": True},
    ]
    files["contents.json"] = json.dumps(contents)
    erp, _, _ = build(files)
    (flag,) = [f for f in erp["results"]["flags"] if "lawfully or fairly" in f["rationale"]]
    assert flag["rationale"].startswith("The models used x, columns about a person")
    # in the record's terms, never a domain's (I16 on census incomes printed "a lender")
    assert "lender" not in flag["rationale"]


def test_a_treatment_is_named_by_the_standard_s_phrase_for_its_arm():
    erp, _, _ = build(_files(None))
    names = {t["treatment_id"]: t["name"] for t in erp["protocol"]["specification"]["treatments"]}
    assert names["LR-NONE"] == "Logistic regression without class weights or resampling"
    assert names["LR-SMOTE"] == "Logistic regression with SMOTE inside the training folds"


def test_the_rows_of_a_table_are_told_apart_by_every_key_column_they_need():
    from management.workspace.writing.bridge import _row_keys

    rows = [{"repeat": r, "fold": f} for r in range(2) for f in range(3)]
    assert _row_keys(["repeat", "fold", "auc", "difference"], rows) == ["repeat", "fold"]
    assert _row_keys(["y", "brier"], [{"y": 0}, {"y": 1}]) == ["y"]


def test_a_withdrawn_analysis_is_a_deviation_line_not_an_analysis_of_the_paper():
    """An outside review of I05 v3: withdrawn inspections of the platform's files were described
    in Methods, one naming "analysis 224"."""
    from logos_contract.artifacts.experiment_result import WITHDRAWN

    from management.workspace.writing.bridge import _explored, _withdrawn

    contents = {
        "designs": [{"design": "d1", "member": "m1"}],
        "data": {"rows": 100, "sealed": {"rows": 20}},
        "seal": {"reason": "once"},
        "explorations": {"analyses": [
            {"number": 7, "design": "d1", "member": "m1", "part": "sealed",
             "purpose": "Recalibrate the weighted model", "after_the_reading": True,
             "items": [{"label": "Platt minus C2 Brier", "estimate": -0.006, "n": 20}],
             "tables": [{"title": "T", "columns": ["y", "b"], "rows": [{"y": 0, "b": 0.1}]}],
             "withdrawn": "The recalibration was fitted on the sealed rows by mistake; "
                          "analysis 8 redoes it."},
            {"number": 8, "design": "d1", "member": "m1", "part": "development",
             "purpose": "Count the rows", "after_the_reading": True,
             "items": [{"label": "Rows", "estimate": 70, "n": 70}]},
            {"number": 9, "design": "d1", "member": "m1", "part": "development",
             "purpose": "Read the platform's files", "withdrawn": "A look at files."},
            {"number": 10, "design": "d1", "member": "m1", "part": "development",
             "purpose": "Read the platform's files again", "withdrawn": "A look at files."},
        ]},
    }  # fmt: skip
    added, descriptives, _ = _explored(contents, {"m1": "H1"}, "brier", "2026-12-21", {})
    assert [a["analysis_id"] for a in added] == ["E1"]
    assert "Count the rows" in added[0]["estimand"]
    assert [d["analysis_id"] for d in descriptives] == ["E1"]
    # one line for all of them, in the supplement: no departure from the plan (an outside
    # review of I16: Methods told 17 withdrawn "interface probes" and a refit's unit labels)
    (line,) = _withdrawn(contents)
    assert line["ran"] == WITHDRAWN and line["planned"] == "not in the plan"
    assert line["description"] == (
        "Three added analyses were withdrawn after they ran, and none of their results is reported."
    )
    assert line["remediation"] == (
        "The recalibration was fitted on the sealed rows by mistake; E1 redoes it (one analysis)."
        " A look at files (two analyses)."
    )
    assert (
        _withdrawn({"explorations": {"analyses": contents["explorations"]["analyses"][1:2]}}) == []
    )


def test_a_withdrawn_run_of_a_planned_analysis_gives_the_numbers_that_differ():
    """An outside review of the joint paper: the withdrawn rerun told two upper limits past the
    margin and no estimate, its reason was cut, "Analysis 141" was printed, and one reason stood
    once for each analysis that replaced a run."""
    from management.workspace.writing.bridge import _withdrawn

    fork = {"id": "planned:p", "name": "Other penalties", "source": "researcher", "kept": True}
    other = {"id": "planned:q", "name": "Curved terms", "source": "researcher", "kept": True}
    row = {"design": "d1", "member": "m1", "part": "sealed"}
    why = "It drew other synthetic rows; " + "the plan's own draw is meant, " * 20
    contents = {
        "designs": [{"design": "d1", "member": "m1", "forks": [fork, other]}],
        "results": [{"estimate": -0.0206}],
        "explorations": {"analyses": [
            {**row, "number": 145, "fork": "planned:p", "withdrawn":
                why + "and analysis 246 ran it. Analysis 141 measures how far a draw matters.",
             "items": [
                 {"label": "Treated minus plain", "estimate": 0.0206, "low": 0.01, "high": 0.03},
                 {"label": "Same", "estimate": 0.0100, "low": 0.0, "high": 0.02},
                 {"label": "Corrected minus plain", "estimate": 0.0028, "low": 0.0014,
                  "high": 0.0042},
                 {"label": "Chosen C", "estimate": 100.0}]},
            {**row, "number": 246, "fork": "planned:p",
             "items": [{"label": "Same", "estimate": -0.0100, "low": -0.02, "high": 0.0}]},
            {**row, "number": 141, "purpose": "Other draws",
             "items": [{"label": "Drawn", "estimate": 0.0028, "low": 0.0014, "high": 0.0042}]},
            {**row, "number": 150, "fork": "planned:p",
             "withdrawn": "The same code ran twice; its numbers are those of analysis 246."},
            {**row, "number": 151, "fork": "planned:q",
             "withdrawn": "The same code ran twice; its numbers are those of analysis 243."},
            {**row, "number": 243, "fork": "planned:q", "items": []},
        ]},
    }  # fmt: skip
    (line,) = _withdrawn(contents)
    assert line["description"].endswith(
        "withdrawn after they ran, and no claim rests on their results."
    )
    said = line["remediation"]
    assert "and P1 ran it. E1 measures how far a draw matters (one analysis)." in said
    assert "nalysis 141" not in said and "\u2026" not in said
    assert "The same code ran twice; its numbers are those of P1 and P2 (two analyses)." in said
    assert said.endswith(
        "The withdrawn run of P1 found: Corrected minus plain, 0.0028 [0.0014, 0.0042]."
    )


def test_an_added_analysis_names_models_by_their_treatment_not_their_configuration():
    """I05: "prior minus C2 Brier" was read in the paper as a comparison with the
    unrecalibrated model; C2 was the unweighted one."""
    from management.workspace.writing.bridge import _explored

    contents = {
        "designs": [{"design": "d1", "member": "m1"}],
        "data": {"rows": 100, "sealed": {"rows": 20}},
        "seal": {"reason": "once"},
        "explorations": {"analyses": [
            {"number": 9, "design": "d1", "member": "m1", "part": "sealed",
             "purpose": "Recalibrate", "after_the_reading": True,
             "items": [{"label": "prior minus C2 Brier", "estimate": -0.0003, "n": 20,
                        "low": -0.002, "high": 0.0013}]},
        ]},
    }  # fmt: skip
    _, descriptives, _ = _explored(
        contents, {"m1": "H1"}, "brier", "2026-12-21", {}, {("d1", "C2"): "LR-NONE"}
    )
    (d,) = descriptives
    assert d["label"] == "prior minus LR-NONE Brier"
    assert (d["ci_low"], d["ci_high"]) == (-0.002, 0.0013)


def test_a_reviewers_point_left_undecided_in_the_data_is_a_question_about_the_preparation():
    """An outside review of I16: the Limitations said "A critique considered the group-wise split
    unnecessary" and "a preparation reviewer proposed retaining the original weight", the words
    of the data stage's reviewer, not a limit of the study: a point on columns no model reads is
    no limit at all, and one on a model's input is said as an open question, never as what a
    reviewer or a critique said."""
    from management.workspace.data.critic import OPEN_PREFIX, OPEN_SUFFIX
    from management.workspace.writing.bridge import _data_limit

    on_id = f"{OPEN_PREFIX}The split by person is unnecessary: person_id is the row.{OPEN_SUFFIX}"
    on_weight = f"{OPEN_PREFIX}Retain fnlwgt unused rather than recoding it.{OPEN_SUFFIX}"
    on_input = f"{OPEN_PREFIX}Cap age at 90 before scaling.{OPEN_SUFFIX}"
    contents = {
        "designs": [{"features": ["age", "sex"]}],
        "data": {
            "columns": [{"name": n} for n in ("person_id", "age", "sex")],
            "limitations": [{"kind": "critique", "text": t} for t in (on_id, on_weight, on_input)]
            + [{"kind": "treated_on_assumption", "columns": ["fnlwgt"], "text": "code on fnlwgt"}],
        },
    }
    assert _data_limit(contents, on_id) == ""
    assert _data_limit(contents, on_weight) == ""
    said = _data_limit(contents, on_input)
    assert said == (
        "An open question about the data preparation, left undecided: cap age at 90 before scaling."
    )
    assert "reviewer" not in said and "critique" not in said


def test_an_open_timing_question_limits_only_the_columns_the_models_read():
    """I16: "when 15 columns are measured is not settled" named fnlwgt, person_id and columns no
    model read."""
    from management.workspace.writing.bridge import _data_limit

    text = (
        "when 4 columns are measured is not settled: the design uses them on the assumption that "
        "they are known before the outcome: age, fnlwgt, hours, person_id"
    )
    limit = {"kind": "timing_open", "text": text,
             "columns": ["age", "fnlwgt", "hours", "person_id"]}  # fmt: skip
    contents = {"data": {"limitations": [limit]},
                "designs": [{"features": ["age", "hours", "sex"]}]}  # fmt: skip
    assert _data_limit(contents, text) == (
        "when the 2 columns the models read are measured is not settled: the design uses them "
        "on the assumption that they are known before the outcome: age, hours"
    )
    contents["designs"] = [{"features": ["sex"]}]
    assert _data_limit(contents, text) == ""


def test_a_step_is_told_with_the_setting_its_locked_code_holds():
    """An outside review: the paper on three SMOTE studies gave neither the ratio nor the number
    of neighbours, so no reader could repeat the step."""
    from management.workspace.writing.bridge import _step

    said = _step("imbalance:smote", "INNER_FOLDS = 3\nSMOTE_NEIGHBOURS = 7\n")
    assert "one of its 7 nearest rows" in said and "both classes are equally common" in said
    # code that does not state it leaves the step by its name
    assert _step("imbalance:smote") == "SMOTE (inside folds)"


def test_the_rule_as_the_paper_words_it_keeps_the_better_side():
    """Read in its order, "it excludes zero but not the margin" called an interval on the worse
    side "better", which the rule's code never does."""
    from logos_design.rules import shared_comparison

    from management.workspace.writing.bridge import READ_AS

    said = shared_comparison([("H1", 0.01), ("H2", 0.02)])
    assert "unclear size if it lies wholly on the better side of zero" in said
    assert "on the better side of zero" in READ_AS["better_size_unclear"]
