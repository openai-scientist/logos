"""The writing bridge hands the engine everything the research package holds that a paper reports,
and nothing that is the Workspaces' own process. C01's second paper was thin and odd because the
bridge dropped the robustness analyses, the secondary metric and the analyses added after the
plan, offered the literature reviewer's note on why a paper was kept as that paper's finding (so
the engine could cite 2 of 10 studies), and turned 45 process notes ("data stage found …",
"literature: 38 papers … not screened") into limitations of the study."""

import re

from management.workspace.writing.bridge import (
    _adjusted_p,
    _adjusted_side,
    _class_word,
    _data_facts,
    _evidence,
    _explored,
    _flags,
    _imbalance,
    _metric_definition,
    _metric_named,
    _multiplicity,
    _none_removed,
    _reading_of,
    _robustness,
)

LABELS = {"m1": "H1", "m2": "H2"}


def test_only_the_limits_of_the_study_s_evidence_become_flags():
    answered = (
        "No row of the scoring fold is a copy. 139 rows match a training row. If they are the "
        "same unit, ask the data stage; otherwise state it as a limit. (Score profiles (1 to 10) "
        "repeat; the split keeps every code on one side.)"
    )
    contents = {
        "limitations": [
            {"source": "plan", "member": "m1", "text": answered},
            {"source": "dry_run", "member": "m1", "text": "No row of the scoring fold is a copy.",
             "detail": "139 rows match a training row. If they are the same unit, ask the data "
                       "stage; otherwise state it as a limit."},
            {"source": "dry_run", "member": "m2", "text": "No row of the scoring fold is a copy.",
             "detail": "139 rows match a training row. If they are the same unit, ask the data "
                       "stage; otherwise state it as a limit."},
            # the critic's reading of the protocol text, which the run settled
            {"source": "plan", "member": "m2", "text": "The bootstrap unit is not confirmed."},
            {"source": "diagnosis", "member": "m2", "kind": "too_weak_for_its_margin",
             "power_at_the_margin": "0.0275"},
            {"source": "review", "on": "m1 and m2 sealed", "text": "Not an external validation."},
            {"source": "data", "member": "m1",
             "text": "exact_duplicates on col0 kept as it is: Researcher chose to keep them."},
            {"source": "data", "member": "m1",
             "text": "A step the agent wrote as code is only rebuildable."},
            {"source": "data", "member": "m1", "text": "score col10 with Balanced accuracy."},
            {"source": "question", "text": "data stage found drift on col6, col7"},
            {"source": "question",
             "text": "literature: 38 papers the searches found were not screened"},
            {"source": "request", "to": "design", "text": "Clarify or repair forks …"},
            {"source": "level", "member": "m1", "text": "The development rows chose the plan."},
        ]
    }  # fmt: skip
    flags = _flags(contents, LABELS)
    said = [f["rationale"] for f in flags]
    assert len(flags) == 4
    # what the dry run found with the researcher's answer, one limit both hypotheses share:
    # never the check's hope ("No row … is a copy") nor its advice ("ask the data stage")
    assert said[0] == (
        "139 rows match a training row. Score profiles (1 to 10) repeat; the split keeps every "
        "code on one side."
    )
    assert flags[0]["affected_ids"] == ["H1", "H2"]
    assert "3% power" in said[1] and flags[1]["affected_ids"] == ["H2"]
    # the power it states is kept for the record, so the paper may print the number
    assert flags[1]["_power"] == (None, "0.0275") and "_power" not in flags[0]
    assert flags[2]["affected_ids"] == ["H1", "H2"]  # the review names both
    assert said[3].startswith("Exact duplicates on col0 kept as it is")
    assert not any("bootstrap unit" in s or "found drift" in s or "screened" in s for s in said)


def test_a_card_offers_the_study_s_own_checked_words_never_the_reviewer_s_note():
    contents = {
        "question": {
            "state": "delivered",
            "hypotheses": [],
            "papers": [
                {
                    "label": "paper 1",
                    "kept": True,
                    "doi": "10.1/x",
                    "title": "T",
                    "why": "Evaluates both models; full text unavailable.",
                    "quote": "AUROC was 0.997 \nto 0.999.",
                    "quote_checked": True,
                    "read": "full_text",
                },  # fmt: skip
                {
                    "label": "paper 2",
                    "kept": True,
                    "doi": "10.1/y",
                    "title": "U",
                    "why": "Relevant.",
                    "quote": "x",
                    "quote_checked": False,
                },  # fmt: skip
            ],
            "gaps": [],
        }
    }
    ev = _evidence(contents, LABELS)
    assert ev["cards"][0]["findings"] == "AUROC was 0.997 to 0.999."
    assert ev["findings"][0]["claim"] == "AUROC was 0.997 to 0.999."
    assert ev["findings"][0]["measure"] == "as the full text states"
    assert ev["cards"][1]["findings"] is None  # an unchecked quote is no finding
    assert not any("unavailable" in str(c) for c in ev["cards"])


def _robust_contents():
    return {
        "designs": [
            {
                "design": "d2",
                "member": "m2",
                "metric": "roc_auc",
                "forks": [
                    {
                        "id": "unseen_seeds_recheck",
                        "name": "unseen seeds recheck",
                        "change": "The confirmation is run again with unseen seeds.",
                    },
                    {
                        "id": "limit:a",
                        "name": "Without the limit a",
                        "change": "Repeat the main analysis without col6.",
                    },
                    {
                        "id": "limit:b",
                        "name": "Without the limit b",
                        "change": "Repeat the main analysis without col10.",
                    },
                ],  # fmt: skip
            }
        ],
        "tables": [
            {
                "design": "d2",
                "key": "robustness",
                "rows": [
                    {"analysis": "main", "part": "sealed", "estimate": -0.001},
                    {
                        "analysis": "unseen_seeds_recheck",
                        "part": "sealed",
                        "result": "C2-C1",
                        "estimate": -0.0003,
                        "low": -0.0027,
                        "high": 0.0015,
                        "conclusion": "equivalent",
                        "kind": "run",
                    },
                    {
                        "analysis": "limit:a",
                        "part": "sealed",
                        "by": "assistant",
                        "label": "Forest minus logistic AUC without col6",
                        "estimate": -0.0012,
                        "low": -0.0053,
                        "high": 0.0,
                    },
                    {
                        "analysis": "limit:b",
                        "part": "sealed",
                        "not_carried_out": "**Not carried out**: never run.",
                    },
                ],  # fmt: skip
            }
        ],
        "limitations": [
            {
                "source": "request",
                "text": "Clarify forks limit:b for both designs: it removes "
                "the outcome needed for scoring.",
            },  # fmt: skip
        ],
    }


def test_a_recheck_says_what_the_locked_rule_read_it_as_in_the_words_of_its_rule():
    """COIL run 8e6e2995: "the checked contrasts remained within the prespecified margin" was
    refused for want of a source, though the record held the reading."""
    margin, sign = {"smallest_difference": 0.005}, {}
    assert _reading_of("equivalent", margin) == (
        "the two practically equivalent, the interval wholly within the margin"
    )
    assert _reading_of("worse", margin).endswith("not wholly within the margin")
    # a rule with no margin says nothing of one
    for conclusion in ("better_size_unclear", "worse", "inconclusive"):
        assert "margin" not in _reading_of(conclusion, sign)
    assert _reading_of("equivalent", sign) is None and _reading_of(None, margin) is None


def test_the_planned_robustness_analyses_stand_beside_the_main_comparison():
    treatments = {("d2", "C1"): "LR", ("d2", "C2"): "RF"}
    robust, not_run, _ = _robustness(
        _robust_contents(), LABELS, treatments, {("d2", "sealed"): "A4"},
        lambda design, tid, part: [f"{tid}-{part}"],
        {"LR": "Logistic regression", "RF": "Random forest"},
    )  # fmt: skip
    assert [r["comparison_id"] for r in robust] == ["A4-R1", "A4-R2"]
    seeds, col6 = robust
    assert seeds["role"] == "robustness" and seeds["analysis_id"] == "A4"
    assert (seeds["target_treatment_id"], seeds["control_treatment_id"]) == ("RF", "LR")
    assert seeds["note"] == "read by the locked rule as equivalent"
    assert col6["read_as"] is None  # the rule read nothing of it: no reading is made up
    # each method a noun phrase the result sentence takes: the ED standard's, or Design's fork
    assert seeds["method"] == "a rerun with seeds never used during development"
    assert col6["method"] == "the main analysis repeated without col6"
    # the assistant's row names its arms in words: the forest is the target
    assert (col6["target_treatment_id"], col6["control_treatment_id"]) == ("RF", "LR")
    # a fork the plan could not run as written is the plan's error, named
    assert not_run[0]["description"] == (
        "One planned sensitivity analysis, the main analysis repeated without col10, could not "
        "be run, because the locked plan specified it wrongly: it removes the outcome needed for "
        "scoring."
    )


def test_the_analyses_added_after_the_plan_are_exploratory_with_what_they_found():
    contents = {
        "seal": {"at": "2026-12-17T16:48:04+00:00"},
        "explorations": {
            "analyses": [
                {
                    "number": "29",
                    "member": "m2",
                    "part": "development",
                    "fork": None,
                    "after_the_reading": False,
                    "purpose": "Check whether the comparison varies by origin.",
                    "items": [{"label": "Both models wrong", "n": 465, "estimate": 0.03}],
                    "tables": [
                        {
                            "title": "AUC by origin",
                            "columns": ["origin", "gain", "n"],
                            "rows": [{"origin": "(0, 0)", "gain": -0.0015, "n": 94}],
                        }
                    ],
                },
                {"member": "m2", "part": "sealed", "fork": "limit:a", "purpose": "x"},
                {
                    "number": "97",
                    "member": "m2",
                    "part": "sealed",
                    "fork": None,
                    "after_the_reading": True,
                    "purpose": "Errors by class.",
                    "failure": "the code stopped (AssertionError at line 1)",
                },
            ]  # fmt: skip
        },
    }
    files = {
        "analyses/29.json": '{"at": "2026-12-17T16:48:03+00:00"}',
        "analyses/97.json": '{"at": "2026-12-17T16:50:19+00:00"}',
    }
    added, found, _ = _explored(contents, LABELS, "roc_auc", "2026-12-18T16:45:00+00:00", files)
    assert [a["analysis_id"] for a in added] == ["E1", "E2"]  # a planned fork is a robustness row
    assert added[0]["analysis_class"] == "exploratory" and added[0]["hypothesis_ids"] == ["H2"]
    # dated by its own file, never by the paper's build, and placed against the sealed reading
    assert added[0]["added_at"] == "2026-12-17T16:48:03+00:00"
    assert "before the results on the sealed rows were read" in added[0]["method"]
    assert "after the results on the sealed rows were read" in added[1]["method"]
    assert added[1]["method"].endswith("its code stopped with an error, so it has no result")
    assert [d["value"] for d in found] == [0.03, -0.0015]
    assert found[1]["label"] == "AUC by origin: gain, origin (0, 0)"
    # a share of errors is no ROC AUC; an AUC table is
    assert [d["metric_id"] for d in found] == [None, "roc_auc"]


def test_the_record_says_how_the_family_was_adjusted_and_each_adjusted_p():
    contents = {
        "designs": [{"member": "m1"}, {"member": "m2"}],
        "results": [
            {
                "key": "d1/sealed/C2-C1",
                "level": "confirmation",
                "conclusion": "equivalent",
                "adjusted_by": "holm",
                "p_adjusted": {"within_margin": 0.001999},
                "read_with": ["d2/sealed/C2-C1"],
            },
        ],  # fmt: skip
    }
    said = _multiplicity(contents, True)
    assert said.startswith("every conclusion follows the locked rule read as one-sided tests")
    assert "Holm-adjusted across the 2 confirmatory hypotheses;" in said
    # a printed p says its scale: 0.032 stood beside "tests at the 2.5% level" (run 4d857d45)
    assert said.endswith(
        "on the two-sided scale, twice the one-sided value, so a test passes below 0.05"
    )
    # the plan's family stays the plan's when execution counted more (I05 v3: the locked-plan
    # table said six comparisons for a plan of two hypotheses); the count is a deviation
    contents["results"][0]["read_with"] = [f"d{i}/sealed/x" for i in range(5)]
    assert "Holm-adjusted across the 2 confirmatory hypotheses;" in _multiplicity(contents, True)
    assert _multiplicity(contents, False) is None
    assert _adjusted_p(contents, "d1/sealed/C2-C1") == (
        "Holm-adjusted p = 0.002 for a difference within the margin"
    )
    assert _adjusted_p(contents, "d1/development/C2-C1") is None


def test_a_difference_of_unclear_size_prints_the_p_of_its_side_not_of_the_margin():
    """A study of hospital deaths printed 0.518, the p of the margin, beside "supported"."""
    r = {"key": "d1/sealed/E1", "conclusion": "better_size_unclear", "adjusted_by": "none",
         "p_adjusted": {"better": 2e-28, "beyond_margin": 0.518}}  # fmt: skip
    assert _adjusted_side({"results": [r]}, "d1/sealed/E1") == (
        2e-28, "a difference in favour", "p"
    )  # fmt: skip


def test_the_metric_says_what_the_model_outputs_in_the_dictionary_s_words():
    outcome = {"positive_class": "4", "definition": "Diagnosis: 2 benign, 4 malignant."}
    assert _class_word(outcome) == "malignant"
    assert _class_word({"positive_class": "yes", "definition": "Dropped out"}) == "“yes”"
    said = _metric_definition("roc_auc", outcome)
    assert said.startswith("ROC AUC of the predicted probability of malignant")
    assert "ranks cases with the outcome above those without" in said


def test_the_missing_values_of_the_file_add_up_from_its_two_parts():
    contents = {
        "data": {"rows": 699, "sealed": {"rows": 140}},
        "designs": [{"design": "d1"}],
        "tables": [
            {
                "design": "d1",
                "key": "characteristics_all",
                "rows": [
                    {"part": "development", "column": "col6", "missing": 0.028622540250447227},
                    {"part": "sealed", "column": "col6", "missing": 0.0},
                    {"part": "development", "column": "col1", "missing": 0.0},
                ],
            },  # fmt: skip
        ],
    }
    assert _data_facts(contents, ["col1", "col6"]) == {"missing_values": 16}


def test_the_record_says_whether_the_classes_were_rebalanced():
    plain = [{"configs": [{"steps": ["impute_missing", "scale_numeric"], "arm": "model:lr"}]}]
    assert "no step rebalanced the outcome classes" in _imbalance(plain)
    weighted = [{"configs": [{"steps": ["impute_missing"], "arm": "imbalance:class_weight"}]}]
    assert "rebalanced by class weight" in _imbalance(weighted)
    # Compared with and without it: one clause a reader can take in, with nothing "named for it".
    both = [{"configs": [*weighted[0]["configs"], {"steps": [], "arm": "imbalance:none"}]}]
    assert _imbalance(both) == (
        "; only the models whose names say so rebalance the outcome classes (class weight), and "
        "the others leave them as they are"
    )


def test_no_row_removed_as_invalid_only_when_the_runs_read_every_row():
    data = {"rows": 699, "sealed": {"rows": 140}, "cleaning": []}
    assert "no row was removed as invalid" in _none_removed(data, [{"rows": 559}, {"rows": 699}])
    assert _none_removed(data, [{"rows": 559}, {"rows": 650}]) == ""
    assert _none_removed({**data, "cleaning": [{"step": "drop"}]}, [{"rows": 699}]) == ""
    # a step of the study's own code may drop a column and keep every row: the rows of the
    # source file settle it (COIL's paper was returned for the item in every run)
    dropped = {**data, "cleaning": [{"kind": "code"}]}
    assert _none_removed(dropped, [{"rows": 699}]) == ""
    assert "no row was removed as invalid" in _none_removed(dropped, [{"rows": 699}], 699)
    assert _none_removed(dropped, [{"rows": 699}], 705) == ""


def test_an_interval_cut_by_the_metric_s_bound_is_said_to_be_cut():
    from management.workspace.writing.bridge import _at_bound

    # LR minus a constant prediction scoring 0.5: ROC AUC cannot go past 1, so 0.5 is the most
    note = _at_bound([0.4904, 0.5], 0.5, "roc_auc")
    assert note and "cannot be above 0.5" in note and "upper end" in note
    assert _at_bound([-0.004, 0.0003], 0.9973, "roc_auc") is None


def test_the_tuning_is_read_from_the_code_that_ran_never_the_plan_s_word():
    from management.workspace.writing.bridge import _grid_of, _run_code, _search

    code = (
        "TUNING_BUDGET = 20\nINNER_FOLDS = 3\nINNER_SCORING = 'roc_auc'\n"
        "CONFIGS = {'C1': {'space': {'C': [0.01, 1.0]}, 'tuned': True},\n"
        " 'C2': {'space': {'max_features': ['sqrt', 0.5]}, 'tuned': True},\n"
        " 'C3': {'space': {}, 'tuned': False}}\n"
        "def run():\n    raise SystemExit\n"
    )
    ran = _run_code({"code/d1.py": code}, "d1")
    assert _grid_of(ran, "C1") == {"C": [0.01, 1.0]}
    assert _grid_of(ran, "C2") == {"max_features": ["sqrt", 0.5]}
    assert _grid_of(ran, "C3") == {}
    # the engine's sentence adds the rows and the metric: the procedure says neither twice
    assert _search(ran, "roc_auc") == (
        "a random search of at most 20 settings of each model's grid, each scored over 3 inner "
        "folds,"
    )
    assert _search(_run_code({}, "d1"), "roc_auc") is None


def test_an_attempt_whose_code_stopped_is_the_first_try_of_the_analysis_run_after_it():
    contents = {
        "explorations": {
            "analyses": [
                {"number": "215", "design": "d2", "member": "m2", "part": "sealed", "fork": None,
                 "after_the_reading": True, "purpose": "Count overlap.",
                 "failure": "the code stopped (TypeError at line 2)"},
                {"number": "220", "design": "d2", "member": "m2", "part": "sealed", "fork": None,
                 "after_the_reading": True, "purpose": "Count overlap.",
                 "items": [{"label": "Rows matching", "n": 140, "estimate": 67}]},
                {"number": "230", "design": "d1", "member": "m1", "part": "sealed", "fork": None,
                 "after_the_reading": True, "purpose": "Alone.", "failure": "the code stopped"},
            ]
        }
    }  # fmt: skip
    added, _, _ = _explored(contents, LABELS, "roc_auc", "2026-12-19T00:00:00+00:00", {})
    assert [a["reason"] for a in added] == ["Count overlap.", "Alone."]
    assert added[0]["method"].endswith(
        "one earlier attempt gave no result and the code was run again"
    )
    assert added[1]["method"].endswith("its code stopped with an error, so it has no result")


def test_a_count_is_a_count_and_an_adjusted_p_is_a_value_the_paper_can_print():
    from management.workspace.writing.bridge import _adjusted_side

    contents = {
        "explorations": {
            "analyses": [
                {"number": "1", "member": "m2", "part": "sealed", "fork": None,
                 "purpose": "Count.",
                 "items": [{"label": "Rows matching", "n": 140, "estimate": 67},
                           {"label": "Share wrong", "n": 140, "estimate": 0.03}]},
            ]
        },
        "results": [{"key": "d1/sealed/C2-C1", "conclusion": "equivalent",
                     "adjusted_by": "holm", "p_adjusted": {"within_margin": 0.001999}}],
    }  # fmt: skip
    _, found, _ = _explored(contents, LABELS, "roc_auc", "2026-12-19T00:00:00+00:00", {})
    assert [d["unit"] for d in found] == ["count", "share or mean"]  # never "67.000 rows"
    # The same in a table: its column of whole numbers counts, and a row is named "outcome 0".
    contents["explorations"]["analyses"][0].update(
        items=[],
        tables=[{"title": "Rows by outcome", "columns": ["outcome", "rows", "mean"],
                 "rows": [{"outcome": 0.0, "rows": 665.0, "mean": 0.25},
                          {"outcome": 1.0, "rows": 2282.0, "mean": 0.5}]}],
    )  # fmt: skip
    _, found, _ = _explored(contents, LABELS, "roc_auc", "2026-12-19T00:00:00+00:00", {})
    assert [d["unit"] for d in found] == ["count", "value", "count", "value"]
    assert found[0]["label"].endswith("outcome 0")
    assert _adjusted_side(contents, "d1/sealed/C2-C1") == (
        0.001999,
        "a difference within the margin",
        "Holm-adjusted p",
    )


def test_a_model_run_with_and_without_a_step_is_two_treatments_and_each_design_keeps_its_metric():
    """I08: logistic regression with and without SMOTE, the Brier score in one design and ROC AUC
    in the other, read over the development origins of an exploration."""
    from management.workspace.writing.bridge import _arm_id, _fold_method, _lead

    assert (_arm_id("imbalance:smote"), _arm_id("imbalance:none")) == ("SMOTE", "NONE")
    assert _arm_id("imbalance:class_weight") == "CW"
    assert _fold_method({"method": "corrected_resampled_t"}, False).endswith(
        "with a corrected resampled t interval"
    )
    assert _fold_method({"method": "spread"}, True) == (
        "Mean of the paired differences over the origins"
    )
    assert _lead({"conclusion": "inconclusive"}).startswith(
        "read by the locked rule as inconclusive: a lead"
    )
    assert _lead({}) is None


def test_the_limits_the_data_stage_hands_on_are_study_limits_but_its_process_is_not():
    contents = {
        "limitations": [
            {"source": "data", "member": "m1",
             "text": "the unit of observation is not established (clients cannot be told apart)"},
            {"source": "data", "member": "m1",
             "text": "score y with Average precision, against prevalence (agent): rare class"},
            {"source": "data", "member": "m1",
             "text": "A step the agent wrote as code is only rebuildable: run again it gives the"},
        ]
    }  # fmt: skip
    assert [f["rationale"] for f in _flags(contents, LABELS)] == [
        "the unit of observation is not established (clients cannot be told apart)"
    ]


def test_a_class_named_by_a_word_is_its_own_word_and_brier_is_better_lower():
    from management.workspace.writing.bridge import _direction

    outcome = {"positive_class": "yes", "definition": "yes indicates subscription (column y)."}
    assert _class_word(outcome) == "“yes”"
    said = _metric_definition("brier", outcome, sealed=False)
    assert "probability of “yes”" in said and "sealed" not in said
    assert _direction("brier") == "lower" and _direction("roc_auc") == "higher"


def test_an_exploration_s_planned_comparison_is_read_by_its_locked_rule_as_a_lead():
    """I08: two designs locked as explorations, each with a comparison of the same model with
    and without a step and a second pair that decides nothing; no sealed row was read."""
    import json

    from management.workspace.writing.bridge import build

    def design(i, metric, member):
        return {
            "design": f"d{i}", "member": member, "level": "exploration", "metric": metric,
            "question": f"Does the step change metric {i} of the model?",
            "statement": f"The step changes metric {i} of the model.",
            "rule": {"text": "Rule.", "smallest_difference": 0.01, "higher_is_better": False},
            "validation": {"origins": 2, "tuning": "none"}, "features": ["x"],
            "configs": [
                {"id": "C1", "model": "logistic_regression", "role": "compared",
                 "arm": "imbalance:smote", "arm_label": "SMOTE (inside folds)"},
                {"id": "C2", "model": "logistic_regression", "role": "baseline",
                 "arm": "imbalance:none", "arm_label": "No handling"},
            ],
        }  # fmt: skip

    def result(i, metric, member):
        ev = {"method": "corrected_resampled_t", "estimate": -0.1, "values": [-0.2, 0.0]}
        return {
            "design": f"d{i}", "member": member, "part": "development",
            "arms": [
                {"config": "C1", "metric": metric, "value": 0.3, "folds": 2, "by_fold": [0.4, 0.2]},
                {"config": "C2", "metric": metric, "value": 0.2, "folds": 2, "by_fold": [0.2, 0.2]},
            ],
            "items": [
                {"key": "C2-C1", "kind": "comparison", "compared": "C2", "reference": "C1",
                 "evidence": ev},
                {"key": "C1-C2", "kind": "comparison", "compared": "C1", "reference": "C2",
                 "evidence": ev},
            ],
        }  # fmt: skip

    contents = {
        "title": "T",
        "designs": [design(1, "brier", "m1"), design(2, "roc_auc", "m2")],
        "data": {"rows": 100, "sealed": {"rows": 20, "method": "tail_by_order"}},
        "trace": {"family": {"members": [{"member": "m1"}, {"member": "m2"}]}},
        "reporting": [{"topic": "Leakage", "state": "held", "why": "checked"}],
    }
    readings = [
        {"key": f"d{i}/development/C2-C1",
         "decision": {"conclusion": "inconclusive", "interval": [-0.4, 0.05]}}
        for i in (1, 2)
    ]  # fmt: skip
    files = {
        "contents.json": json.dumps(contents),
        "readings.json": json.dumps(readings),
        "results/d1-development.json": json.dumps(result(1, "brier", "m1")),
        "results/d2-development.json": json.dumps(result(2, "roc_auc", "m2")),
    }
    erp, _, _ = build(files)
    spec, res = erp["protocol"]["specification"], erp["results"]
    assert [t["treatment_id"] for t in spec["treatments"]] == ["LR-SMOTE", "LR-NONE"]
    # one comparison per pair (its mirror is the same difference), each in its design's metric
    assert [(c["label"], c["metric_id"]) for c in res["comparisons"]] == [
        ("LR-NONE − LR-SMOTE", "brier"), ("LR-NONE − LR-SMOTE", "roc_auc")
    ]  # fmt: skip
    assert [(a["analysis_class"], a["design_class"]) for a in spec["analyses"]] == [
        ("confirmatory", "exploratory")
    ] * 2
    assert [v["verdict"] for v in res["verdicts"]] == ["not_shown", "not_shown"]
    assert spec["classification"]["strategy"] == "exploratory"
    # each development run's own score is observed: a record with none reads as a proposal
    assert len(res["observations"]) == 8
    assert "the sealed rows were not opened" in res["flags"][-1]["rationale"]
    brier = next(m for m in spec["metrics"] if m["metric_id"] == "brier")
    assert brier["direction"] == "lower"


def test_a_comparison_names_its_control_s_score_in_its_own_metric():
    """I05: the second design compared ROC AUC, and its analysis said the control "scored
    0.153", which was that model's Brier score, the first design's metric."""
    import json

    from management.workspace.writing.bridge import build

    def design(i, metric, member):
        return {
            "design": f"d{i}", "member": member, "level": "confirmation", "metric": metric,
            "question": f"Does the step change metric {i} of the model?",
            "statement": f"The step changes metric {i} of the model.",
            "rule": {"text": "Rule.", "smallest_difference": 0.01, "higher_is_better": True},
            "validation": {"origins": 2}, "features": ["x"],
            "configs": [
                {"id": "C1", "model": "logistic_regression", "role": "baseline",
                 "arm": "imbalance:none", "arm_label": "No handling"},
                {"id": "C2", "model": "logistic_regression", "role": "compared",
                 "arm": "imbalance:smote", "arm_label": "SMOTE (inside folds)"},
            ],
        }  # fmt: skip

    def sealed(i, metric, member, scores):
        return {
            "design": f"d{i}", "member": member, "part": "sealed",
            "arms": [{"config": c, "metric": m, "value": v, "folds": 1}
                     for m, pair in scores.items() for c, v in zip(("C1", "C2"), pair)],
            "items": [{"key": "C2-C1", "kind": "comparison", "compared": "C2", "reference": "C1",
                       "evidence": {"method": "paired_bootstrap", "estimate": 0.01, "n": 50,
                                    "draws": [0.0] * 2000 if i == 1 else []}}],
        }  # fmt: skip

    contents = {
        "title": "T",
        "designs": [design(1, "brier", "m1"), design(2, "roc_auc", "m2")],
        "data": {"rows": 100, "sealed": {"rows": 50, "method": "random"}},
        "seal": {"reason": "once"},
        "trace": {"family": {"members": [{"member": "m1"}, {"member": "m2"}]}},
        "reporting": [{"topic": "Leakage", "state": "held", "why": "checked"}],
    }
    scores = {"brier": (0.153, 0.168), "roc_auc": (0.827, 0.826)}
    files = {
        "contents.json": json.dumps(contents),
        "readings.json": json.dumps([
            {"key": f"d{i}/sealed/C2-C1", "units": 50,
             "decision": {"conclusion": "inconclusive", "interval": [-0.01, 0.02]}}
            for i in (1, 2)
        ]),
        "results/d1-sealed.json": json.dumps(sealed(1, "brier", "m1", scores)),
        "results/d2-sealed.json": json.dumps(sealed(2, "roc_auc", "m2", scores)),
    }  # fmt: skip
    erp, _, _ = build(files)
    first, second = erp["protocol"]["specification"]["analyses"]
    # The plan says what is estimated and holds no result (COIL run c8ae194c printed the sealed
    # scores under "the analysis plan as it was locked"); each score stands in the results, with
    # the metric it is of (I05's ROC AUC comparison was told its control "scored 0.153").
    for planned in (first, second):
        assert not re.search(r"scored|0\.\d{3}", planned["estimand"])
    kept = {
        (d["metric_id"], round(d["value"], 3))
        for d in erp["results"]["descriptives"]
        if d["basis"] == "scored once on the sealed rows"
    }
    assert {("brier", 0.153), ("brier", 0.168), ("roc_auc", 0.827), ("roc_auc", 0.826)} <= kept
    # The method says how many resamples its interval drew, when the result kept them.
    assert first["method"].startswith("Paired bootstrap of the difference, 2,000 resamples")
    assert "resamples" not in second["method"]


def test_a_family_counted_wider_than_the_plan_is_a_deviation_with_both_p():
    from management.workspace.writing.bridge import _family_deviation

    def result(key, raw, adjusted, conclusion):
        return {"key": key, "level": "confirmation", "conclusion": conclusion,
                "adjusted_by": "holm", "p": raw, "p_adjusted": adjusted,
                "read_with": [f"x{i}" for i in range(5)]}  # fmt: skip

    contents = {
        "designs": [{"member": "m1"}, {"member": "m2"}],
        "results": [
            result("d1/sealed/C2-C1", {"beyond_margin": 0.6, "better": 0.07, "within_margin": 1.0},
                   {"beyond_margin": 1.0, "better": 0.42}, "inconclusive"),
            result("d2/sealed/C2-C1", {"within_margin": 0.001, "beyond_margin": 1.0},
                   {"within_margin": 0.006, "beyond_margin": 1.0}, "equivalent"),
        ],
    }  # fmt: skip
    deciding = [("H1", "A3", "superiority", "d1/sealed/C2-C1"),
                ("H2", "A7", "equivalence", "d2/sealed/C2-C1")]  # fmt: skip
    deviation, planned = _family_deviation(contents, deciding)
    assert deviation["planned"] == "Holm across the 2 confirmatory hypotheses"
    assert deviation["ran"] == "Holm across 6 comparisons"
    assert (
        "H2 (A7), 0.002 for a difference within the margin (0.006 as run)"
        in (deviation["description"])
    )
    assert deviation["description"].endswith("No conclusion changes under either count.")
    assert planned == {"A3-p": 1.0, "A7-p": 0.002}
    # counted as planned: nothing to say
    for r in contents["results"]:
        r["read_with"] = ["other"]
    assert _family_deviation(contents, deciding) == (None, {})


def test_a_design_locked_to_read_no_difference_claims_equivalence():
    """I16: H2 stated non-inferiority and was tested by the stricter equivalence; read as a
    performance claim, its equivalence became "trivial"."""
    from management.workspace.writing.bridge import _form

    contents = {"question": {"hypotheses": [{"statement": "s", "form": "performance"}]}}
    assert _form(contents, {"question": "s"}) == "performance"
    assert _form(contents, {"question": "s", "locked_direction": "no_difference"}) == (
        "equivalence"
    )


def test_a_pair_reported_beside_the_family_is_no_part_of_its_adjustment():
    """I16: gradient boosting pairs read alone ("none") left the family's Holm unsaid."""
    from management.workspace.writing.bridge import _family_counts

    contents = {
        "designs": [{"member": "m1"}, {"member": "m2"}, {"member": "m3"}],
        "results": [
            {"level": "confirmation", "adjusted_by": "holm", "read_with": ["a", "b"]},
            {"level": "confirmation", "adjusted_by": "none", "read_with": []},
        ],
    }
    assert _family_counts(contents) == ("holm", 3, 3)


def _secondary_contents(analyses):
    plan = {
        "id": "planned:bias_share", "name": "Share of the extra Brier score a constant removes",
        "change": "The gain of the correction over the harm of the weights, on the sealed rows.",
        "why": "Says whether the harm is a shift.", "source": "researcher", "kept": True,
    }  # fmt: skip
    return {
        "seal": {"at": "2026-12-23T09:00:00+00:00"},
        "designs": [{"design": "d2", "member": "m2", "metric": "brier", "forks": [plan]}],
        "explorations": {"analyses": analyses},
    }


def test_a_secondary_analysis_locked_with_the_plan_is_planned_not_added():
    """COIL: three analyses locked before the seal would have been told as exploratory, added
    after the sealed rows were read."""
    ran = {"design": "d2", "member": "m2", "part": "sealed", "after_the_reading": True}
    contents = _secondary_contents([
        {**ran, "fork": "planned:bias_share", "purpose": "first try", "failure": "it stopped"},
        {**ran, "fork": None, "purpose": "Errors by class.",
         "items": [{"label": "errors", "n": 40, "estimate": 0.2}]},
        {**ran, "fork": "planned:bias_share", "purpose": "P1",
         "items": [{"label": "C2: share removed", "n": 2947, "estimate": 0.97, "low": 0.9,
                    "high": 1.02}]},
        {**ran, "fork": "limit:a", "purpose": "another way to run the main one",
         "items": [{"label": "x", "n": 40, "estimate": 0.1}]},
    ])  # fmt: skip
    added, found, planned = _explored(
        contents, LABELS, "brier", "2026-12-23T10:00:00+00:00", {}, {("d2", "C2"): "LBPC"}
    )
    assert [a["analysis_id"] for a in added] == ["E1"]
    [p] = planned
    assert p["analysis_id"] == "P1" and p["secondary"] is True and p["decision"] is None
    assert p["design_class"] == "confirmatory" and p["hypothesis_ids"] == ["H2"]
    assert p["estimand"] == "Share of the extra Brier score a constant removes"
    assert "added" not in p["method"] and "added_at" not in p
    assert "locked" in p["analysis_class_reason"]
    share = next(d for d in found if d["analysis_id"] == "P1")
    assert (share["label"], share["ci_low"]) == ("LBPC: share removed", 0.9)


def test_a_locked_secondary_analysis_never_run_is_told_as_one():
    contents = _secondary_contents([]) | {
        "tables": [{"design": "d2", "key": "robustness", "rows": [
            {"analysis": "main", "part": "sealed", "estimate": -0.001},
            {"analysis": "planned:bias_share", "part": "sealed",
             "name": "Share of the extra Brier score a constant removes",
             "not_carried_out": "**Not carried out**: never run."},
        ]}],
    }  # fmt: skip
    robust, not_run, _ = _robustness(contents, LABELS, {}, {("d2", "sealed"): "A4"}, {}, {})
    assert robust == []
    assert not_run[0]["description"] == (
        "One planned secondary analysis, share of the extra Brier score a constant removes, "
        "was not run."
    )


def test_a_group_that_code_numbers_from_zero_is_given_its_place():
    """COIL's Results spoke of "risk group 4", the last of five numbered from 0."""
    from management.workspace.writing.bridge import _from_zero

    assert _from_zero([0, 1, 2, 3, 4])[4] == " (number 5 of 5)"
    assert _from_zero([0.0, 1.0, 2.0])[0] == " (number 1 of 3)"
    # two groups are the classes of an outcome, and names or a gap are no numbering
    assert _from_zero([0, 1]) == {} and _from_zero([1, 2, 3]) == {}
    assert _from_zero(["a", "b", "c"]) == {} and _from_zero([0, 1, 2, "all"]) == {}


def test_a_value_is_called_the_metric_only_when_it_is_one():
    """The merged paper's S2 printed the share of an extra Brier score, and a mean probability in
    a table titled "Held-out Brier difference …", as Brier scores."""
    label = "Share of the extra Brier score of the SMOTE model that the constant alone removes"
    assert _metric_named(label, "brier") is None
    assert _metric_named("Rows of the same kind: corrected minus plain Brier score", "brier")
    assert _metric_named("Unweighted pooled out-of-fold ROC AUC", "roc_auc") == "roc_auc"
    rows = [{"y": 0, "brier_difference": 0.1, "weighted_probability": 0.4, "n": 5},
            {"y": 1, "brier_difference": 0.2, "weighted_probability": 0.6, "n": 5}]  # fmt: skip
    folds = [{"fold": 0, "difference": 0.1}, {"fold": 1, "difference": 0.2}]
    analysis = {
        "number": 7, "design": "d", "member": "m", "part": "development", "purpose": "Look",
        "tables": [
            {"title": "Brier difference by outcome", "columns": list(rows[0]), "rows": rows},
            {"title": "Brier difference by fold", "columns": list(folds[0]), "rows": folds},
        ],
    }  # fmt: skip
    contents = {"explorations": {"analyses": [analysis]}}
    _, found, _ = _explored(contents, LABELS, "brier", "2026-12-25T00:00:00+00:00", {})
    named = [(d["value"], d["metric_id"]) for d in found]
    assert named == [(0.1, "brier"), (0.4, None), (0.2, "brier"), (0.6, None),
                     (0.1, "brier"), (0.2, "brier")]  # fmt: skip


def test_an_equivalence_shows_the_p_of_its_own_test():
    """Letter Recognition printed 0.003, the p of a difference from zero, beside "not shown"."""
    from management.workspace.writing.bridge import _adjusted_side

    p = {"within_margin": 1.0, "worse": 0.003, "better": 1.0, "beyond_margin": 1.0}
    found = {"key": "d/sealed/C2-C1", "conclusion": "worse", "p_adjusted": p, "adjusted_by": "holm"}
    contents = {"results": [found]}
    assert _adjusted_side(contents, "d/sealed/C2-C1", "equivalence")[0] == 1.0
    assert _adjusted_side(contents, "d/sealed/C2-C1", "performance")[0] == 0.003


def test_a_metric_written_for_the_study_keeps_the_better_side_of_its_locked_rule():
    from management.workspace.writing import bridge

    design = {"question_type": "predict", "metric": "calls_wasted", "validation": {"folds": 5},
              "rule": {"higher_is_better": False}}  # fmt: skip
    held = bridge._SPLIT.held
    try:
        bridge._split_words([design], {})
        assert bridge._direction("calls_wasted") == "lower"
        assert bridge._direction("brier") == "lower" and bridge._direction("other") is None
    finally:
        bridge._SPLIT.held = held
