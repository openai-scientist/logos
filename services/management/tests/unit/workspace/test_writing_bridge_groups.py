"""A comparison of two groups of rows reaches the writer as the two things it compares, with the
locked rule's interval and what the plan reads its conclusion as."""

import json

import pytest

from management.workspace.writing import bridge

RULE = {"template": "comparison_min_effect_equivalence", "smallest_difference": 5.0,
        "higher_is_better": True, "text": "the locked rule"}  # fmt: skip


def _files(conclusion="worse", says="fits") -> dict[str, str]:
    key = "d1/development/E1"
    design = {
        "design": "d1", "member": "h1", "question": "early is lower than usual",
        "question_type": "compare_groups", "level": "exploration", "metric": "mean_difference",
        "outcome": "score", "rule": RULE, "adjust_for": ["age"], "features": [],
        "groups": {"a": [{"column": "start", "op": "==", "value": "early"}], "b": [],
                   "a_label": "early", "b_label": "usual"},
        "configs": [{"id": "E1", "model": "registered:mean_difference", "role": "estimate"}],
        "leakage": [{"code": "L1.1", "text": "kept apart", "status": "not_applicable"}],
    }  # fmt: skip
    rows = [{"part": "development", "group": g, "n": n, "mean": m, "sd": 2.0, "from": 0, "to": 1,
             "share": 1.0} for g, n, m in (("early", 40, 3.0), ("usual", 50, 12.0))]  # fmt: skip
    contents = {
        "title": "Early and usual start", "designs": [design], "not_computed": [],
        "data": {"rows": 90, "version": 1},
        "results": [{"key": key, "conclusion": conclusion, "for_the_hypothesis": says}],
        "figures": [{"design": "d1", "key": "groups", "id": "F1", "state": "delivered",
                     "title": "The outcome in each group", "rows": rows}],
        "reporting": [{"topic": "Who paid for the study", "state": "missing"}],
    }  # fmt: skip
    item = {"key": "E1", "kind": "estimate", "metric": "mean_difference", "method": "Welch",
            "label": "early minus usual", "evidence": {"method": "registered_interval",
                                                       "estimate": -9.0, "n": 90}}  # fmt: skip
    reading = {"key": key, "decision": {"conclusion": conclusion, "text": "Lower",
                                        "interval": [-12.0, -6.0]}}  # fmt: skip
    return {
        "contents.json": json.dumps(contents),
        "readings.json": json.dumps([reading]),
        "results/d1-development.json": json.dumps(
            {"design": "d1", "member": "h1", "part": "development", "items": [item], "arms": []}
        ),
    }


@pytest.mark.parametrize(
    ("conclusion", "says", "verdict"),
    [
        ("worse", "fits", "supported"),  # the hypothesis said lower
        ("worse", "against", "contradicted"),
        ("equivalent", "against", "trivial"),
        ("inconclusive", "not_settled", "not_shown"),
    ],
)
def test_two_groups_are_compared_by_the_locked_rule(conclusion, says, verdict):
    erp, _, _ = bridge.build(_files(conclusion, says))
    spec, results = erp["protocol"]["specification"], erp["results"]
    assert [(t["name"], t["role"]) for t in spec["treatments"]] == [
        ("early", "proposed"), ("usual", "control"),
    ]  # fmt: skip
    (pair,) = results["comparisons"]
    assert (pair["estimate"], pair["ci_low"], pair["ci_high"]) == (-9.0, -12.0, -6.0)
    (found,) = results["verdicts"]
    assert found["verdict"] == verdict
    means = {d["descriptive_id"]: (d["value"], d["n"]) for d in results["descriptives"]}
    assert means["D-early"] == (3.0, 40) and means["D-usual"] == (12.0, 50)
    # the words of a study that fits no model, and a topic left to the author is no failed check
    assert "model" not in json.dumps([spec["metrics"], erp["design"]["randomization"]])
    assert "age held equal" in spec["analyses"][0]["estimand"] and results["checks"] == []
    assert erp["quality"]["gates"][0]["status"] == "waived"


@pytest.mark.parametrize(
    ("claim", "method", "design", "causes", "blocked"),
    [
        ("associational", "Welch", "observational", "never", False),
        # a plan claims a cause only where the source says a lot made the groups
        ("causal", "Student", "experiment", "allowed", False),
        ("causal", "interval over the units, one left out", "experiment", "allowed", False),
        # an estimator of the study that is not given the person in each row takes them for many
        ("causal", "The estimator written for this study (plain)", "experiment", "allowed", True),
    ],
)  # fmt: skip
def test_the_writer_reads_a_comparison_of_groups_as_a_study_with_results(
    claim, method, design, causes, blocked
):
    """189 of 192 real packages were read as proposals, whose findings may claim nothing."""
    from logos_contract.artifacts.experiment_result import ExperimentResultPackage
    from logos_writing.frame import FIELDS, StudyProfile, check_record, derive_profile

    files = _files()
    contents = json.loads(files["contents.json"])
    contents["designs"][0] |= {"estimand": {"claim": claim}, "validation": {"unit": ["person"]}}
    contents["results"][0]["method"] = method
    results = json.loads(files["results/d1-development.json"])
    results["items"][0]["method"] = method
    files |= {"contents.json": json.dumps(contents),
              "results/d1-development.json": json.dumps(results)}  # fmt: skip
    package = ExperimentResultPackage.model_validate(bridge.build(files)[0])
    profile = StudyProfile(time=False, **derive_profile(package, 0).facts)
    assert (profile.phase, profile.design) == ("results", design)
    read = check_record({f.id: "said" for f in FIELDS}, {}, profile)
    assert read.blocked is blocked and read.ceiling.causes == causes
    assert (read.ceiling.strength == "none") is blocked


def test_the_paper_of_a_comparison_of_groups_speaks_of_groups_and_not_of_models():
    """A real paper said "compared two models", "the models drew on ." and "the 0 packages
    pinned", held no mean of either group, and was held back for an evaluation out of sample."""
    from logos_contract.artifacts.experiment_result import ExperimentResultPackage
    from logos_writing import desk, verbalize
    from logos_writing.evidence import build_evidence
    from logos_writing.package import supplement

    files = _files()
    contents = json.loads(files["contents.json"])
    contents["data"] |= {
        "outcome": "score", "table": {"columns": 23},
        "dictionary": [{"column": "score", "sourced": False,
                        "meaning": "The researcher asks whether starting early helps."}],
    }  # fmt: skip
    contents["designs"][0]["adjust_for"] = []
    name = "results/d1-development.json"
    used = {"python": "3.12.4", "system": "Linux", "machine": "x86_64",
            "libraries": {"numpy": "2.5.3", "pandas": "3.0.6", "joblib": None}}  # fmt: skip
    files["contents.json"] = json.dumps(contents)
    files[name] = json.dumps(json.loads(files[name]) | {"environment": used})
    files["SHA256SUMS"] = f"{'a' * 64}  {name}\n"
    package = ExperimentResultPackage.model_validate(bridge.build(files)[0])
    spec = package.protocol.specification
    assert "researcher" not in spec.outcome["definition"]
    evidence = build_evidence(package)
    told = [*verbalize.data_section(evidence, []), *verbalize.methods_section(evidence)]
    said = " ".join(x.text for p in told for x in p.sentences)
    assert "two groups of rows" in said and "drew on" not in said and " models" not in said
    assert "2 packages" in said and "Python 3.12.4" in said
    assert package.provenance.data[0].columns == 23
    assert [r for r in supplement.s2(package) if "Mean outcome in" in r and "3" in r]
    assert "how the data were split" not in [e.item for e in desk.essential_gaps(package)]


def _confirmed(level="confirmation", sealed=True, **design) -> dict[str, str]:
    """The same study confirmed on sealed rows: the group's effect is short of 5, on known rows."""
    files = _files("equivalent", "fits")
    contents = json.loads(files["contents.json"])
    contents["designs"][0] |= {
        "level": "confirmation", "assignment": "A lot drew the start of each pupil.",
        "forks": [{"id": "missing_handling_alternatives", "name": "Missing values in other ways"},
                  {"id": "robust_errors", "name": "Without an equal spread"}],
    } | design  # fmt: skip
    contents["data"]["sealed"] = {"rows": 30, "method": "random", "id": "seal"}
    contents["seal"] = {"at": "2026-12-28T15:38:32+00:00",
                        "approved": [{"at": "2026-12-28T15:37:02+00:00"}]}  # fmt: skip
    contents["trace"] = {"runs": {"d1/development": {"at": "2026-12-28T15:37:16+00:00"}}}
    contents["conclusions"] = {"h1": "Open for the pupils whose score is not known."}
    contents["results"] = [
        {"key": f"d1/{part}/E1", "design": "d1", "part": part, "conclusion": "equivalent",
         "for_the_hypothesis": "fits"} for part in ("development", "sealed")]  # fmt: skip
    contents["coverage"] = {"runs": [
        {"design": "d1", "part": "sealed", "scope_rows": 30,
         "recount": {"rows": 27, "rows_a": 12, "rows_b": 15},
         "flow": [{"step": "outcome_missing", "rows": 27, "dropped": 3}]}]}  # fmt: skip
    again = {
        "analysis": "missing_handling_alternatives",
        "part": "sealed",
        "by": "assistant",
        "n": 30,
    }
    contents["tables"] = [{"design": "d1", "key": "robustness", "rows": [
        {"analysis": "robust_errors", "part": "sealed", "kind": "same",
         "not_carried_out": "The main interval does this already."},
        again | {"label": "Difference if unknown scores are 0", "estimate": 1.0, "low": -1.0,
                 "high": 3.0},
        again | {"label": "Difference if unknown scores are 99", "estimate": 9.0, "low": 6.0,
                 "high": 12.0}]}]  # fmt: skip
    contents["explorations"] = {"analyses": [
        {"number": 1, "design": "d1", "part": "sealed",
         "fork": "missing_handling_alternatives", "tables": [
            {"title": "Scores", "columns": ["start", "n", "mean", "missing"], "rows": [
                {"start": "early", "n": 15, "mean": 3.5, "missing": 3},
                {"start": "usual", "n": 15, "mean": 2.5, "missing": 0}]}]}]}  # fmt: skip
    item = json.loads(files["results/d1-development.json"])["items"][0]
    item["evidence"]["estimate"] = 1.0
    readings = []
    for part in ("development", "sealed") if sealed else ("development",):
        files[f"results/d1-{part}.json"] = json.dumps(
            {"design": "d1", "member": "h1", "part": part, "items": [item], "arms": []}
        )
        readings.append({"key": f"d1/{part}/E1", "level": level, "reasons": ["The test changed."],
                         "decision": {"conclusion": "equivalent", "text": "Within the margin",
                                      "alpha": 0.1, "interval": [-1.0, 3.0]}})  # fmt: skip
    if not sealed:
        contents["not_computed"] = ["d1 on the sealed rows: too few rows to compare."]
    locked = {"question": {"hypothesis": {"direction": "below_size"}}}
    files["protocols/d1.json"] = json.dumps(locked)
    return files | {"contents.json": json.dumps(contents), "readings.json": json.dumps(readings)}


def test_what_the_reading_rests_on_reaches_the_paper():
    """The taxi paper said its hypothesis was supported, and nothing of the planned alternative
    that gave 21 dollars, of the researcher's open conclusion, or of who had no value."""
    erp, _, _ = bridge.build(_confirmed())
    results, protocol = erp["results"], erp["protocol"]
    main = next(c for c in results["comparisons"] if c["analysis_id"] == "A2")
    assert (main["n_used"], main["ci_level"], main["run_ids"]) == (27, 0.9, ["H1-sealed"])
    assert [g["n"] for g in main["n_by_group"]] == [12, 15]
    again = [c for c in results["comparisons"] if c["role"] == "robustness"]
    assert [(c["estimate"], c["n_used"]) for c in again] == [(1.0, 30), (9.0, 30)]
    plan = next(a for a in protocol["specification"]["analyses"] if a["analysis_id"] == "A2")
    assert plan["decision"]["claim"] == "below" and "90% interval lies below 5" in plan["estimand"]
    (verdict,) = results["verdicts"]
    assert verdict["verdict"] == "supported"
    assert "unknown scores are 99" in verdict["reason"]
    assert "Open for the pupils" in verdict["reason"]
    # the alternative gave the other answer: the claim is withheld, said once and not as a flag too
    assert verdict["assessment"]["value"] == "inconclusive"
    assert verdict["assessment"]["codes"] == ["planned_alternative_disagrees"]
    assert not [f for f in results["flags"] if f.get("kind") == "sensitivity"]
    told = {d["label"]: d["value"] for d in results["descriptives"]}
    assert told["Scores: missing, start early"] == 3 and told["Scores: mean, start usual"] == 2.5
    # what the main analysis is already was not left out of the plan
    assert protocol["deviations"] == []
    assert "3 of 30 sealed rows" in protocol["specification"]["exclusion_rule"]
    assert erp["design"]["randomization"]["assignment"].startswith("A lot drew")
    assert [r["run_id"] for r in erp["execution"]["runs"]] == ["H1-development", "H1-sealed"]
    assert protocol["lock"]["frozen_at"] < erp["execution"]["started_at"] < "2026-12-29"


def test_a_claim_execution_lowered_is_no_confirmation():
    erp, _, _ = bridge.build(_confirmed(level="exploration"))
    plan = next(a for a in erp["protocol"]["specification"]["analyses"] if a["analysis_id"] == "A2")
    assert plan["design_class"] == "exploratory"
    assert "The test changed" in plan["analysis_class_reason"]
    assert erp["quality"]["assurance"]["achieved"] == "E1"
    assert any(f.get("kind") == "claim_lowered" for f in erp["results"]["flags"])


def test_a_confirmation_that_gave_no_number_is_written_as_open():
    erp, _, _ = bridge.build(_confirmed(sealed=False))
    (h,) = erp["protocol"]["specification"]["hypotheses"]
    assert (h["status"], h["reason"]) == ("deferred", "too few rows to compare.")
    assert erp["results"]["verdicts"] == [] and erp["results"]["comparisons"]


def test_the_mean_of_one_group_is_not_called_the_difference_of_two():
    from management.workspace.writing.bridge import _metric_named

    assert _metric_named("Known and unknown tips by button mean", "mean_difference") is None
    assert _metric_named("New minus old, mean", "mean_difference") == "mean_difference"
    assert _metric_named("fold auc", "roc_auc") == "roc_auc"


def test_the_figure_draws_the_planned_comparison_and_says_whether_rows_were_kept_apart():
    """The figure of an exploratory study was headed "Sealed rows": it had sealed none."""
    figure = bridge.build(_confirmed())[0]["figures"][0]
    assert [r["round"] for r in figure["rows"]] == ["development", "sealed"]
    sealed = figure["rows"][1]
    assert (sealed["n"], sealed["margin"]) == (27, 5)
    contents = _files()
    explored = bridge.build(contents)[0]
    assert {r["round"] for f in explored["figures"] for r in f["rows"]} <= {"all_rows"}


def test_a_lock_the_record_does_not_date_is_given_no_date():
    lock = bridge.build(_files())[0]["protocol"]["lock"]
    assert lock["dated"] is False


def test_an_alternative_that_holds_nothing_equal_turns_no_answer():
    """Filmed stones sold for less before weight was held equal and for more after: another
    question, which left five papers on the same stones open. A study's own analysis that holds
    the same columns equal asks the same one, and may turn it."""
    from management.workspace.writing.bridge import _another_question

    design, crude = {"adjust_for": ["carat", "cut"]}, {-859.4345361337297}
    assert _another_question({"analysis": "unadjusted", "estimate": 1.0}, design, set())
    for name in ("limit:timing", "own:raw_means"):
        row = {"analysis": name, "estimate": -859.4345361337278}
        assert _another_question(row, design, crude)
        assert not _another_question(row, {"adjust_for": []}, crude)
    other = {"analysis": "own:recorded_scenario", "estimate": 17.48}
    assert not _another_question(other, design, crude)


def test_two_studies_that_claim_less_than_a_margin_join_and_keep_the_claim():
    import copy
    from datetime import UTC, datetime

    from management.workspace.writing.studies import Study, combine

    erp, case, evidence = bridge.build(_confirmed())
    made = [Study(name, copy.deepcopy(erp), case, evidence, None) for name in ("First", "Second")]
    choice = {
        "question": "Does an early start raise the score?",
        "purpose": "Decide whether to start early.",
        "reason": "The same comparison in two schools.",
    }
    joined, _, _ = combine(made, choice, generated_at=datetime.now(UTC))
    (family,) = joined["families"]
    assert family["claim"] == "below"
    for s in joined["studies"]:
        assert s["assignment"].startswith("A lot drew") and s["split"]["folds"] is None


def test_what_the_platform_reruns_of_two_groups_reaches_the_paper_and_is_no_open_answer():
    """Its rows name one estimate and no pair, and every one of them was left out: 156 of 193
    stored packages showed no robustness analysis."""
    files = _confirmed()
    contents = json.loads(files["contents.json"])
    table = next(x for x in contents["tables"] if x["key"] == "robustness")
    table["rows"] = [
        {"design": table["design"], "analysis": "as_recorded:score", "part": "sealed",
         "result": "E1", "kind": "run", "name": "With score as it was recorded", "holds": False,
         "estimate": 40.0, "low": 30.0, "high": 50.0, "conclusion": "better_meaningful"}
    ]  # fmt: skip
    results = bridge.build(files | {"contents.json": json.dumps(contents)})[0]["results"]
    (again,) = [c for c in results["comparisons"] if c["role"] == "robustness"]
    assert again["estimate"] == 40.0
    assert results["verdicts"][0].get("assessment") is None
    (flag,) = [f for f in results["flags"] if f.get("kind") == "sensitivity"]
    assert flag["severity"] == "serious" and again["comparison_id"] in flag["affected_ids"]


def test_the_figures_of_the_package_reach_the_paper():
    """A comparison of models has no interval to draw, and its paper came out without a figure
    while the package held eight."""
    label = "random_forest minus logistic_regression in average_precision, over 5 origins"
    rows = {
        "folds": [{"part": "development", "label": label, "fold": i, "difference": d}
                  for i, d in enumerate((-0.01, 0.02), start=1)],
        "pr_curve": [{"part": "development", "config": "C1", "x": x, "y": 0.1} for x in (0.1, 0.2)],
        "groups": [{"part": p, "group": g, "n": 100, "from": 0.0, "to": 1.0, "share": s}
                   for p in ("development", "sealed") for g, s in (("new", 0.4), ("old", None))],
        "flow": [{"part": "development", "step": "version", "rows": 9}],
    }  # fmt: skip
    contents = {"figures": [{"key": k, "state": "delivered", "design": "d", "rows": r}
                            for k, r in rows.items()],
                "results": [{"part": "sealed"}]}  # fmt: skip
    made = bridge._delivered_figures(
        contents, {("d", "C1"): "LR"}, {"LR": {"name": "Logistic regression"}}, "card tip"
    )
    folds, curve, groups = made
    assert {r["comparison"] for r in folds["rows"]} == {"random forest minus logistic regression"}
    assert folds["y"]["label"] == "Difference in average precision"
    assert {r["model"] for r in curve["rows"]} == {"Logistic regression"}
    # the rows the study decides by, and no bin too small to show
    assert [(r["group"], r["count"], r["round"]) for r in groups["rows"]] == [("new", 40, "sealed")]
    assert groups["title"] == "Card tip in each group on the sealed rows"


def test_a_figure_calls_a_column_what_the_record_says_it_is():
    line = "aps | Feature | Continuous | APACHE III score, day 3. |  | no"
    assert bridge._called(line, 45) == "APACHE III score"
    assert bridge._called("Credit card tip amount; excludes cash tips", 45) == (
        "Credit card tip amount")  # fmt: skip
    assert bridge._called("A" * 60, 45) == bridge._called(None, 45) == ""
