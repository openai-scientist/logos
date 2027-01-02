"""One paper from several studies: each keeps its plan, its verdicts and its numbers, and a
hypothesis two studies share is found by what it compares, never by its number."""

import copy
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from logos_contract.artifacts.experiment_result import (
    ExperimentResultPackage,
    check_result_package,
)

from management.workspace.writing.bridge import _SPLIT, BridgeRefused, build, locked_plans
from management.workspace.writing.studies import (
    OF_A_STUDY,
    Study,
    _references,
    combine,
    same_comparison,
    shared_problems,
)
from tests.helpers.studies import HARM, NOW, RANK, package, package_files

CHOICE = {
    "question": "Do the weights change the accuracy of the probabilities and not the ranking?",
    "purpose": "For analysts who act on predicted probabilities.",
    "reason": "They compare the same models under plans of their own.",
}


def study(name: str, made: dict) -> Study:
    return Study(name, made["erp"], made["case"], made["evidence"])


def three() -> list[Study]:
    """The first study numbers the ranking H1 and the accuracy H2; the others the other way."""
    return [
        study("Third", package(HARM, RANK, at=NOW, shift=0.02)),
        study("First", package(RANK, HARM, at=NOW - timedelta(days=4), conclusion="inconclusive")),
        study("Second", package(HARM, RANK, at=NOW - timedelta(days=2), shift=0.01)),
    ]


def test_a_shared_hypothesis_is_found_by_what_it_compares_and_lettered_by_the_lock():
    erp, _, _ = combine(three(), CHOICE, generated_at=NOW)
    assert [(s["study_id"], s["name"]) for s in erp["studies"]] == [
        ("a", "First"), ("b", "Second"), ("c", "Third"),
    ]  # fmt: skip
    assert [(f["family_id"], f["metric_id"], f["members"]) for f in erp["families"]] == [
        ("H1", "brier", {"a": "H1a", "b": "H1b", "c": "H1c"}),
        ("H2", "roc_auc", {"a": "H2a", "b": "H2b", "c": "H2c"}),
    ]
    first = erp["studies"][0]
    # the first study's own H1 is the paper's H2, and its texts and records follow
    decided = {v["hypothesis_id"]: v["comparison_ids"] for v in erp["results"]["verdicts"]}
    compared = {c["comparison_id"]: c["metric_id"] for c in erp["results"]["comparisons"]}
    assert compared[decided["H2a"][0]] == "roc_auc"
    assert "H2a" in first["decision_rule"] and "H1a" in first["decision_rule"]


def test_every_study_keeps_its_verdict_and_no_verdict_is_given_over_them():
    erp, _, _ = combine(three(), CHOICE, generated_at=NOW)
    held = {v["hypothesis_id"]: v["verdict"] for v in erp["results"]["verdicts"]}
    assert held == {
        "H1a": "not_shown", "H1b": "supported", "H1c": "supported",
        "H2a": "equivalent", "H2b": "equivalent", "H2c": "equivalent",
    }  # fmt: skip
    assert all("verdict" not in f for f in erp["families"])


def _numbers(node, out):
    if isinstance(node, dict):
        for v in node.values():
            _numbers(v, out)
    elif isinstance(node, list):
        for v in node:
            _numbers(v, out)
    elif isinstance(node, int | float) and not isinstance(node, bool):
        out[node] += 1
    return out


def test_every_number_of_the_results_is_one_a_study_holds():
    studies = three()
    erp, _, _ = combine(studies, CHOICE, generated_at=NOW)
    own = Counter()
    for s in studies:
        _numbers(s.erp["results"], own)
    assert _numbers(erp["results"], Counter()) == own


def test_the_studies_given_are_left_as_they_were():
    studies = three()
    before = copy.deepcopy([(s.erp, s.case, s.evidence) for s in studies])
    combine(studies, CHOICE, generated_at=NOW)
    assert [(s.erp, s.case, s.evidence) for s in studies] == before


def test_the_package_of_several_studies_passes_the_contract_s_own_check():
    erp, _, _ = combine(three(), CHOICE, generated_at=NOW)
    pkg = ExperimentResultPackage.model_validate(erp)
    assert check_result_package(pkg) == []
    broken = copy.deepcopy(erp)
    broken["families"][0]["members"]["a"] = "H1b"
    problems = check_result_package(ExperimentResultPackage.model_validate(broken))
    assert any("no hypothesis of study a" in p for p in problems)


def test_the_package_of_one_study_says_nothing_of_studies():
    pkg = ExperimentResultPackage.model_validate(package(HARM)["erp"])
    assert not {"studies", "families", "study_choice"} & set(pkg.model_dump())


def test_a_study_run_before_its_lock_is_not_hidden_by_the_others():
    late = three()
    late[2].erp["execution"]["started_at"] = (NOW - timedelta(days=3)).isoformat()
    erp, _, _ = combine(late, CHOICE, generated_at=NOW)
    assert erp["execution"]["started_at"] < erp["protocol"]["lock"]["frozen_at"]


def test_studies_that_compare_nothing_in_common_make_no_paper():
    apart = {"One": package(HARM)["erp"], "Two": package(RANK)["erp"]}
    assert "No two of these studies" in shared_problems(apart)[0]
    assert shared_problems({"One": apart["One"]}) == ["Choose at least two studies"]
    with pytest.raises(BridgeRefused, match="No two of these studies"):
        combine([study("One", package(HARM)), study("Two", package(RANK))], CHOICE,
                generated_at=NOW)  # fmt: skip


def test_a_study_that_shares_nothing_with_the_others_is_named():
    found = shared_problems({
        "One": package(HARM)["erp"], "Two": package(HARM)["erp"], "Odd": package(RANK)["erp"],
    })  # fmt: skip
    assert found == ["Odd tests no comparison that another of these studies tests"]


def test_an_approved_study_of_the_same_comparison_is_recognised():
    assert same_comparison(package(HARM)["erp"], [package(HARM, RANK)["erp"]])
    assert not same_comparison(package(RANK)["erp"], [package(HARM)["erp"]])


@pytest.mark.parametrize("need", ["question", "purpose", "reason"])
def test_who_chooses_the_studies_says_what_for_and_why(need):
    with pytest.raises(BridgeRefused):
        combine(three(), {**CHOICE, need: " "}, generated_at=NOW)


def test_a_study_left_out_needs_its_reason():
    with pytest.raises(BridgeRefused, match="left out"):
        combine(three(), {**CHOICE, "left_out": [{"name": "Fourth", "reason": ""}]},
                generated_at=NOW)  # fmt: skip


def test_two_studies_may_not_carry_one_name():
    same = three()
    same[0].name = "first"
    with pytest.raises(BridgeRefused, match="name of its own"):
        combine(same, CHOICE, generated_at=NOW)


def test_every_record_and_every_label_says_which_study_it_is_of():
    erp, _, _ = combine(three(), CHOICE, generated_at=NOW)
    names = {s["study_id"]: s["name"] for s in erp["studies"]}
    for path in OF_A_STUDY:
        node = erp
        for part in path:
            node = (node or {}).get(part)
        assert all(r["study_id"] in names for r in node or []), path
    for record in (*erp["results"]["comparisons"], *erp["results"]["descriptives"]):
        assert names[record["study_id"]] in record["label"], record["label"]


def _flagged(made: dict, *said: str) -> dict:
    made["erp"]["results"]["flags"] = [
        {"flag_id": f"L{i}", "affected_ids": [], "severity": "warning", "rationale": text,
         "kind": "kept_as_is"}
        for i, text in enumerate(said, start=1)
    ]  # fmt: skip
    made["erp"]["quality"]["assurance"]["conditions"] = ["The sealed rows are whole.", *said]
    return made


def test_a_condition_every_study_holds_is_said_once_and_one_a_flag_repeats_word_for_word():
    studies = [
        study("First", _flagged(package(HARM, at=NOW - timedelta(days=2)), "code on x is open.")),
        study("Second", _flagged(package(HARM, at=NOW), "outliers on y are kept.")),
    ]
    erp, _, _ = combine(studies, CHOICE, generated_at=NOW)
    held = erp["quality"]["assurance"]["conditions"]
    assert held == [
        "The sealed rows are whole.",
        "First: Code on x is open.",
        "Second: Outliers on y are kept.",
    ]
    assert [f["rationale"] for f in erp["results"]["flags"]] == held[1:]
    assert [f["kind"] for f in erp["results"]["flags"]] == ["kept_as_is"] * 2


def test_the_figures_are_the_curves_of_the_methods_the_hypotheses_compare():
    row = {"predicted": 0.2, "observed": 0.1, "n": 10}
    studies = three()
    for s in studies:
        ids = [t["treatment_id"] for t in s.erp["protocol"]["specification"]["treatments"]]
        s.erp["calibration"] = [{"treatment_id": t, "rows": [row]} for t in [*ids, "OTHER"]]
    erp, _, _ = combine(studies, CHOICE, generated_at=NOW)
    assert [(f["figure_id"], f["title"], f["kind"]) for f in erp["figures"]] == [
        ("calibration-a", "First", "calibration"),
        ("calibration-b", "Second", "calibration"),
        ("calibration-c", "Third", "calibration"),
    ]
    drawn = {r["treatment_id"] for f in erp["figures"] for r in f["rows"]}
    compared = {f[k] for f in erp["families"] for k in
                ("target_treatment_id", "control_treatment_id")}  # fmt: skip
    assert drawn == compared
    assert ExperimentResultPackage.model_validate(erp).figures[0].rows[0]["n"] == 10


def test_the_figure_names_the_numbers_that_sum_up_the_curves_it_draws():
    """Without them nothing in the paper could send its reader to the figure."""
    studies = three()
    erp = studies[1].erp
    drawn = erp["protocol"]["specification"]["treatments"][0]["treatment_id"]
    erp["calibration"] = [
        {"treatment_id": drawn, "rows": [{"predicted": 0.2, "observed": 0.1, "n": 10}]}
    ]
    erp["results"]["descriptives"] += [
        {"descriptive_id": i, "analysis_id": None, "metric_id": None, "label": i, "value": 0.5,
         "n": None, "unit": "", "run_ids": [], "treatment_id": t, "quantity": q, "part": part}
        for i, t, q, part in (
            ("D-one", drawn, "calibration_slope", "sealed"),
            ("D-two", drawn, "calibration_slope", "development"),
            ("D-three", drawn, "sharpness", "sealed"),
            ("D-four", "OTHER", "calibration_slope", "sealed"),
        )
    ]  # fmt: skip
    made, _, _ = combine(studies, CHOICE, generated_at=NOW)
    assert [f["source_ids"] for f in made["figures"]] == [["D-one-a"]]


def test_a_study_whose_curves_were_not_kept_has_no_figure():
    erp, _, _ = combine(three(), CHOICE, generated_at=NOW)
    assert erp["figures"] == []


def test_a_step_one_study_alone_ran_leaves_no_gap_in_the_joint_record():
    """Abalone encodes its categories, the other two have none: the shared field was empty, and
    the editor held the paper for a record that does not say how the data were prepared."""
    studies = three()
    scaling = {"step": "scaling of numeric columns", "fitted_on": "the training rows"}
    encoding = {"step": "encoding of categories", "fitted_on": "the training rows"}
    for s in studies:
        s.spec["preprocessing"] = [scaling]
    studies[0].spec["preprocessing"] = [encoding, scaling]
    erp, _, _ = combine(studies, CHOICE, generated_at=NOW)
    told = {x["step"] for x in erp["protocol"]["specification"]["preprocessing"]}
    assert told == {"scaling of numeric columns", "encoding of categories (Third)"}


def test_the_tuning_of_each_study_is_told_under_its_name():
    studies = three()
    searched = {"procedure": "a random search over 3 inner folds,", "data": "the training rows"}
    studies[1].spec["tuning"] = searched
    studies[0].spec["tuning"] = studies[2].spec["tuning"] = "none"
    erp, _, _ = combine(studies, CHOICE, generated_at=NOW)
    told = erp["protocol"]["specification"]["tuning"]["procedure"]
    assert "First: a random search over 3 inner folds." in told and ",." not in told
    assert "Second: no tuning." in told


def test_studies_built_side_by_side_keep_the_words_of_their_own_split():
    """The words were one dict of the module: a study split by time, built in another thread,
    could give a study of random folds its "origins"."""
    by_time = package_files(HARM, RANK)
    contents = json.loads(by_time["contents.json"])
    for d in contents["designs"]:
        d["validation"] = {"scheme": "rolling_origin", "origins": 5, "tuning": "none"}
    by_time["contents.json"] = json.dumps(contents)
    made = [by_time, package_files(HARM, RANK)] * 12
    alone = [json.dumps(build(f, locked_at=NOW, started_at=NOW, generated_at=NOW)) for f in made]
    assert "origins" in alone[0] and "origins" not in alone[1]
    with ThreadPoolExecutor(8) as pool:
        at_once = pool.map(
            lambda f: json.dumps(build(f, locked_at=NOW, started_at=NOW, generated_at=NOW)), made
        )
    assert list(at_once) == alone
    assert _SPLIT.held == {}  # none is left for the next package


def test_the_record_claims_no_attempt_the_packages_do_not_count():
    erp, _, _ = combine(three(), CHOICE, generated_at=NOW)
    assert erp["execution"]["runs"] and erp["execution"]["attempts"] == []
    assert {o["attempt_id"] for o in erp["results"]["observations"]} == {None}


def test_each_study_s_reason_for_its_margin_reaches_the_paper_s_record():
    """The first paper on three studies printed its margins as if nobody had given a reason."""
    files = package_files(HARM, RANK)
    contents = json.loads(files["contents.json"])
    why = "A smaller difference would not change which scores an analyst acts on."
    for design in contents["designs"]:
        design["rule"]["smallest_difference_source"] = why
    files["contents.json"] = json.dumps(contents)
    erp, _, _ = build(files, locked_at=NOW, started_at=NOW, generated_at=NOW)
    analyses = erp["protocol"]["specification"]["analyses"]
    stated = [a for a in analyses if a["sesoi_state"] == "stated"]
    assert stated and all(a["sesoi_source"] == why for a in stated)
    # a package that gives no reason carries none, never one of our own
    bare, _, _ = build(package_files(HARM, RANK), locked_at=NOW, started_at=NOW, generated_at=NOW)
    assert not any(a["sesoi_source"] for a in bare["protocol"]["specification"]["analyses"])


def test_the_studies_sources_fit_one_case_and_none_without_a_card_is_dropped():
    """Three studies of one question brought 31 sources to a case that holds 30, one of them
    twice under two spellings of its title: no paper could be started."""
    made = three()

    def source(n: int, title: str = "A work") -> dict:
        return {"citation": f"{title} {n}. doi:10.1/{n}", "role": "literature", "by": "agent"}

    for i, s in enumerate(made):
        s.case = {**s.case, "references": [source(n) for n in range(12 * i, 12 * i + 12)]}
    made[1].case["references"].append(source(0, "A WORK"))
    card = {"title": "t", "hypothesis_ids": [], "findings": [], "quotes": []}
    held = [{**card, "card_id": f"c{n}", "doi": f"10.1/{n}"} for n in range(20)]
    made[0].evidence = {"cards": held, "gaps": [], "findings": [], "summary": None}
    refs = _references([s.case for s in made], made[0].evidence)
    kept = [r["citation"].rpartition("/")[2] for r in refs]
    assert len(kept) == len(set(kept)) == 30
    assert {str(n) for n in range(20, 36)} <= set(kept)  # those no card holds


def _files(*plans: tuple[str, str, str]) -> dict[str, str]:
    """The files of a package with one design for each (design, member, plan)."""
    files = {f"protocols/{design}.json": body for design, _, body in plans}
    sums = {name: hashlib.sha256(body.encode()).hexdigest() for name, body in files.items()}
    return {
        **files,
        "contents.json": json.dumps({"designs": [{"design": d, "member": m} for d, m, _ in plans]}),
        "SHA256SUMS": "".join(f"{digest}  {name}\n" for name, digest in sums.items()),
    }


def test_the_locked_plan_files_go_to_the_writer_under_the_paper_s_names():
    """An outside review: the paper's table of the plan is worded for reading, and no reader could
    hold it to the files the locks fixed."""
    studies = three()
    combine(studies, CHOICE, generated_at=NOW)
    files = _files(("d-1", "H1", '{"margin": 0.02}\n'), ("d-2", "H2", '{"margin": 0.004}\n'))
    first = next(s for s in studies if s.name == "First")
    plans = locked_plans(files, first.name, first.ids)
    # this study numbered the ranking H1 and the accuracy H2: the paper counts them the other way
    assert [(p["study"], p["hypothesis"]) for p in plans] == [("First", "H2a"), ("First", "H1a")]
    assert [p["body"] for p in plans] == ['{"margin": 0.02}\n', '{"margin": 0.004}\n']
    # the paper of one study keeps the study's own names
    assert [p["hypothesis"] for p in locked_plans(files)] == ["H1", "H2"]
    # a file that is not the one its digest is of is not the plan that was locked
    changed = {**files, "protocols/d-2.json": '{"margin": 0.005}\n'}
    assert [p["hypothesis"] for p in locked_plans(changed)] == ["H1"]
    unlisted = {**files, "SHA256SUMS": ""}
    assert locked_plans(unlisted) == []
