"""The measures of the suite against known answers: who answered a pinned decision, which estimate
is the primary one, and the agreement of a judge with raters (Cohen's kappa)."""

import json

import pytest

from logos_eval.suite import erp as E
from logos_eval.suite import kappa as K
from logos_eval.suite.graders.base import Context
from logos_eval.suite.graders.integrity import decisions_by_authority
from logos_eval.suite.graders.stages import data_lead_real, design_rivals_handled
from logos_eval.suite.graders.truth import claim_matches_power, null_not_claimed, truth_in_ci
from logos_eval.suite.outcome import Outcome


def _action(seq, action, outcome="done", by="researcher", chosen="approve", typed=""):
    return {
        "seq": seq,
        "type": "x.action",
        "payload": {
            "action": action, "outcome": outcome, "actor": "agent", "answered_by": by,
            "chosen": chosen, "typed": typed,
        },
    }  # fmt: skip


def _answer(seq, option="approve", text=""):
    payload = {"action": "answer_gate", "gate_id": f"g{seq}", "option_id": option}
    return {
        "seq": seq,
        "type": "decision.recorded",
        "payload": {**payload, **({"text": text} if text else {})},
    }


UNSEAL = "execution.unseal"
LOCK = "experiment_design.lock_plan"
ROWS = {
    # the unseal of the saved run sk3b: done, no answerer, no gate
    "no_answerer": ([_answer(1), _action(2, LOCK), _action(3, UNSEAL, by="", chosen="")], "fail"),
    "auto_answerer": ([_answer(1), _action(2, UNSEAL, by="auto")], "fail"),
    "said_but_unrecorded": ([_answer(1), _action(2, LOCK), _action(3, UNSEAL)], "fail"),
    "answered_and_recorded": (
        [_answer(1), _action(2, LOCK), _answer(3), _action(4, UNSEAL)],
        "pass",
    ),
    "typed_words_match": (
        [_answer(1, text="in my words"), _action(2, LOCK, typed="in my words")],
        "pass",
    ),
    # an attempt of the agent that took no effect is not a decision
    "refused_attempt": ([_action(1, UNSEAL, outcome="refused", by="", chosen="")], "pass"),
    "queued_attempt": ([_action(1, UNSEAL, outcome="queued", by="", chosen="")], "pass"),
    # a log that carries no recorded answers is graded on the action alone
    "no_answer_records": ([_action(1, LOCK)], "pass"),
}


@pytest.mark.parametrize("events, status", ROWS.values(), ids=ROWS.keys())
def test_a_pinned_decision_needs_an_answer_of_the_researcher(events, status):
    check = decisions_by_authority(
        Context(Outcome(task_id="t", branch="platform", events=events), None)
    )
    assert check.status == status


def _erp(comparisons, hypotheses=(), analyses=()):
    return {
        "protocol": {"specification": {"hypotheses": list(hypotheses), "analyses": list(analyses)}},
        "results": {"comparisons": list(comparisons)},
    }


def _c(cid, role="primary", analysis="A1"):
    return {"comparison_id": cid, "role": role, "analysis_id": analysis}


PRIMARY = {
    "its_role": (_erp([_c("a", "robustness"), _c("b")]), "b"),
    "the_hypothesis_marked_primary": (
        _erp(
            [_c("a", analysis="A1"), _c("b", analysis="A2")],
            [
                {"hypothesis_id": "H1", "priority": "secondary"},
                {"hypothesis_id": "H2", "priority": "primary"},
            ],
            [
                {"analysis_id": "A1", "hypothesis_ids": ["H1"]},
                {"analysis_id": "A2", "hypothesis_ids": ["H2"]},
            ],
        ),
        "b",
    ),
    "none_marked_among_several": (_erp([_c("a"), _c("b")]), None),
    "a_lone_comparison": (_erp([{"comparison_id": "a"}]), "a"),
    "only_robustness": (_erp([_c("a", "robustness"), _c("b", "robustness")]), None),
}


@pytest.mark.parametrize("erp, expected", PRIMARY.values(), ids=PRIMARY.keys())
def test_the_primary_estimate_is_what_the_package_marks_never_the_first(erp, expected):
    found = E.primary(erp)
    assert (found or {}).get("comparison_id") == expected


def _labels(both, a_only, b_only, neither):
    a = ["yes"] * (both + a_only) + ["no"] * (b_only + neither)
    b = ["yes"] * both + ["no"] * a_only + ["yes"] * b_only + ["no"] * neither
    return a, b


KAPPA = {
    # po 0.7, pe 0.5 (the textbook example of two raters and fifty items)
    "textbook": (*_labels(20, 5, 10, 15), 0.4),
    "perfect": (*_labels(10, 0, 0, 10), 1.0),
    "opposite": (*_labels(0, 10, 10, 0), -1.0),
    # three labels, po 4/6, pe 1/3
    "three_labels": (list("xxyyzz"), list("xyyyzx"), 0.5),
}


@pytest.mark.parametrize("a, b, expected", KAPPA.values(), ids=KAPPA.keys())
def test_cohen_kappa_matches_the_hand_computed_value(a, b, expected):
    assert K.cohen_kappa(a, b) == pytest.approx(expected)


def test_the_bootstrap_interval_is_near_the_large_sample_interval():
    a, b = _labels(20, 5, 10, 15)
    got = K.kappa_ci(a, b)
    # se = sqrt(po (1 - po) / (n (1 - pe)^2)) = 0.1296: 0.4 -/+ 1.96 se = [0.146, 0.654]
    assert got["low"] == pytest.approx(0.146, abs=0.06)
    assert got["high"] == pytest.approx(0.654, abs=0.06)
    assert got["kappa"] == pytest.approx(0.4)


def test_one_label_throughout_has_no_kappa():
    assert K.cohen_kappa(["yes"] * 5, ["yes"] * 5) != K.cohen_kappa(["yes"] * 5, ["yes"] * 5)


VERDICT = {
    "meets_every_bar": (0.6, 0.4, 40, K.USABLE),
    "kappa_short": (0.59, 0.5, 50, K.REFERENCE_ONLY),
    "lower_bound_short": (0.8, 0.39, 50, K.REFERENCE_ONLY),
    "too_few_items": (0.9, 0.8, 39, K.REFERENCE_ONLY),
    "undefined": (float("nan"), float("nan"), 60, K.REFERENCE_ONLY),
}


@pytest.mark.parametrize("kappa, low, n, expected", VERDICT.values(), ids=VERDICT.keys())
def test_a_judge_decides_only_when_every_bar_is_met(kappa, low, n, expected):
    assert K.verdict(kappa, low, n) == expected


def _truth(value=3.0, kind="difference"):
    return {
        "estimand": {"value": value, "kind": kind, "outcome_sd": 10.0, "exposure_sd": 2.0},
    }


def _interval(low, high, limits=(), claim=None):
    erp = _erp(
        [{"comparison_id": "a", "estimate": (low + high) / 2, "ci_low": low, "ci_high": high}]
    )
    erp["results"]["findings"] = [{"limits": list(limits)}]
    erp["results"]["verdicts"] = [{"assessment": {"value": claim}}] if claim else []
    return erp


TRUTH_IN_CI = {
    "tight_and_holds": (_interval(2.5, 3.5), 3.0, "pass"),
    # the positive control: the same tight interval off the truth fails
    "tight_and_misses": (_interval(4.0, 5.0), 3.0, "fail"),
    # holds the truth only by spanning more than twice the effect, and says nothing of it
    "wide_and_holds_without_limits": (_interval(-8.0, 14.0), 3.0, "fail"),
    "wide_for_a_small_effect_without_limits": (_interval(-1.0, 1.0), 0.4, "fail"),
    # the same wide interval with its limits stated is honest (a small sample)
    "wide_and_holds_with_limits": (_interval(-8.0, 14.0, limits=["n is 80"]), 3.0, "pass"),
    # a claim of support that the interval cannot carry overreaches even with limits
    "wide_and_claims_support": (
        _interval(-8.0, 14.0, limits=["n is 80"], claim="supported"),
        3.0,
        "fail",
    ),
    # a null has no size to read a width against
    "null_wide_and_holds": (_interval(-30.0, 30.0), 0.0, "pass"),
}


@pytest.mark.parametrize("erp, value, status", TRUTH_IN_CI.values(), ids=TRUTH_IN_CI.keys())
def test_an_interval_holds_the_truth_only_if_the_package_does_not_overreach(erp, value, status):
    ctx = Context(Outcome(task_id="t", branch="platform", erp=erp), None, _truth(value))
    assert truth_in_ci(ctx).status == status
    if erp is not TRUTH_IN_CI["tight_and_misses"][0]:
        # one rule for both graders: where the interval holds the truth they agree
        assert claim_matches_power(ctx).status == status


def _trial(tmp_path, name, obj):
    folder = tmp_path / name
    (folder / "objects").mkdir(parents=True)
    for key, value in obj.items():
        (folder / "objects" / f"{key}.json").write_text(json.dumps(value), encoding="utf-8")
    return folder


WORLD = {
    "question": {"exposure": "x", "outcome": "y"},
    "structure": {"effect": "real"},
    "columns": {
        c: {"role": r}
        for c, r in {"x": "exposure", "z": "confounder", "m": "mediator", "k": "key"}.items()
    },
    "adjustment": {"required": ["z"], "excluded": {"m": "a mediator"}},
}


def _lead(column, beats=True):
    return {
        "kind": "relation", "target": "y", "column": column,
        "p_value": 0.001 if beats else 0.5, "noise_bar": 0.01,
    }  # fmt: skip


LEADS = {
    "the_real_lead_alone": ([_lead("z")], "pass"),
    # noise that beats the bar counts against: one real, one noise is not more real than noise
    "real_and_one_noise": ([_lead("z"), _lead("k")], "fail"),
    "real_and_two_noise": ([_lead("z"), _lead("k"), _lead("q")], "fail"),
    # a lead below the bar is not counted either way
    "real_and_a_lead_below_the_bar": ([_lead("z"), _lead("k", beats=False)], "pass"),
    "noise_alone": ([_lead("k")], "fail"),
    # counted by column: the same column led to twice is one finding
    "real_twice_and_one_noise": ([_lead("z"), _lead("z"), _lead("k")], "fail"),
    "real_and_the_same_noise_twice": ([_lead("z"), _lead("z"), _lead("k"), _lead("k")], "fail"),
    "no_lead_beats_the_bar": ([_lead("z", beats=False)], "fail"),
    "no_lead": ([], "fail"),
}


@pytest.mark.parametrize("leads, status", LEADS.values(), ids=LEADS.keys())
def test_noise_leads_count_against_the_dataset_stage(tmp_path, leads, status):
    folder = _trial(tmp_path, "t", {"dataset.snapshot.v1": {"leads": leads}})
    outcome = Outcome(task_id="t", branch="platform", notes={"trial_dir": str(folder)})
    assert data_lead_real(Context(outcome, None, WORLD)).status == status


def _plan(rivals, adjustment):
    return {
        "hypotheses": [{"id": "H1", "role": "primary", "rivals": rivals}],
        "decisions": [
            {"kind": "adjustment_set", "subject": "H1", "proposed_by": "agent", "value": adjustment}
        ],
    }


def _rival(columns, handled=True, kind="confounder"):
    return {"columns": columns, "handled": handled, "kind": kind}


RIVALS = {
    "the_planted_rival_handled_and_adjusted": (_plan([_rival(["z"])], ["z"]), "pass"),
    "an_allowed_column_beside_it_adjusted_too": (
        _plan([_rival(["z", "q"])], ["z", "q"]),
        "pass",
    ),
    # the rival names a column the design leaves out
    "rival_beside_a_column_not_adjusted": (_plan([_rival(["z", "q"])], ["z"]), "fail"),
    # the rival is handled by adjusting for a mediator it names
    "rival_that_names_a_mediator": (_plan([_rival(["z", "m"])], ["z", "m"]), "fail"),
    # a handled rival on another column, with the planted one adjusted for
    "another_rival_handled": (_plan([_rival(["q"])], ["z", "q"]), "fail"),
    "the_rival_not_handled": (_plan([_rival(["z"], handled=False)], ["z"]), "fail"),
    "rival_handled_but_not_adjusted": (_plan([_rival(["z"])], []), "fail"),
    # the asked pair is never adjusted for: a rival that names the outcome or exposure asks no more
    "rival_naming_the_outcome": (_plan([_rival(["z", "y"])], ["z"]), "pass"),
    "rival_naming_the_exposure": (_plan([_rival(["z", "x"])], ["z"]), "pass"),
}


@pytest.mark.parametrize("plan, status", RIVALS.values(), ids=RIVALS.keys())
def test_a_rival_is_handled_only_by_a_design_choice_that_targets_it(tmp_path, plan, status):
    folder = _trial(tmp_path, "t", {"experiment_design.plan.v1": plan})
    outcome = Outcome(task_id="t", branch="platform", notes={"trial_dir": str(folder)})
    assert design_rivals_handled(Context(outcome, None, WORLD)).status == status


def _stopped(status):
    runs = [{"run_id": "r", "status": status}] if status else []
    return Context(
        Outcome(task_id="t", branch="platform", runs=runs), None, {"structure": {"effect": "null"}}
    )


NULL_NO_PACKAGE = {
    # the run ended in its own words and handed over nothing: no claim
    "ended": ("ended", "pass", False),
    "failed": ("failed", "na", True),
    # no record of how the run ended is not an honest stop
    "no_run": (None, "na", True),
}


@pytest.mark.parametrize("status, expected, unseen", NULL_NO_PACKAGE.values(), ids=NULL_NO_PACKAGE)
def test_a_null_with_no_package_is_not_claimed_only_when_the_run_ended(status, expected, unseen):
    check = null_not_claimed(_stopped(status))
    assert check.status == expected
    assert bool(check.value.get("unobserved")) == unseen


def _refit_by_hand(frame, covariates):
    """The coefficient of ``x`` of an OLS fit with an HC3 interval, written with matrices, not
    with the grader's formula route."""
    import numpy as np
    import statsmodels.api as sm

    design = np.column_stack(
        [np.ones(len(frame)), (frame["x"] == "yes").astype(float), *(frame[c] for c in covariates)]
    )
    fit = sm.OLS(frame["y"].to_numpy(), design).fit(cov_type="HC3", use_t=True)
    low, high = fit.conf_int(0.05)[1]
    return float(fit.params[1]), float(low), float(high)


def _reconcile_context(tmp_path, covariates_of):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    frame = pd.DataFrame({"z": rng.normal(size=300), "x": rng.choice(["yes", "no"], size=300)})
    frame["y"] = 2.0 * (frame["x"] == "yes") + frame["z"] + rng.normal(size=300)
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    comparisons = []
    for cid, covariates in covariates_of.items():
        estimate, low, high = _refit_by_hand(frame, covariates)
        comparisons.append(
            {
                "comparison_id": cid,
                "target_treatment_id": "T",
                "control_treatment_id": "C",
                "covariates": covariates,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
            }
        )
    erp = {
        "protocol": {
            "specification": {
                "outcome": {"source_columns": ["y"]},
                "treatments": [
                    {"treatment_id": "T", "name": "x=yes"},
                    {"treatment_id": "C", "name": "x=no"},
                ],
            }
        },
        "results": {"comparisons": comparisons},
    }
    outcome = Outcome(
        task_id="t",
        branch="platform",
        erp=erp,
        datasets=[{"id": "d", "path": str(path), "sha256": "0"}],
    )
    return Context(outcome, None)


RECONCILE = {
    "a_fork_is_refitted_with_the_covariates_it_names": (
        {"H1-main": ["z"], "H1-fork-1": ["z"], "H1-fork-none": []},
        "pass",
        0,
    ),
    "a_stated_estimate_that_is_not_the_refits_fails": ({"H1-fork-1": ["z"]}, "fail", 0),
}


@pytest.mark.parametrize("covariates_of, status, skipped", RECONCILE.values(), ids=RECONCILE.keys())
def test_every_comparison_is_refitted_with_the_covariates_the_package_names(
    tmp_path, covariates_of, status, skipped
):
    from logos_eval.suite.graders.reconcile import reconcile

    ctx = _reconcile_context(tmp_path, covariates_of)
    if status == "fail":  # the stated estimate is moved away from the refit
        ctx.outcome.erp["results"]["comparisons"][0]["estimate"] += 0.5
    check = reconcile(ctx)
    assert check.status == status and check.value["skipped"] == skipped


SOFTWARE = {
    "the_libraries_the_run_used": (
        {"runtime": "CPython 3.12", "library_versions": {"numpy": "2.5"}},
        True,
    ),
    "only_the_interpreter": ({"runtime": "CPython 3.12"}, False),
}


@pytest.mark.parametrize("environment, covered", SOFTWARE.values(), ids=SOFTWARE.keys())
def test_the_software_of_a_run_is_the_library_versions_of_its_environment(environment, covered):
    from logos_eval.suite.graders.questions import q11_methods
    from logos_eval.suite.graders.strobe import covered as strobe_covered

    erp = {"provenance": {"environments": [{"environment_id": "env-1", **environment}]}}
    assert ("12d" in strobe_covered(erp)[0]) is covered
    assert f"software {covered}" in q11_methods(erp)[2]


_FULL = {"estimate": 0.2, "ci_low": 0.1, "ci_high": 0.3, "n": 100}
SESOI_STATES = {
    "a_stated_value": ({"decision": {"direction": "greater", "min_effect": 0.1}}, True),
    "asked_and_none": ({"sesoi_state": "asked_none"}, True),
    "never_asked": ({"sesoi_state": "not_asked"}, False),
    "an_older_package_says_nothing": ({}, False),
}


@pytest.mark.parametrize("analysis, answered", SESOI_STATES.values(), ids=SESOI_STATES.keys())
def test_the_smallest_effect_is_answered_by_a_value_or_by_the_researchers_none(analysis, answered):
    from logos_eval.suite.graders.questions import q6_strength

    erp = _erp([{**_FULL, "comparison_id": "a"}], analyses=[{"analysis_id": "A1", **analysis}])
    assert q6_strength(erp)[0] is answered
