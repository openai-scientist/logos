"""The researcher report renders optional evidence branches without recomputing numbers."""

from __future__ import annotations

from logos_contract import Forecast

from logos_execution.report import render
from tests.report import scenario
from tests.report import support as report_support


def _parts():
    bundle, parts = scenario.bundle()
    return bundle, parts["plan"]


def test_the_report_formats_values_p_values_and_margin_notes_deterministically():
    assert render.fmt(None) == "none"
    assert render.fmt(True) == "yes" and render.fmt(False) == "no"
    assert render.fmt(12345.6) == "12346"
    assert render.fmt([1.0, None]) == "1, none"
    assert render.fmt_p(0.00001).startswith("< ")
    assert render.verdict_level_note({"alpha": 0.05, "p": 0.02, "p_adjusted": 0.02}) is None
    assert render.verdict_level_note({"alpha": 0.01, "p": 0.02, "p_adjusted": 0.03})


def test_the_report_states_computed_balance_power_contrasts_and_margin_points():
    bundle, plan = _parts()
    bundle = bundle.model_copy(
        update={
            "tables_and_figures": [
                *bundle.tables_and_figures,
                {
                    "kind": "balance",
                    "figure_id": "balance-extra",
                    "reference": 0.2,
                    "rows": [{"covariate": "age", "smd": 0.3}, {"covariate": "sex", "smd": 0.1}],
                },
            ],
            "robustness": [
                *bundle.robustness,
                {
                    "kind": "margin_sensitivity",
                    "hypothesis_id": "H1",
                    "direction": "positive",
                    "points": [
                        {
                            "id": "small",
                            "value": 0.2,
                            "kind": "locked",
                            "source": "plan",
                            "bound": 0.3,
                            "clears": True,
                        }
                    ],
                },
            ],
        }
    )
    raw = plan.model_dump(mode="python")
    raw["hypotheses"][0]["decision_rule"]["mde"] = 0.4
    raw["hypotheses"][0]["decision_rule"]["mde_power"] = 0.8
    raw["hypotheses"][0]["decision_rule"]["power_curve"] = {"0.2": 0.5}
    raw["hypotheses"][0]["falsification"] = "the sign reverses"
    plan = plan.model_validate(raw)
    lines = render._computed_lines(bundle, plan)
    margin = render._margin_lines(bundle, "H1")

    assert any("balance-extra" in line for line in lines)
    assert any("detectable effect" in line for line in lines)
    assert any("falsification" in line for line in lines)
    assert any("small" in line for line in margin)


def test_the_report_states_confounds_sensitivity_missingness_and_power_paths():
    found = {
        "status": "computed",
        "rv_q": 0.2,
        "rv_qa": 0.0,
        "estimate": 0.7,
        "bounds": [
            {
                "covariate": "age",
                "adjusted_estimate": 0.4,
                "adjusted_lower": 0.1,
                "adjusted_upper": 0.8,
                "reaches_zero": False,
            },
            {"covariate": "sex", "gap": "too few rows"},
        ],
        "largest": "age",
    }
    lines = render._unmeasured_robustness_lines(found, association=True)
    assert any("already insignificant" in line for line in lines)
    assert any("has no bound" in line for line in lines)
    assert render._unmeasured_benchmark_lines({"status": "not_computed"}) == []
    assert render._unmeasured_benchmark_lines(
        {"status": "computed", "largest": {"covariate": "age", "evalue": 2.1}}
    )
    assert render._confounding_sensitivity_lines(
        {
            "confounding_sensitivity": {
                "status": "not_computed",
                "robustness": {"reason": "gap"},
                "benchmark_evalue": {"reason": "missing"},
            },
            "identification": {"reason": "order."},
        }
    )
    assert render._realised_power_lines(
        {
            "planned_power": {
                "kind": "at_sesoi",
                "points": [{"value": 0.2, "power": 0.8, "type_m": None}],
                "sesoi": 0.2,
            }
        }
    )
    assert render._realised_power_lines({"planned_power": None}) == []
    assert render._sensitivity_entry_lines(
        {"hypothesis_id": "h", "status": "not_needed", "incomplete_share": 0.01, "share_at": 0.05}
    )
    assert render._sensitivity_entry_lines(
        {"hypothesis_id": "h", "status": "failed", "gap": "no model"}
    )
    done = {
        "hypothesis_id": "h",
        "status": "done",
        "incomplete_share": 0.2,
        "complete_case": {"estimate": 0.2},
        "imputations": 3,
        "outcome_sd": 1.0,
        "grid": [{"delta_sd": -1, "estimate": 0.1, "ci_low": -0.1, "ci_high": 0.3, "p_value": 0.4}],
        "tipping_point_sd": 0.5,
        "limitation": "the estimate crosses the margin",
    }
    assert "Tipping point" in "\n".join(render._sensitivity_entry_lines(done))
    assert "shifts" in render._range_tried({**done, "tipping_point_sd": None, "sesoi": 0.5})


def test_the_report_lists_screen_candidates_replicator_and_robustness_entries():
    bundle, _ = _parts()
    diagnostic = {
        "kind": "exposure_screen",
        "ran": True,
        "exposures": 4,
        "rows": 100,
        "adjusted_for": {"outcome": ["age"]},
        "tests": 3,
        "skipped": 1,
        "level": 0.05,
        "margin": 0.4,
        "in_plan": [{"exposure": "planned", "outcome": "result"}],
        "near_copy_pairs": [{"exposure": "copy", "outcome": "result"}],
        "outcome_side": ["later"],
        "candidates": [
            {
                "card": "card",
                "exposure": "new",
                "outcome": "result",
                "estimate": 0.8,
                "q_value": 0.01,
                "n": 100,
                "order": "proposed",
                "result": "surprising",
                "attenuated": {"columns": ["age"], "before": 0.8, "after": 0.2, "n": 100},
            }
        ],
    }
    bundle = bundle.model_copy(
        update={
            "diagnostics": [diagnostic],
            "tried_ledger": [
                {
                    "index": 1,
                    "arguments": {"hypothesis_id": "H1", "modifiers": ["site"]},
                    "rows_used": 100,
                    "signal": 3.0,
                    "noise_bar": 1.0,
                    "surprise": True,
                    "best_cell": {
                        "modifier": "site",
                        "level": "north",
                        "n": 50,
                        "interaction": 0.5,
                        "z": 3.0,
                    },
                    "candidate": "card",
                    "candidate_outcome": "held",
                }
            ],
            "replicator_report": {
                "all_equal": False,
                "entries": [{"entry_id": "H1", "then": "a" * 20, "now": "b" * 20, "equal": False}],
            },
        }
    )
    screen_lines = render._screen_lines(bundle)
    candidate_lines = render._candidate_lines(bundle)
    replicator_lines = render._replicator_lines(bundle)

    assert any("Exposure screen" in line for line in screen_lines)
    assert any("not confirmed" in line or "proposed" in line for line in screen_lines)
    assert any("site = north" in line for line in candidate_lines) or candidate_lines
    assert any("did not reproduce" in line for line in replicator_lines)
    assert render._screen_lines(
        bundle.model_copy(
            update={"diagnostics": [{"kind": "exposure_screen", "ran": False, "gaps": ["offline"]}]}
        )
    )


def test_the_report_renders_interpretation_road_forecasts_and_unstudied_sections():
    bundle, plan = _parts()
    interpretation = {
        "facts": [{"key": "v", "value": 2.0, "unit": "units"}],
        "readings": [
            {
                "hypothesis_id": "H1",
                "answer": {"text": "The value is {{v}}", "refs": ["result"]},
                "rests_on": [
                    {
                        "assumption": "the order is stable",
                        "made_by": "researcher",
                        "refs": ["decision"],
                        "alternatives": [
                            {"case": "If it changes", "reading": "the effect moves", "refs": []}
                        ],
                        "settles": "answer the timing question",
                    }
                ],
                "explanations": [
                    {
                        "kind": "confounder",
                        "tag": "live",
                        "statement": "a reason",
                        "support": "support",
                        "against": "against",
                        "test": "test",
                        "refs": [],
                    }
                ],
                "ruled_out": [{"kind": "rival", "why": "not this", "refs": []}],
                "size": {"text": "small", "refs": []},
                "against_known": {"text": "known", "refs": []},
                "would_change": {"text": "new data", "next_study": "replicate", "refs": []},
                "left_out": {"rest": "not checked"},
                "not_published": [{"part": "guess", "reason": "not grounded"}],
            }
        ],
    }
    assert render._interpretation_lines(interpretation, "H1")
    assert "2 units" in render._resolved("{{v}} {{missing}}", {"v": interpretation["facts"][0]})
    assert render._case("  If it changes") == "it changes"
    assert render._no_reading_lines({"readings": [], "findings": ["no answer"]})
    assert render._answer_lines(interpretation, "en")
    assert render._split_step(None) is None
    split = {
        "method": "by_unit",
        "unit_column": "unit",
        "parts": {"exploration": 10, "confirmation": 20, "reserve": 0},
    }
    assert render._split_step(split, main_rows=10)
    assert render._split_step(split, computed=False)
    assert render._road_lines(bundle, plan, split)
    lock = report_support.lock().model_copy(
        update={
            "forecasts": [
                Forecast(hypothesis_id="H1", probability=0.8, reason="strong prior"),
                Forecast(hypothesis_id="H2", probability=0.2, reason="weak prior"),
            ]
        }
    )
    assert render._forecast_lines(bundle, plan, lock)

    raw = plan.model_dump(mode="python")
    raw["not_studied"] = [{"target": f"target-{i}", "reason": "out of scope"} for i in range(14)]
    plan_with_unstudied = plan.model_validate(raw)
    lines = render._not_studied_lines(plan_with_unstudied)
    assert "and 2 more" in lines[-2]


def test_the_report_method_and_empty_optional_sections_are_explicit():
    bundle, _ = _parts()
    results = [
        {
            "hypothesis_id": "h",
            "se_method": "cluster_cr1",
            "permutation_units": {"column": "id", "n_units": 4},
        },
        {"hypothesis_id": "h", "se_method": "hc3"},
        {"hypothesis_id": "h", "se_method": "model"},
        {"hypothesis_id": "h", "se_method": "design"},
    ]
    bundle = bundle.model_copy(
        update={"confirmatory_results": results, "replicator_report": {"ran": False}}
    )
    methods = render._method_lines(bundle)
    assert any("clustered" in line for line in methods)
    assert "Clustered means" in "\n".join(methods)
    assert render._replicator_lines(bundle)[2] == "The replicator did not run."
    assert render._by_name({"b": {"name": "b"}, "a": {"name": "a"}})[0][0] == "a"
    assert render._by_name([{"name": "b"}, {"name": "a"}])[0][0] == "a"
    assert render._short(None) is None and render._short("abcdefghijklmnop") == "abcdefghijkl"
