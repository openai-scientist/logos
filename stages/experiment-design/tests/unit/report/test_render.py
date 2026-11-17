import hashlib

import pytest

from logos_experiment_design.report.render import (
    fmt,
    render_hash,
    render_preregistration,
    render_sap,
)

from .plan_fixture import build_plan, edited

SAP_SECTIONS = [
    "# Statistical analysis plan",
    "## Pinned inputs",
    "## Data and split",
    "## Hypotheses",
    "#### Estimand",
    "#### Protocol",
    "#### Causal diagram",
    "#### Program",
    "#### Decision rule",
    "#### Interpretation",
    "## Family structure",
    "## Robustness",
    "## Design diagnosis",
    "## External validation",
    "## Figure slots",
    "## Deviations",
]
PREREG_SECTIONS = [
    "## Hypotheses",
    "## Data",
    "## Prior knowledge of the data",
    "## Variables",
    "## Analyses",
    "## Inference criteria",
    "## Robustness",
    "## Design diagnosis summary",
]


@pytest.mark.parametrize("render", [render_sap, render_preregistration])
def test_render_is_byte_identical_and_hash_matches(render) -> None:
    first, second = render(build_plan()), render(build_plan())
    assert first == second
    assert render_hash(first) == render_hash(second)
    assert render_hash(first) == hashlib.sha256(first.encode("utf-8")).hexdigest()
    assert "\r" not in first
    assert first.endswith("\n") and not first.endswith("\n\n")


def test_sap_has_every_section_and_the_plan_content() -> None:
    text = render_sap(build_plan())
    for heading in SAP_SECTIONS:
        assert heading in text
    assert "### H1: Remote work raises job satisfaction." in text
    assert "| Target trial element | Specification |" in text
    assert "Age -> RemoteWork" in text
    assert "Adjustment set: Age" in text
    assert "ConvertedCompYearly from 1000 to 1000000" in text
    assert "log of ConvertedCompYearly" in text
    assert "rank_difference when not_converged" in text
    assert "| supported |" in text
    assert "{{ref:H1.estimate}}" in text
    assert "Power at the SESOI 0.5: 0.91" in text
    assert "Golden output hash: " + "b" * 64 in text
    assert "Closed-form cross-check: two_sample_t gives power 0.9" in text
    assert "Monte Carlo error 0.0141" in text
    assert "a deviation recorded by the execution stage" in text


def test_the_plan_says_how_the_false_positive_rate_was_measured_and_its_error() -> None:
    from logos_experiment_design.report.render import false_positive_words

    text = render_sap(build_plan())
    assert (
        "False-positive rate: 0.048 (Monte Carlo error 0.0151), the share of 200 simulated tables "
        "with no effect" in text
    )
    assert "Permutation" not in text and "permutations" not in text
    assert "Monte Carlo error 0.0151" in render_preregistration(build_plan())
    # positive control: an equivalence test and an entry stored with permutations say otherwise
    at_sesoi = {
        "measured_on": "replicates_at_sesoi",
        "replicates": 150,
        "false_positive_rate": 0.02,
        "mcse": 0.0114,
    }
    assert "with the effect at the SESOI whose interval lies inside" in false_positive_words(
        at_sesoi
    )
    stored = {"permutations": 500, "false_positive_rate": 0.05}
    assert false_positive_words(stored) == "False-positive rate: 0.05 over 500 permutations"


@pytest.mark.parametrize("render", [render_sap, render_preregistration])
def test_the_rendered_plan_states_holm_across_the_family_and_no_gate(render) -> None:
    text = render(build_plan())
    assert "Holm correction" in text and "Correction across the family: holm" in text
    assert "Gatekeeping: none" in text
    assert "fixed_sequence" not in text and "only when the primary" not in text


def test_sap_states_the_effect_measure_with_its_meaning() -> None:
    text = render_sap(build_plan())
    assert (
        "- Effect measure: mean_difference (the difference of group means, in outcome units)"
        in text
    )
    assert "- Summary measure: difference in means" in text


def test_preregistration_has_every_section_and_lists_every_release() -> None:
    plan = build_plan()
    text = render_preregistration(plan)
    for heading in PREREG_SECTIONS:
        assert heading in text
    assert "Meta-Psychology 2021" in text
    prior = text.split("## Prior knowledge of the data")[1].split("## Variables")[0]
    assert "No aggregate relating a variable to an outcome was released before the lock" in prior
    for release in plan.design_diagnosis["releases"]:
        assert release["id"] in prior
        assert release["op"] in prior


def test_every_release_is_listed_when_there_are_several() -> None:
    plan = build_plan()
    releases = [
        *plan.design_diagnosis["releases"],
        {
            "id": "release-2",
            "job_id": "job-2",
            "op": "relations",
            "columns": ["Age"],
            "related": [],
            "population": [{"variable": "Age", "levels": ["25-34"], "min": None, "max": None}],
            "answer_sha256": "f" * 64,
            "at": "2026-10-27T11:00:00Z",
        },
    ]
    text = render_preregistration(
        edited(plan, design_diagnosis={**plan.design_diagnosis, "releases": releases})
    )
    assert "release-1" in text and "release-2" in text
    assert "Age is one of 25-34" in text


def test_float_formatting_is_fixed() -> None:
    text = render_sap(build_plan())
    assert "0.01235" in text  # 0.0123456 to four significant digits
    assert "0.0123456" not in text


@pytest.mark.parametrize("render", [render_sap, render_preregistration])
def test_missing_optional_parts_render_cleanly(render) -> None:
    plan = build_plan()
    hypotheses = [dict(item) for item in plan.hypotheses]
    hypotheses[0] = {**hypotheses[0], "dag": None}
    diagnosis = {
        **plan.design_diagnosis,
        "hypotheses": {
            "H1": {**plan.design_diagnosis["hypotheses"]["H1"], "closed_form": None},
            "H3": plan.design_diagnosis["hypotheses"]["H3"],
        },
    }
    text = render(
        edited(plan, hypotheses=hypotheses, external_validation=None, design_diagnosis=diagnosis)
    )
    assert "not diagnosed" in text
    if render is render_sap:
        assert "No causal diagram" in text
        assert "No external validation source." in text
        assert "Closed-form cross-check" in text  # H3 still has one


def test_sap_without_closed_form_omits_that_line() -> None:
    plan = build_plan()
    diagnosis = {
        **plan.design_diagnosis,
        "hypotheses": {
            hid: {**entry, "closed_form": None}
            for hid, entry in plan.design_diagnosis["hypotheses"].items()
        },
    }
    assert "Closed-form" not in render_sap(edited(plan, design_diagnosis=diagnosis))


def test_empty_plan_renders() -> None:
    from logos_contract.handoff import AnalysisPlan

    empty = AnalysisPlan(id="analysis-plan", version=1)
    for render in (render_sap, render_preregistration):
        text = render(empty)
        assert text.endswith("\n")


def test_a_large_number_reads_in_full_and_a_small_one_keeps_four_digits():
    assert fmt(1000000.0) == "1000000"
    assert fmt(12345.6) == "12346"
    assert fmt(0.123456) == "0.1235"
