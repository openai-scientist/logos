import copy
from pathlib import Path

import pytest
from logos_contract.handoff import AnalysisPlan, EvidenceBundle

from logos_paper.charts import REGISTRY, Rendered, figure_problems, objects_of, render_slot
from logos_paper.tokens import unreferenced_numbers

FIXTURES = Path(__file__).resolve().parents[4] / "eval" / "fixtures" / "so2025"


@pytest.fixture(scope="module")
def bundle() -> EvidenceBundle:
    return EvidenceBundle.model_validate_json(
        (FIXTURES / "evidence_bundle.json").read_text("utf-8")
    )


@pytest.fixture(scope="module")
def plan() -> AnalysisPlan:
    return AnalysisPlan.model_validate_json((FIXTURES / "analysis_plan.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def rendered(bundle: EvidenceBundle, plan: AnalysisPlan) -> dict[str, Rendered]:
    out: dict[str, Rendered] = {}
    for slot in plan.figure_slots:
        result = render_slot(slot, bundle, plan)
        assert isinstance(result, Rendered), result
        out[slot["id"]] = result
    return out


def test_every_slot_draws_its_records_and_required_elements(
    plan: AnalysisPlan, bundle: EvidenceBundle, rendered: dict[str, Rendered]
) -> None:
    objects = objects_of(bundle, plan)
    for slot in plan.figure_slots:
        figure = rendered[slot["id"]]
        entry = REGISTRY[slot["chart_key"]]
        assert set(figure.elements) == set(entry.required_elements)
        assert figure_problems(figure.drawn, figure.elements, objects) == [], slot["id"]
        assert figure.png.startswith(b"\x89PNG") and figure.pdf.startswith(b"%PDF")
        assert unreferenced_numbers(figure.caption) == [], slot["id"]


def test_estimate_interval_draws_the_main_fork_and_validation_estimates_of_its_hypothesis(
    rendered: dict[str, Rendered],
) -> None:
    pointers = {item["pointer"] for item in rendered["F2"].drawn}
    # F2 is the slot of H1: its main estimate is entry 1 of the figures, the H1 fork is
    # robustness 0 and the H1 validation is robustness 3; no other hypothesis is drawn.
    for name in ("value", "ci_low", "ci_high", "ci90_low", "ci90_high", "n_used"):
        assert f"bundle:/tables_and_figures/1/data/{name}" in pointers
        assert f"bundle:/robustness/0/estimate/{name}" in pointers
        assert f"bundle:/robustness/3/estimate/{name}" in pointers
    bundle_pointers = [p for p in pointers if p.startswith("bundle:/robustness/")]
    assert {p.split("/")[2] for p in bundle_pointers} == {"0", "3"}
    assert "plan:/hypotheses/0/decision_rule/sesoi" in pointers
    labels = {item["label"] for item in rendered["F2"].drawn}
    assert "H1 Reduced adjustment estimate" in labels
    assert "H1 Validation source estimate" in labels


def test_flow_discloses_small_counts_and_derives_exclusions(rendered: dict[str, Rendered]) -> None:
    drawn = rendered["F1"].drawn
    missing = [d for d in drawn if d["pointer"].endswith("/missing/Age")]
    assert missing and all(d["value"] == "<5" for d in missing)
    excluded = [d for d in drawn if d.get("formula") == "difference"]
    assert any(d["value"] == 39359 - 13538 for d in excluded)


def test_a_changed_drawn_value_is_named(
    plan: AnalysisPlan, bundle: EvidenceBundle, rendered: dict[str, Rendered]
) -> None:
    objects = objects_of(bundle, plan)
    drawn = copy.deepcopy(rendered["F2"].drawn)
    target = next(d for d in drawn if d["pointer"] == "bundle:/tables_and_figures/1/data/value")
    target["value"] = 0.27
    problems = figure_problems(drawn, rendered["F2"].elements, objects)
    assert len(problems) == 1
    assert "0.27" in problems[0] and "0.2676222298" in problems[0]


def test_a_changed_record_is_named_for_direct_and_derived_values(
    plan: AnalysisPlan, bundle: EvidenceBundle, rendered: dict[str, Rendered]
) -> None:
    objects = objects_of(bundle, plan)
    changed = copy.deepcopy(objects)
    changed["bundle"]["tables_and_figures"][0]["data"]["programs"]["H1-main"][1]["rows"] = 13537
    problems = figure_problems(rendered["F1"].drawn, rendered["F1"].elements, changed)
    labels = " ".join(problems)
    assert "H1-main filter RemoteWork rows" in labels
    assert "H1-main filter RemoteWork rows excluded" in labels
    assert "H1-main filter Employment rows excluded" in labels


def test_a_missing_element_and_a_missing_record_are_named(
    plan: AnalysisPlan, bundle: EvidenceBundle, rendered: dict[str, Rendered]
) -> None:
    objects = objects_of(bundle, plan)
    elements = {**rendered["F6"].elements, "full_axis": False}
    assert figure_problems(rendered["F6"].drawn, elements, objects) == [
        "required element full_axis is missing from the drawing"
    ]
    unreported = {k: v for k, v in rendered["F6"].elements.items() if k != "full_axis"}
    required = REGISTRY["design_diagnosis"].required_elements
    assert figure_problems(rendered["F6"].drawn, unreported, objects, required) == [
        "required element full_axis is not reported by the drawing"
    ]
    assert figure_problems(rendered["F6"].drawn, rendered["F6"].elements, objects, required) == []
    broken = [{"pointer": "bundle:/robustness/99/estimate/value", "value": 1.0, "label": "X"}]
    assert "does not exist" in figure_problems(broken, {}, objects)[0]


def test_the_same_inputs_give_the_same_pdf(
    plan: AnalysisPlan, bundle: EvidenceBundle, rendered: dict[str, Rendered]
) -> None:
    for slot in plan.figure_slots:
        again = render_slot(slot, bundle, plan)
        assert isinstance(again, Rendered)
        assert again.pdf == rendered[slot["id"]].pdf


def test_a_larger_variant_still_passes_the_checks(
    plan: AnalysisPlan, bundle: EvidenceBundle
) -> None:
    objects = objects_of(bundle, plan)
    for slot in plan.figure_slots:
        figure = render_slot(slot, bundle, plan, variant=2)
        assert isinstance(figure, Rendered)
        assert figure_problems(figure.drawn, figure.elements, objects) == []


def test_a_slot_whose_entry_is_missing_is_refused(
    plan: AnalysisPlan, bundle: EvidenceBundle
) -> None:
    changed = copy.deepcopy(bundle.model_dump(mode="json"))
    changed["tables_and_figures"][1] = {"slot_id": "F2", "missing": "no estimate was computed"}
    broken = EvidenceBundle.model_validate(changed)
    slot = next(s for s in plan.figure_slots if s["id"] == "F2")
    reason = REGISTRY["estimate_interval"].applies(slot, broken, plan)
    assert reason and "no estimate was computed" in reason
    assert render_slot(slot, broken, plan) == reason


def test_an_estimate_without_an_interval_and_a_flow_without_programs_are_refused(
    plan: AnalysisPlan, bundle: EvidenceBundle
) -> None:
    changed = copy.deepcopy(bundle.model_dump(mode="json"))
    changed["tables_and_figures"][1]["data"]["ci_low"] = None
    changed["tables_and_figures"][0]["data"]["programs"] = {}
    broken = EvidenceBundle.model_validate(changed)
    slots = {s["id"]: s for s in plan.figure_slots}
    assert "no interval" in str(render_slot(slots["F2"], broken, plan))
    assert "no programs" in str(render_slot(slots["F1"], broken, plan))


def test_an_unknown_chart_is_refused(plan: AnalysisPlan, bundle: EvidenceBundle) -> None:
    reason = render_slot({"id": "F9", "chart_key": "pie", "placement": "main"}, bundle, plan)
    assert isinstance(reason, str) and "pie" in reason
