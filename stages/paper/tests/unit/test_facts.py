"""The facts table: every number the paper may print, each equal to the record it names."""

import math

import pytest
from logos_contract.handoff import content_hash

from logos_paper.assemble import Inputs, build_document
from logos_paper.document import texts
from logos_paper.facts import build_facts, known_years, render, resolve
from logos_paper.figures import draw_figures
from logos_paper.methods import filter_text
from logos_paper.prelude import provenance_problems
from logos_paper.supplement import envelope_table
from logos_paper.tokens import tokens, unreferenced_numbers
from tests.support.study import MODELS, load

#: Objects a source pointer may name; ``derived``, ``run`` and ``registry`` facts are computed.
OBJECTS = ("bundle", "plan", "lock", "snapshot", "literature")


@pytest.fixture(scope="module")
def study():
    return load()


@pytest.fixture(scope="module")
def facts(study):
    return build_facts(
        study.bundle, study.plan, study.snapshot, study.literature, study.lock.locked_at, MODELS
    )


def _objects(study):
    return {name: getattr(study, name).model_dump(mode="json") for name in OBJECTS}


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0)
    return a == b


def test_every_fact_of_a_record_equals_the_record_it_points_to(study, facts):
    objects = _objects(study)
    checked = 0
    for fact in facts.values():
        pointers = [s for s in fact.sources if s.partition(":")[0] in OBJECTS]
        if not pointers or len(pointers) != len(fact.sources):
            continue
        found = [resolve(p, objects) for p in pointers]
        value = found[0] if len(found) == 1 else found
        if fact.kind == "count" and isinstance(value, list) and len(pointers) == 1:
            assert len(value) == fact.value, fact  # a count of the records of a list
        elif fact.kind in ("count", "hash", "time", "word", "version"):
            assert str(value).startswith(str(fact.value)) or value == fact.value, fact
        elif isinstance(value, list):
            assert all(_same(a, b) for a, b in zip(value, fact.value, strict=True)), fact
        else:
            assert _same(value, fact.value), fact
        checked += 1
    assert checked > 200


def test_a_fact_prints_its_value_rendered_by_its_kind(facts):
    assert facts["H1.estimate"].text == "0.268"
    assert facts["H1.interval"].text == "[0.144, 0.391]"
    assert facts["H1.p"].text == "p < 0.001"
    assert facts["data.rows"].text == "49,191"
    assert facts["H2.percent"].text == "29%"
    assert all(f.text == render(f.kind, f.value) for f in facts.values())


def test_a_result_fact_names_the_claim_that_prints_it(facts):
    assert facts["H1.estimate"].claim == "H1"
    assert facts["H2.percent"].claim == "H2"
    assert facts["data.rows"].claim is None


def test_a_population_bound_of_the_plan_is_a_fact_the_methods_print(study):
    plan = study.plan.model_dump(mode="json")
    plan["hypotheses"][0]["program"]["population"].append(
        {"variable": "YearsCode", "levels": None, "min": 0.30000000000000004, "max": 40}
    )
    plan = type(study.plan).model_validate(plan)
    facts = build_facts(
        study.bundle, plan, study.snapshot, study.literature, study.lock.locked_at, MODELS
    )
    index = len(plan.hypotheses[0]["program"]["population"]) - 1
    low, high = facts[f"H1.population.{index}.min"], facts[f"H1.population.{index}.max"]
    assert (low.text, high.text) == ("0.3", "40")
    assert low.sources == [f"plan:/hypotheses/0/program/population/{index}/min"]
    text = filter_text(plan.hypotheses[0]["program"]["population"][index], f"H1.population.{index}")
    assert text == (
        f"YearsCode is at least {{{{ref:H1.population.{index}.min}}}} and at most "
        f"{{{{ref:H1.population.{index}.max}}}}"
    )
    assert unreferenced_numbers(text) == []


def test_the_envelope_table_prints_every_hash_an_entry_holds(study):
    bundle = study.bundle.model_dump(mode="json")
    bundle["envelope_log"][0]["result_sha256"] = "f" * 64
    bundle = type(study.bundle).model_validate(bundle)
    facts = build_facts(
        bundle, study.plan, study.snapshot, study.literature, study.lock.locked_at, MODELS
    )
    rows = envelope_table(bundle, facts).rows
    assert rows[0][3] == ("{{ref:envelope.0.result_sha256}}; {{ref:envelope.0.answer_sha256}}")
    assert facts["envelope.0.result_sha256"].value == "f" * 64
    posts = [row for row, e in zip(rows, bundle.envelope_log, strict=True) if e["kind"] == "post"]
    assert posts and all(row[3].startswith("{{ref:envelope.") for row in posts)


def test_the_years_a_text_may_type_come_from_text_and_year_fields_only():
    record = {
        "title": "The 2025 Stack Overflow Developer Survey",
        "year": 2019,
        "date": "2024-05-01",
        "min_cell": 2087,
        "doi": "10.1000/2053.17",
        "hash": "sha256:a2031b",
    }
    assert known_years(record) == ["2019", "2024", "2025"]
    assert known_years({"edition": "the survey of 2016-2018", "id": "a-2017"}) == ["2016", "2018"]


def test_every_reference_of_the_code_written_paper_is_a_fact(study, facts):
    inputs = Inputs(study.bundle, study.plan, study.lock, study.snapshot, study.literature)
    document, _ = build_document(inputs, facts, [], [], {})
    refs = {t.value for text in texts(document) for t in tokens(text) if t.kind == "ref"}
    assert len(refs) > 50
    assert refs <= set(facts)


def test_every_main_figure_is_placed_in_the_paper(study, facts):
    inputs = Inputs(study.bundle, study.plan, study.lock, study.snapshot, study.literature)
    drawn = draw_figures(study.bundle, study.plan, {}).figures
    every_main = [f.model_copy(update={"placement": "main"}) for f in drawn]
    document, _ = build_document(inputs, facts, every_main, [], {})
    placed = [b.ref for b in document.blocks if b.kind == "figure"]
    assert sorted(placed) == sorted(f.slot_id for f in every_main)
    assert len(placed) == len(set(placed))


def test_the_five_inputs_of_the_study_are_one_study(study):
    assert (
        provenance_problems(study.bundle, study.plan, study.lock, study.snapshot, study.literature)
        == []
    )


def test_a_plan_edited_after_its_lock_is_not_the_study_of_the_bundle(study):
    plan = study.plan.model_copy(update={"robustness": {**study.plan.robustness, "edited": True}})
    assert content_hash(plan) != content_hash(study.plan)
    problems = provenance_problems(study.bundle, plan, study.lock, study.snapshot, study.literature)
    assert problems == [
        "the evidence bundle was computed from another version of the plan analysis-plan",
        "the lock locks another version of the analysis plan",
    ]


def test_a_bundle_that_pins_no_snapshot_is_refused(study):
    pinned = {k: v for k, v in study.bundle.pinned.items() if k != study.snapshot.id}
    bundle = study.bundle.model_copy(update={"pinned": pinned})
    problems = provenance_problems(bundle, study.plan, study.lock, study.snapshot, study.literature)
    assert problems == ["the evidence bundle does not pin the snapshot dataset-snapshot"]
