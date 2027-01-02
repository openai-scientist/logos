"""Each claim read against the Writing Bank's matrix: designs, claim types, evidence and modifiers
from the record, each with where it came from, and the level (logos spec 11, §5 to §7)."""

import copy
import json
from datetime import UTC, datetime, timedelta

import pytest
from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import Statement
from logos_writing.bank.claims import (
    ClaimProposal,
    PersonChoice,
    ProposedModifier,
    bank_claims,
    design_options,
    evidence_types_of,
    match_designs,
)
from logos_writing.bank.data import Bank
from logos_writing.steps.bank_claims import (
    Proposals,
    applies_to,
    proposal_problems,
    questions,
    record_heads,
    remedied,
)

from .support.data import erp_bytes
from .test_bank_frame import _read, _release

DOWN = [
    "mod.risk-of-bias",
    "mod.small-sample",
    "mod.inconsistency",
    "mod.indirectness",
    "mod.selective-reporting",
    "mod.data-leakage",
]


def _bank() -> Bank:
    """A copy of its own: a test that edits an entry leaves the next test's bank whole."""
    return Bank.from_release(copy.deepcopy(_release()))


def _blueprint(context_id: str) -> dict:
    return _read("blueprints-2026.11.13.json.gz")[context_id]["blueprint"]


def _doc() -> dict:
    return json.loads(erp_bytes())


def _pkg(doc: dict | None = None) -> ExperimentResultPackage:
    return ExperimentResultPackage.model_validate(doc or _doc())


def _statements() -> dict[str, Statement]:
    """The dropout study's claims as the plan locks them: two findings on their analyses, the main
    conclusion and an implication resting on the first finding."""
    return {
        "F1": Statement(
            statement_id="F1",
            type="finding",
            status="supported",
            text="GB-ES1 had higher recall than GB-E.",
            analysis_ids=["A1"],
        ),
        "F3": Statement(
            statement_id="F3",
            type="finding",
            status="inconclusive",
            text="No clear difference between GB-E and LR-E.",
            analysis_ids=["A3"],
        ),
        "C1": Statement(
            statement_id="C1",
            type="conclusion",
            status="proposed",
            text="First-semester records add ranking information.",
            origin="model",
        ),
        "IMP1": Statement(
            statement_id="IMP1",
            type="implication",
            status="proposed",
            text="The team can rank students for contact.",
            origin="model",
        ),
    }


SUPPORTS = {"C1": ["F1"], "IMP1": ["F1"]}
LOGOS = {"F1": "indicate", "F3": "indicate", "C1": "suggest", "IMP1": "suggest"}


def _no(sid: str, claim_type: str | None = None) -> ClaimProposal:
    return ClaimProposal(
        statement_id=sid,
        claim_type=claim_type,
        claim_type_reason="its words" if claim_type else "",
        modifiers=[
            ProposedModifier(modifier=m, answer="no", reason="shown", where="results.comparisons")
            for m in DOWN
        ],
    )


def _read_claims(context="pt.neurips.empirical", pkg=None, **kw):
    kw.setdefault(
        "proposals", {s: _no(s, "ct.recommendation" if s == "IMP1" else None) for s in LOGOS}
    )
    kw.setdefault("accepted_by", "agent")
    out = bank_claims(
        _bank(), _blueprint(context), pkg or _pkg(), _statements(), "C1", SUPPORTS, LOGOS, **kw
    )
    return out, {c.statement_id: c for c in out.claims}


# ---------- designs (WB-451 to WB-453) ----------
def test_wb451_an_offline_evaluation_is_a_benchmark_evaluation_read_from_the_bank():
    (match,) = match_designs(_bank(), _pkg())
    assert (match.design, match.evidence_type, match.source) == (
        "rd.benchmark-evaluation",
        "evt.benchmark-experiment",
        "code",
    )
    assert match.where == "protocol.specification.classification.methods[0]"


def test_wb451_the_evidence_type_is_the_banks_own_never_a_fixed_pair():
    bank = _bank()
    entry = bank.get("evidence-types", "evt.benchmark-experiment")
    entry["designs"] = []
    assert evidence_types_of(bank, "rd.benchmark-evaluation") == []
    (match,) = match_designs(bank, _pkg())
    assert match.evidence_type is None and "no evidence type" in match.reason


def test_wb451_an_online_ab_test_is_a_randomised_controlled_experiment():
    doc = _doc()
    doc["protocol"]["specification"]["classification"]["methods"] = ["online_ab"]
    (match,) = match_designs(_bank(), _pkg(doc))
    assert (match.design, match.evidence_type) == ("rd.controlled-experiment", "evt.rct")


def test_wb453_an_observational_evaluation_waits_for_the_researchers_design():
    doc = _doc()
    doc["protocol"]["specification"]["classification"]["methods"] = ["observational_evaluation"]
    (match,) = match_designs(_bank(), _pkg(doc))
    assert match.design is None and match.source is None
    assert match.options == [
        "rd.retrospective-records-study|evt.cohort",
        "rd.cohort-study|evt.cohort",
        "rd.cross-sectional-study|evt.cross-sectional",
    ]
    chosen = {
        "observational_evaluation": {"design": "rd.cohort-study", "evidence_type": "evt.cohort"}
    }
    (match,) = match_designs(_bank(), _pkg(doc), chosen)
    assert (match.design, match.evidence_type, match.source) == (
        "rd.cohort-study",
        "evt.cohort",
        "person",
    )
    wrong = {"observational_evaluation": {"design": "rd.case-study"}}
    (match,) = match_designs(_bank(), _pkg(doc), wrong)
    assert match.design is None and "not one of them" in match.reason


def test_wb453_a_controlled_experiment_needs_its_assignment_chosen():
    """The record does not say whether units were assigned at random: a randomised design and a
    non-randomised controlled comparison are both offered, as the bank pairs them."""
    options = design_options(_bank(), "controlled_experiment")
    assert "rd.controlled-experiment|evt.rct" in options
    assert "rd.factorial-experiment|evt.controlled-experiment" in options
    assert "rd.engineering-research|evt.controlled-experiment" in options
    assert "rd.controlled-experiment|evt.controlled-experiment" not in options


def test_wb451_the_ablation_objective_adds_the_ablation_design():
    doc = _doc()
    doc["protocol"]["specification"]["classification"]["objectives"].append("ablation")
    matches = match_designs(_bank(), _pkg(doc))
    assert [(m.method, m.design, m.evidence_type) for m in matches][-1] == (
        "objective:ablation",
        "rd.ablation-study",
        "evt.ablation",
    )


def test_wb451_a_claim_on_an_ablated_treatment_rests_on_the_ablation_design():
    doc = _doc()
    spec = doc["protocol"]["specification"]
    spec["classification"]["objectives"].append("ablation")
    next(t for t in spec["treatments"] if t["treatment_id"] == "LR-E")["role"] = "ablation"
    _, by = _read_claims(pkg=_pkg(doc))
    assert by["F3"].design == "rd.ablation-study" and by["F3"].evidence.value == "evt.ablation"
    assert by["F1"].design == "rd.benchmark-evaluation"


def test_wb451_a_claim_of_a_study_with_two_methods_waits_for_its_design():
    doc = _doc()
    doc["protocol"]["specification"]["classification"]["methods"].append("simulation")
    _, by = _read_claims(pkg=_pkg(doc))
    assert by["F1"].evidence.value is None and "evidence" in by["F1"].missing
    assert by["F1"].bank_strength is None


# ---------- claim types (WB-403) ----------
def test_wb403_the_main_claim_takes_its_type_from_the_claim_kind():
    _, by = _read_claims()
    assert by["C1"].role == "main"
    assert (by["C1"].claim_type.value, by["C1"].claim_type.source) == ("ct.predictive", "code")
    assert by["C1"].claim_type.where == "protocol.specification.claim_kind"


def test_wb403_an_explanatory_main_claim_is_chosen_between_two_types():
    doc = _doc()
    doc["protocol"]["specification"]["claim_kind"] = "explanatory"
    _, by = _read_claims(pkg=_pkg(doc), proposals={})
    assert by["C1"].claim_type.value is None
    assert by["C1"].claim_type.options == ["ct.correlational", "ct.mechanistic"]
    off = {"C1": _no("C1", "ct.causal")}
    _, by = _read_claims(pkg=_pkg(doc), proposals=off)
    assert by["C1"].claim_type.value is None, "a proposal outside the options is not taken"
    _, by = _read_claims(pkg=_pkg(doc), proposals={"C1": _no("C1", "ct.mechanistic")})
    assert (by["C1"].claim_type.value, by["C1"].claim_type.source) == ("ct.mechanistic", "proposed")


def test_wb403_a_finding_on_a_comparison_is_comparative_by_code():
    _, by = _read_claims()
    part = by["F1"].claim_type
    assert (part.value, part.source) == ("ct.comparative", "code")
    assert part.where == "results.comparisons[A1] (GB-ES1 against GB-E)"


def test_wb402_a_proposed_type_is_taken_and_the_researchers_choice_comes_first():
    _, by = _read_claims()
    assert (by["IMP1"].claim_type.value, by["IMP1"].claim_type.source) == (
        "ct.recommendation",
        "proposed",
    )
    person = {
        "IMP1": PersonChoice(claim_type="ct.generalisation"),
        "F1": PersonChoice(claim_type="ct.null"),
    }
    _, by = _read_claims(person=person)
    assert (by["IMP1"].claim_type.value, by["IMP1"].claim_type.source) == (
        "ct.generalisation",
        "person",
    )
    assert by["F1"].claim_type.value == "ct.comparative", "what the record fixes is not overruled"


def test_wb401_a_claim_with_no_type_gets_no_level_and_is_listed():
    out, by = _read_claims(proposals={s: _no(s) for s in LOGOS})
    assert by["IMP1"].claim_type.value is None and by["IMP1"].bank_strength is None
    assert by["IMP1"].final_strength == "suggest", "logos's own level stands"
    assert any(o.startswith("IMP1: claim type") for o in out.open)


# ---------- modifiers (WB-405, WB-406) ----------
def _mods(claim) -> dict[str, tuple[bool, str]]:
    return {m.modifier: (m.applies, m.source) for m in claim.modifiers}


def test_wb405_code_reads_the_modifiers_the_record_fixes():
    _, by = _read_claims()
    f1 = _mods(by["F1"])
    assert f1["mod.single-run"] == (False, "code")
    assert f1["mod.exploratory-as-confirmatory"] == (False, "code")
    assert f1["mod.weak-baselines"] == (False, "code")
    assert f1["mod.inconsistency"] == (False, "code")
    assert f1["mod.indirectness"] == (False, "code")
    # A3's estimate changes sign across seeds.
    assert _mods(by["F3"])["mod.inconsistency"] == (True, "code")
    where = next(m.where for m in by["F3"].modifiers if m.modifier == "mod.inconsistency")
    assert where == "results.comparisons[A3].per_seed"


def test_wb405_one_seed_lowers_a_comparison():
    doc = _doc()
    doc["design"]["randomization"]["seeds"] = [1]
    _, by = _read_claims(pkg=_pkg(doc))
    assert _mods(by["F1"])["mod.single-run"] == (True, "code")
    assert by["F1"].allowed["evidence"]["effective"] == "evl.e2"


def test_wb405_a_lock_after_the_first_run_makes_confirmatory_analyses_exploratory():
    doc = _doc()
    started = datetime.fromisoformat(doc["execution"]["started_at"].replace("Z", "+00:00"))
    doc["protocol"]["lock"]["frozen_at"] = (
        (started + timedelta(hours=1)).astimezone(UTC).isoformat()
    )
    _, by = _read_claims(pkg=_pkg(doc))
    assert _mods(by["F1"])["mod.exploratory-as-confirmatory"] == (True, "code")


def test_wb405_an_untuned_baseline_against_a_tuned_method_is_weak():
    doc = _doc()
    next(t for t in doc["protocol"]["specification"]["treatments"] if t["treatment_id"] == "GB-E")[
        "grid"
    ] = {}
    _, by = _read_claims(pkg=_pkg(doc))
    assert _mods(by["F1"])["mod.weak-baselines"] == (True, "code")


def test_wb405_the_conclusion_carries_the_modifiers_of_what_supports_it():
    _, by = _read_claims()
    assert _mods(by["C1"])["mod.single-run"] == (False, "code")
    supports = {"C1": ["F1", "F3"], "IMP1": ["F1"]}
    out = bank_claims(
        _bank(),
        _blueprint("pt.neurips.empirical"),
        _pkg(),
        _statements(),
        "C1",
        supports,
        LOGOS,
        proposals={s: _no(s, "ct.recommendation" if s == "IMP1" else None) for s in LOGOS},
        accepted_by="agent",
    )
    c1 = next(c for c in out.claims if c.statement_id == "C1")
    assert _mods(c1)["mod.inconsistency"] == (True, "code")


def test_wb405_preregistration_is_never_raised_from_the_run_lock():
    proposals = {s: _no(s, "ct.recommendation" if s == "IMP1" else None) for s in LOGOS}
    proposals["F1"].modifiers.append(
        ProposedModifier(
            modifier="mod.preregistration", answer="yes", reason="locked", where="protocol.lock"
        )
    )
    _, by = _read_claims(proposals=proposals)
    assert _mods(by["F1"])["mod.preregistration"][0] is False


def test_wb405_a_raise_applies_only_on_the_researchers_word():
    proposals = {s: _no(s, "ct.recommendation" if s == "IMP1" else None) for s in LOGOS}
    proposals["F3"].modifiers.append(
        ProposedModifier(
            modifier="mod.large-effect", answer="yes", reason="big", where="results.comparisons"
        )
    )
    _, by = _read_claims(context="pt.nature.empirical", proposals=proposals)
    assert _mods(by["F3"])["mod.large-effect"] == (False, "proposed")
    assert by["F3"].allowed["evidence"]["net"] == -1
    person = {"F3": PersonChoice(modifiers={"mod.large-effect": True})}
    _, by = _read_claims(context="pt.nature.empirical", proposals=proposals, person=person)
    assert _mods(by["F3"])["mod.large-effect"] == (True, "person")
    assert by["F3"].allowed["evidence"]["net"] == 0


def test_wb401_a_modifier_nobody_answered_leaves_the_claim_without_a_level():
    proposals = {s: _no(s, "ct.recommendation" if s == "IMP1" else None) for s in LOGOS}
    proposals["F1"].modifiers = [
        m for m in proposals["F1"].modifiers if m.modifier != "mod.data-leakage"
    ]
    out, by = _read_claims(proposals=proposals)
    assert by["F1"].bank_strength is None
    assert "modifiers not answered: mod.data-leakage" in by["F1"].missing
    assert any(o.startswith("F1:") for o in out.open)


def test_wb402_proposals_wait_for_the_researcher_in_a_guided_run():
    _, by = _read_claims(accepted_by="researcher at the lock")
    proposed = [m for m in by["F1"].modifiers if m.source == "proposed"]
    assert proposed and {m.decided_by for m in proposed} == {"researcher at the lock"}


# ---------- the level (WB-501 to WB-506) ----------
def test_wb502_the_final_level_is_the_lower_of_the_bank_and_logos():
    _, by = _read_claims()
    f1 = by["F1"]
    assert f1.allowed["evidence"]["start"] == "evl.e3", "a benchmark is E3 in computer science"
    assert (f1.bank_strength, f1.logos_strength, f1.final_strength) == (
        "show",
        "indicate",
        "indicate",
    )
    assert (by["C1"].bank_strength, by["C1"].final_strength) == ("indicate", "suggest")


def test_wb404_the_start_level_follows_the_venues_discipline():
    out, by = _read_claims(context="pt.nature.empirical")
    assert out.discipline == "general"
    assert by["F1"].allowed["evidence"]["start"] == "evl.e2"
    assert (by["F1"].bank_strength, by["F1"].final_strength) == ("suggest", "suggest")
    # Inconsistent across seeds, F3 falls to E1, where a comparison is worded at none.
    assert (by["F3"].allowed["evidence"]["effective"], by["F3"].final_strength) == (
        "evl.e1",
        "none",
    )


def test_wb504_the_record_answers_the_cells_conditions_it_can():
    _, by = _read_claims()
    checked = {r.text: r.met for r in by["F1"].requires if r.checked_by == "code"}
    assert checked == {
        "Both sides were measured under the same conditions.": True,
        "Variation is reported, with an interval or a named test.": True,
    }
    assert any(r.checked_by == "reviewer" for r in by["F1"].requires)


def test_wb504_an_unmet_condition_sends_the_claim_to_the_cells_fallback():
    doc = _doc()
    for c in doc["results"]["comparisons"]:
        if c["comparison_id"] == "A1":
            c["ci_low"] = c["ci_high"] = None
    _, by = _read_claims(pkg=_pkg(doc))
    assert by["F1"].bank_strength == "suggest"
    (unmet,) = [r for r in by["F1"].reasons if r["code"] == "requirement_unmet"]
    assert unmet["params"]["fallbackMax"] == "str.s1"


def test_wb506_the_level_is_advice_while_its_entries_are_drafts():
    _, by = _read_claims()
    assert all(c.advisory for c in by.values())


def test_wb503_each_level_keeps_the_banks_reasons():
    _, by = _read_claims()
    codes = [r["code"] for r in by["F3"].reasons]
    assert codes[0] == "evidence_shift" and "matrix_cap" in codes


# ---------- what the model is asked, and how its answer is checked ----------
def test_the_model_is_asked_only_what_the_record_and_the_researcher_left_open():
    bank = _bank()
    first, _ = _read_claims(proposals={})
    asked = questions(bank, first, _statements())
    f1 = [m["id"] for m in asked["F1"]["modifiers"]]
    assert "mod.single-run" not in f1 and "mod.preregistration" not in f1
    assert set(DOWN) - {"mod.inconsistency", "mod.indirectness"} <= set(f1)
    assert "mod.large-effect" in f1
    assert "mod.indirectness" in [m["id"] for m in asked["C1"]["modifiers"]]
    assert asked["F1"]["options"] == [] and asked["IMP1"]["options"]
    # F2-like: no per-seed values, so inconsistency is asked.
    doc = copy.deepcopy(_doc())
    for c in doc["results"]["comparisons"]:
        c["per_seed"] = None
    first, _ = _read_claims(pkg=_pkg(doc), proposals={})
    assert "mod.inconsistency" in [
        m["id"] for m in questions(bank, first, _statements())["F1"]["modifiers"]
    ]


def test_an_answer_without_the_field_it_rests_on_is_sent_back():
    bank = _bank()
    first, _ = _read_claims(proposals={})
    asked = questions(bank, first, _statements())
    heads = record_heads(_pkg())
    bad = Proposals(
        claims=[
            ClaimProposal(
                statement_id="F1",
                claim_type="ct.null",
                modifiers=[ProposedModifier(modifier="mod.data-leakage", answer="no", reason="x")],
            )
        ]
    )
    problems = proposal_problems(bad, asked, heads)
    assert any("claim_type ct.null is not one of its options" in p for p in problems)
    assert any("mod.data-leakage: name the field" in p for p in problems)
    assert any(p.startswith("IMP1: answer this claim") for p in problems)


def _yes(sid: str, modifier: str, where: str = "results.comparisons") -> ClaimProposal:
    """Every lowering modifier "no" but one, said to apply."""
    no = _no(sid, "ct.recommendation" if sid == "IMP1" else None)
    return no.model_copy(
        update={
            "modifiers": [
                m.model_copy(update={"answer": "yes", "where": where})
                if m.modifier == modifier
                else m
                for m in no.modifiers
            ]
        }
    )


def test_a_finding_is_never_lowered_for_what_its_measure_stands_in_for():
    """A finding states its own analysis's estimate on the data evaluated: the bank lowers only a
    claim about a target the measure stands in for, such as the conclusion."""
    said = {s: _yes(s, "mod.indirectness") for s in LOGOS}
    _, by = _read_claims(proposals=said)
    assert _mods(by["F1"])["mod.indirectness"] == (False, "code")
    assert _mods(by["C1"])["mod.indirectness"] == (True, "proposed")


def test_a_bias_resting_on_a_deviation_repeated_as_planned_is_sent_back():
    """The record shows the deviation repeated as planned with every verdict unchanged: it
    pushes no reported result one way."""
    bank = _bank()
    pkg = _pkg()
    assert remedied(pkg) == {"D1"}
    first, _ = _read_claims(proposals={})
    asked = questions(bank, first, _statements())
    heads = record_heads(pkg)
    on_d1 = Proposals(
        claims=[_yes(s, "mod.risk-of-bias", "protocol.deviations[D1]") for s in asked]
    )
    problems = proposal_problems(on_d1, asked, heads, remedied(pkg))
    assert any(
        "F1: mod.risk-of-bias: the record shows D1 repeated as planned" in p for p in problems
    )
    elsewhere = Proposals(claims=[_yes(s, "mod.risk-of-bias", "design.splits") for s in asked])
    assert not [p for p in proposal_problems(elsewhere, asked, heads, remedied(pkg)) if "D1" in p]


def test_each_modifier_is_asked_with_the_claims_the_bank_says_it_changes():
    bank = _bank()
    first, _ = _read_claims(proposals={})
    asked = questions(bank, first, _statements())
    given = {m["id"]: m for m in asked["C1"]["modifiers"]}
    assert given["mod.indirectness"]["applies_to"].startswith("Lowers the evidence one level")
    assert (
        "the claim about the proxy itself is not affected"
        in given["mod.indirectness"]["applies_to"]
    )
    assert applies_to("A note with no level.") == ""


@pytest.mark.parametrize(
    "context", ["pt.nature.empirical", "pt.neurips.empirical", "pt.plos-one.empirical"]
)
def test_every_claim_is_read_on_every_context(context):
    out, by = _read_claims(context=context)
    assert set(by) == set(LOGOS) and not out.open
    assert all(c.final_strength in ("none", "suggest", "indicate", "show") for c in by.values())


def test_the_reader_of_the_claims_evidence_reads_no_cell_of_table_one_but_its_group_counts():
    # The dropout package holds 2,612 cells of Table 1 among its 2,616 descriptives: the reader
    # of how far each claim's evidence goes reads none of them but the count of each group.
    import json

    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.steps.bank_claims import claims_record
    from logos_writing.steps.common import beside_table_one

    from .support.data import erp_bytes

    base = ExperimentResultPackage.model_validate(json.loads(erp_bytes()))
    one = base.results.descriptives[0]
    cells = [
        one.model_copy(update={"descriptive_id": f"H1-main-table-one-{g}-{c}"})
        for g in ("low", "high")
        for c in ("n", "Age at enrollment-median", "Course-p95", "Gender-share-1")
    ]
    pkg = base.model_copy(
        update={
            "results": base.results.model_copy(
                update={"descriptives": [*base.results.descriptives, *cells]}
            )
        }
    )
    kept = [d["descriptive_id"] for d in claims_record(pkg)["results"]["descriptives"]]
    every = [d.descriptive_id for d in base.results.descriptives]
    assert kept == [*every, "H1-main-table-one-low-n", "H1-main-table-one-high-n"]
    assert "observations" not in claims_record(pkg)["results"]
    assert beside_table_one("H1-main-table-one-low-n") and beside_table_one("H1-main")
    assert not beside_table_one("H1-main-table-one-low-Age at enrollment-median")


def test_the_reader_of_the_claims_is_given_the_runs_counted_not_listed():
    """COIL run b3be2513: 165,676 characters, half of them run ids and empty fields."""
    import json

    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.steps.bank_claims import claims_record, natural, rounded

    from .support.data import erp_bytes

    pkg = ExperimentResultPackage.model_validate(json.loads(erp_bytes()))
    record = claims_record(pkg)
    of = {j.job_id: j.treatment_id for j in pkg.design.jobs}
    runs = {r.run_id: of[r.job_id] for r in pkg.execution.runs}
    for given, held in zip(record["results"]["comparisons"], pkg.results.comparisons, strict=True):
        assert "run_ids" not in given
        assert sum(given.get("runs", {}).values()) == len(held.run_ids)
        assert set(given.get("runs", {})) == {runs[r] for r in held.run_ids}
    plan = {x["treatment_id"]: x for x in record["design"]["jobs"]}
    assert sum(x["jobs"] for x in plan.values()) == len(pkg.design.jobs)
    assert sorted(["r10", "r2", "r1"], key=natural) == ["r1", "r2", "r10"]
    assert rounded({"a": [0.123456789, 3]}) == {"a": [0.12346, 3]}
