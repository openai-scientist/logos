"""Each limitation of the locked claims is weighed by whether, if it holds, a claim of the paper
could change. One that changes none, as a second reader bears out, goes to a supplementary table
with why; the Limitations discuss the rest, gravest first, and name the table. Code keeps in the
Limitations the part of the question left unanswered, a claim the record withholds, and any limit
a claim's argument rests on, whatever the weighing says."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_contract import InteractionMode
from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.limit_weighing import (
    ASIDE_TABLE,
    LimitWeighing,
    SecondWeighing,
    aside_problems,
    kept_by_code,
    weigh_limits,
    weigh_problems,
)
from logos_writing.package.supplement import supplementary
from logos_writing.verbalize import SUPPLEMENTARY

from .support.data import erp_bytes
from .test_research_decisions import Ctx

CTX = SimpleNamespace(settings=SimpleNamespace(verify_model_role="review"))


def _entry(sid: str, type_: str = "limitation", **more) -> dict:
    return {"statement_id": sid, "type": type_, "text": f"{sid} text", "label": "IN", **more}


ENTRIES = [
    _entry("C1", "conclusion"),
    _entry("LIM-condition-1"),
    _entry("LIM-condition-2"),
    _entry("LIM-threat-confounding"),
    _entry("LIM-question-scope"),
]


def _ask(first: dict, second: dict | None = None, seen: list | None = None):
    def ask(ctx, name, *, role, system, task, schema, check):
        if seen is not None:
            seen.append(name)
        out = schema.model_validate(first if schema is LimitWeighing else second)
        assert schema in (LimitWeighing, SecondWeighing)
        return out, check(out, True)

    return ask


def _weight(sid: str, changes: str, **more) -> dict:
    why = "the claim rests on the adjusted estimate, which this limit does not touch"
    return {"statement": sid, "changes": changes, "why": why, **more}


def test_a_limit_that_changes_no_claim_goes_to_the_table_when_a_second_reader_agrees():
    first = {
        "weights": [
            _weight("LIM-condition-1", "no"),
            _weight("LIM-condition-2", "no"),
            _weight("LIM-threat-confounding", "yes", bears_on=["C1"], direction="toward no effect"),
            _weight("LIM-question-scope", "no"),
        ]
    }
    second = {
        "verdicts": [
            {"statement": "LIM-condition-1", "agree": True},
            {"statement": "LIM-condition-2", "agree": False, "why": "it bears on C1's rows"},
            {"statement": "LIM-question-scope", "agree": True},
        ]
    }
    rows, aside = weigh_limits(_ask(first, second), CTX, ENTRIES, {}, [], [])
    by = {r["statement"]: r for r in rows}
    assert aside == ["LIM-condition-1"]
    assert (
        by["LIM-condition-2"]["changes"] == "unclear"
        and "C1's rows" in by["LIM-condition-2"]["why"]
    )
    assert by["LIM-threat-confounding"]["place"] == "limitations"
    # the part of the question left unanswered stays in the Limitations whatever the weighing
    assert (
        by["LIM-question-scope"]["kept_by_code"]
        and by["LIM-question-scope"]["place"] == "limitations"
    )


def test_with_no_limit_weighed_as_changing_none_no_second_reader_is_asked():
    seen: list = []
    first = {"weights": [_weight(e["statement_id"], "yes", bears_on=["C1"]) for e in ENTRIES[1:]]}
    rows, aside = weigh_limits(_ask(first, seen=seen), CTX, ENTRIES, {}, [], [])
    assert aside == [] and seen == ["limit-weigh-1"]


def test_many_limits_are_weighed_in_parts_each_read_by_a_second_reader():
    entries = [_entry("C1", "conclusion"), *(_entry(f"LIM-condition-{n}") for n in range(1, 9))]
    seen: list = []

    def ask(ctx, name, *, role, system, task, schema, check):
        seen.append(name)
        # every part sees all the limitations and is asked for its own
        assert len(task["limitations"]) == 8
        if schema is LimitWeighing:
            out = schema(weights=[_weight(s, "no") for s in task["weigh"]])
        else:
            out = schema(
                verdicts=[{"statement": w["statement"], "agree": True} for w in task["weighed"]]
            )
        assert check(out, True) == []
        return out, []

    rows, aside = weigh_limits(ask, CTX, entries, {}, [], [])
    assert [r["statement"] for r in rows] == aside == [f"LIM-condition-{n}" for n in range(1, 9)]
    assert seen == ["limit-weigh-1", "limit-weigh-check-1", "limit-weigh-2", "limit-weigh-check-2"]


def test_a_limit_a_claims_argument_rests_on_is_kept_by_code():
    card = SimpleNamespace(model_dump_json=lambda: '{"rebuttals": ["LIM-condition-2"]}')
    linked = [*ENTRIES, _entry("F1", "finding", links_from=["LIM-condition-1"])]
    kept = kept_by_code(linked, {"C1": card})
    assert {"LIM-condition-1", "LIM-condition-2", "LIM-question-scope"} <= kept
    assert "LIM-threat-confounding" not in kept
    # an id is matched whole: LIM-condition-1 is not named by LIM-condition-12
    other = SimpleNamespace(model_dump_json=lambda: '{"data": ["LIM-condition-12"]}')
    assert "LIM-condition-1" not in kept_by_code(ENTRIES, {"C1": other})


def test_code_checks_each_limit_is_weighed_once_with_its_claims_and_reason():
    out = LimitWeighing.model_validate(
        {
            "weights": [
                {"statement": "LIM-condition-1", "changes": "yes"},
                {"statement": "LIM-condition-2", "changes": "no", "why": "small"},
                {"statement": "LIM-x", "changes": "yes", "bears_on": ["C9"]},
            ]
        }
    )
    found = weigh_problems(out, ["LIM-condition-1", "LIM-condition-2", "LIM-q"], {"C1"})
    assert any("weigh LIM-q" in p for p in found)
    assert any("LIM-x is not one of" in p for p in found)
    assert any("LIM-condition-1: name in bears_on" in p for p in found)
    assert any("LIM-condition-2: say why" in p for p in found)
    assert any("C9 is no claim" in p for p in found)


def test_a_limit_set_aside_says_its_reason_without_a_statements_id():
    """A reviewer read "F1 compares GB-ES1 with GB-E" in the supplementary table: the reason a
    limit changes no claim is printed there as written, so it names no statement by its id."""
    weights = {
        "weights": [
            {
                "statement": "LIM-condition-1",
                "changes": "no",
                "why": "F1 compares the proposed model with its baseline, which this leaves alone.",
            },
            {
                "statement": "LIM-condition-2",
                "changes": "no",
                "why": "The finding compares the two models on the same splits, which this leaves.",
                "remedy": "Rerun C1 on a later cohort.",
            },
            {
                "statement": "LIM-q",
                "changes": "yes",
                "bears_on": ["C1"],
                "why": "It could reverse C1.",
            },
        ]
    }
    out = LimitWeighing.model_validate(weights)
    found = weigh_problems(
        out, ["LIM-condition-1", "LIM-condition-2", "LIM-q"], {"C1", "F1", "F12"}
    )
    assert any(p.startswith("LIM-condition-1: why names F1 by id") for p in found)
    assert any(p.startswith("LIM-condition-2: remedy names C1 by id") for p in found)
    # A limit that stays in the Limitations is not printed in the table, and F1 is not F12.
    assert not any(p.startswith("LIM-q:") for p in found)
    assert len(found) == 2


def test_the_limitations_name_the_table_when_limits_were_set_aside():
    aside = [{"statement_id": "LIM-condition-1"}]
    assert aside_problems("limitations", ["We note the limits."], aside)
    assert aside_problems("limitations", [f"Others are listed in {ASIDE_TABLE}."], aside) == []
    assert aside_problems("limitations", ["We note the limits."], []) == []
    assert aside_problems("discussion", ["x"], aside) == []


def test_the_supplement_lists_the_limits_set_aside_after_its_fixed_tables():
    assert f"Supplementary Table S{len(SUPPLEMENTARY) + 1}" == ASIDE_TABLE
    evidence = build_evidence(ExperimentResultPackage.model_validate(json.loads(erp_bytes())))
    weight = {"why": "no claim rests on it", "direction": "unknown", "remedy": "a second site"}
    text = supplementary(
        evidence, None, [{"statement_id": "LIM-condition-1", "text": "One site.", "weight": weight}]
    )
    assert f"## {ASIDE_TABLE}: Limitations weighed as changing no claim" in text
    assert "| One site. | no claim rests on it | unknown | a second site |" in text
    assert ASIDE_TABLE not in supplementary(evidence, None)


def test_the_supplement_prints_the_values_a_weighing_names():
    """Three rows of the first paper on three studies printed "{{E5b-7}}" where its value belongs:
    only the limit's own words were rendered, not why it changes no claim."""
    from logos_writing.document import whole

    evidence = build_evidence(ExperimentResultPackage.model_validate(json.loads(erp_bytes())))
    key = next(k for k, e in evidence.ledger.items() if e.kind == "estimate")
    told = f"the difference was {{{{{key}}}}}"
    weight = {"why": told, "direction": told, "remedy": told}
    aside = [{"statement_id": "LIM-condition-1", "text": "One site.", "weight": weight}]
    text = supplementary(evidence, None, aside)
    row = next(x for x in text.split("\n") if x.startswith("| One site. |"))
    assert "{{" not in text and row.count("the difference was ") == 3

    # A mark no value answers is found by the last check of the document, there and in a table.
    left = "a mark left unrendered in a table or the supplementary material"
    frame = SimpleNamespace(statements={})
    weight["why"] = "the difference was {{Z9-9}}"
    unknown = supplementary(evidence, None, aside)
    assert whole(frame, "# T\n\nText.\n", unknown, "")[left] == ["{{Z9-9}}"]
    assert whole(frame, "# T\n\n| a |\n|---|\n| {{A1}} |\n", text, "")[left] == ["{{A1}}"]


def test_the_lock_takes_the_split_as_the_researcher_decides(monkeypatch):
    import logos_writing.limit_weighing as lw
    from logos_writing.steps.evaluate import place_limits, weigh

    rows = [{"statement": "LIM-condition-1"}, {"statement": "LIM-threat-confounding"}]
    monkeypatch.setattr(lw, "weigh_limits", lambda *a, **k: (rows, ["LIM-condition-1"]))
    frame = SimpleNamespace(
        evidence=build_evidence(ExperimentResultPackage.model_validate(json.loads(erp_bytes())))
    )
    light = Ctx(InteractionMode.light)
    _, aside, decided = place_limits(light, *weigh(light, ENTRIES, {}, frame))
    assert aside == ["LIM-condition-1"] and decided["by"] == "agent"
    assert decided["answer"] == "weighed" and ASIDE_TABLE in decided["options"][0]["label"]
    guided = Ctx(InteractionMode.light, stage_reviews=True, answer="all")
    _, aside, decided = place_limits(guided, *weigh(guided, ENTRIES, {}, frame))
    assert aside == [] and decided["by"] == "researcher"


def test_a_limit_the_researcher_names_at_the_lock_stays_in_the_limitations():
    seen: list = []

    def ask(ctx, name, *, role, system, task, schema, check):
        seen.append(task)
        if schema is LimitWeighing:
            out = {"weights": [_weight(e["statement_id"], "no") for e in ENTRIES[1:]]}
        else:
            out = {
                "verdicts": [{"statement": w["statement"], "agree": True} for w in task["weighed"]]
            }
        return schema.model_validate(out), []

    comment = {"text": "keep LIM-condition-2 in the Limitations: the list serves later cohorts"}
    rows, aside = weigh_limits(ask, CTX, ENTRIES, {}, [], [], [comment])
    assert "LIM-condition-2" not in aside and "LIM-condition-1" in aside
    assert seen[0]["researcher_comments"] == [comment]
    assert next(r for r in rows if r["statement"] == "LIM-condition-2")["kept_by_code"]


def test_each_limit_is_tied_to_the_threat_of_the_bank_it_is_a_case_of():
    threats = [{"threat": "vt.missing-data", "name": "Missing data"}]
    first = {
        "weights": [
            _weight("LIM-condition-1", "yes", bears_on=["C1"], threat="vt.missing-data"),
            _weight("LIM-condition-2", "yes", bears_on=["C1"], threat="vt.made-up"),
            _weight("LIM-threat-confounding", "yes", bears_on=["C1"]),
            _weight("LIM-question-scope", "yes", bears_on=["C1"]),
        ]
    }
    out = LimitWeighing.model_validate(first)
    ids = [e["statement_id"] for e in ENTRIES[1:]]
    found = weigh_problems(out, ids, {"C1"}, {"vt.missing-data"})
    assert found == ["LIM-condition-2: vt.made-up is not one of the threats given"]
    rows, _ = weigh_limits(_ask(first), CTX, ENTRIES, {}, [], threats)
    by = {r["statement"]: r for r in rows}
    assert by["LIM-condition-1"]["threat"] == "vt.missing-data"
    assert by["LIM-condition-2"]["threat"] == "" and by["LIM-question-scope"]["threat"] == ""


def test_each_limit_says_how_much_it_could_move_the_result_and_the_limitations_read_it():
    from logos_writing.limit_weighing import WEIGH
    from logos_writing.prompts import CONTRACTS, SECTION
    from logos_writing.steps.contracts import limit_weights
    from logos_writing.steps.evaluate import LIMIT_PLAN

    assert '"size"' in WEIGH
    first = {
        "weights": [
            _weight("LIM-condition-1", "yes", bears_on=["C1"], size="within the interval"),
            *(_weight(e["statement_id"], "yes", bears_on=["C1"]) for e in ENTRIES[2:]),
        ]
    }
    rows, _ = weigh_limits(_ask(first), CTX, ENTRIES, {}, [], [])
    plan = {"weights": [*rows, {"statement": "LIM-x", "place": "supplement", "changes": "no"}]}
    ctx = Ctx(InteractionMode.light)
    ctx.files[("evaluate", LIMIT_PLAN)] = plan
    weights = limit_weights(ctx)
    by = {w["statement"]: w for w in weights}
    assert by["LIM-condition-1"]["size"] == "within the interval" and "LIM-x" not in by
    assert all('"limit_weights"' in p for p in (CONTRACTS, SECTION))
