"""Each doubt the dataset stage raised runs as a fork beside the main program: it is computed by
code, posted before the unseal, published after it, and it moves no seed, verdict or grade."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, content_hash
from logos_contract.handoff_dataset import Claim, Finding, Timeline

from logos_execution import handoff, programs
from logos_execution.data import doubts
from logos_execution.data.missingness import sensitivity_result
from logos_execution.data.results import program_result
from logos_execution.data.screen import candidate_exposures, near_copy_pairs
from logos_execution.data.subgroups import snapshot_order
from logos_execution.data.tables import column_facts
from logos_execution.report.claims import ceiling_notes, held_claim
from logos_execution.report.render import ASSOCIATION_NOTE, _data_doubt_lines, _found_lines
from logos_execution.report.result_package import build_package
from logos_execution.report.student import summary_lines
from logos_execution.settings import ExecutionSettings
from logos_execution.tools.interpret import (
    KINDS,
    SYSTEM_PROMPT,
    _Answer,
    _problems,
    mains,
    records_of,
    task_of,
)
from logos_execution.workspace import listing, mapping, plan_of, put
from tests.data import builders
from tests.data.builders import program, survey, survey_card
from tests.support import world

ALPHA = 0.05
MNAR_Y = {"id": "mnar:y", "column": "y", "kind": "missing_not_at_random", "reason": "r"}
MNAR_AGE = {"id": "mnar:age", "column": "age", "kind": "missing_not_at_random", "reason": "r"}
EXTREME_AGE = {
    "id": "suspicion:extreme:age",
    "column": "age",
    "kind": "extreme_values",
    "reason": "r",
    "anomaly_id": "extreme:age",
    "distance": 10.0,
}


def _suspect(column: str = "y", value: str = "999") -> dict:
    anomaly = f"code:{column}:{value}"
    return {
        "id": f"suspicion:{anomaly}",
        "column": column,
        "kind": "suspect_code",
        "reason": "r",
        "anomaly_id": anomaly,
        "value": value,
    }


def _relocked(base: world.World, requests: list[dict], findings: list[dict], ceiling=None):
    """The world with doubts in its snapshot and locked plan, hashed as the design stage does."""
    snapshot = copy.deepcopy(base.snapshot)
    snapshot["findings"] = findings
    plan = copy.deepcopy(base.plan)
    plan["hypotheses"][0]["sensitivity_requests"] = requests
    if ceiling:
        plan["robustness"]["H1"]["claim_ceiling"] = ceiling
    plan["pinned"][snapshot["id"]] = content_hash(DatasetSnapshot.model_validate(snapshot))
    spec_hash = content_hash(AnalysisPlan.model_validate(plan))
    lock = {**base.lock, "spec_hash": spec_hash, "pinned": {plan["id"]: spec_hash}}
    return replace(base, snapshot=snapshot, plan=plan, lock=lock)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = world.build(tmp_path_factory.mktemp("doubts"))
    value = float(base.frame["age"].mode()[0])
    shown = str(int(value)) if value == int(value) else repr(value)
    coded = {
        "id": f"code:age:{shown}",
        "check_id": "suspect_code",
        "category": "plausibility",
        "columns": ["age"],
    }
    far = {
        "id": "extreme:age",
        "check_id": "extreme_values",
        "category": "plausibility",
        "columns": ["age"],
    }
    doubted = _relocked(
        base,
        [MNAR_Y, MNAR_AGE, _suspect("age", shown), EXTREME_AGE],
        [coded, far],
        ceiling="association",
    )
    finished = []
    for one in (base, doubted):
        ctx, ws = world.prepared(one)
        before = copy.deepcopy(mapping(ws, "envelope"))
        world.call(ctx, ws, "request_unseal")
        finished.append(SimpleNamespace(ctx=ctx, ws=ws, before=before))
    return SimpleNamespace(base=finished[0], doubted=finished[1])


def test_one_fork_answers_the_missing_cells_and_each_other_doubt_has_its_own():
    groups = doubts.fork_groups(
        {"sensitivity_requests": [_suspect(), MNAR_Y, EXTREME_AGE, MNAR_AGE]}
    )
    assert [[r["id"] for r in g] for g in groups] == [
        ["mnar:y", "mnar:age"],
        ["suspicion:code:y:999"],
        ["suspicion:extreme:age"],
    ]


def test_a_plan_without_doubts_has_no_fork():
    assert doubts.fork_groups({"id": "H1"}) == []


def test_a_fork_moves_no_seed_and_shares_the_imputations_of_the_sensitivity_analysis(runs):
    before = programs.slots(plan_of(runs.base.ws), sensitivity=True)
    after = programs.slots(plan_of(runs.doubted.ws), sensitivity=True)
    assert [(s.entry_id, s.index) for s in after[: len(before)]] == [
        (s.entry_id, s.index) for s in before
    ]
    forks = {s.entry_id: s for s in after if s.kind == programs.DATA_DOUBT}
    assert sorted(forks) == ["H1-doubt-1", "H1-doubt-2", "H1-doubt-3"]
    analysis = next(s for s in after if s.entry_id == "H1-sensitivity")
    assert forks["H1-doubt-1"].index == analysis.index
    others = [forks["H1-doubt-2"].index, forks["H1-doubt-3"].index]
    assert min(others) >= len(before) and others[0] != others[1]


def test_a_fork_is_posted_before_the_unseal_and_the_workspace_keeps_only_its_receipt(runs):
    receipt = runs.doubted.before["H1-doubt-2"]
    assert receipt["envelope"] == "robustness" and "result_sha256" in receipt
    assert not {"estimate", "data_doubt"} & set(receipt)
    posted = mapping(runs.doubted.ws, "results")["H1-doubt-2"]
    assert "data_doubt" in posted  # the same key is there once the envelope is open


def test_the_lock_check_passes_with_the_doubts_of_a_locked_plan(runs):
    assert mapping(runs.doubted.ws, "lock_check").get("problems") in ([], None)


def test_a_fork_changes_no_verdict_flag_or_points(runs):
    def judged(run):
        kept = [v for v in listing(run.ws, "verdicts") if v["experiment_id"].endswith("-main")]
        return [(v["experiment_id"], v["verdict"], v.get("flags")) for v in kept]

    def points(run):
        return {k: g["points"] for k, g in mapping(run.ws, "grades").items()}

    assert judged(runs.doubted) == judged(runs.base)
    assert points(runs.doubted) == points(runs.base)


def test_the_replicator_recomputes_each_fork_and_finds_it_equal(runs):
    """Every fork, the one that shares the imputations of the sensitivity analysis included, is
    computed again and equals what was posted: the report says equal for each, not just names it."""
    report = mapping(runs.doubted.ws, "replicator")
    equal = {e["entry_id"]: e["equal"] for e in report["entries"]}
    forks = [
        s
        for s in programs.slots(plan_of(runs.doubted.ws), sensitivity=True)
        if s.kind == programs.DATA_DOUBT
    ]
    assert sorted(s.entry_id for s in forks) == ["H1-doubt-1", "H1-doubt-2", "H1-doubt-3"]
    assert all(equal[s.entry_id] is True for s in forks)
    posted = mapping(runs.doubted.ws, "results")
    for slot in forks:
        again = programs.compute(runs.doubted.ctx, runs.doubted.ws, slot)
        assert again == posted[slot.entry_id], slot.entry_id
    # positive control: a recomputation that differs is not equal
    changed = copy.deepcopy(posted["H1-doubt-1"])
    changed["data_doubt"]["status"] = "gap"
    assert changed != programs.compute(runs.doubted.ctx, runs.doubted.ws, forks[0])


def test_the_bundle_and_the_results_publish_every_doubt(runs):
    with world.bound_workspace(runs.doubted.ws):
        bundle = handoff.build_bundle(runs.doubted.ws)
        text = handoff.build_results_md(runs.doubted.ws)
    published = [d for d in bundle.robustness if d.get("kind") == "data_doubt_fork"]
    assert {r["id"] for d in published for r in d["requests"]} == {
        "mnar:y",
        "mnar:age",
        "suspicion:extreme:age",
        next(r["id"] for d in published for r in d["requests"] if r["kind"] == "suspect_code"),
    }
    assert "Data doubt fork for H1" in text
    with world.bound_workspace(runs.base.ws):
        plain = handoff.build_bundle(runs.base.ws)
    assert not [d for d in plain.robustness if d.get("kind") == "data_doubt_fork"]


def _doubt_entry(bundle, entry_id: str) -> dict:
    return next(
        d
        for d in bundle.robustness
        if d.get("kind") == "data_doubt_fork" and d.get("experiment_id") == entry_id
    )


def _published(run, results: dict, envelope: dict | None = None):
    """The bundle and results.md of ``run`` when the workspace holds ``results`` (and ``envelope``)
    in place of its own; the workspace is left as it was."""
    ws = run.ws
    kept = {key: copy.deepcopy(mapping(ws, key)) for key in ("results", "envelope")}
    try:
        put(ws, "results", results)
        if envelope is not None:
            put(ws, "envelope", envelope)
        with world.bound_workspace(ws):
            return handoff.build_bundle(ws), handoff.build_results_md(ws)
    finally:
        for key, value in kept.items():
            put(ws, key, value)


def test_a_fork_that_posted_no_result_is_a_gap_with_its_reason_in_the_bundle_and_the_results(runs):
    results = copy.deepcopy(mapping(runs.doubted.ws, "results"))
    del results["H1-doubt-2"]
    envelope = {
        **copy.deepcopy(mapping(runs.doubted.ws, "envelope")),
        "H1-doubt-2": {"error": "the tables are not there"},
    }
    bundle, text = _published(runs.doubted, results, envelope)
    gap = _doubt_entry(bundle, "H1-doubt-2")
    assert gap["status"] == "gap" and gap["gap"] == "the tables are not there"
    assert [r["column"] for r in gap["requests"]] == ["age"]
    assert "H1-doubt-2" in text and "gap: the tables are not there" in text
    # positive control: the forks that did post stay as they were
    assert _doubt_entry(bundle, "H1-doubt-1")["status"] != "gap"


def test_a_fork_with_no_entry_at_all_says_it_was_not_posted(runs):
    results = copy.deepcopy(mapping(runs.doubted.ws, "results"))
    del results["H1-doubt-3"]
    envelope = copy.deepcopy(mapping(runs.doubted.ws, "envelope"))
    del envelope["H1-doubt-3"]
    bundle, _ = _published(runs.doubted, results, envelope)
    assert "not posted" in _doubt_entry(bundle, "H1-doubt-3")["gap"]


def test_every_extra_program_of_the_plan_can_be_found_and_repaired_by_its_id(runs):
    plan = plan_of(runs.doubted.ws)
    for entry_id in ("H1-doubt-2", "H1-sensitivity"):
        assert programs.slot_of(plan, entry_id).entry_id == entry_id
    assert programs.slot_of(plan, "H1-main") is not None  # positive control
    assert programs.slot_of(plan, "H1-nothing") is None


def test_a_fork_that_failed_twice_is_a_gap_that_the_bundle_can_publish(runs):
    plan = plan_of(runs.doubted.ws)
    slot = programs.slot_of(plan, "H1-doubt-2")
    again = programs.failed_twice(slot, "the computation raised KeyError")
    assert again["data_doubt"]["status"] == "gap"
    results = {**mapping(runs.doubted.ws, "results"), "H1-doubt-2": again}
    bundle, text = _published(runs.doubted, results)
    assert "raised KeyError" in _doubt_entry(bundle, "H1-doubt-2")["gap"]
    assert "raised KeyError" in text
    sensitivity = programs.failed_twice(programs.slot_of(plan, "H1-sensitivity"), "x")
    assert sensitivity["sensitivity"]["status"] == "gap"


def test_the_ceiling_of_the_plan_reaches_the_verdict_and_a_plan_without_one_has_none(runs):
    main = next(
        v for v in listing(runs.doubted.ws, "verdicts") if v["experiment_id"].endswith("-main")
    )
    plain = next(
        v for v in listing(runs.base.ws, "verdicts") if v["experiment_id"].endswith("-main")
    )
    assert main["claim_ceiling"] == "association"
    assert "claim_ceiling" not in plain


def test_a_claim_above_its_ceiling_gets_a_note_and_one_within_it_none():
    assert ceiling_notes("causal", "association") == [
        "the causal claim can go only as far as an association"
    ]
    assert ceiling_notes("association", "descriptive") == [
        "the association claim can go only as far as a description"
    ]
    assert ceiling_notes("association", "association") == []
    assert ceiling_notes("causal", "causal") == []
    assert ceiling_notes("causal", None) == []


# -- the ceiling holds the claim ---------------------------------------------------------------


def test_the_claim_a_text_may_state_is_the_lower_of_the_claim_type_and_the_ceiling():
    assert held_claim("causal", "association") == "association"
    assert held_claim("association", "descriptive") == "descriptive"
    assert held_claim("causal", "descriptive") == "descriptive"
    # positive controls: a claim within its ceiling, a claim with no ceiling and a prediction stay
    assert held_claim("causal", "causal") == "causal"
    assert held_claim("association", "causal") == "association"
    assert held_claim("causal", None) == "causal"
    assert held_claim("prediction", "association") == "prediction"


def _reading_with(ws, statement: str) -> _Answer:
    """An answer that is right in every way but one: H1's first explanation says ``statement``."""
    first = {h["id"]: sorted(records_of(ws)[h["id"]])[0] for h, _ in mains(ws)}
    readings = [
        {
            "hypothesis_id": h["id"],
            "explanations": [
                {
                    "kind": kind,
                    "statement": statement
                    if (h["id"], kind) == ("H1", KINDS[0])
                    else f"A {kind.split('_')[0]} story could be behind {h['id']}.",
                    "test": f"Compare the {kind.split('_')[0]} story with the others.",
                    "refs": [first[h["id"]]],
                }
                for kind in KINDS
            ],
        }
        for h, _ in mains(ws)
    ]
    premortem = [
        {"item_id": item["id"], "status": "not_testable", "refs": []}
        for item in plan_of(ws).premortem
    ]
    return _Answer.model_validate({"readings": readings, "premortem": premortem})


def test_a_cause_word_is_sent_back_when_the_ceiling_holds_a_causal_claim_at_an_association(runs):
    said = "Remote work increases the score."
    _, held = _problems(runs.doubted.ws, _reading_with(runs.doubted.ws, said))
    assert any("may state a cause" in p and "H1" in p for p in held)
    # positive control: the same sentence stands when the ceiling lets the claim be causal
    _, free = _problems(runs.base.ws, _reading_with(runs.base.ws, said))
    assert not [p for p in free if "may state a cause" in p and "H1" in p]


def test_the_task_of_the_interpretation_names_the_held_claim_and_the_prompt_says_so(runs):
    def claims(run) -> dict[str, str]:
        return {h["hypothesis_id"]: h["claim_type"] for h in task_of(run.ws, "n")["hypotheses"]}

    assert claims(runs.doubted)["H1"] == "association"
    assert claims(runs.base)["H1"] == "causal"
    assert "ceiling" in SYSTEM_PROMPT


def _only_h1(plan: AnalysisPlan) -> AnalysisPlan:
    return plan.model_copy(update={"hypotheses": [h for h in plan.hypotheses if h["id"] == "H1"]})


def test_the_results_and_the_summary_print_the_held_claim(runs):
    def texts(run):
        with world.bound_workspace(run.ws):
            bundle = handoff.build_bundle(run.ws)
            results = handoff.build_results_md(run.ws)
        plan = _only_h1(plan_of(run.ws))
        return (
            results,
            "\n".join(_found_lines(bundle, plan)),
            "\n".join(summary_lines(bundle, plan)),
        )

    results, found, summary = texts(runs.doubted)
    assert "claim type: association (stated as causal)" in results
    assert ASSOCIATION_NOTE in found and ASSOCIATION_NOTE in summary
    assert "the causal claim can go only as far as an association" in results
    # positive control: a claim that is causal under no ceiling prints as causal and has no note
    results, found, summary = texts(runs.base)
    assert "claim type: causal" in results and "stated as" not in results
    assert ASSOCIATION_NOTE not in found and ASSOCIATION_NOTE not in summary


def test_the_package_does_not_call_a_held_claim_causal(runs):
    def kind(run) -> str:
        with world.bound_workspace(run.ws):
            package = build_package(run.ws)
        return package["protocol"]["specification"]["claim_kind"]

    assert kind(runs.doubted) == "descriptive"
    assert kind(runs.base) == "causal"


# -- what a fork computes ------------------------------------------------------------------------


def _snapshot(*findings: Finding) -> SimpleNamespace:
    return SimpleNamespace(findings=list(findings))


def _declared(column: str, code: str):
    """The survey card with ``code`` declared as a missing code of ``column``."""
    card = survey_card()
    card.variable(column).missing_values = [code]
    return card


def _body(requests, frame, *_unread, card=None, **changes):
    """What a fork finds. The request states what to look for (its code, its distance), so a
    snapshot a caller still builds is not read and is not passed on."""
    return doubts.fork_body(
        requests,
        program(),
        card or survey_card(),
        frame,
        np.ones(len(frame), dtype=bool),
        3,
        ExecutionSettings(permutation_k=1, **changes),
        None,
    )


def _main_p(frame) -> float:
    keep = np.ones(len(frame), dtype=bool)
    found = program_result(program(), survey_card(), frame, keep, seed=3, permutation_k=0)
    return found["estimate"]["p_value"]


def _coded() -> tuple:
    frame = survey(n=1500, effect=0.0, seed=7)
    arm = frame.index[frame["group"] == "b"][:40]
    frame.loc[arm, "y"] = 999.0
    return frame, _snapshot(_finding("suspect_code", ["y"], "code:y:999"))


def test_a_fork_leaves_out_the_rows_that_break_a_rule_nobody_confirmed():
    frame, _ = _coded()
    rule = {"kind": "range", "params": {"max": 900}}
    request = {"id": "rule:y", "column": "y", "kind": "unconfirmed_rule", "reason": "r"}
    body = _body([{**request, "rule": rule}], frame)
    assert _main_p(frame) < ALPHA < body["estimate"]["p_value"]
    assert body["status"] == "done" and body["rows_left_out"] == 40
    assert "y" in body["rule"]
    # a request that does not state its rule cannot be located and says so
    assert _body([request], frame)["status"] == "gap"


def test_a_result_that_a_suspect_code_makes_loses_its_effect_in_the_fork():
    frame, snapshot = _coded()
    body = _body([_suspect()], frame, snapshot)
    assert _main_p(frame) < ALPHA < body["estimate"]["p_value"]
    assert body["status"] == "done" and body["rows_left_out"] == 40
    assert body["rule"] == "y equal to 999"


def test_a_result_that_far_values_make_loses_its_effect_in_the_fork():
    frame = survey(n=1500, effect=0.0, seed=7)
    rng = np.random.default_rng(1)
    arm = frame.index[frame["group"] == "b"][:40]
    frame.loc[arm, "y"] = rng.uniform(300.0, 600.0, len(arm))
    body = _body([{**EXTREME_AGE, "column": "y"}], frame, _snapshot())
    assert _main_p(frame) < ALPHA < body["estimate"]["p_value"]
    assert body["rows_left_out"] == 40


def test_a_suspect_code_is_printed_as_the_request_states_it():
    frame = survey(n=500, seed=2)
    for text in ("12345678", "0.000123456789", "-99"):
        frame.loc[frame.index[:40], "y"] = float(text)
        body = _body([_suspect("y", text)], frame)
        assert body["rule"] == f"y equal to {text}"
        assert body["rows_left_out"] == 40  # positive control: the same rows are still found


def test_a_declared_missing_code_is_no_far_value_and_is_not_counted_as_left_out():
    frame = survey(n=1500, effect=0.0, seed=7)
    frame.loc[frame.index[:3], "y"] = 9999.0  # fewer rows than a suspect code needs
    request = {**EXTREME_AGE, "column": "y"}
    declared = _body([request], frame, _snapshot(), card=_declared("y", "9999"))
    assert declared == {
        "status": "not_needed",
        "rule": "y more than 10 robust spreads from its median",
        "rows_left_out": 0,
    }
    # positive control: without the declaration the same three rows are far values
    undeclared = _body([request], frame, _snapshot())
    assert undeclared["status"] == "done" and undeclared["rows_left_out"] == "<5"


def test_the_far_rows_of_a_column_with_a_declared_code_are_the_rows_the_check_counts():
    frame = survey(n=2000, effect=0.0, seed=7)
    rng = np.random.default_rng(5)
    age = rng.normal(50, 5, len(frame))
    age[:20] = 110.0 + rng.normal(0, 0.5, 20)
    age[1400:] = -1.0  # 30% of the rows hold the declared code
    frame["age"] = age.round(3)
    body = _body([EXTREME_AGE], frame, _snapshot(), card=_declared("age", "-1"))
    assert body["status"] == "done" and body["rows_left_out"] == 20
    # positive control: the declared code in the spread hides the 20 far rows
    assert _body([EXTREME_AGE], frame, _snapshot())["status"] == "not_needed"


def test_a_fork_with_no_doubted_row_is_not_run():
    frame = survey(n=500, seed=2)
    body = _body([_suspect()], frame, _snapshot(_finding("suspect_code", ["y"], "code:y:999")))
    assert body == {"status": "not_needed", "rule": "y equal to 999", "rows_left_out": 0}


def test_a_count_under_the_minimum_cell_is_not_shown():
    frame, snapshot = _coded()
    frame.loc[frame["y"] == 999.0, "y"] = 0.0
    frame.loc[frame.index[:3], "y"] = 999.0
    assert _body([_suspect()], frame, snapshot, min_cell=5)["rows_left_out"] == "<5"


def test_only_the_rows_the_main_program_uses_count_as_left_out():
    frame, snapshot = _coded()
    coded = frame.index[frame["y"] == 999.0]
    frame.loc[coded[:25], "group"] = None  # the main program has no exposure for these rows
    body = _body([_suspect()], frame, snapshot)
    assert body["rows_left_out"] == len(coded) - 25  # positive control: the others still count
    frame.loc[coded[25:], "group"] = None
    assert _body([_suspect()], frame, snapshot)["status"] == "not_needed"


def test_a_hidden_count_cannot_be_read_from_the_rows_the_fork_used():
    frame, snapshot = _coded()
    shown = _body([_suspect()], frame, snapshot)
    assert shown["rows_left_out"] == 40 and shown["n_used"] == len(frame) - 40
    frame.loc[frame["y"] == 999.0, "y"] = 0.0
    frame.loc[frame.index[:3], "y"] = 999.0
    hidden = _body([_suspect()], frame, snapshot, min_cell=5)
    assert hidden["rows_left_out"] == "<5" and hidden["n_used"] is None


def _separating() -> tuple:
    """A logistic program of independent rows whose covariate still separates, and a code in the
    exposure: every level but the reference holds one outcome level (``r1`` no event, ``r2`` only
    events), so leaving their rows out leaves the covariate one level, and only the merge of the
    two rare levels gives a fit."""
    rng = np.random.default_rng(5)
    n = 400
    event = np.where(rng.random(n) < 0.5, "Yes", "No")
    site = np.array(["a"] * n, dtype=object)
    site[:6], event[:6] = "r1", "No"
    site[6:12], event[6:12] = "r2", "Yes"
    frame = pd.DataFrame({"x": rng.normal(size=n).round(3), "event": event, "site": site})
    frame.loc[frame.index[200:230], "x"] = 999.0
    card = builders.card(
        builders.variable("x", 0, "scale"),
        builders.variable("event", 1, "nominal", ("No", "Yes")),
        builders.variable("site", 2, "nominal", ("a", "r1", "r2")),
    )
    made = builders.program(
        family="logistic_regression",
        outcome=["event"],
        exposure=["x"],
        covariates=["site"],
        reference_level=None,
        event_level="Yes",
    )
    return frame, card, made


def test_a_fork_publishes_the_merge_of_rare_levels_it_ran_on():
    frame, card, made = _separating()

    def run(merge):
        return doubts.fork_body(
            [_suspect("x")],
            made,
            card,
            frame,
            np.ones(len(frame), dtype=bool),
            3,
            ExecutionSettings(permutation_k=1),
            merge,
        )

    merged = run(10)
    assert merged["separation_merged"] == ["site"] and merged["fallback"] is None
    assert merged["status"] == "done" and merged["estimate"] is not None
    # positive control: without the merge the plan registered the same fit separates
    alone = run(None)
    assert alone["status"] == "gap" and alone["gap"] == "separation"
    assert "separation_merged" not in alone


def test_a_fork_publishes_the_fallback_family_it_used(monkeypatch):
    frame, snapshot = _coded()
    found = {
        "estimate": {"value": 0.1, "ci_low": 0.0, "ci_high": 0.2, "p_value": 0.3},
        "n_used": 1460,
        "permutation_p": 0.2,
        "fallback": "linear_regression",
    }
    monkeypatch.setattr(doubts, "program_result", lambda *a, **k: found)
    assert _body([_suspect()], frame, snapshot)["fallback"] == "linear_regression"


def test_the_report_names_the_fallback_and_the_merge_of_a_fork():
    done = {
        "hypothesis_id": "H1",
        "experiment_id": "H1-doubt-1",
        "requests": [{"column": "y"}],
        "status": "done",
        "rule": "y equal to 999",
        "rows_left_out": 40,
        "n_used": 1460,
        "estimate": {"value": 0.01, "ci_low": -0.1, "ci_high": 0.12, "p_value": 0.8},
        "fallback": "linear_regression",
        "separation_merged": ["site"],
    }
    text = "\n".join(_data_doubt_lines(done))
    assert "fallback family linear_regression" in text and "rare levels of site merged" in text
    plain = "\n".join(_data_doubt_lines({**done, "fallback": None, "separation_merged": []}))
    assert "fallback" not in plain and "merged" not in plain


def test_a_doubt_that_cannot_be_located_is_a_gap_with_its_reason():
    frame = survey(n=200, seed=2)
    assert _body([_suspect("gone")], frame)["status"] == "gap"
    no_code = _body([{**_suspect(), "value": None}], frame)
    assert no_code == {"status": "gap", "gap": "the request does not state the suspect code of y"}
    no_distance = _body([{**EXTREME_AGE, "distance": None}], frame)
    assert no_distance["status"] == "gap" and "does not state the distance" in no_distance["gap"]
    assert _body([_suspect()], frame)["status"] == "not_needed"  # positive control: it is located


def test_the_missing_cell_fork_runs_below_the_share_of_the_sensitivity_analysis():
    frame = survey(n=1000, seed=4)
    frame.loc[frame.index[:20], "y"] = np.nan  # 2% of the rows
    keep = np.ones(len(frame), dtype=bool)
    gated = sensitivity_result(
        program(),
        survey_card(),
        frame,
        keep,
        3,
        share_at=0.05,
        imputations=2,
        deltas=[0.5],
        min_cell=5,
    )
    assert gated["status"] == "not_needed"
    body = _body(
        [MNAR_Y, MNAR_AGE],
        frame,
        _snapshot(),
        sensitivity_imputations=2,
        sensitivity_deltas=[0.5],
    )
    assert body["status"] == "done"
    assert body["shifted_column"] == "y" and body["not_shifted"] == ["age"]


def test_the_report_says_what_a_fork_found_and_what_it_could_not_shift():
    head = {
        "hypothesis_id": "H1",
        "experiment_id": "H1-doubt-1",
        "requests": [{"column": "y"}],
    }
    done = {
        **head,
        "status": "done",
        "rule": "y equal to 999",
        "rows_left_out": 40,
        "n_used": 1460,
        "estimate": {"value": 0.01, "ci_low": -0.1, "ci_high": 0.12, "p_value": 0.8},
    }
    text = "\n".join(_data_doubt_lines(done))
    assert "without the rows with y equal to 999" in text
    assert "The verdict stays that of the main program" in text
    skipped = {**head, "status": "not_needed", "rule": "y equal to 999", "rows_left_out": 0}
    assert "so it was not run" in "\n".join(_data_doubt_lines(skipped))
    failed = {**head, "status": "gap", "gap": "no such column"}
    assert "gap: no such column" in "\n".join(_data_doubt_lines(failed))
    shifted = {
        **head,
        "status": "gap",
        "gap": "x",
        "shifted_column": "y",
        "not_shifted": ["age"],
    }
    assert "under missing at random only" in "\n".join(_data_doubt_lines(shifted))


# -- what the run reads from the snapshot --------------------------------------------------------


def _finding(kind: str, columns: list[str], fid: str = "f1", text: str = "") -> Finding:
    return Finding(id=fid, check_id=kind, category="plausibility", columns=columns, text=text)


def test_a_finding_is_read_with_its_check_as_the_kind_and_its_own_sentence():
    found = _finding("near_copy", ["a", "b"], text="they move together")
    assert column_facts(_snapshot(found)) == [
        {"id": "f1", "kind": "near_copy", "columns": ["a", "b"], "text": "they move together"}
    ]


def test_a_snapshot_without_findings_has_no_column_facts():
    snapshot = _snapshot()
    assert column_facts(snapshot) == []
    assert near_copy_pairs(snapshot) == set()


def test_a_near_copy_is_found_in_the_findings():
    assert near_copy_pairs(_snapshot(_finding("near_copy", ["a", "b"]))) == {frozenset({"a", "b"})}


def _timeline(status: str, source: str = "codebook") -> Timeline:
    claim = Claim(value="after", source=source, status=status)
    return Timeline(tiers=["before", "concurrent", "after"], columns={"age": claim})


def test_the_order_of_a_column_keeps_whether_its_tier_is_confirmed_or_proposed():
    confirmed = SimpleNamespace(timeline=_timeline("confirmed"), dictionary=[])
    proposed = SimpleNamespace(timeline=_timeline("proposed", "model"), dictionary=[])
    assert snapshot_order(confirmed) == {"age": ("after", "confirmed")}
    assert snapshot_order(proposed) == {"age": ("after", "proposed")}


def test_a_snapshot_without_a_timeline_places_no_column_in_time():
    old = SimpleNamespace(timeline=None, dictionary=[{"column": "age", "time_axis": "after"}])
    assert snapshot_order(old) == {}


def test_the_screen_drops_a_column_a_confirmed_or_a_proposed_tier_puts_after_the_outcome():
    frame = survey(n=200, seed=3)
    rows = [{"column": c, "type": "numeric"} for c in frame.columns]

    def exposures(timeline: Timeline | None) -> set[str]:
        snapshot = SimpleNamespace(dictionary=rows, timeline=timeline, findings=[])
        return set(candidate_exposures(snapshot, frame, ["y"], None))

    assert "age" not in exposures(_timeline("confirmed", "codebook"))
    assert "age" not in exposures(_timeline("proposed", "model"))
    # positive control: no claim on the column keeps it a possible exposure
    assert "age" in exposures(None)
