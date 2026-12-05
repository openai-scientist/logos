"""The experiment result package: built from the plan, the lock, the snapshot, the bundle and the
run record; every value comes from a record or is named in the missing items."""

import hashlib
import json
from pathlib import Path
from typing import Any

import logos_recompute.core as recompute_core
import pytest
from logos_contract import StageModelUse
from logos_contract.artifacts import ExperimentResultPackage, ValueLabel, check_result_package
from logos_contract.handoff import (
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    Lock,
    content_hash,
)
from logos_contract.handoff_dataset import Finding
from logos_engine.harness import Actor, bound_workspace

from logos_execution import handoff, names
from logos_execution.report.result_package import build_package, result_package
from logos_execution.table_one import describe_exposure_groups
from logos_execution.workspace import cards_of, lock_of, mapping, plan_of, snapshot_of
from tests.support import world


def leaves(value: Any):
    if isinstance(value, dict):
        for inner in value.values():
            yield from leaves(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from leaves(inner)
    else:
        yield value


def rows_in(body: Any, values: set[float]) -> list[float]:
    """The values of a data column that appear as a number of the package."""
    return sorted(v for v in leaves(body) if isinstance(v, float) and v in values)


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("package")))
    world.call(ctx, ws, "request_unseal")
    return ctx, ws


def parts(ws) -> tuple[AnalysisPlan, Lock, DatasetSnapshot, EvidenceBundle, dict[str, Any]]:
    return (
        plan_of(ws),
        lock_of(ws),
        snapshot_of(ws),
        handoff.build_bundle(ws),
        mapping(ws, "run_record"),
    )


def built(ws, **over: Any) -> ExperimentResultPackage:
    plan, lock, snapshot, bundle, record = parts(ws)
    found = {"plan": plan, "lock": lock, "snapshot": snapshot, "bundle": bundle, "record": record}
    found.update(over)
    package = result_package(
        found["plan"],
        found["lock"],
        found["snapshot"],
        found["bundle"],
        found["record"],
        hypothesis_set=found.get("hypothesis_set"),
        literature=found.get("literature"),
    )
    assert package is not None
    return package


def test_the_package_passes_the_contract_check_and_keeps_the_schema_name(done):
    _, ws = done
    body = build_package(ws)
    assert body is not None and body["schema"] == "platform.experiment_result/v1"
    package = ExperimentResultPackage.model_validate(body)
    assert check_result_package(package) == []
    assert package.status == "partial"
    assert [g.gate_id for g in package.quality.gates] == [f"QG{i:02d}" for i in range(1, 11)]
    # what the paper's editor needs of the protocol: the tuning and the preprocessing
    spec = body["protocol"]["specification"]
    # the filters the programs ran are listed; none of them, and no transform, learns from rows
    assert spec["tuning"] == "none"
    assert {s["fitted_on"] for s in spec["preprocessing"]} <= {"no value is learned from the rows"}
    # the split counts agree with its parts: exploration rows first, confirmation rows after
    snapshot = parts(ws)[2]
    counted = {"exploration": 328, "confirmation": 321, "reserve": 0}
    split_of = {**snapshot.split, "parts": counted}
    drawn = built(ws, snapshot=snapshot.model_copy(update={"split": split_of}))
    split = drawn.design.randomization.splits[0]
    assert (split.n_train, split.n_test, split.facts) == (328, 321, counted)
    # the objectives follow the claim kind the plan holds
    assert (spec["claim_kind"], spec["classification"]["objectives"]) == (
        "causal",
        ["causal_effect"],
    )
    plan = parts(ws)[0]
    associated = [{**h, "claim_type": "association"} for h in plan.hypotheses]
    kept = built(ws, plan=plan.model_copy(update={"hypotheses": associated}))
    spec = kept.protocol.specification
    assert (spec.claim_kind, spec.classification.objectives) == ("association", ["comparison"])


@pytest.mark.parametrize("meaning", [None, "Final exam score on a 0-20 scale."])
def test_the_outcome_is_defined_from_the_dictionary_or_named_as_missing(done, meaning):
    _, ws = done
    plan, _, snapshot, _, _ = parts(ws)
    column = plan.hypotheses[0]["program"]["outcome"]
    column = column[0] if isinstance(column, list) else column
    dictionary = [
        {**d, "meaning": meaning} if d.get("column") == column else d for d in snapshot.dictionary
    ]
    package = built(ws, snapshot=snapshot.model_copy(update={"dictionary": dictionary}))
    spec = package.protocol.specification.model_dump()
    lacks = [m.item for m in package.quality.validation.missing_items]
    if meaning is None:
        assert "outcome" not in spec and f"meaning of {column}" in lacks
    else:
        assert spec["outcome"]["source_columns"] == [column]
        assert f"meaning of {column}" not in lacks


@pytest.mark.parametrize(("bounds_shown", "learned"), [(True, False), (False, True)])
def test_a_reverse_is_preprocessing_only_when_the_card_shows_no_bounds(done, bounds_shown, learned):
    ctx, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    hypothesis = plan.hypotheses[0]
    card = cards_of(ctx, ws)[hypothesis["id"]]
    variable = next(v for v in card.variables if v.type == "numeric" and v.summary.min is not None)
    scale = [ValueLabel(value=str(code)) for code in range(1, 6)]
    declared = variable.model_copy(
        update={
            "values": scale if bounds_shown else [],
            "values_source": "codebook" if bounds_shown else None,
        }
    )
    swapped = [declared if v.name == variable.name else v for v in card.variables]
    card = card.model_copy(update={"variables": swapped})
    program = dict(hypothesis["program"])
    program["transforms"] = [
        *(program.get("transforms") or []),
        {"kind": "reverse", "variables": [variable.name]},
    ]
    hypotheses = [{**hypothesis, "program": program}, *plan.hypotheses[1:]]
    package = result_package(
        plan.model_copy(update={"hypotheses": hypotheses}),
        lock,
        snapshot,
        bundle,
        record,
        cards={hypothesis["id"]: card},
    )
    assert package is not None
    steps = package.protocol.specification.model_dump()["preprocessing"]
    assert any(f"reverse of {variable.name}" in s["step"] for s in steps) is learned


@pytest.mark.parametrize("stated", [None, "CC BY 4.0"])
def test_the_package_gives_the_release_not_the_upload_id_and_never_a_null_citation(done, stated):
    _, ws = done
    snapshot = snapshot_of(ws)
    states = {k: "confirmed" for k in ("licence", "citation", "release")} if stated else {}
    sources = [
        {
            **s,
            "licence": stated,
            "citation": stated,
            "release": stated,
            "dataset_version_id": "upload-1",
            "data_kind": "published",
            "states": states,
        }
        for s in snapshot.sources
    ]
    package = built(ws, snapshot=snapshot.model_copy(update={"sources": sources}))
    kept = package.provenance.data
    assert kept
    said = stated or "not established"  # a stated value in every case, never null
    assert all((d.license, d.citation, d.version) == (said,) * 3 for d in kept)
    assert all(d.upload_id == "upload-1" and d.data_kind == "published" for d in kept)
    state = "confirmed" if stated else "unknown"
    assert all((d.states["license"], d.states["version"]) == (state, state) for d in kept)
    shown = [d.model_dump(mode="json") for d in kept]
    assert "not provided" not in set(leaves(shown))
    # positive control: the scan sees the placeholder when one is there
    shown[0]["license"] = "not provided"
    assert "not provided" in set(leaves(shown))


def gate_of(package: ExperimentResultPackage, gate_id: str):
    return next(g for g in package.quality.gates if g.gate_id == gate_id)


@pytest.mark.parametrize(
    ("state", "value", "status"),
    [
        ("unknown", None, "failed"),
        ("proposed", "a proposal", "pending"),
        ("none_by_nature", None, "passed"),
        ("confirmed", "the value", "passed"),
    ],
)
def test_the_provenance_gate_follows_the_state_of_each_field_of_the_source(
    done, state, value, status
):
    _, ws = done
    snapshot = snapshot_of(ws)
    fields = ("licence", "citation", "source_url")
    sources = [
        {**s, **{k: value for k in fields}, **{f"{k}_state": state for k in fields}}
        for s in snapshot.sources
    ]
    package = built(ws, snapshot=snapshot.model_copy(update={"sources": sources}))
    assert gate_of(package, "QG02").status == status


def test_the_provenance_gate_reads_the_states_the_dataset_stage_records(done):
    _, ws = done
    snapshot = snapshot_of(ws)
    fields = ("licence", "citation", "source_url")
    states = {k: "confirmed" for k in fields} | {"citation": "proposed"}
    sources = [
        {**s, **{k: "a value" for k in fields}, "data_kind": "published", "states": states}
        for s in snapshot.sources
    ]
    package = built(ws, snapshot=snapshot.model_copy(update={"sources": sources}))
    assert gate_of(package, "QG02").status == "pending"


def test_a_fork_that_crosses_zero_or_a_second_path_that_differs_fails_its_gate(done):
    _, ws = done
    plan, _, _, bundle, _ = parts(ws)

    def moved(low: float, high: float) -> ExperimentResultPackage:
        confirmatory = [
            {**r, "estimate": {**r["estimate"], "value": 5.0, "ci_low": 4.0, "ci_high": 6.0}}
            if r.get("estimate")
            else r
            for r in bundle.confirmatory_results
        ]
        forks = [
            {**e, "estimate": {**e["estimate"], "value": 5.0, "ci_low": low, "ci_high": high}}
            if e.get("kind") == "fork" and e.get("estimate")
            else e
            for e in bundle.robustness
        ]
        return built(
            ws,
            bundle=bundle.model_copy(
                update={"confirmatory_results": confirmatory, "robustness": forks}
            ),
        )

    crossed = moved(-1.0, 6.0)
    warned = {f.flag_id.removesuffix("-fork_crosses_zero") for f in crossed.results.flags}
    warned = {h for h in warned if h in {v.hypothesis_id for v in crossed.results.verdicts}}
    assert warned
    # the warning sits on its hypothesis; the claim is lowered by the assessment (see
    # test_claim_assessment), and no package gate fails
    assert gate_of(crossed, "QG07").status == "passed"
    clear = moved(4.5, 5.5)
    assert not [f for f in clear.results.flags if f.flag_id.endswith("-fork_crosses_zero")]
    confirmatory = {h["id"] for h in plan.hypotheses if h.get("label") == "confirmatory"}
    for second, failed in (
        ({"status": "differs", "reason": "x"}, True),
        ({"status": "equal"}, False),
    ):
        results = [
            {**r, "second_path": second} if r.get("hypothesis_id") in confirmatory else r
            for r in bundle.confirmatory_results
        ]
        held = built(ws, bundle=bundle.model_copy(update={"confirmatory_results": results}))
        assert ("second computation" in gate_of(held, "QG08").rationale) is failed


def test_an_empty_deviation_record_passes_and_a_finding_about_one_result_fails_no_gate(done):
    _, ws = done
    _, _, _, bundle, _ = parts(ws)
    assert not bundle.deviation_log
    assert gate_of(built(ws), "QG05").status == "passed"
    unread = bundle.model_copy(update={"deviation_log": [{"kind": "next_step"}]})
    assert gate_of(built(ws, bundle=unread), "QG05").status == "pending"

    def flagged(flag: str) -> ExperimentResultPackage:
        verdicts = [
            {**v, "flags": [*(v.get("flags") or []), flag]}
            if v.get("experiment_id") == "H1-main"
            else v
            for v in bundle.verdicts
        ]
        return built(ws, bundle=bundle.model_copy(update={"verdicts": verdicts}))

    for warning in (
        "adjustment_dependent",
        "not_robust",
        "bad_diagnostic",
        "negative_control_associated",
        "adjustment_flips",
    ):
        shown = flagged(warning)
        assert f"H1-{warning}" in [f.flag_id for f in shown.results.flags]
        assert gate_of(shown, "QG07").status == "passed"
    # the gate says whether a robustness fork was computed; with none it stays pending
    bare = bundle.model_copy(update={"robustness": []})
    assert gate_of(built(ws, bundle=bare), "QG07").status == "pending"


@pytest.mark.parametrize("method", ["cluster_cr1", None])
def test_a_fork_carries_its_own_standard_error_method(done, method):
    _, ws = done
    _, _, _, bundle, _ = parts(ws)
    forks = [
        {**e, "se_method": method} if e.get("kind") == "fork" else e for e in bundle.robustness
    ]
    package = built(ws, bundle=bundle.model_copy(update={"robustness": forks}))
    labels = [c.method for c in package.results.comparisons if c.role == "robustness"]
    assert labels
    assert all(("cluster_cr1" in m) is (method is not None) for m in labels)
    assert all(("standard errors not recorded" in m) is (method is None) for m in labels)


@pytest.mark.parametrize(
    ("second_path", "level"),
    [
        ({"status": "not_run", "reason": "no second computation"}, "E2"),
        ({"status": "differs", "reason": "another number"}, "E2"),
        ({"status": "equal"}, "E3"),
    ],
)
def test_a_result_computed_once_never_gets_the_highest_assurance_target(done, second_path, level):
    _, ws = done
    plan, _, _, bundle, _ = parts(ws)
    confirmatory = {h["id"] for h in plan.hypotheses if h.get("label") == "confirmatory"}
    assert confirmatory
    results = [
        {**r, "second_path": second_path} if r.get("hypothesis_id") in confirmatory else r
        for r in bundle.confirmatory_results
    ]
    package = built(ws, bundle=bundle.model_copy(update={"confirmatory_results": results}))
    # the plan holds a confirmatory hypothesis: it aimed for E3, and reached what the paths show
    assert package.protocol.specification.assurance_target == "E3"
    assert package.quality.assurance.target == "E3"
    assert package.quality.assurance.achieved == level
    lacks = [m.item for m in package.quality.validation.missing_items]
    assert "assurance level achieved" not in lacks
    # no estimate computed at all: the lowest level reached
    bare = [{**r, "estimate": None} for r in bundle.confirmatory_results]
    none = built(ws, bundle=bundle.model_copy(update={"confirmatory_results": bare}))
    assert none.quality.assurance.achieved == "E1"
    # an exploratory-only plan aims for E1, and its estimates never count as confirmatory
    exploratory = [{**h, "label": "exploratory"} for h in plan.hypotheses]
    solo = built(ws, plan=plan.model_copy(update={"hypotheses": exploratory}), bundle=bundle)
    assert (solo.quality.assurance.target, solo.quality.assurance.achieved) == ("E1", "E1")


def test_the_specification_carries_the_inputs_and_the_outcome_ends_from_the_records(done):
    _, ws = done
    plan, _, snapshot, _, _ = parts(ws)
    lead = plan.hypotheses[0]
    outcome = lead["program"]["outcome"]
    outcome = outcome[0] if isinstance(outcome, list) else outcome
    ends = Finding(
        id=f"screen:floor_ceiling:{outcome}:zero_share",
        check_id="floor_ceiling",
        category="plausibility",
        columns=[outcome],
        counts={"n_rows": 649, "n_zero": 15},
        statistic={"name": "zero_share", "value": 0.023},
    )
    other = ends.model_copy(
        update={
            "id": "screen:floor_ceiling:other",
            "columns": ["other"],
            "statistic": ends.statistic.model_copy(update={"value": 0.5}),
        }
    )
    found = [*snapshot.findings, ends, other]
    package = built(ws, snapshot=snapshot.model_copy(update={"findings": found}))
    spec = package.protocol.specification
    groups = {g.group_id: g for g in spec.inputs}
    assert groups
    assert all(g.columns == len(g.column_names) for g in groups.values())
    assert all(t.inputs and set(t.inputs) <= set(groups) for t in spec.treatments)
    assert all(m.unit != "linear_coefficient" for m in spec.metrics)
    cited = [a.reference for a in spec.analyses if a.reference]
    assert cited
    zeros = [d for d in package.results.descriptives if d.descriptive_id.endswith("zero_share")]
    assert zeros
    assert all((d.value, d.n, d.unit) == (0.023, 649, "share") for d in zeros)
    assert {d.analysis_id for d in zeros} <= {f"{h['id']}-analysis" for h in plan.hypotheses}
    assert check_result_package(package) == []
    # an outcome a transform made of a column is matched through the column it reads
    source = Finding(
        id="screen:floor_ceiling:source",
        check_id="floor_ceiling",
        category="plausibility",
        columns=["source_col"],
        counts={"n_rows": 649, "n_at_end": 15},
        statistic={"name": "floor_share", "value": 0.023},
    )
    renamed = [
        {
            **h,
            "program": {
                **h["program"],
                "outcome": ["source_col_score"],
                "transforms": [
                    {"into": "source_col_score", "kind": "scale_mean", "variables": ["source_col"]}
                ],
            },
        }
        for h in plan.hypotheses
    ]
    range_check = {
        "id": "range:source_col",
        "kind": "range",
        "columns": ["source_col"],
        "params": {"min": 7, "max": 20},
        "source_mark": "researcher",
    }

    def floors_of(checks):
        snap = snapshot.model_copy(
            update={"findings": [*snapshot.findings, source], "data_checks": checks}
        )
        package = built(ws, plan=plan.model_copy(update={"hypotheses": renamed}), snapshot=snap)
        return [d for d in package.results.descriptives if d.descriptive_id.endswith("floor_share")]

    documented, observed = floors_of([range_check]), floors_of([])
    assert documented and observed
    assert all((d.value, d.n) == (0.023, 649) for d in [*documented, *observed])
    # the number is the documented end of the scale, never a value of the rows (S3)
    assert all("7" in d.label for d in documented)
    assert not any("7" in d.label for d in observed)
    # a range the model proposed and the researcher did not confirm names no end
    proposed = floors_of([{**range_check, "source_mark": "model"}])
    assert not any("7" in d.label for d in proposed)


def test_the_verdict_of_each_hypothesis_is_the_one_the_bundle_judged(done):
    _, ws = done
    bundle = handoff.build_bundle(ws)
    package = built(ws)
    judged = {v["hypothesis_id"]: v["verdict"] for v in bundle.verdicts if v["gate"] != "none"}
    said = {v.hypothesis_id: v.verdict for v in package.results.verdicts}
    assert set(said) == {"H1", "H2"}
    for hid, verdict in said.items():
        assert verdict == (judged[hid] if judged[hid] != "inconclusive" else "not_shown")
    assert all(v.reason for v in package.results.verdicts)


def test_each_comparison_carries_what_a_checker_needs_to_compute_its_estimate_again(done):
    ctx, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    package = built(ws)
    assert check_result_package(package) == []
    found = {c.comparison_id: c.model_dump(mode="json") for c in package.results.comparisons}
    locked = {p["experiment_id"]: p for p in bundle.replication_package["programs"]}
    assert set(found) <= set(locked)
    # the confirmatory linear regression: the locked program copied, how each column entered
    main, program = found["H1-main"], locked["H1-main"]["program"]
    assert program["family"] == "linear_regression"
    copied = ("family", "method_version", "outcome", "exposure", "reference_level", "covariates")
    assert {k: main["program"].get(k) for k in copied} == {k: program.get(k) for k in copied}
    assert main["program"]["program_sha256"] == locked["H1-main"]["program_sha256"]
    assert main["program"]["computation_sha256"] == locked["H1-main"]["computation_sha256"]
    assert main["covariates"] == program["covariates"] == ["age"]
    assert main["design"] == [
        {"role": "exposure", "variable": "group", "entry": "indicators", "levels": ["b"],
         "reference": "a"},
        {"role": "covariate", "variable": "age", "entry": "numeric", "levels": [],
         "reference": None},
    ]  # fmt: skip
    # a family that fits no design states none; every comparison names its covariates
    assert "design" not in found["H2-main"]
    assert all(c["covariates"] == locked[i]["program"]["covariates"] for i, c in found.items())

    # a fork with its own adjustment set, and a transform that learns a value and one that does not
    def changed(program: dict[str, Any]) -> dict[str, Any]:
        return {
            **program,
            "covariates": ["age", "extra"],
            "method_version": 6,
            "transforms": [
                {"kind": "log", "variables": ["age"], "levels": [], "into": None},
                {"kind": "zscore", "variables": ["extra"], "levels": [], "into": None},
            ],
        }

    programs = [
        {**p, "program": changed(p["program"])} if p["experiment_id"] == "H1-fork-1" else p
        for p in bundle.replication_package["programs"]
    ]
    wide = bundle.model_copy(
        update={"replication_package": {**bundle.replication_package, "programs": programs}}
    )
    fork = {c.comparison_id: c for c in built(ws, bundle=wide).results.comparisons}["H1-fork-1"]
    assert fork.covariates == ["age", "extra"]
    assert fork.program.method_version == 6
    assert [(t.kind, t.learns) for t in fork.program.transforms] == [
        ("log", False),
        ("zscore", True),
    ]

    # a rival of the researcher and a request in the ledger reach the package, nothing filtered
    rivals = [
        {"kind": "confounder", "statement": "the researcher's own words", "by": "researcher",
         "columns": ["age"], "handled": True, "settled_by": "age is adjusted for"},
        {"kind": "selection", "statement": "who stayed in the sample", "columns": [],
         "handled": False},
    ]  # fmt: skip
    hypotheses = [{**plan.hypotheses[0], "rivals": rivals}, *plan.hypotheses[1:]]
    asked = {"id": "open_question:q#1", "kind": "open_question", "subject": "open_question:q",
             "value": None, "source": "researcher", "state": "none", "by": "researcher",
             "quote": "check the second school too"}  # fmt: skip
    spec = built(
        ws,
        plan=plan.model_copy(update={"hypotheses": hypotheses}),
        bundle=bundle.model_copy(update={"ledger": [asked]}),
    ).protocol.specification
    stated = {r.statement: r.model_dump(mode="json") for r in spec.hypotheses[0].rivals}
    assert stated["the researcher's own words"] == {
        "kind": "confounder", "statement": "the researcher's own words", "by": "researcher",
        "columns": ["age"], "handled": True, "settled_by": "age is adjusted for",
    }  # fmt: skip
    assert stated["who stayed in the sample"]["handled"] is False
    assert [(r.id, r.quote) for r in spec.researcher_requests] == [
        ("open_question:q#1", "check the second school too")
    ]
    assert spec.merge_rule is None


def test_a_merged_level_is_stated_by_its_rule_and_its_card_label_and_names_no_member(done):
    from logos_contract.artifacts.dataset import ValueLabel

    ctx, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    cards = {h: card.model_copy(deep=True) for h, card in cards_of(ctx, ws).items()}
    label = "<2 levels below min_cell>"
    cards["H1"].variable("group").values.append(ValueLabel(value=label, count=None))
    package = result_package(plan, lock, snapshot, bundle, record, cards=cards)
    rule = package.protocol.specification.merge_rule.model_dump(mode="json")
    assert rule == {
        "rule": "levels_below_min_cell_merged",
        "min_cell": cards["H1"].min_cell,
        "columns": [{"hypothesis_id": "H1", "variable": "group", "label": label}],
    }
    # positive control: a card that merged nothing states no rule
    plain = result_package(plan, lock, snapshot, bundle, record, cards=cards_of(ctx, ws))
    assert plain.protocol.specification.merge_rule is None


def test_no_data_row_is_in_the_package(done):
    _, ws = done
    values = {float(v) for v in world.make_frame()["y"].tolist()}
    body = build_package(ws)
    # the forecast scores are probabilities and squared gaps to a verdict, never a row: a score
    # of 0.25 can equal a value of the column by chance
    body["results"].pop("forecast_scores")
    # a percentile of a group of at least twice min_cell rows is released by the firewall's
    # statistics rule and can be a row's value (the median of an odd count): the percentile
    # cells of Table 1 and of the outcome figure are the one place a value may coincide
    cut = ("p5", "p25", "median", "p75", "p95")
    body["results"]["descriptives"] = [
        d
        for d in body["results"]["descriptives"]
        if d["descriptive_id"].rsplit("-", 1)[-1] not in cut
    ]
    for figure in body["figures"]:
        for row in figure["rows"]:
            for field in ("q05", "q25", "median", "q75", "q95"):
                row.pop(field, None)
    assert rows_in(body, values) == []
    # positive control: the scan sees a row value when one is there
    body["results"]["comparisons"][0]["note"] = None
    body["figures"].append({"rows": [{"y": next(iter(values))}]})
    assert rows_in(body, values) == [next(iter(values))]


def test_the_package_text_holds_no_key_of_a_model_entry(done, monkeypatch):
    ctx, ws = done
    planted = "sk-planted-0123456789"
    entry = {"stage_key": "dataset", "role": "stage", "provider": "p", "model": "m-a"}
    given = {**entry, "api_key": planted, "base_url": "https://gateway.invalid"}
    used = [StageModelUse.model_validate(given)]
    monkeypatch.setattr(
        ctx.request, "inputs", ctx.request.inputs.model_copy(update={"stage_models": used})
    )
    assert planted not in json.dumps(build_package(ws))
    # positive control: the same scan finds the planted string when it is in a model entry
    leaked = [StageModelUse.model_validate({**entry, "model": planted})]
    monkeypatch.setattr(
        ctx.request, "inputs", ctx.request.inputs.model_copy(update={"stage_models": leaked})
    )
    assert planted in json.dumps(build_package(ws))


def test_a_failed_run_is_a_failure_with_its_reason(done):
    _, ws = done
    record = mapping(ws, "run_record")
    runs = [
        {**r, "status": "failed", "status_reason": "the computation raised ValueError"}
        if r["run_id"] == "H2-fork-1"
        else r
        for r in record["runs"]
    ]
    attempts = [
        {**a, "exit_reason": "timeout"} if a["run_id"] == "H2-fork-1" else a
        for a in record["attempts"]
    ]
    package = built(ws, record={**record, "runs": runs, "attempts": attempts})
    (failure,) = [f for f in package.results.failures if f.run_id == "H2-fork-1"]
    assert failure.category == "timeout" and failure.detail.startswith("the computation raised")
    assert check_result_package(package) == []


def test_a_fork_that_was_not_computed_is_a_failure_and_no_comparison(done):
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    forks = [e for e in bundle.robustness if e.get("kind") == "fork"]
    assert forks
    target = forks[0]["experiment_id"]
    changed = [
        {**e, "estimate": None, "not_computed": "no rows left"}
        if e.get("experiment_id") == target and e.get("kind") == "fork"
        else e
        for e in bundle.robustness
    ]
    package = built(ws, bundle=bundle.model_copy(update={"robustness": changed}))
    (failure,) = [f for f in package.results.failures if f.run_id == target]
    assert failure.category == "data" and failure.detail == "no rows left"
    assert target not in {c.comparison_id for c in package.results.comparisons}
    assert check_result_package(package) == []


SESOI_STATES = {
    "stated": ({"sesoi_state": "stated"}, "stated"),
    "asked_none": ({"sesoi": None, "sesoi_state": "asked_none"}, "asked_none"),
    "an_older_plan": ({"sesoi": None}, None),
}


@pytest.mark.parametrize("rule, state", SESOI_STATES.values(), ids=SESOI_STATES.keys())
def test_each_analysis_carries_how_the_researcher_answered_the_margin_question(done, rule, state):
    _, ws = done
    plan = plan_of(ws)
    changed = [{**h, "decision_rule": {**h["decision_rule"], **rule}} for h in plan.hypotheses]
    package = built(ws, plan=plan.model_copy(update={"hypotheses": changed}))
    body = package.model_dump(mode="json")
    analyses = body["protocol"]["specification"]["analyses"]
    assert {a["sesoi_state"] for a in analyses if a["analysis_id"].endswith("-analysis")} == {state}
    assert check_result_package(package) == []


def test_a_column_of_personal_data_marks_the_data_as_personal(done):
    _, ws = done
    snapshot = snapshot_of(ws)
    pii = Finding(
        id="possible_pii:contact",
        check_id="possible_pii",
        category="conformance",
        columns=["contact"],
    )
    flagged = snapshot.model_copy(update={"findings": [*snapshot.findings, pii]})
    assert not any(d.personal_data for d in built(ws).provenance.data)
    assert any(d.personal_data for d in built(ws, snapshot=flagged).provenance.data)
    sensitive = snapshot.model_copy(update={"sensitive_columns": {"sex": "sex_gender"}})
    assert any(d.personal_data for d in built(ws, snapshot=sensitive).provenance.data)


def test_the_package_agrees_with_the_bundle_on_the_flow_figure_and_the_control(done):
    _, ws = done
    package = built(ws)
    flow = [f for f in package.figures if f.model_extra.get("chart_key") == "flow_diagram"]
    assert flow
    assert "R13.1" in {i.item for i in package.quality.strobe.covered}
    plan, lock, snapshot, bundle, record = parts(ws)
    # a derived column states the rows it could not define, from the steps the computation released
    derive = {"step": "derive ratio_x (ratio)", "rows": 300, "missing": {"ratio_x": 7}}
    figures = [
        {
            **f,
            "data": {
                **f["data"],
                "programs": {e: [*s, derive] for e, s in f["data"]["programs"].items()},
            },
        }
        if f.get("chart_key") == "flow_diagram"
        else f
        for f in bundle.tables_and_figures
    ]
    derived = built(ws, bundle=bundle.model_copy(update={"tables_and_figures": figures}))
    steps = derived.protocol.specification.model_dump()["preprocessing"]
    assert {s["rows_undefined"] for s in steps if s["step"].startswith("derive ratio_x")} == {7}
    assert all("rows_undefined" not in s for s in steps if not s["step"].startswith("derive "))
    attempted = [
        {**e, "estimate": None, "not_computed": "levels"}
        if e.get("kind") == "negative_control"
        else e
        for e in bundle.robustness
    ]
    controls = [e for e in attempted if e.get("kind") == "negative_control"]
    assert controls
    held = built(ws, bundle=bundle.model_copy(update={"robustness": attempted}))
    gate = next(g for g in held.quality.gates if g.gate_id == "QG04")
    assert gate.status == "pending" and "attempted" in gate.rationale


def test_each_count_is_the_rows_its_computation_used_and_names_its_population(done):
    _, ws = done
    body = build_package(ws)
    package = ExperimentResultPackage.model_validate(body)
    plan, lock, snapshot, bundle, record = parts(ws)
    used = {r["experiment_id"]: r["estimate"]["n_used"] for r in bundle.confirmatory_results}
    primary = [c for c in package.results.comparisons if c.role == "primary"]
    assert primary
    for c in primary:
        # the rows the estimate used, as its computation counted them
        assert c.n_used == used[c.comparison_id]
        assert c.n_population
        if c.n_by_group:
            assert sum(g.n for g in c.n_by_group) == c.n_used
    # the table total is its own count, never the count of an analysis
    wide = snapshot.model_copy(
        update={
            "sources": [{**s, "rows": 10_000} for s in snapshot.sources],
            "split": {**snapshot.split, "parts": {"exploration": 4_000, "confirmation": 6_000}},
        }
    )
    counts = {r.population: r.n for r in built(ws, snapshot=wide).results.row_counts}
    assert counts == {"table": 10_000, "exploration": 4_000, "confirmation": 6_000}
    assert all(c.n_used != counts["table"] for c in primary)
    # the status of each fact about the data is on the wire, with who stands behind it
    status = {(i.subject, i.scope): i for i in package.provenance.data_status}
    assert {"licence", "citation", "timing"} <= {s for s, _ in status}
    assert all(i.state != "confirmed" or i.said_by != "nobody" for i in status.values())
    assert body["quality"]["readiness"] and {r["status"] for r in body["quality"]["readiness"]} <= {
        "met",
        "missing",
    }


def missing_items(body: dict[str, Any]) -> set[str]:
    return {m["item"] for m in body["quality"]["validation"]["missing_items"]}


def test_a_context_that_wrote_no_output_lists_no_artifact_and_names_the_gap(done):
    # the listed files are checked on the real run, in the full-run flow test
    _, ws = done
    held = build_package(ws)
    assert held["artifacts"] == [] and "artifacts" in missing_items(held)


def test_the_figures_repeat_cited_values_and_a_missing_interval_makes_no_figure(
    done, tmp_path_factory
):
    ctx, ws = done
    with bound_workspace(ws):
        describe_exposure_groups(ctx, ws)
    body = build_package(ws)
    cited = {d["descriptive_id"]: d["value"] for d in body["results"]["descriptives"]}
    cited |= {c["comparison_id"]: c["estimate"] for c in body["results"]["comparisons"]}
    # a figure of the richer sets is computed series of its own, so it names the hypothesis it
    # describes and repeats no other record
    named = {h["hypothesis_id"] for h in body["protocol"]["specification"]["hypotheses"]}
    sets = [f for f in body["figures"] if set(f["source_ids"]) <= named]
    assert {(f["kind"], f.get("layout")) for f in sets} >= {
        ("balance", None),
        ("sensitivity", "spec_curve"),
    }
    # the writing stage reads the y field of a bar as its number
    for figure in body["figures"]:
        if figure["chart"] == "bar":
            field = figure["y"]["field"]
            assert all(isinstance(r.get(field), int | float) for r in figure["rows"]), figure
    drawn = [f for f in body["figures"] if f["chart"] in ("bar", "interval") and f not in sets]
    intervals = [f for f in drawn if f["chart"] == "interval"]
    assert intervals and [f for f in drawn if f["chart"] == "bar"]
    for figure in drawn:
        values = [cited[s] for s in figure["source_ids"]]
        for row in figure["rows"]:
            numbers = [v for v in row.values() if isinstance(v, int | float)]
            assert any(abs(n - c) < 5e-4 for n in numbers for c in values)
    margins = {
        a["hypothesis_ids"][0]: (a["decision"] or {}).get("min_effect")
        for a in body["protocol"]["specification"]["analyses"]
    }
    for figure in intervals:
        hid = figure["figure_id"].removesuffix("-estimate-interval")
        for row in figure["rows"]:
            assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
            assert row["margin"] == margins[hid]
    # an interval that was not computed makes no figure, and the package stays valid
    plan, lock, snapshot, bundle, record = parts(ws)

    def blank(entry: dict[str, Any]) -> dict[str, Any]:
        estimate = entry.get("estimate")
        if not estimate:
            return entry
        return {**entry, "estimate": {**estimate, "ci_low": None, "ci_high": None}}

    blanked = bundle.model_copy(
        update={
            "confirmatory_results": [blank(r) for r in bundle.confirmatory_results],
            "robustness": [blank(r) for r in bundle.robustness],
        }
    )
    package = built(ws, bundle=blanked)
    assert check_result_package(package) == []
    assert [f for f in package.figures if f.chart == "interval"] == []
    assert any("no interval figure" in w for w in package.quality.validation.warnings)

    # sealed: Table 1 lists no outcome, so no outcome figure; the unsealed table above lists it
    def outcome_columns(held) -> list[Any]:
        return [
            c
            for t in held.get("table_one")["hypotheses"].values()
            for g in t["groups"]
            for c in g["columns"]
            if c["role"] == "outcome"
        ]

    assert outcome_columns(ws)
    sealed_ctx, sealed = world.prepared(world.build(tmp_path_factory.mktemp("sealed")))
    with bound_workspace(sealed):
        describe_exposure_groups(sealed_ctx, sealed)
    assert sealed.get("table_one")["hypotheses"] and outcome_columns(sealed) == []
    shut = build_package(sealed)
    assert shut["status"] == "blocked"
    assert [f for f in shut["figures"] if f["chart"] == "bar"] == []


def test_the_code_row_replays_the_locked_programs_and_pins_the_second_computation(done):
    _, ws = done
    code = {c["code_id"]: c for c in build_package(ws)["provenance"]["code"]}
    core_digest = hashlib.sha256(Path(recompute_core.__file__).read_bytes()).hexdigest()
    assert code["second-computation"]["sha256"] == core_digest
    words = code["locked-programs"]["command"].split()
    files = {w[2:]: words[i + 1] for i, w in enumerate(words) if w.startswith("--")}
    assert set(files) == {"csv", "snapshot", "plan", "lock", "bundle", "out"}
    for flag, schema in (
        ("snapshot", names.SNAPSHOT),
        ("plan", names.PLAN),
        ("lock", names.LOCK),
        ("bundle", names.BUNDLE),
    ):
        assert files[flag] == schema.replace("/", ".") + ".json"


def test_a_package_that_fails_its_own_check_is_published_blocked_with_the_problems(
    done, monkeypatch
):
    from logos_execution.report import result_package as module

    _, ws = done
    package, bundle = module.assemble(ws)
    assert package["status"] == "partial" and bundle.verdicts  # positive control
    monkeypatch.setattr(module, "check_result_package", lambda _package: ["id X does not resolve"])
    broken, _ = module.assemble(ws)
    assert broken["status"] == "blocked"
    assert broken["quality"]["gates"][-1]["status"] == "failed"
    assert "id X does not resolve" in broken["quality"]["validation"]["warnings"]
    assert broken["results"]["verdicts"] == package["results"]["verdicts"]  # no result is lost


def test_a_run_that_stopped_before_the_unseal_still_has_a_package_that_says_so(tmp_path):
    from logos_execution.report import result_package as module

    _, ws = world.prepared(world.build(tmp_path))
    package, bundle = module.assemble(ws)
    assert package["status"] == "blocked" and bundle.verdicts == []
    assert not any("stopped" in c for c in package["quality"]["assurance"]["conditions"])
    ws.put(module.STOP, {"kind": "budget", "reason": "the token budget was used"}, Actor.code)
    stopped, _ = module.assemble(ws)
    assert stopped["status"] == "blocked"
    assert any(
        "budget" in c and "token budget" in c for c in stopped["quality"]["assurance"]["conditions"]
    )
    assert check_result_package(ExperimentResultPackage.model_validate(stopped)) == []


def test_a_run_whose_package_cannot_be_built_still_publishes_a_blocked_package(done, monkeypatch):
    from logos_execution.report import result_package as module

    _, ws = done
    assert module.assemble(ws)[0]["status"] == "partial"  # positive control

    def broken(*_args, **_kwargs):
        raise RuntimeError("the plan could not be read")

    monkeypatch.setattr(module, "plan_of", broken)
    package, _ = module.assemble(ws)
    assert package["status"] == "blocked"
    assert package["quality"]["gates"][-1]["status"] == "failed"
    assert any(
        c.startswith("assembly failed: RuntimeError")
        for c in package["quality"]["assurance"]["conditions"]
    )
    assert package["results"]["verdicts"] == [] and package["results"]["comparisons"] == []
    assert check_result_package(ExperimentResultPackage.model_validate(package)) == []
    assert module.package_gaps(ws)


def test_the_trace_of_the_session_is_listed_and_the_provenance_points_at_it(done):
    trace = {
        "artifact_id": f"ART-{names.TRACE_FILE}",
        "kind": "trace",
        "uri": names.TRACE_FILE,
        "sha256": "a" * 64,
        "size_bytes": 10,
        "media_type": "application/json",
        "run_id": None,
        "deviation_id": None,
        "access": "open",
        "included": True,
        "withheld_reason": None,
        "checksum_verified": True,
    }
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    kept = result_package(plan, lock, snapshot, bundle, record, artifacts=[trace])
    assert kept.provenance.trace_artifact_id == trace["artifact_id"]
    assert check_result_package(kept) == []
    assert built(ws).provenance.trace_artifact_id is None  # positive control: none, none named


@pytest.mark.parametrize(
    ("model", "older", "student", "scored"),
    [
        # the student's number scores although the model forecast nothing for the claim
        ([], None, {"H1": 0.3}, [("student", 0.3)]),
        # a lock made before the field held the number on the model's forecast
        ([("H1", 0.6)], 0.2, {}, [("model", 0.6), ("student", 0.2)]),
        # the field outranks the older place, and a hypothesis nobody forecast has no score
        ([("H1", 0.6)], 0.2, {"H1": 0.4}, [("model", 0.6), ("student", 0.4)]),
        ([], None, {}, []),
    ],
)
def test_the_students_forecast_is_scored_with_or_without_the_models(model, older, student, scored):
    from types import SimpleNamespace

    from logos_contract.handoff import Forecast

    from logos_execution.report.student_loops import forecast_scores

    plan = SimpleNamespace(hypotheses=[{"id": "H1", "program": {"experiment_id": "H1-main"}}])
    bundle = SimpleNamespace(
        verdicts=[{"hypothesis_id": "H1", "experiment_id": "H1-main", "verdict": "supported"}]
    )
    forecasts = [
        Forecast(hypothesis_id=hid, probability=p, reason="r", student_probability=older)
        for hid, p in model
    ]
    lock = Lock.model_construct(forecasts=forecasts, student_forecasts=student)
    found = forecast_scores(plan, lock, bundle)
    assert [(e["forecaster"], e["probability"]) for e in found] == scored
    assert all(e["brier"] == pytest.approx((1 - e["probability"]) ** 2) for e in found)


def test_a_chosen_finding_never_lifts_an_exploratory_plan_to_a_confirmatory_analysis(done):
    _, ws = done
    plan = parts(ws)[0]

    def classes(label: str, chosen: bool) -> tuple[set[str], set[str]]:
        found = [{"analysis_id": "H-main", "approach": "registry", "node_id": "n01", "differs": []}]
        held = [
            {**h, "label": label, **({"chosen_analyses": found} if chosen else {})}
            for h in plan.hypotheses
        ]
        spec = built(ws, plan=plan.model_copy(update={"hypotheses": held})).protocol.specification
        return {a.analysis_class for a in spec.analyses}, {h.priority for h in spec.hypotheses}

    # positive control: a confirmatory plan keeps its label, with or without a chosen finding
    assert classes("confirmatory", False)[0] == {"confirmatory"}
    assert classes("confirmatory", True)[0] == {"confirmatory"}
    # the plan said exploratory: the package says so too, and no hypothesis is primary
    assert classes("exploratory", True) == ({"exploratory"}, {"secondary"})


def with_label(plan: AnalysisPlan, lock: Lock, label: str) -> dict[str, Any]:
    """The plan with another label and the lock of that plan, as if the researcher locked it."""
    why = "power was not measured"
    held = [{**h, "label": label, "label_reason": why} for h in plan.hypotheses]
    changed = plan.model_copy(update={"hypotheses": held})
    digest = content_hash(changed)
    pinned = {**lock.pinned, changed.id: digest}
    return {
        "plan": changed,
        "lock": lock.model_copy(update={"spec_hash": digest, "pinned": pinned}),
    }


def not_computed(bundle: EvidenceBundle) -> dict[str, Any]:
    results = [
        {**r, "estimate": None, "not_computed": "no rows"} for r in bundle.confirmatory_results
    ]
    return {"bundle": bundle.model_copy(update={"confirmatory_results": results})}


# case: (what changes in the run, the label the package keeps, the design it states)
DESIGN_CLASS = {
    "confirmation_round": (lambda plan, lock, bundle: {}, "confirmatory", "confirmatory"),
    # positive control: the design is code's reading of the lock and the run, not the label
    "labelled_exploratory_lock_holds": (
        lambda plan, lock, bundle: with_label(plan, lock, "exploratory"),
        "exploratory",
        "confirmatory",
    ),
    "exploration_round": (
        lambda plan, lock, bundle: {"plan": plan.model_copy(update={"row_mode": "explore"})},
        "confirmatory",
        "exploratory",
    ),
    "not_computed": (lambda plan, lock, bundle: not_computed(bundle), "confirmatory", None),
    # the plan no longer hashes to what the lock fixed
    "plan_changed_after_the_lock": (
        lambda plan, lock, bundle: {"plan": with_label(plan, lock, "exploratory")["plan"]},
        "exploratory",
        None,
    ),
}


@pytest.mark.parametrize("change, label, design", DESIGN_CLASS.values(), ids=DESIGN_CLASS.keys())
def test_each_analysis_says_how_it_was_made_apart_from_its_reporting_class(
    done, change, label, design
):
    _, ws = done
    plan, lock, _, bundle, _ = parts(ws)
    body = built(ws, **change(plan, lock, bundle)).model_dump(mode="json")
    analyses = [
        a
        for a in body["protocol"]["specification"]["analyses"]
        if a["analysis_id"].endswith("-analysis")
    ]
    assert analyses
    assert {a["design_class"] for a in analyses} == {design}
    assert {a["analysis_class"] for a in analyses} == {label}
    if label == "exploratory":
        assert {a["analysis_class_reason"] for a in analyses} == {"power was not measured"}


@pytest.mark.parametrize(
    "estimate, state, computation",
    [
        # positive control: an own-code analysis with an estimate was computed once
        ({"value": 0.4, "ci_low": 0.1, "ci_high": 0.7, "n_used": 90}, None, "computed once"),
        ({"value": 0.4, "ci_low": 0.1, "ci_high": 0.7, "n_used": 90}, "agreed", "agreed"),
        (
            {"value": 0.4, "ci_low": 0.1, "ci_high": 0.7, "n_used": 90},
            "computations_differ",
            "differs",
        ),
        (None, None, "not computed"),
        ({"value": None}, None, "not computed"),
    ],
)
def test_an_own_code_analysis_without_an_estimate_is_not_computed(
    done, estimate, state, computation
):
    _, ws = done
    plan, _, _, bundle, _ = parts(ws)
    code = {"analysis_id": "H-code", "approach": "code", "node_id": "n77", "method": {}}
    held = [{**h, "chosen_analyses": [code]} for h in plan.hypotheses]
    released = {"estimate": estimate, "reason": "the sandbox wrote no estimate"}
    search = [
        {
            "node_id": "H-code",
            "chosen": True,
            "confirm": {"released": released},
            **({"computation": state} if state else {}),
        }
    ]
    # the package keeps the search under the replication package, where the stage stores it
    kept = {**bundle.replication_package, "search": search}
    body = built(
        ws,
        plan=plan.model_copy(update={"hypotheses": held}),
        bundle=bundle.model_copy(update={"replication_package": kept}),
    ).model_dump(mode="json")
    rows = [
        a for a in body["protocol"]["specification"]["analyses"] if a["analysis_id"] == "H-code"
    ]
    assert rows
    assert {a["computation"] for a in rows} == {computation}
    # the estimation method of the main program is not cited for an analysis it did not compute
    assert not any(a.get("reference") for a in rows)


def earlier_stages(plan: AnalysisPlan) -> tuple[dict[str, Any], dict[str, Any]]:
    """A hypothesis set and a literature base for the first hypothesis of the plan: one study of its
    pair (and one effect of another pair), a rival, a gap and a prior judgement."""
    h = plan.hypotheses[0]
    exposure, outcome, *_ = f"{h['claim_key']}|".split("|")
    effect = {
        "exposure": exposure,
        "outcome": outcome,
        "measure": "odds ratio",
        "value": 1.4,
        "ci_low": 1.1,
        "ci_high": 1.8,
        "direction": "positive",
        "quote": "OR 1.4 (95% CI 1.1 to 1.8)",
    }
    card = {
        "card_id": "c1",
        "record_id": "r1",
        "reference_key": "r1",
        "design": {"value": "cohort"},
        "population": {"value": "adults"},
        "effects": [effect, {**effect, "outcome": "elsewhere", "value": 9.0}],
    }
    literature = {
        "id": "literature_base",
        "version": 1,
        "evidence_cards": [card],
        "appraisals": [
            {"card_id": "c1", "risk_of_bias": "low", "population_match": True, "reason": "sound"}
        ],
        "evidence_map": {
            "cells": [
                {
                    "exposure": exposure,
                    "outcome": outcome,
                    "card_ids": ["c1"],
                    "study_count": 1,
                    "directions": {"positive": 1},
                    "certainty": "low",
                },
                {"exposure": "x", "outcome": "y", "card_ids": ["c1"], "study_count": 1},
            ]
        },
        "references": [
            {"key": "r1", "card_id": "c1", "title": "A cohort", "authors": ["Ng, A."], "year": 2019}
        ],
        "chosen_gaps": [{"id": "G1", "kind": "population", "sentences": ["Not in students."]}],
        "syntheses": [
            {
                "id": "syn-1",
                "exposure": exposure,
                "outcome": outcome,
                "decision": "pooled",
                "scale": "log_or",
                "reason": "alike",
                "pooled": {"k": 2, "estimate": 0.3, "tau2": 0.01, "i2": 12.0},
            }
        ],
    }
    hypothesis_set = {
        "id": "hypothesis_set",
        "version": 1,
        "hypotheses": [
            {
                "id": h["id"],
                "statement": h["statement"],
                "primary": True,
                "literature_summary": {"synthesis": {"id": "syn-1", "decision": "pooled"}},
                "prior_support": {
                    "facts": {"studies": 1, "card_ids": ["c1"]},
                    "judgement": "mixed",
                    "reason": "one cohort",
                },
                "inquiry": {
                    "rivals": [
                        {
                            "kind": "confounder",
                            "statement": "age",
                            "columns": ["a"],
                            "card_ids": ["c1"],
                        }
                    ]
                },
            }
        ],
        "not_studied": [{"target": "sleep", "reason": "no column"}],
        "research_ideas": [
            {
                "id": "I1",
                "idea": "Repeat in students.",
                "source": "gap",
                "refs": ["G1"],
                "why": "x",
                "would_change": {"target": "H1", "reason": "weaken"},
            }
        ],
    }
    return hypothesis_set, literature


@pytest.mark.parametrize(
    "case",
    [
        "full",
        "none",
        "missing_card",
        "by_columns",
        "other_columns",
        "no_synthesis",
        "related_only",
        "no_studies",
    ],
)
def test_the_package_carries_what_the_earlier_stages_knew_or_names_what_it_did_not_get(done, case):
    _, ws = done
    plan, _, snapshot, _, _ = parts(ws)
    given = dict(zip(("hypothesis_set", "literature"), earlier_stages(plan), strict=True))
    received = case != "none"
    if case == "no_synthesis":
        del given["literature"]["syntheses"], given["hypothesis_set"]["research_ideas"]
    [cell_in] = [c for c in given["literature"]["evidence_map"]["cells"] if c["exposure"] != "x"]
    if case == "missing_card":
        cell_in["card_ids"] = ["c1", "c9"]
    if case == "related_only":
        cell_in.update(card_ids=[], study_count=0, related_card_ids=["c1"], search_capped=True)
    if case == "no_studies":
        cell_in.update(card_ids=[], study_count=0, unscreened=7, sources_answered=3)
    over: dict[str, Any] = {}
    if case in ("by_columns", "other_columns"):
        # the plan of a design stage lists the columns of each hypothesis; the test world does not
        program = plan.hypotheses[0]["program"]
        listed = {"exposure": list(program["exposure"]), "outcome": list(program["outcome"])}
        h = {**plan.hypotheses[0], **listed}
        over["plan"] = plan.model_copy(update={"hypotheses": [h, *plan.hypotheses[1:]]})
        cell_in.update(exposure="Concept A", outcome="Concept B")
        for effect in given["literature"]["evidence_cards"][0]["effects"][:1]:
            effect.update(exposure="concept  a", outcome="CONCEPT B")  # spelled as a key would fold
        cell_in["pairs"] = [
            {"exposure_column": h["exposure"][0], "outcome_column": h["outcome"][0]}
            if case == "by_columns"
            else {"exposure_column": h["exposure"][0], "outcome_column": "elsewhere"}
        ]
    anomaly = Finding(
        id="F1", check_id="gated_missing", category="completeness", columns=["y"], explanation="why"
    )
    package = built(
        ws,
        snapshot=snapshot.model_copy(update={"findings": [anomaly]}),
        **(given if received else {}),
        **over,
    )
    data = package.data_intelligence
    # the dataset stage's records reach the package whatever else arrives
    assert data is not None and data.snapshot_id == snapshot.id
    assert [(f.finding_id, f.reading) for f in data.findings] == [("F1", "why")]
    found = package.scientific_foundation
    assert found is not None
    if not received:
        assert set(found.not_available) == {"hypothesis_set", "literature_base"}
        assert (found.hypotheses, found.pair_evidence, found.references) == ([], [], [])
        return
    if case == "other_columns":
        # only one side of the pair is the hypothesis's: the cell is not its cell
        assert found.pair_evidence == [] and "pair_evidence" in found.not_available
        return
    hid = plan.hypotheses[0]["id"]
    [cell] = found.pair_evidence
    assert cell.hypothesis_ids == [hid] and cell.certainty == "low"
    assert cell.matched_by == {hid: "columns" if case == "by_columns" else "claim_key"}
    if case == "related_only":
        # an indirect study is carried apart from the direct ones, with its reference
        assert (cell.studies, cell.study_count) == ([], 0)
        [related] = cell.related_studies
        assert (related.card_id, related.comparable_as, len(related.effects)) == ("c1", None, 2)
        assert [r.card_ids for r in found.references] == [["c1"]]
        assert found.not_available == {}
        return
    if case == "no_studies":
        # no study at all: the search record says why, as data of the cell
        assert [k for k in found.not_available if k.startswith("pair_studies:")]
        assert (cell.studies, cell.related_studies) == ([], [])
        return
    if case == "no_synthesis":
        assert set(found.not_available) == {"syntheses", "research_ideas"}
        assert (found.syntheses, found.research_ideas) == ([], [])
    else:
        # the agent's decision on pooling and its next-study ideas are carried as recorded
        assert [(x.synthesis_id, x.decision, x.pooled["i2"]) for x in found.syntheses] == [
            ("syn-1", "pooled", 12.0)
        ]
        assert [(i.idea_id, i.source, i.refs) for i in found.research_ideas] == [
            ("I1", "gap", ["G1"])
        ]
        assert found.research_ideas[0].would_change == {"target": "H1", "reason": "weaken"}
        assert found.hypotheses[0].synthesis == {"id": "syn-1", "decision": "pooled"}
    if case == "missing_card":
        # the cell counts a card the run could not read: said, not dropped
        assert cell.unread_card_ids == ["c9"] and set(found.not_available) == {"cards_unread"}
    elif case != "no_synthesis":
        assert found.not_available == {}
    # only the effects of the tested pair are carried, with the study's appraisal and its source
    [study] = cell.studies
    assert (study.risk_of_bias, study.design, len(study.effects), study.effects_filtered) == (
        "low",
        "cohort",
        1,
        1,
    )
    assert [(r.key, r.year, r.card_ids) for r in found.references] == [("r1", 2019, ["c1"])]
    [hypothesis] = found.hypotheses
    assert hypothesis.tested and hypothesis.rivals[0].card_ids == ["c1"]
    assert (found.gaps[0].text, found.not_studied) == (
        "Not in students.",
        [{"target": "sleep", "reason": "no column"}],
    )


def test_a_diagnostic_check_carries_the_number_it_measured_as_a_number(done):
    _ctx, ws = done
    bundle = parts(ws)[3]
    measured = {
        f"{d['experiment_id']}-{d['check']}": d.get("value")
        for d in bundle.diagnostics
        if d.get("check")
    }
    checks = built(ws).results.checks
    numbers = [
        c
        for c in checks
        if isinstance(measured.get(c.check_id), int | float)
        and not isinstance(measured.get(c.check_id), bool)
    ]
    assert numbers, "the world holds no diagnostic with a number"
    assert all(c.value == float(measured[c.check_id]) for c in numbers)
    assert all(c.value is None for c in checks if c.check_id not in measured)


def test_the_design_the_plan_chose_among_the_banks_reaches_the_package(done):
    _, ws = done
    plan = plan_of(ws)
    assert built(ws).protocol.specification.classification.design is None
    chosen = plan.model_copy(
        update={"design": {"design": "rd.retrospective-records-study", "reason": "r"}}
    )
    package = built(ws, plan=chosen)
    assert package.protocol.specification.classification.design == "rd.retrospective-records-study"
    assert check_result_package(package) == []


def test_a_column_the_researcher_placed_against_another_has_that_time_not_an_unknown():
    from logos_execution.report.paper_facts import timing_item

    answer = {"source": "researcher", "status": "confirmed", "value": "before"}
    timeline = {
        "tiers": ["before", "after"],
        "columns": {},
        "measurement_timing": [
            {"reference": "hours", "columns": {"age": answer, "tenure": answer}}
        ],
    }
    adjusters = timing_item(
        {"group_id": "H1-adjusters", "column_names": ["age", "tenure"]}, timeline
    )
    exposure = timing_item({"group_id": "H1-exposure", "column_names": ["hours"]}, timeline)
    assert (adjusters["state"], adjusters["said_by"]) == ("confirmed", "researcher")
    assert adjusters["value"] == "before hours"
    assert (exposure["state"], exposure["value"]) == ("confirmed", "after age; after tenure")
    # a time an agent proposed gives way to the researcher's placement; one nobody placed stays
    proposed = {"source": "model", "status": "proposed", "value": "after"}
    with_proposal = {**timeline, "columns": {"age": proposed, "plant": proposed}}
    held = timing_item({"group_id": "H1-adjusters", "column_names": ["age"]}, with_proposal)
    assert (held["state"], held["said_by"], held["value"]) == (
        "confirmed",
        "researcher",
        "before hours",
    )
    kept = timing_item({"group_id": "H1-other", "column_names": ["plant"]}, with_proposal)
    assert (kept["state"], kept["said_by"]) == ("proposed", "agent")
    # positive control: a column nobody placed stays unknown
    none = timing_item({"group_id": "H1-other", "column_names": ["plant"]}, timeline)
    assert (none["state"], none["value"]) == ("unknown", None)
    unknown = {**answer, "status": "unknown", "value": None}
    said = {**timeline, "measurement_timing": [{"reference": "hours", "columns": {"age": unknown}}]}
    assert (
        timing_item({"group_id": "H1-adjusters", "column_names": ["age"]}, said)["state"]
        == "unknown"
    )
