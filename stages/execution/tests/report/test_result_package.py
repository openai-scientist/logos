"""The experiment result package: built from the plan, the lock, the snapshot, the bundle and the
run record; every value comes from a record or is named in the missing items."""

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from logos_contract.artifacts import ExperimentResultPackage, check_result_package
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, EvidenceBundle, Lock
from pydantic import ValidationError

from logos_execution import handoff
from logos_execution.report.result_package import build_package, result_package
from logos_execution.workspace import lock_of, mapping, plan_of, snapshot_of
from tests.support import world

_PLACEHOLDER_WORDS = ("not recorded", "placeholder", "tbd", "n/a")


def placeholders(value: Any, path: str = "") -> list[str]:
    """The places where a value stands in for one the run does not have: a digest of zeros or a
    word that says nothing was recorded."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, inner in value.items():
            found += placeholders(inner, f"{path}.{key}")
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            found += placeholders(inner, f"{path}[{i}]")
    elif isinstance(value, str) and (
        re.fullmatch(r"0{64}", value) or value.strip().lower() in _PLACEHOLDER_WORDS
    ):
        found.append(path)
    return found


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
        found["plan"], found["lock"], found["snapshot"], found["bundle"], found["record"]
    )
    assert package is not None
    return package


def gate(package: ExperimentResultPackage, gate_id: str):
    return next(g for g in package.quality.gates if g.gate_id == gate_id)


def test_the_package_passes_the_contract_check_and_keeps_the_schema_name(done):
    _, ws = done
    body = build_package(ws)
    assert body is not None and body["schema"] == "platform.experiment_result/v1"
    package = ExperimentResultPackage.model_validate(body)
    assert check_result_package(package) == []
    assert package.status == "partial"
    assert [g.gate_id for g in package.quality.gates] == [f"QG{i:02d}" for i in range(1, 11)]


def test_the_run_facts_are_the_ones_the_run_recorded(done):
    _, ws = done
    record = mapping(ws, "run_record")
    package = built(ws)
    assert package.execution.started_at.isoformat().startswith(record["started_at"][:19])
    assert {r.run_id for r in package.execution.runs} == {r["run_id"] for r in record["runs"]}
    assert len(package.execution.attempts) == len(record["attempts"])
    assert {a.exit_reason for a in package.execution.attempts} == {"succeeded"}
    (environment,) = package.provenance.environments
    assert environment.lockfile_sha256 == record["environments"][0]["lockfile_sha256"]
    assert package.quality.validation.missing_items
    assert "start time of the run" not in {m.item for m in package.quality.validation.missing_items}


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


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        ("equivalent", "equivalent"),
        ("trivial", "trivial"),
        ("contradicted", "contradicted"),
        ("inconclusive", "not_shown"),
        ("not_computed", "not_shown"),
    ],
)
def test_a_verdict_keeps_its_name_unless_the_package_has_no_word_for_it(done, given, kept):
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    changed = [
        {**v, "verdict": given} if v["experiment_id"] == "H1-main" else v for v in bundle.verdicts
    ]
    package = built(ws, bundle=bundle.model_copy(update={"verdicts": changed}))
    assert {v.hypothesis_id: v.verdict for v in package.results.verdicts}["H1"] == kept


def test_the_bundle_is_the_same_after_the_package_is_built(done):
    _, ws = done
    before = handoff.build_bundle(ws).model_dump(mode="json")
    build_package(ws)
    assert handoff.build_bundle(ws).model_dump(mode="json") == before


def test_no_placeholder_stands_in_for_a_value_the_run_lacks(done):
    _, ws = done
    body = build_package(ws)
    assert placeholders(body) == []
    # a run that kept no record has gaps, and they are named, not filled
    plan, lock, snapshot, bundle, _ = parts(ws)
    bare = result_package(plan, lock, snapshot, bundle, None)
    assert bare is not None
    assert placeholders(bare.model_dump(mode="json", by_alias=True)) == []


def test_the_placeholder_scan_finds_a_placeholder_when_there_is_one(done):
    _, ws = done
    body = build_package(ws)
    body["provenance"]["environments"][0]["lockfile_sha256"] = "0" * 64
    body["quality"]["validation"]["warnings"].append("Not recorded")
    assert placeholders(body) == [
        ".provenance.environments[0].lockfile_sha256",
        ".quality.validation.warnings[0]",
    ]


def test_no_data_row_is_in_the_package(done):
    _, ws = done
    values = {float(v) for v in world.make_frame()["y"].tolist()}
    body = build_package(ws)
    assert rows_in(body, values) == []
    # positive control: the scan sees a row value when one is there
    body["results"]["comparisons"][0]["note"] = None
    body["figures"].append({"rows": [{"y": next(iter(values))}]})
    assert rows_in(body, values) == [next(iter(values))]


def test_a_run_without_a_record_names_each_absent_value(done):
    _, ws = done
    plan, lock, snapshot, bundle, _ = parts(ws)
    package = result_package(plan, lock, snapshot, bundle, None)
    assert package is not None
    items = {m.item for m in package.quality.validation.missing_items}
    assert {
        "start time of the run",
        "environment",
        "attempts and exit reasons of the runs",
        "title and question",
    } <= items
    assert package.provenance.environments == []
    assert package.execution.attempts == []
    assert check_result_package(package) == []


def test_a_source_without_a_digest_is_named_missing_and_not_listed(done):
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    sources = [{**s, "sha256": None} if s["role"] == "primary" else s for s in snapshot.sources]
    package = built(ws, snapshot=snapshot.model_copy(update={"sources": sources}))
    assert "digest of source primary" in {m.item for m in package.quality.validation.missing_items}
    assert [d.data_id for d in package.provenance.data] == ["validation"]


def test_an_environment_without_a_lockfile_digest_is_named_missing(done):
    _, ws = done
    record = mapping(ws, "run_record")
    environments = [{**e, "lockfile_sha256": None} for e in record["environments"]]
    package = built(ws, record={**record, "environments": environments})
    assert package.provenance.environments == []
    assert "environment lockfile digest" in {
        m.item for m in package.quality.validation.missing_items
    }
    assert all(a.environment_id is None for a in package.execution.attempts)
    assert gate(package, "QG02").status == "pending"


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


def test_each_gate_is_set_from_the_record_it_names(done):
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    package = built(ws)
    assert gate(package, "QG06").status == "not_applicable" and gate(package, "QG06").rationale
    assert gate(package, "QG08").status == "passed"
    assert gate(package, "QG08").evidence_refs == ["locked-programs"]
    assert gate(package, "QG09").evidence_refs == ["H1", "H2"]
    # the replicator found a difference
    differs = {**bundle.replicator_report, "all_equal": False}
    bad = built(ws, bundle=bundle.model_copy(update={"replicator_report": differs}))
    assert gate(bad, "QG08").status == "failed"
    # the replicator did not run
    off = {**bundle.replicator_report, "ran": False}
    skipped = built(ws, bundle=bundle.model_copy(update={"replicator_report": off}))
    assert gate(skipped, "QG08").status == "pending"
    assert any("QG08" in u for u in skipped.quality.assurance.unmet)
    # a violated diagnostic fails QG04 and names its check; with none violated it passes
    quiet = [{**d, "bad": False} for d in bundle.diagnostics]
    clean = built(ws, bundle=bundle.model_copy(update={"diagnostics": quiet}))
    assert gate(clean, "QG04").status == "passed" and gate(clean, "QG04").evidence_refs == []
    diagnostics = [*quiet, {"experiment_id": "H1-main", "check": "few_clusters", "bad": True}]
    flagged = built(ws, bundle=bundle.model_copy(update={"diagnostics": diagnostics}))
    assert gate(flagged, "QG04").status == "failed"
    assert gate(flagged, "QG04").evidence_refs == ["H1-main-few_clusters"]
    # a hypothesis without a verdict fails QG09
    fewer = [v for v in bundle.verdicts if v["hypothesis_id"] != "H2"]
    silent = built(ws, bundle=bundle.model_copy(update={"verdicts": fewer}))
    assert gate(silent, "QG09").status == "failed"


def test_the_conditions_hold_the_limits_of_the_plan_and_of_the_data(done):
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    hypotheses = [
        {**h, "population_limitations": [{"column": "age", "requirement": "adults only"}]}
        if h["id"] == "H1"
        else h
        for h in plan.hypotheses
    ]
    package = built(
        ws,
        plan=plan.model_copy(update={"hypotheses": hypotheses}),
        snapshot=snapshot.model_copy(update={"fitness_reasons": ["rows of one unit repeat"]}),
    )
    conditions = package.quality.assurance.conditions
    assert "rows of one unit repeat" in conditions
    assert "H1 population: age: adults only" in conditions
    assert package.quality.assurance.target is None and package.quality.assurance.achieved is None


def test_a_plan_without_hypotheses_has_no_package(done):
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    assert (
        result_package(plan.model_copy(update={"hypotheses": []}), lock, snapshot, bundle, record)
        is None
    )


def test_an_exploratory_hypothesis_is_an_exploratory_analysis_and_not_primary(done):
    _, ws = done
    plan = plan_of(ws)
    hypotheses = [
        {**h, "label": "exploratory", "label_reason": "power is below the floor"}
        if h["id"] == "H1"
        else h
        for h in plan.hypotheses
    ]
    package = built(ws, plan=plan.model_copy(update={"hypotheses": hypotheses}))
    spec = package.protocol.specification
    assert {a.hypothesis_ids[0]: a.analysis_class for a in spec.analyses} == {
        "H1": "exploratory",
        "H2": "confirmatory",
    }
    assert {h.hypothesis_id: h.priority for h in spec.hypotheses}["H1"] == "secondary"
    assert {r.run_id: r.phase for r in package.execution.runs}["H1-main"] == "exploratory"
    assert "H1 is exploratory: power is below the floor" in package.quality.assurance.conditions
    assert check_result_package(package) == []


SAVED = os.environ.get("LOGOS_SAVED_RUNS")


def saved(folder: Path, name: str, cls):
    """The object in the folder, or None when it is absent or in a shape older than the contract."""
    files = sorted(folder.glob(f"{name}*.json"))
    try:
        return cls.model_validate(json.loads(files[0].read_text("utf-8"))) if files else None
    except ValidationError:
        return None


@pytest.mark.live
@pytest.mark.skipif(not SAVED, reason="LOGOS_SAVED_RUNS names the folder of the saved runs")
def test_every_saved_run_builds_a_package_that_passes_the_check():
    """The saved runs of ``plans/evidence``: each one with all four objects in the current shape."""
    found = 0
    for folder in sorted(Path(SAVED or ".").glob("**/objects")):
        plan = saved(folder, "experiment_design.plan", AnalysisPlan)
        bundle = saved(folder, "execution.bundle", EvidenceBundle)
        lock = saved(folder, "experiment_design.lock", Lock)
        snapshot = saved(folder, "dataset.snapshot", DatasetSnapshot)
        if not (plan and bundle and lock and snapshot):
            continue
        if not all("family" in (h.get("program") or {}) and "label" in h for h in plan.hypotheses):
            continue
        package = result_package(plan, lock, snapshot, bundle, None)
        assert package is not None and check_result_package(package) == [], folder
        assert placeholders(package.model_dump(mode="json", by_alias=True)) == [], folder
        found += 1
    assert found


@pytest.mark.live
@pytest.mark.skipif(not SAVED, reason="LOGOS_SAVED_RUNS names the folder of the saved runs")
def test_the_clinic_run_states_its_exploratory_hypotheses_as_tested_and_exploratory():
    """On ``t48/full-clinic_followup`` the plan labels H1 and H2 exploratory and the execution
    stage judged both: the package gives each an exploratory analysis and run phase, a secondary
    priority and a stated verdict, so a reader reads them neither as confirmatory nor untested."""
    folder = Path(SAVED or ".") / "t48" / "full-clinic_followup" / "objects"
    plan = saved(folder, "experiment_design.plan", AnalysisPlan)
    bundle = saved(folder, "execution.bundle", EvidenceBundle)
    lock = saved(folder, "experiment_design.lock", Lock)
    snapshot = saved(folder, "dataset.snapshot", DatasetSnapshot)
    assert plan and bundle and lock and snapshot
    package = result_package(plan, lock, snapshot, bundle, None)
    assert package is not None and check_result_package(package) == []
    spec = package.protocol.specification
    assert {a.hypothesis_ids[0]: a.analysis_class for a in spec.analyses} == {
        "H1": "exploratory",
        "H2": "exploratory",
    }
    assert {h.hypothesis_id: h.priority for h in spec.hypotheses} == {
        "H1": "secondary",
        "H2": "secondary",
    }
    phases = {r.run_id: r.phase for r in package.execution.runs}
    assert phases["H1-main"] == phases["H2-main"] == "exploratory"
    stated = {v.hypothesis_id: v.verdict for v in package.results.verdicts}
    assert stated == {"H1": "supported", "H2": "supported"}


def test_a_package_that_cannot_be_built_is_a_gap_and_never_fails_the_run(monkeypatch):
    from types import SimpleNamespace

    from logos_execution.report import result_package as module

    stored = {}
    ws = SimpleNamespace(
        ctx=SimpleNamespace(params={}),
        get=stored.get,
        put=lambda key, value, actor: stored.__setitem__(key, value),
    )
    for name in ("plan_of", "lock_of", "snapshot_of"):
        monkeypatch.setattr(module, name, lambda _ws: None)
    monkeypatch.setattr(module, "mapping", lambda _ws, _key: {})
    monkeypatch.setattr(module.handoff, "build_bundle", lambda _ws: None)

    def broken(*_args):
        raise ValueError("bad shape")

    monkeypatch.setattr(module, "result_package", broken)
    assert module.build_package(ws) is None
    assert module.package_gaps(ws) == [
        "no result package for the writing stage: ValueError: bad shape"
    ]


def test_gates_without_a_record_are_pending_and_heteroscedasticity_does_not_fail_leakage(done):
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    no_controls = [e for e in bundle.robustness if e.get("kind") != "negative_control"]
    bare = bundle.model_copy(
        update={"diagnostics": [], "robustness": no_controls, "deviation_log": []}
    )
    package = built(ws, bundle=bare)
    assert gate(package, "QG04").status == "pending"
    assert gate(package, "QG05").status == "pending"
    spread = [{"experiment_id": "H1-main", "check": "heteroscedasticity", "bad": True}]
    package = built(ws, bundle=bare.model_copy(update={"diagnostics": spread}))
    assert gate(package, "QG04").status == "pending"
    # positive control: an independence check that is bad fails the same gate
    clusters = [{"experiment_id": "H1-main", "check": "few_clusters", "bad": True}]
    package = built(ws, bundle=bare.model_copy(update={"diagnostics": clusters}))
    assert gate(package, "QG04").status == "failed"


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


def test_the_bundle_carries_not_computed_of_a_fork(done):
    _, ws = done
    result = mapping(ws, "run_record")  # the run is real; the bundle is rebuilt from its results
    assert result
    from logos_execution.report.bundle import _robustness

    verdict = {
        "hypothesis_id": "H2",
        "experiment_id": "H2-fork-1",
        "verdict": "inconclusive",
        "p": None,
    }
    results = {"H2-fork-1": {"kind": "fork", "estimate": None, "not_computed": "no rows left"}}
    (entry,) = _robustness([verdict], results, {"H2-main"}, {}, {}, [])
    assert entry["not_computed"] == "no rows left"


def test_the_recorded_split_seed_is_the_seed_of_the_draw(done):
    from logos_tables.split import split_seed

    from logos_execution.data.tables import primary_source

    _, ws = done
    snapshot = snapshot_of(ws)
    package = built(ws)
    (split,) = package.design.randomization.splits
    assert split.seed == split_seed(primary_source(snapshot)["sha256"])


def test_a_column_of_personal_data_marks_the_data_as_personal(done):
    _, ws = done
    snapshot = snapshot_of(ws)
    flagged = snapshot.model_copy(
        update={
            "profile": {
                **snapshot.profile,
                "anomalies": [
                    *snapshot.profile.get("anomalies", []),
                    {"id": "possible_pii:contact", "kind": "possible_pii", "columns": ["contact"]},
                ],
            }
        }
    )
    assert not any(d.personal_data for d in built(ws).provenance.data)
    assert any(d.personal_data for d in built(ws, snapshot=flagged).provenance.data)


def _flow_with(bundle: EvidenceBundle, program: str) -> EvidenceBundle:
    figures = [
        {
            **f,
            "data": {
                **f["data"],
                "programs": {**f["data"]["programs"], program: [{"step": "x", "rows": 5}]},
            },
        }
        if f.get("chart_key") == "flow_diagram"
        else f
        for f in bundle.tables_and_figures
    ]
    return bundle.model_copy(update={"tables_and_figures": figures})


def test_a_program_with_no_run_has_no_descriptive_and_the_package_passes_its_check(done):
    _, ws = done
    plan, lock, snapshot, bundle, record = parts(ws)
    program = "H2-fork-1"
    runs = [r for r in record["runs"] if r["run_id"] != program]
    receipts = {
        k: v
        for k, v in bundle.replication_package["envelope_result_sha256"].items()
        if k != program
    }
    stripped = bundle.model_copy(
        update={
            "replication_package": {
                **bundle.replication_package,
                "envelope_result_sha256": receipts,
            }
        }
    )
    package = built(ws, bundle=_flow_with(stripped, program), record={**record, "runs": runs})
    assert program not in {r.run_id for r in package.execution.runs}
    assert not any(d.descriptive_id.startswith(f"{program}-") for d in package.results.descriptives)
    assert check_result_package(package) == []


def test_a_package_that_fails_its_own_check_is_not_published_and_is_a_gap(done, monkeypatch):
    from logos_execution.report import result_package as module

    _, ws = done
    monkeypatch.setattr(module, "check_result_package", lambda _package: ["id X does not resolve"])
    assert module.build_package(ws) is None
    (gap,) = module.package_gaps(ws)
    assert "id X does not resolve" in gap
