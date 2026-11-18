from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    HypothesisSet,
    LiteratureBase,
    Lock,
)

from logos_eval import e2e_checks as checks
from logos_eval import e2e_recompute

FIXTURES = Path(__file__).parents[1] / "fixtures" / "so2025"
FILES = {
    DatasetSnapshot: "dataset_snapshot.json",
    HypothesisSet: "hypothesis_set.json",
    AnalysisPlan: "analysis_plan.json",
    Lock: "lock.json",
    EvidenceBundle: "evidence_bundle.json",
    LiteratureBase: "literature_base.json",
}
PROGRAM_MATCH = {"experiment_id": "H1-main", "status": "match"}
RARE = [f"zq-rare-respondent-{i:03d}" for i in range(5)]


def fixture_objects() -> dict[str, Any]:
    objects = {
        HANDOFF_SCHEMAS[cls]: json.loads((FIXTURES / name).read_text(encoding="utf-8"))
        for cls, name in FILES.items()
    }
    # The fixture run unsealed on another day than the timeline below.
    log = objects[HANDOFF_SCHEMAS[EvidenceBundle]]["envelope_log"]
    next(e for e in log if e["kind"] == "unseal")["unsealed_at"] = "2026-11-01T10:09:00Z"
    # The fixture run is older than the rules that change a next step and a statement behind a
    # closed gate, so its main verdicts take what the stage writes today.
    bundle = objects[HANDOFF_SCHEMAS[EvidenceBundle]]
    replayed = checks.replayed_verdicts(
        AnalysisPlan.model_validate(objects[HANDOFF_SCHEMAS[AnalysisPlan]]),
        EvidenceBundle.model_validate(bundle),
        DatasetSnapshot.model_validate(objects[HANDOFF_SCHEMAS[DatasetSnapshot]]),
    )
    fresh = {v["experiment_id"]: v for v in replayed}
    for verdict in bundle["verdicts"]:
        verdict.update(fresh.get(verdict["experiment_id"], {}))
    return objects


def event(seq: int, stage: str, type_: str, payload: dict[str, Any] | None = None, **more: Any):
    return {
        "seq": seq,
        "stage_key": stage,
        "stage_run_id": f"sr-{stage}",
        "type": type_,
        "ts": f"2026-11-01T10:{seq:02d}:00Z",
        "payload": payload or {},
        **more,
    }


def timeline(objects: dict[str, Any]) -> list[dict[str, Any]]:
    """Events of the five stages; the execution stage unseals at seq 9 and then shows a result."""
    result = objects[HANDOFF_SCHEMAS[EvidenceBundle]]["confirmatory_results"][0]
    return [
        event(1, "dataset", "run.gate_opened", {"gate_id": "g1"}),
        event(
            2, "dataset", "run.cost", {"usage": {"stage": {"input_tokens": 10, "output_tokens": 5}}}
        ),
        event(3, "hypothesis", "hypothesis.item", {"key": "cards", "state": "needs_you"}),
        event(4, "hypothesis", "hypothesis.agent.done", {"agent": "repair-cards"}),
        event(5, "hypothesis", "hypothesis.agent.tool", {"tool": "cannot_repair"}),
        event(6, "experiment_design", "run.gate_opened", {"gate_id": "g2"}),
        event(7, "execution", "execution.item", {"key": "envelope", "state": "green", "p": 0.5}),
        event(8, "execution", "execution.agent.done", {"agent": "repair-envelope"}),
        event(
            9, "execution", "execution.action", {"action": "execution.unseal", "outcome": "done"}
        ),
        event(10, "execution", "execution.result", {"estimate": result["estimate"]}),
        event(11, "writing", "writing.item", {"key": "paper", "state": "green"}),
    ]


def run_file() -> dict[str, Any]:
    stages = [
        {
            "stage_run_id": f"sr-{key}",
            "stage_key": key,
            "status": "ACCEPTED",
            "created_at": "2026-11-01T10:00:00Z",
            "finished_at": "2026-11-01T10:30:00Z",
        }
        for key in checks.STAGES
    ]
    answers = [{"stage": "dataset", "gate_id": "g1", "rule": "recommended option", "answer": {}}]
    return {"run_id": "r1", "stages": stages, "answers": answers, "failure": None}


def write_out(
    tmp_path: Path,
    objects: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    run: dict[str, Any] | None = None,
) -> Path:
    out = tmp_path / "out"
    (out / checks.OBJECTS_DIR).mkdir(parents=True)
    objects = fixture_objects() if objects is None else objects
    for schema_id, body in objects.items():
        path = out / checks.OBJECTS_DIR / checks.schema_filename(schema_id)
        path.write_text(json.dumps(body), encoding="utf-8")
    (out / checks.RUN_FILE).write_text(json.dumps(run or run_file()), encoding="utf-8")
    report = {"ok": True, "summary": {"match": 1}, "checks": [], "programs": [PROGRAM_MATCH]}
    (out / checks.RECOMPUTE_REPORT).write_text(json.dumps(report), encoding="utf-8")
    lines = [json.dumps(e) for e in (timeline(objects) if events is None else events)]
    (out / checks.EVENTS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def table(tmp_path: Path) -> Path:
    path = tmp_path / "table.csv"
    rows = ["Name,Pay,Note"] + [f"{cell},{1000 + i},ok" for i, cell in enumerate(RARE)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def statuses(proof: dict[str, Any]) -> dict[str, str]:
    return {c["key"]: c["status"] for c in proof["checks"]}


def saved_checks(out: Path) -> dict[str, checks.Check]:
    saved = checks.load_saved(out)
    return {
        "stages": checks.check_stages(saved.run),
        "chain": checks.check_hash_chain(saved.objects),
        "seal": checks.check_seal(saved.events, saved.objects, saved.run),
        "verdicts": checks.check_verdicts(saved.objects),
        "replicator": checks.check_replicator(saved.objects),
    }


def test_e2e_proof_of_a_good_run_passes_every_check_and_exits_zero(tmp_path: Path) -> None:
    out = write_out(tmp_path)
    proof = checks.build_proof(out, table(tmp_path))
    assert statuses(proof) == dict.fromkeys(statuses(proof), "pass"), proof["checks"]
    assert proof["overall"] == "pass" and checks.exit_code(proof) == 0
    checks.write_proof(out, proof)
    text = (out / checks.PROOF_MD).read_text(encoding="utf-8")
    assert "H1" in text and "H1-main" in text and "Hash chain" in text
    facts = proof["stage_facts"]
    assert facts["hypothesis"]["repair_attempts"] == 1 and facts["hypothesis"]["cannot_repair"] == 1
    assert facts["hypothesis"]["gaps"]["items_needing_the_researcher"] == ["cards"]
    assert facts["dataset"]["tokens"]["total"] == 15 and facts["dataset"]["questions_asked"] == 1
    assert facts["dataset"]["minutes"] == 30.0
    assert proof["verdicts"][0]["source_record_id"] == "H1-main"


def test_e2e_a_stage_that_is_not_accepted_fails_the_stage_check(tmp_path: Path) -> None:
    run = run_file()
    run["stages"][3]["status"] = "COMPLETED"
    run["failure"] = {"stage": "execution", "code": "X", "message": "m"}
    found = saved_checks(write_out(tmp_path, run=run))["stages"]
    assert found.status == checks.FAIL and "execution COMPLETED" in found.reason


def test_e2e_a_stage_that_never_started_fails_and_a_missing_run_file_is_unproven() -> None:
    run = run_file()
    run["stages"] = run["stages"][:2]
    assert checks.check_stages(run).status == checks.FAIL
    assert checks.check_stages({}).status == checks.UNPROVEN


def test_e2e_a_failed_stage_after_the_last_stage_is_listed_and_does_not_fail_the_check() -> None:
    run = run_file()
    run["stages"][4]["status"] = "FAILED"
    assert checks.check_stages(run).status == checks.FAIL
    scoped = checks.check_stages(run, "execution")
    assert scoped.status == checks.PASS and scoped.reason == "all 4 stages are ACCEPTED"
    assert scoped.detail["out_of_scope"] == {"writing": "FAILED"}
    run["stages"][3]["status"] = "COMPLETED"
    assert checks.check_stages(run, "execution").status == checks.FAIL


def test_e2e_a_changed_plan_breaks_the_lock_and_bundle_links(tmp_path: Path) -> None:
    objects = fixture_objects()
    objects[HANDOFF_SCHEMAS[AnalysisPlan]]["family_structure"]["order"] = ["H1"]
    found = saved_checks(write_out(tmp_path, objects))["chain"]
    broken = [i["link"] for i in found.detail["links"] if i["status"] == checks.FAIL]
    assert found.status == checks.FAIL
    assert "lock.spec_hash = hash of the plan" in broken
    assert "bundle.pinned[plan] = hash of the plan" in broken


def test_e2e_a_changed_split_digest_and_snapshot_version_fail_the_lock_links(
    tmp_path: Path,
) -> None:
    objects = fixture_objects()
    objects[HANDOFF_SCHEMAS[DatasetSnapshot]]["split"]["mask_digest"] = "0" * 64
    objects[HANDOFF_SCHEMAS[Lock]]["snapshot_version"] = 2
    found = saved_checks(write_out(tmp_path, objects))["chain"]
    broken = {i["link"] for i in found.detail["links"] if i["status"] == checks.FAIL}
    assert {
        "lock.split_digest = snapshot split digest",
        "lock.snapshot_version = snapshot.version",
    } <= broken


def test_e2e_a_link_the_objects_do_not_carry_is_unproven_not_passed(tmp_path: Path) -> None:
    objects = fixture_objects()
    objects[HANDOFF_SCHEMAS[AnalysisPlan]]["pinned"] = {}
    found = saved_checks(write_out(tmp_path, objects))["chain"]
    by_link = {i["link"]: i["status"] for i in found.detail["links"]}
    assert by_link["plan.pinned[snapshot] = hash of the snapshot"] == checks.UNPROVEN
    assert found.status != checks.PASS


def test_e2e_a_missing_lock_leaves_the_chain_unproven(tmp_path: Path) -> None:
    objects = fixture_objects()
    del objects[HANDOFF_SCHEMAS[Lock]]
    found = saved_checks(write_out(tmp_path, objects))["chain"]
    unproven = [i for i in found.detail["links"] if i["status"] == checks.UNPROVEN]
    assert found.status == checks.UNPROVEN and len(unproven) == 5
    assert all("was not saved" in i["reason"] for i in unproven)


def test_e2e_an_estimate_before_the_unseal_fails_the_seal_check(tmp_path: Path) -> None:
    objects = fixture_objects()
    leak = timeline(objects)
    leak[6]["payload"] = {"receipt": {"estimate": {"value": 0.1, "p_value": 0.3}}}
    found = saved_checks(write_out(tmp_path, events=leak))["seal"]
    assert found.status == checks.FAIL
    assert found.detail["leaks"][0]["seq"] == 7


def test_e2e_a_result_number_in_text_before_the_unseal_fails_the_seal_check(
    tmp_path: Path,
) -> None:
    events = timeline(fixture_objects())
    events[1]["stage_key"] = "dataset"
    events[1]["summary"] = "the estimate is 0.267622 so far"
    assert saved_checks(write_out(tmp_path, events=events))["seal"].status == checks.FAIL


def test_e2e_a_matcher_that_finds_nothing_after_the_unseal_is_unproven(tmp_path: Path) -> None:
    events = timeline(fixture_objects())[:9]  # the timeline ends at the unseal
    objects = fixture_objects()
    bundle = objects[HANDOFF_SCHEMAS[EvidenceBundle]]
    # The saved bundle holds none of the numbers either.
    for result in bundle["confirmatory_results"]:
        result["estimate"] = {"value": 1, "p_value": 1}
        result["permutation_p"] = None
    found = saved_checks(write_out(tmp_path, objects, events))["seal"]
    assert found.status == checks.UNPROVEN


def test_e2e_no_sign_of_the_unseal_is_unproven(tmp_path: Path) -> None:
    objects = fixture_objects()
    objects[HANDOFF_SCHEMAS[EvidenceBundle]]["envelope_log"] = []
    events = [e for e in timeline(objects) if e["type"] != "execution.action"]
    found = saved_checks(write_out(tmp_path, objects, events))["seal"]
    assert found.status == checks.UNPROVEN and "unseal" in found.reason


def test_e2e_the_logged_unseal_time_marks_the_cutoff_when_no_action_event_exists() -> None:
    bundle = EvidenceBundle.model_validate(fixture_objects()[HANDOFF_SCHEMAS[EvidenceBundle]])
    events = [e for e in timeline(fixture_objects()) if e["type"] != "execution.action"]
    stamped = copy.deepcopy(bundle.model_dump())
    stamped["envelope_log"] = [{"kind": "unseal", "unsealed_at": "2026-11-01T10:07:30Z"}]
    cutoff, source = checks.unseal_cutoff(events, EvidenceBundle.model_validate(stamped))
    assert cutoff == 8 and "time" in source


def test_e2e_a_changed_verdict_fails_the_judge_recompute(tmp_path: Path) -> None:
    objects = fixture_objects()
    objects[HANDOFF_SCHEMAS[EvidenceBundle]]["verdicts"][0]["verdict"] = "supported"
    found = saved_checks(write_out(tmp_path, objects))["verdicts"]
    assert found.status == checks.FAIL and "H1-main.verdict" in found.detail["diff"][0]


def test_e2e_a_comparison_sentence_of_another_rule_fails_the_judge_recompute(
    tmp_path: Path,
) -> None:
    objects = fixture_objects()
    assert saved_checks(write_out(tmp_path / "same", objects))["verdicts"].status == checks.PASS
    # a sentence the judge would not write: the replay writes the comparison rule again
    objects[HANDOFF_SCHEMAS[EvidenceBundle]]["verdicts"][0]["adjustment_note"] = (
        "The comparison set wide_adjustment lies outside the planned interval."
    )
    found = saved_checks(write_out(tmp_path / "other", objects))["verdicts"]
    assert found.status == checks.FAIL
    assert any("H1-main.adjustment_note" in d for d in found.detail["diff"])


def test_e2e_the_recompute_withholds_an_equivalent_verdict_a_timing_fork_contradicts(
    tmp_path: Path,
) -> None:
    objects = fixture_objects()
    plan = objects[HANDOFF_SCHEMAS[AnalysisPlan]]
    bundle = objects[HANDOFF_SCHEMAS[EvidenceBundle]]
    fork = plan["robustness"]["H3"]["forks"][0]
    fork.update(comparison="unconfirmed_timing_column", column="YearsCode")
    result = next(
        r for r in bundle["robustness"] if r["experiment_id"] == fork["program"]["experiment_id"]
    )
    main = next(r for r in bundle["confirmatory_results"] if r["experiment_id"] == "H3-main")
    main["estimate"].update(
        value=0.01, ci_low=-0.02, ci_high=0.04, ci90_low=-0.015, ci90_high=0.035, p_value=0.5
    )
    main["p"] = 0.5
    main["second_path"] = {"status": "equal"}  # computed twice: the order is what is missing

    def replay() -> dict[str, Any]:
        return next(
            v
            for v in checks.replayed_verdicts(
                AnalysisPlan.model_validate(plan),
                EvidenceBundle.model_validate(bundle),
                DatasetSnapshot.model_validate(objects[HANDOFF_SCHEMAS[DatasetSnapshot]]),
            )
            if v["experiment_id"] == "H3-main"
        )

    assert replay()["verdict"] == "equivalent"  # the fork inside the margin agrees
    result["estimate"].update(
        value=2.0, ci_low=1.8, ci_high=2.2, ci90_low=1.85, ci90_high=2.15, p_value=1e-9
    )
    result["p"] = 1e-9
    withheld = replay()
    assert withheld["verdict"] == "equivalent" and withheld["next_step"] == "confirm_order"
    found = saved_checks(write_out(tmp_path, objects))["verdicts"]
    assert found.status == checks.FAIL
    assert any(
        d.startswith("H3-main.next_step:") and d.endswith("judge 'confirm_order'")
        for d in found.detail["diff"]
    )


def test_e2e_a_next_step_that_ignores_a_failed_requirement_fails_the_recompute(
    tmp_path: Path,
) -> None:
    objects = fixture_objects()
    bundle = objects[HANDOFF_SCHEMAS[EvidenceBundle]]
    verdict = next(v for v in bundle["verdicts"] if v["experiment_id"] == "H1-main")
    verdict["flags"] = []  # no flag changes the step, so only the failed requirement can
    limited = {"status": "limited", "reason": "the data can only describe this pair"}
    sides = (
        "timing",
        "measurement",
        "sample_strength",
        "missing",
        "positivity",
        "cluster",
        "generalisation",
    )
    objects[HANDOFF_SCHEMAS[DatasetSnapshot]]["pair_fitness"] = [
        {
            "exposure": "RemoteWork",
            "outcome": "JobSat_score",
            **dict.fromkeys(sides, limited),
            "claim_ceiling": "descriptive",
        }
    ]
    # a pair the data can only describe needs data that can carry the claim
    verdict["next_step"] = "collect_more_data"
    verdict["next_step_note"] = next(
        v["next_step_note"]
        for v in checks.replayed_verdicts(
            AnalysisPlan.model_validate(objects[HANDOFF_SCHEMAS[AnalysisPlan]]),
            EvidenceBundle.model_validate(bundle),
            DatasetSnapshot.model_validate(objects[HANDOFF_SCHEMAS[DatasetSnapshot]]),
        )
        if v["experiment_id"] == "H1-main"
    )
    assert "dataset_fitness" in verdict["next_step_note"]
    assert saved_checks(write_out(tmp_path / "kept", objects))["verdicts"].status == checks.PASS
    verdict["next_step"] = "write_paper"
    found = saved_checks(write_out(tmp_path / "ignored", objects))["verdicts"]
    assert found.status == checks.FAIL
    assert found.detail["diff"] == [
        "H1-main.next_step: bundle 'write_paper', judge 'collect_more_data'"
    ]


def test_e2e_a_missing_bundle_leaves_verdicts_and_replicator_unproven(tmp_path: Path) -> None:
    objects = fixture_objects()
    events = timeline(objects)
    del objects[HANDOFF_SCHEMAS[EvidenceBundle]]
    found = saved_checks(write_out(tmp_path, objects, events))
    assert found["verdicts"].status == checks.UNPROVEN
    assert found["replicator"].status == checks.UNPROVEN


def test_e2e_unequal_replicator_hashes_fail(tmp_path: Path) -> None:
    objects = fixture_objects()
    entry = objects[HANDOFF_SCHEMAS[EvidenceBundle]]["replicator_report"]["entries"][2]
    entry["now"], entry["equal"] = "f" * 64, True  # a flag that lies is not trusted
    found = saved_checks(write_out(tmp_path, objects))["replicator"]
    assert found.status == checks.FAIL and found.detail["unequal"] == ["H3-main"]


def test_e2e_a_row_of_the_table_in_the_out_folder_fails_the_leak_check(tmp_path: Path) -> None:
    out = write_out(tmp_path)
    csv_path = table(tmp_path)
    assert checks.check_no_row_leak(csv_path, out).status == checks.PASS
    (out / "notes.txt").write_text(f"respondent {RARE[3]} said", encoding="utf-8")
    found = checks.check_no_row_leak(csv_path, out)
    assert found.status == checks.FAIL and found.detail["leaked"] == 1


def test_e2e_leak_check_is_unproven_without_a_table_or_a_rare_cell(tmp_path: Path) -> None:
    out = write_out(tmp_path)
    assert checks.check_no_row_leak(None, out).status == checks.UNPROVEN
    plain = tmp_path / "plain.csv"
    plain.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    assert checks.check_no_row_leak(plain, out).status == checks.UNPROVEN


def test_e2e_leak_check_looks_for_row_ids_of_a_purely_numeric_table(tmp_path: Path) -> None:
    out = write_out(tmp_path)
    numeric = tmp_path / "numeric.csv"
    numeric.write_text("id,x\n100123,1.5\n100124,2.5\n", encoding="utf-8")
    (out / "notes.txt").write_text("an estimate of 0.1001234 and 7100123", encoding="utf-8")
    assert checks.check_no_row_leak(numeric, out).status == checks.PASS
    (out / "notes.txt").write_text('{"input_tokens": 100124}', encoding="utf-8")
    assert checks.check_no_row_leak(numeric, out).status == checks.PASS
    (out / "notes.txt").write_text('{"student_id": 100124}', encoding="utf-8")
    found = checks.check_no_row_leak(numeric, out)
    assert found.status == checks.FAIL and found.detail["leaked"] == 1


def test_e2e_facts_are_unproven_when_a_stage_has_no_event(tmp_path: Path) -> None:
    events = [e for e in timeline(fixture_objects()) if e["stage_key"] != "dataset"]
    proof = checks.build_proof(write_out(tmp_path, events=events), table(tmp_path))
    assert statuses(proof)["facts"] == checks.UNPROVEN
    assert proof["overall"] == checks.UNPROVEN and checks.exit_code(proof) == 1


def test_e2e_one_failed_check_makes_the_exit_code_one(tmp_path: Path) -> None:
    run = run_file()
    run["stages"][0]["status"] = "FAILED"
    proof = checks.build_proof(write_out(tmp_path, run=run), table(tmp_path))
    assert proof["overall"] == checks.FAIL and checks.exit_code(proof) == 1


@pytest.mark.parametrize("statuses_", [["pass", "unproven"], ["pass", "fail", "unproven"]])
def test_e2e_rollup_never_turns_unproven_into_pass(statuses_: list[str]) -> None:
    assert checks.rollup(statuses_) != checks.PASS


def write_report(out: Path, report: dict[str, Any] | None) -> checks.Check:
    path = out / checks.RECOMPUTE_REPORT
    if report is None:
        path.unlink()
    else:
        path.write_text(json.dumps(report), encoding="utf-8")
    return checks.check_recompute(out)


def test_e2e_recompute_passes_when_the_report_is_ok(tmp_path: Path) -> None:
    assert write_report(write_out(tmp_path), None).status == checks.UNPROVEN
    ok = {"ok": True, "programs": [PROGRAM_MATCH], "checks": [{"name": "file", "status": "match"}]}
    assert write_report(write_out(tmp_path / "a"), ok).status == checks.PASS


def test_e2e_recompute_mismatch_in_a_program_or_an_input_fails(tmp_path: Path) -> None:
    bad = {"experiment_id": "H1-main", "status": "mismatch"}
    report = {"ok": False, "programs": [bad], "checks": []}
    result = write_report(write_out(tmp_path), report)
    assert result.status == checks.FAIL and "H1-main" in result.reason
    report = {"ok": False, "programs": [], "checks": [{"name": "split", "status": "mismatch"}]}
    result = write_report(write_out(tmp_path / "b"), report)
    assert result.status == checks.FAIL and "split" in result.reason


def test_e2e_recompute_unproven_programs_are_named_and_never_pass(tmp_path: Path) -> None:
    open_ = {"experiment_id": "H2-main", "status": "unproven", "reason": "family not covered"}
    report = {"ok": False, "programs": [PROGRAM_MATCH, open_], "checks": []}
    result = write_report(write_out(tmp_path), report)
    assert result.status == checks.UNPROVEN
    assert "1 of 2" in result.reason and "family not covered" in result.reason


def test_e2e_recompute_absent_report_is_unproven_and_names_the_command(tmp_path: Path) -> None:
    result = write_report(write_out(tmp_path), None)
    assert result.status == checks.UNPROVEN and "e2e_recompute" in result.reason


def test_e2e_contract_valid_set_passes_and_names_the_version(tmp_path: Path) -> None:
    saved = checks.load_saved(write_out(tmp_path))
    result = checks.check_contract(saved.objects, saved.run)
    assert result.status == checks.PASS and checks.CONTRACT_VERSION in result.reason
    assert HANDOFF_SCHEMAS[LiteratureBase] in result.detail["paper_reads"]


def test_e2e_contract_corrupted_object_fails(tmp_path: Path) -> None:
    objects = fixture_objects()
    objects[HANDOFF_SCHEMAS[Lock]]["unknown_field_for_the_test"] = 1
    objects[HANDOFF_SCHEMAS[Lock]].pop("id", None)
    saved = checks.load_saved(write_out(tmp_path, objects=objects))
    result = checks.check_contract(saved.objects, saved.run)
    assert result.status == checks.FAIL and HANDOFF_SCHEMAS[Lock] in result.reason


def test_e2e_contract_missing_object_fails_once_execution_ended_and_not_before(
    tmp_path: Path,
) -> None:
    objects = fixture_objects()
    del objects[HANDOFF_SCHEMAS[LiteratureBase]]
    saved = checks.load_saved(write_out(tmp_path, objects=objects))
    result = checks.check_contract(saved.objects, saved.run)
    assert result.status == checks.FAIL and HANDOFF_SCHEMAS[LiteratureBase] in result.reason
    running = run_file()
    running["stages"][3]["status"] = "RUNNING"
    assert checks.check_contract(saved.objects, running).status == checks.UNPROVEN


PACKAGE = (
    Path(__file__).parents[2] / "packages/contract/tests/fixtures/experiment_result_dropout.json"
)


def saved_with_package(tmp_path: Path, edit=None) -> checks.Saved:
    out = write_out(tmp_path)
    body = json.loads(PACKAGE.read_text(encoding="utf-8"))
    if edit:
        edit(body)
    path = out / checks.OBJECTS_DIR / checks.schema_filename(PLATFORM_EXPERIMENT_RESULT)
    path.write_text(json.dumps(body), encoding="utf-8")
    return checks.load_saved(out)


def test_e2e_result_package_valid_one_passes(tmp_path: Path) -> None:
    result = checks.check_result_package_saved(saved_with_package(tmp_path).objects)
    assert result is not None and result.status == checks.PASS
    assert result.detail["status"] == "complete"


def test_e2e_result_package_not_saved_makes_no_check(tmp_path: Path) -> None:
    saved = checks.load_saved(write_out(tmp_path))
    assert checks.check_result_package_saved(saved.objects) is None


def test_e2e_result_package_with_a_dangling_id_fails_and_names_it(tmp_path: Path) -> None:
    def break_it(body: dict[str, Any]) -> None:
        body["results"]["comparisons"][0]["run_ids"] = ["no-such-run"]

    result = checks.check_result_package_saved(saved_with_package(tmp_path, break_it).objects)
    assert result is not None and result.status == checks.FAIL and "no-such-run" in result.reason


def test_e2e_result_package_that_breaks_the_contract_or_is_blocked_fails(tmp_path: Path) -> None:
    shapeless = saved_with_package(tmp_path, lambda body: body.pop("design"))
    result = checks.check_result_package_saved(shapeless.objects)
    assert result is not None and result.status == checks.FAIL
    assert "contract" in result.reason
    blocked = saved_with_package(tmp_path / "b", lambda body: body.update(status="blocked"))
    result = checks.check_result_package_saved(blocked.objects)
    assert result is not None and result.status == checks.FAIL and "blocked" in result.reason


def counter_events() -> list[dict[str, Any]]:
    def done(seq: int, agent: str, reason: str, **more: Any) -> dict[str, Any]:
        return event(
            seq, "dataset", "dataset.agent.done", {"agent": agent, "reason": reason, **more}
        )

    return [
        event(1, "dataset", "dataset.item", {"key": "a", "state": "red"}),
        done(2, "repair-a", "accepted", tool_errors=2, rejections=1),
        event(3, "dataset", "dataset.item", {"key": "a", "state": "green"}),
        event(4, "dataset", "dataset.item", {"key": "a", "state": "red"}),
        event(5, "dataset", "dataset.item", {"key": "b", "state": "needs_you"}),
        done(6, "repair-b", "no accepted answer within 12 turns", tool_errors="1"),
        done(7, "profile", "accepted"),
        event(8, "dataset", "dataset.action", {"action": "x", "outcome": "done"}),
        event(9, "dataset", "dataset.action", {"action": "y", "outcome": "refused"}),
        event(10, "dataset", "dataset.review", {"round": 1, "findings": 5, "blocking": 2}),
        event(11, "dataset", "dataset.inbox_item", {"id": "i1"}),
        event(12, "dataset", "run.gate_opened", {"gate_id": "g"}),
        event(13, "dataset", "dataset.agent.tool", {"result": "AskLimitReached: limit reached"}),
    ]


def test_e2e_counters_come_from_the_events_and_count_a_regression(tmp_path: Path) -> None:
    out = write_out(tmp_path, events=counter_events())
    proof = checks.build_proof(out, None)
    dataset = proof["counters"]["dataset"]
    assert dataset["repairs_started"] == 2 and dataset["repairs_green"] == 1
    assert dataset["repairs_not_accepted"] == 1
    assert dataset["items_left_red"] == 1 and dataset["items_left_needs_you"] == 1
    assert dataset["regressions"] == 1
    assert dataset["actions"] == {"done": 1, "refused": 1}
    assert (dataset["review_rounds"], dataset["review_findings"], dataset["review_blocking"]) == (
        1,
        5,
        2,
    )
    assert dataset["inbox_items"] == 1 and dataset["gates_opened"] == 1
    assert (dataset["tool_errors"], dataset["rejections"]) == (3, 1)
    assert dataset["ask_limit_mentions"] == 1
    assert proof["counters"]["execution"]["repairs_started"] == 0
    assert all(c["key"] != "counters" for c in proof["checks"])
    checks.write_proof(out, proof)
    assert "## Counters" in (out / checks.PROOF_MD).read_text(encoding="utf-8")


def test_e2e_recompute_command_is_isolated_and_imports_no_logos_module(tmp_path: Path) -> None:
    argv = e2e_recompute.command(tmp_path / "out", tmp_path / "t.csv")
    assert argv[argv.index("python") + 1] == "-I" and "--no-project" in argv
    withs = [argv[i + 1] for i, a in enumerate(argv) if a == "--with"]
    assert sorted(withs) == ["pandas", "scipy", "statsmodels"]
    assert Path(argv[argv.index("-I") + 1]).name == "recompute.py"
    assert Path(argv[argv.index("-I") + 1]).is_file()
    assert str(tmp_path / "out" / checks.RECOMPUTE_REPORT) == argv[-1]
    assert "-m" not in argv and "PYTHONPATH" not in " ".join(argv)


def test_e2e_proof_is_written_again_after_the_recomputation_and_says_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = write_out(tmp_path)
    (out / checks.RECOMPUTE_REPORT).unlink()
    csv_file = table(tmp_path)
    checks.write_proof(out, checks.build_proof(out, csv_file))
    assert "| unproven |" in (out / checks.PROOF_MD).read_text(encoding="utf-8")
    report = {"ok": True, "programs": [PROGRAM_MATCH], "checks": []}

    real_run = e2e_recompute.subprocess.run

    def fake_run(argv: list[str], **kwargs: Any) -> Any:
        if argv[0] == "git":
            return real_run(argv, **kwargs)
        (out / checks.RECOMPUTE_REPORT).write_text(json.dumps(report), encoding="utf-8")
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(e2e_recompute.subprocess, "run", fake_run)
    assert e2e_recompute.main(["--out", str(out), "--csv", str(csv_file)]) == 0
    proof = json.loads((out / checks.PROOF_JSON).read_text(encoding="utf-8"))
    assert statuses(proof)["recompute"] == "pass"
    assert "unproven" not in (out / checks.PROOF_MD).read_text(encoding="utf-8")


def test_e2e_proof_records_the_commit_and_the_scorer_hash_and_says_not_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checks, "FROZEN_FILE", tmp_path / "no_such_file")
    out = write_out(tmp_path)
    proof = checks.build_proof(out, table(tmp_path))
    info = proof["provenance"]
    assert info["commit"] == checks.git_head() and info["freeze"] == checks.NOT_FROZEN
    assert info["scorer_sha256"] == hashlib.sha256(Path(checks.__file__).read_bytes()).hexdigest()
    assert "freeze" not in statuses(proof) and proof["overall"] == checks.PASS
    checks.write_proof(out, proof)
    text = (out / checks.PROOF_MD).read_text(encoding="utf-8")
    assert "Not frozen" in text and info["scorer_sha256"] in text


def test_e2e_freeze_check_fails_when_the_commit_differs_and_passes_when_it_is_equal(
    tmp_path: Path,
) -> None:
    out = write_out(tmp_path)
    head = checks.git_head()
    assert head
    frozen_file = tmp_path / "frozen_commit"
    frozen_file.write_text(head, encoding="utf-8")
    same = checks.build_proof(out, table(tmp_path), frozen=frozen_file)
    assert statuses(same)["freeze"] == checks.PASS and same["overall"] == checks.PASS
    other = checks.build_proof(out, table(tmp_path), frozen="0" * 40)
    assert statuses(other)["freeze"] == checks.FAIL
    assert other["overall"] == checks.FAIL and checks.exit_code(other) == 1
    checks.write_proof(out, other)
    assert "differs from the frozen" in (out / checks.PROOF_MD).read_text(encoding="utf-8")


def test_e2e_freeze_reads_the_commit_saved_at_the_start_of_the_run_before_the_head_now(
    tmp_path: Path,
) -> None:
    head = checks.git_head()
    assert head
    started_at = "1" * 40
    out = write_out(tmp_path, run={**run_file(), "commit": started_at})
    proof = checks.build_proof(out, table(tmp_path), frozen=started_at)
    assert proof["provenance"]["commit"] == started_at
    assert statuses(proof)["freeze"] == checks.PASS
    # positive control: the HEAD of this checkout is not the commit of the run
    other = checks.build_proof(out, table(tmp_path), frozen=head)
    assert statuses(other)["freeze"] == checks.FAIL
    # a saved run without the commit falls back to the HEAD now
    plain = checks.build_proof(write_out(tmp_path / "old"), table(tmp_path), frozen=head)
    assert plain["provenance"]["commit"] == head and statuses(plain)["freeze"] == checks.PASS
