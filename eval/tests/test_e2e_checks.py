from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    HypothesisSet,
    Lock,
)

from logos_eval import e2e_checks as checks

FIXTURES = Path(__file__).parents[1] / "fixtures" / "so2025"
FILES = {
    DatasetSnapshot: "dataset_snapshot.json",
    HypothesisSet: "hypothesis_set.json",
    AnalysisPlan: "analysis_plan.json",
    Lock: "lock.json",
    EvidenceBundle: "evidence_bundle.json",
}
RARE = [f"zq-rare-respondent-{i:03d}" for i in range(5)]


def fixture_objects() -> dict[str, Any]:
    objects = {
        HANDOFF_SCHEMAS[cls]: json.loads((FIXTURES / name).read_text(encoding="utf-8"))
        for cls, name in FILES.items()
    }
    # The fixture run unsealed on another day than the timeline below.
    log = objects[HANDOFF_SCHEMAS[EvidenceBundle]]["envelope_log"]
    next(e for e in log if e["kind"] == "unseal")["unsealed_at"] = "2026-11-01T10:09:00Z"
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
    """Events of the four stages; the execution stage unseals at seq 9 and then shows a result."""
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
