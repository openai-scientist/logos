"""Export the Platform-owned wire contract without importing application services."""

import argparse
import json
from pathlib import Path
from typing import Any

import logos_contract as c
from logos_contract.activity import _REGISTRY as CONTENT_KINDS
from logos_contract.events import (
    EmptyPayload,
    PhaseChanged,
    StepChanged,
)

CONTRACT = Path(__file__).resolve().parents[1] / "contract"


def _models(parent: type[c.ContractModel]) -> dict[str, type[c.ContractModel]]:
    result = {}
    for model in parent.__subclasses__():
        # Artifact bodies (`logos_contract.artifacts`) and hand-off objects
        # (`logos_contract.handoff`) are stage-to-stage files, not Platform wire models; importing
        # them elsewhere must not add them here.
        if model.__module__.startswith("logos_contract.") and not model.__module__.startswith(
            ("logos_contract.artifacts", "logos_contract.handoff")
        ):
            result[model.__name__] = model
        result.update(_models(model))
    return result


WIRE_MODELS = _models(c.ContractModel)
DIRECTORIES = (
    "",  # manifest.json
    "schema",
    "examples",
    "pi/schema",
    "pi/examples",
    "activity/schema",
    "activity/examples",
)


def folder(model: type[c.ContractModel]) -> str:
    """The PI contract has its own folder so engines vendor only what they implement."""
    return "pi/" if model.__module__ == "logos_contract.pi" else ""


def example_payloads() -> tuple[dict[str, Any], dict[str, Any]]:
    now = "2026-10-14T00:00:00Z"
    model = {"provider": "openai_compatible", "model": "draft-example", "api_key": "example-only"}
    models = {"stage": model, "review": model | {"model": "review-example"}}
    ref = {
        "artifact_id": "a1",
        "schema": "hypothesis.hypotheses/v2",
        "version": 1,
        "sha256": "0" * 64,
        "download_url": "http://platform.test/internal/artifacts/a1",
        "primary": True,
    }
    anchor = {"artifact_id": "a1", "locator": "item:H1/falsification_criteria"}
    envelope_result = {"value": 0.4, "p_value": 0.01}
    envelope_entry = {
        "lock_id": "lock",
        "spec_hash": "0" * 64,
        "entry_id": "H1-main",
        "kind": "confirmatory",
        "job_id": "j1",
        "finished_at": "2026-10-14T00:00:00.000000Z",
        "result": envelope_result,
        "result_sha256": c.result_sha256(envelope_result),
    }
    finding = {
        "finding_id": "F1-1",
        "anchor": anchor,
        "severity": "major",
        "kind": "fix",
        "category": "baseline",
        "issue": "Describe the baseline",
        "author": "researcher",
    }
    gate = {
        "gate_id": "g1",
        "kind": "artifact_review",
        "step_key": "work",
        "header": "Result",
        "prompt": "Review result",
        "artifact_ids": ["a1"],
        "selection": {
            "key": "hypothesis_ids",
            "noun_singular": "hypothesis",
            "noun_plural": "hypotheses",
            "valid_ids": ["H1", "H2"],
        },
        "opened_at": now,
    }
    charter = {
        "objectives": ["Compare A and B"],
        "success_criteria": ["A beats B by 3 points"],
    }
    research_case = {
        "version": 2,
        "status": "settled",
        "intent": {
            "kind": "compare",
            "text": "Choose a retrieval method for the lab's search tool",
        },
        "problem": {
            "text": "Does retrieval method A beat method B on long documents?",
            "source": "researcher",
        },
        "context": "The lab searches long technical reports.",
        "constraints": ["Use public benchmarks only"],
        "references": [{"citation": "10.1000/example.2024.1", "note": "The original method A"}],
        "domains": ["information retrieval"],
        "charter": charter,
    }
    describe_column = {
        "name": "age_years",
        "type": "integer",
        "nullable": True,
        "n_missing": 12,
        "n_distinct": 64,
    }
    case_dataset = {
        "dataset_version_id": "d1",
        "snapshot_sha256": "1" * 64,
        "card_sha256": "2" * 64,
        "storage": "platform",
    }
    estimate = {
        "metric": "mean_difference",
        "value": 0.4,
        "ci_low": 0.1,
        "ci_high": 0.7,
        "ci90_low": 0.15,
        "ci90_high": 0.65,
        "p_value": 0.01,
        "n_used": 120,
    }
    diagnostic = {"check": "vif_above_10", "value": 2.1, "bad": False}
    job_result = {
        "status": "done",
        "runner_version": "example",
        "table": [{"hash": "3" * 64}],
    }
    ingest_report = {
        "source": {"filename": "data.csv", "format": "csv", "sha256": "1" * 64},
        "measures": {"score": "scale"},
    }
    profile_result = {
        "report": ingest_report,
        "variables": [
            {
                "name": "score",
                "position": 0,
                "type": "numeric",
                "measure": "scale",
                "measure_source": "code",
                "summary": {"n_valid": 120, "n_missing": 0},
            }
        ],
        "n_rows": 120,
        "split": {
            "seed": 1,
            "exploration_fraction": 0.3,
            "n_exploration": 36,
            "n_confirmation": 84,
        },
        "disclosure": "standard",
    }
    job_request = {
        "kind": "table",
        "dataset_version_id": "d1",
        "snapshot_sha256": "1" * 64,
        "table": {"filename": "data.csv", "calls": [{"op": "hash"}]},
    }
    request = {
        "contract_version": c.CONTRACT_VERSION,
        "platform_run_id": "r1",
        "stage_run_id": "s1",
        "stage_key": "hypothesis",
        "interaction_mode": "light",
        "models": models,
        "token_budget": 4000000,
        "callback_url": "http://platform.test/api/v1/internal/engines/hypothesis/runs/s1",
        "inputs": {"params": {"case": research_case}},
    }
    consult_ref = ref | {
        "role": "primary",
        "stage_key": "hypothesis",
        "stage_run_id": "s1",
        "size_bytes": 1024,
    }
    pi_decision = {"action": "accept", "selection": {"hypothesis_ids": ["H1"]}}
    obligation = {
        "obligation_id": "R1",
        "source_stage_key": "hypothesis",
        "item_id": "H1",
        "finding_id": "F4-1",
        "text": "The baseline is not named",
        "target_stage_key": "experiment_design",
        "status": "controlled",
        "locator": "plan:baselines",
        "checked_by": "c2",
    }
    pi_result = {
        "consultation_id": "c1",
        "status": "decided",
        "decision": pi_decision,
        "rationale": "H1 fits the charter",
        "confidence": 0.7,
        "handoff": ["Keep the baseline from the charter"],
        "brief": "Accepted H1.",
        "directives_applied": [{"entry_id": "n1", "how": "Small models only"}],
        "trace": [{"actor": "pi", "tool": "read_artifact", "summary": "Read hypothesis H1"}],
    }
    claim_source = {"kind": "result", "id": "e1/E1"}
    claim = {
        "claim_id": "C1",
        "text": "Misleading passages raise the error rate",
        "kind": "empirical",
        "sources": [claim_source],
        "grade": "B",
        "status": "sourced",
    }
    report_record = {
        "record_id": "e1/E1",
        "analysis_id": "E1",
        "hypothesis_ids": ["H1"],
        "role": "primary",
        "verdict": "supported",
        "grade": "B",
        "confirmatory": True,
    }
    attempt_count = {"hypothesis_id": "H1", "analyses": 1, "not_tested": 0}
    pi_report = {
        "schema": c.PI_REPORT,
        "platform_run_id": "run-1",
        "text": "H1 is supported by one confirmatory analysis.",
        "claims": [claim],
        "records": [report_record],
        "attempts": [attempt_count],
        "job_attempts": 1,
    }
    consult_request = {
        "contract_version": c.CONTRACT_VERSION,
        "consultation_id": "c1",
        "platform_run_id": "r1",
        "kind": "stage_outcome",
        "interaction_mode": "light",
        "authority": "decide",
        "case": research_case,
        "profile": {"domain": "information retrieval"},
        "situation": {
            "stage_key": "hypothesis",
            "stage_run_id": "s1",
            "iteration": 1,
            "max_iterations": 3,
            "pipeline": [
                {"stage_key": "hypothesis", "engine": "hypothesis", "status": "COMPLETED"}
            ],
            "budget": {"limit_tokens": 4000000},
        },
        "allowed": [{"action": "accept", "selection_key": "hypothesis_ids"}],
        "artifacts": [consult_ref],
        "notebook": [
            {
                "kind": "directive",
                "text": "Prefer small models",
                "actor": "user",
                "at": now,
                "entry_id": "n1",
            }
        ],
        "obligations": [obligation],
        "models": {"lead": model},
        "settings": {"llm_timeout_seconds": 180, "contact_email": "lab@example.org"},
        "token_budget": 600000,
        "callback_url": "http://platform.test/api/v1/internal/pi/consultations/c1/result",
    }
    activity = {
        "source_seq": 1,
        "type": "hypothesis.screen.scored",
        "class": "activity",
        "phase": "drafting",
        "step_key": "screen",
        "actor": "screener",
        "summary": "Scored one paper",
        "occurred_at": now,
    }
    delivered = {
        "artifact_id": "a1",
        "schema": "hypothesis.hypotheses/v2",
        "version": 1,
        "primary": True,
    }
    leakage_rows = {
        "seed_sha256": "0" * 64,
        "fractions": {"exploration": 0.3, "confirmation": 0.7},
        "parts": ["exploration"],
        "outcomes": ["score"],
    }
    samples = {
        "Charter": charter,
        "Intent": research_case["intent"],
        "Problem": research_case["problem"],
        "Reference": research_case["references"][0],
        "ResearchCase": research_case,
        "CaseDataset": case_dataset,
        "Estimate": estimate,
        "DiagnosticResult": diagnostic,
        "NegativeControl": {"k": 20, "n_significant": 1},
        "JobResult": job_result,
        "JobLimits": {},
        "NodeReceipt": {"body_json": '{"version":1}', "signature": "0" * 128},
        "ProfileOptions": {},
        "ProfileAsk": {"options": {}, "filename": "data.csv"},
        "IngestReport": ingest_report,
        "ProfileResult": profile_result,
        "Recomputed": {
            "name": "score",
            "summary": {"n_valid": 120, "n_missing": 0},
            "absent_codes": ["-9"],
        },
        "LocalDatasetRegistration": {
            "name": "Workplace survey",
            "original_filename": "data.csv",
            "sha256": "1" * 64,
            "size_bytes": 4096,
            "row_count": 120,
            "column_names": ["score"],
            "disclosure": "strict",
            "dictionary": {
                "unit_of_observation": "person",
                "columns": [
                    {"alias": "v1", "kind": "continuous", "role": "outcome", "sensitivity": "none"}
                ],
            },
            "manifest": {
                "name": "workplace-snapshot",
                "resources": [
                    {
                        "name": "survey",
                        "path": "survey.csv",
                        "format": "csv",
                        "bytes": 4096,
                        "hash": "sha256:" + "1" * 64,
                    }
                ],
                "sources": [{"title": "Workplace database"}],
                "source_kind": "database",
                "query_digest": "d" * 64,
                "licence_class": "unknown",
                "checksum_state": "unverifiable",
                "as_of": now,
            },
        },
        "LocalColumnEntry": {
            "alias": "v1",
            "kind": "continuous",
            "role": "outcome",
            "sensitivity": "none",
        },
        "LocalDictionary": {
            "unit_of_observation": "person",
            "columns": [
                {"alias": "v1", "kind": "continuous", "role": "outcome", "sensitivity": "none"}
            ],
        },
        "NodeFamily": {
            "family": "missingness_band",
            "kind": "table",
            "op": "quality",
            "scopes": ["whole"],
            "max_calls": 1,
        },
        "CapabilityManifest": {
            "contract_version": "1",
            "node_version": "0.1.0",
            "families": [
                {
                    "family": "missingness_band",
                    "kind": "table",
                    "op": "quality",
                    "scopes": ["whole"],
                    "max_calls": 1,
                },
                {
                    "family": "data_card",
                    "kind": "profile",
                    "op": None,
                    "scopes": ["whole"],
                    "max_calls": 1,
                },
            ],
            "floors": {"min_cell": 5, "k_min": 5},
            "isolation": "appcontainer",
            "runtime_pin_sha256": "0" * 64,
        },
        "LocalDatasetRegistered": {
            "dataset_id": "ds1",
            "dataset_version_id": "d1",
            "version_number": 1,
        },
        "JobContext": {
            "run_id": "r1",
            "stage": "dataset",
            "step_key": "profile",
            "step_index": 1,
            "steps_total": 12,
            "step_label": "Build data card",
        },
        "ExposureScanArgs": {
            "outcomes": ["score"],
            "exposures": ["candidate"],
            "min_rows": 30,
            "min_cell": 5,
            "mask_digest": "1" * 64,
            "rows": leakage_rows,
        },
        "LeakageRows": leakage_rows,
        "LeakageArgs": {
            "outcome": "score",
            "columns": ["candidate"],
            "threshold": 0.95,
            "mask_digest": "1" * 64,
            "rows": leakage_rows,
        },
        "JobRequest": job_request,
        "TableCall": {"op": "complete", "args": {"groups": [["score", "group"]]}},
        "TableRecipe": {
            "steps": [
                {
                    "kind": "set_invalid_missing",
                    "column": "score",
                    "cites": "check:score_range",
                    "check_id": "score_range",
                }
            ],
            "checks": [
                {
                    "id": "score_range",
                    "kind": "range",
                    "columns": ["score"],
                    "params": {"min": 0, "max": 10},
                    "source_mark": "codebook",
                }
            ],
        },
        "TableAsk": {
            "filename": "data.csv",
            "calls": [{"op": "complete", "args": {"groups": [["score", "group"]]}}],
        },
        "ExecutionAsk": {
            "op": "prelude",
            "filename": "data.csv",
            "snapshot": {"id": "snapshot", "version": 1},
            "plan": {"id": "plan", "version": 1},
            "min_cell": 5,
        },
        "EnvelopeEntry": envelope_entry,
        "EnvelopeReceipt": {"entry_id": "H1-main", "received_at": "2026-10-14T00:00:01.000000Z"},
        "UnsealRequest": {
            "lock_id": "lock",
            "spec_hash": "0" * 64,
            "entry_ids": ["H1-main"],
            "approved_by": "auto",
            "contract_status": {"confirmatory": "green"},
        },
        "UnsealResult": {
            "lock_id": "lock",
            "unsealed_at": "2026-10-14T00:00:02.000000Z",
            "last_confirmatory_at": "2026-10-14T00:00:01.000000Z",
            "approved_by": "auto",
            "entries": [envelope_entry],
        },
        "SourceKind": {
            "key": "zenodo",
            "family": "repository",
            "runs_on": "platform",
            "needs_credential": False,
            "checksum": "md5",
        },
        "DescribeColumn": {
            "name": "age_years",
            "type": "integer",
            "nullable": True,
            "n_missing": 12,
            "n_distinct": 64,
        },
        "DescribeTable": {
            "name": "responses",
            "schema_name": "public",
            "columns": [describe_column],
            "n_rows": 2400,
            "size_bytes": 184_320,
        },
        "DescribeFile": {
            "filename": "survey.csv",
            "format": "csv",
            "url": "https://zenodo.org/records/1234567/files/survey.csv",
            "size_bytes": 184_320,
            "published_sha256": "a" * 64,
            "published_md5": "b" * 32,
        },
        "DescribeCard": {
            "source_kind": "zenodo",
            "record_id": "1234567",
            "title": "Workplace survey 2024",
            "description": "One row per respondent, collected in 2024.",
            "licence": "CC-BY-4.0",
            "licence_class": "attribution",
            "tables": [{"name": "responses", "columns": [describe_column]}],
            "files": [
                {
                    "filename": "survey.csv",
                    "format": "csv",
                    "published_sha256": "a" * 64,
                }
            ],
            "n_rows": 2400,
            "size_bytes": 184_320,
            "as_of": now,
        },
        "ManifestResource": {
            "name": "survey",
            "path": "survey.csv",
            "format": "csv",
            "bytes": 184_320,
            "hash": "sha256:" + "a" * 64,
        },
        "ManifestLicence": {"name": "CC-BY-4.0", "title": "Creative Commons Attribution 4.0"},
        "ManifestSource": {
            "title": "Workplace survey 2024",
            "path": "https://zenodo.org/records/1234567",
        },
        "SnapshotManifest": {
            "name": "workplace-survey-2024",
            "resources": [
                {
                    "name": "survey",
                    "path": "survey.csv",
                    "format": "csv",
                    "bytes": 184_320,
                    "hash": "sha256:" + "a" * 64,
                }
            ],
            "licenses": [{"name": "CC-BY-4.0"}],
            "sources": [{"title": "Workplace survey 2024"}],
            "source_kind": "zenodo",
            "record_id": "1234567",
            "licence_class": "attribution",
            "checksum_state": "verified",
            "published_sha256": "a" * 64,
            "as_of": now,
        },
        "DatasetImport": {
            "source": "zenodo",
            "record_id": "1234567",
            "doi": "10.5281/zenodo.1234567",
            "file_url": "https://zenodo.org/records/1234567/files/survey.csv",
            "filename": "survey.csv",
            "title": "Workplace survey 2024",
            "license": "CC-BY-4.0",
            "citation": "Author (2024). Workplace survey 2024. Zenodo.",
            "source_url": "https://zenodo.org/records/1234567",
            "published_sha256": "a" * 64,
            "licence_confirmed": False,
        },
        "ExtraSource": {
            "artifact_id": "a2",
            "role": "validation",
            "filename": "survey_2026.csv",
            "licence": "ODbL-1.0",
        },
        "JobState": {"job_id": "j1", "state": "finished", "result": job_result},
        "Seal": {
            "seal_id": "seal1",
            "research_run_id": "r1",
            "plan_sha256": "5" * 64,
            "spec_sha256": "4" * 64,
            "case_version": 2,
            "dataset_version_id": "d1",
            "snapshot_sha256": "1" * 64,
            "card_sha256": "2" * 64,
            "split_mask_sha256": "3" * 64,
            "confirmatory": True,
            "created_at": now,
        },
        "Clarification": {
            "question": "Which retrieval benchmark do you trust?",
            "answer": "The long-document one the lab built",
        },
        "Amendment": {
            "version": 3,
            "fields": ["constraints"],
            "reason": "The lab can no longer share its private data",
            "at": now,
        },
        "PipelineStageView": {"stage_key": "hypothesis", "engine": "hypothesis", "status": None},
        "BudgetView": {"limit_tokens": 4000000},
        "Situation": consult_request["situation"],
        "AllowedAction": {"action": "accept", "selection_key": "hypothesis_ids"},
        "ConsultArtifact": consult_ref,
        "NotebookEntry": consult_request["notebook"][0],
        "Obligation": obligation,
        "DirectiveApplied": pi_result["directives_applied"][0],
        "PIModels": consult_request["models"],
        "OversightSettings": consult_request["settings"],
        "ConsultationRequest": consult_request,
        "ConsultationAccepted": {"consultation_id": "c1", "created": True},
        "PIDecision": pi_decision,
        "ConsideredOption": {"action": "send_back", "summary": "Rework", "why_not": "No gap"},
        "EvidencePoint": {"ref": "a1", "point": "H1 states a falsifiable criterion"},
        "Critique": {"verdict": "upheld", "points": ["Baseline is named"]},
        "Escalation": {"reason_code": "low_confidence", "message": "Two hypotheses tie"},
        "NextStepProposal": {
            "question": "Does remote work raise job satisfaction?",
            "claim_keys": ["remote_work|job_satisfaction|>0"],
            "next_step": "replicate",
            "reason": "",
            "known_risks": ["F2: leakage on H1; the next stage checks the split first."],
        },
        "NoteDraft": {"kind": "lesson", "text": "Name baselines early"},
        "ResearchProposal": {
            "proposal_id": "P1",
            "text": "Test the claim remote_work|job_satisfaction|>0 again on new data: only a test "
            "on an independent data file can settle it.",
            "source": "claim remote_work|job_satisfaction|>0",
            "reason": "It answers the case directly.",
        },
        "TraceStep": pi_result["trace"][0],
        "ConsultationResult": pi_result,
        "ClaimSource": claim_source,
        "Claim": claim,
        "ReportRecord": report_record,
        "AttemptCount": attempt_count,
        "PIReport": pi_report,
        "ConsultationState": {"consultation_id": "c1", "status": "decided", "result": pi_result},
        "PIHealth": {
            "status": "ok",
            "service_version": "example",
            "contract_version": c.CONTRACT_VERSION,
        },
        "PICapabilities": {
            "service_version": "example",
            "contract_version": c.CONTRACT_VERSION,
            "kinds": ["charter", "stage_outcome"],
        },
        "Anchor": anchor,
        "Finding": finding,
        "ReviewFindings": {
            "round": 1,
            "reviewed_artifact_id": "a1",
            "reviewer_model": "review-example",
            "findings": [finding],
            "passed": True,
        },
        "RevisionItem": {"finding_id": "F1-1", "outcome": "fixed"},
        "RevisionResponse": {
            "round": 1,
            "artifact_before": "a1",
            "artifact_after": "a2",
            "items": [{"finding_id": "F1-1", "outcome": "fixed"}],
        },
        "RevisionDiff": {
            "round": 1,
            "artifact_before": "a1",
            "artifact_after": "a2",
            "patch": "-old\n+new",
        },
        "DatasetDescriptor": {
            "dataset_version_id": "d1",
            "version_number": 1,
            "original_filename": "data.csv",
            "sha256": "0" * 64,
            "source_type": "upload",
            "download_url": "http://platform.test/data/d1",
        },
        "ResearchProfile": {},
        "PipelineFeedback": {"source_stage_key": "experiment_design", "note": "Revisit baseline"},
        "TokenUsage": {"input_tokens": 10, "output_tokens": 2},
        "RunUsage": {"usage": {"stage": {"input_tokens": 10, "output_tokens": 2}}},
        "PhaseChanged": {"from": "drafting", "reason": "interrupted"},
        "StepChanged": {"from": None},
        "GateClosed": {"gate_id": "g1", "action": "approve", "actor": "user"},
        "ReviewCompleted": {"round": 1, "passed": True, "artifact_id": "review1"},
        "ArtifactDelivered": delivered,
        "RunPublished": {"artifact_id": "a1"},
        "EmptyPayload": {},
        "EventEnvelope": activity,
        "EventBatch": {"events": [activity]},
        "EventPage": {"events": []},
        "ModelConfig": model,
        "Models": models,
        "ArtifactRef": ref,
        "Decisions": {
            "selection": {"hypothesis_ids": ["H1", "H2"]},
            "actor": "user",
            "decided_by": "u1",
        },
        "Inputs": {"artifacts": [ref]},
        "PriorUnseal": {
            "claim_key": "study_time|exam_score|>0",
            "claim_scope": "a1b2c3d4e5f6",
            "run_ids": ["r1"],
            "count": 1,
        },
        "EarlierResult": {
            "run_id": "r1",
            "hypothesis_id": "H1",
            "claim_key": "study_time|exam_score|>0",
            "exposure": ["study_time"],
            "outcome": ["exam_score"],
            "verdict": "supported",
            "assessment": "supported",
            "metric": "mean_difference",
            "estimate": 2.5,
            "ci_low": 1.0,
            "ci_high": 4.0,
            "next_step": "replicate",
            "same_rows": True,
        },
        "StageModelUse": {
            "stage_key": "dataset",
            "role": "stage",
            "provider": "openai",
            "model": "gpt-5",
        },
        "ReviewPolicy": {"max_auto_revisions": 2},
        "ActionType": {"name": "experiment_design.lock_plan", "group": "pinned", "floor": None},
        "PermissionPolicy": {
            "presets": {"hypothesis": "milestones", "experiment_design": "co_work"},
            "overrides": {"hypothesis.accept_protocol": "must_ask"},
            "presence": "present",
        },
        "RunCreateRequest": request,
        "RunResumeRequest": {"models": models, "integrations": {}, "token_budget": 8000000},
        "RunFinishRequest": {
            "gap": "This stage reached its time limit, so it ended on what it had finished."
        },
        "RunCreateResponse": {"engine_run_id": "e1", "phase": "drafting", "created": True},
        "GateOption": {"option_id": "yes", "label": "Yes", "description": "Go on as proposed"},
        "Gate": gate,
        "GateSelection": gate["selection"],
        "GateAnswer": {"action": "approve", "actor": "user", "decided_by": "u1"},
        "FailureInfo": {
            "code": "engine_restarted",
            "message": "Engine restarted before completion",
        },
        "RunState": {
            "engine_run_id": "e1",
            "stage_run_id": "s1",
            "phase": "awaiting_researcher",
            "step_key": "work",
            "waiting_input": True,
            "open_gate": gate,
        },
        "StepInfo": {"step_key": "work", "label": "Work", "order": 1},
        "OutputDecl": {"schema": "hypothesis.hypotheses/v2", "primary": True},
        "Capabilities": {
            "engine_key": "hypothesis",
            "engine_version": "example",
            "contract_version": c.CONTRACT_VERSION,
            "stage_keys": ["hypothesis"],
            "output_schemas": [{"schema": "hypothesis.hypotheses/v2", "primary": True}],
            "steps": [{"step_key": "work", "label": "Work", "order": 1}],
            "activity_types": ["hypothesis.screen.scored"],
            "auto_revision": False,
            "profiles": [{}],
        },
        "Health": {
            "status": "ok",
            "engine_version": "example",
            "contract_version": c.CONTRACT_VERSION,
            "active_runs": 0,
        },
        "ArtifactMeta": {
            "schema": "hypothesis.hypotheses/v2",
            "version": 1,
            "primary": True,
            "filename": "hypotheses.json",
            "media_type": "application/json",
            "sha256": "0" * 64,
        },
    }
    payload_names = {
        "run.phase_changed": "PhaseChanged",
        "run.step_changed": "StepChanged",
        "run.gate_opened": "Gate",
        "run.gate_closed": "GateClosed",
        "review.completed": "ReviewCompleted",
        "artifact.delivered": "ArtifactDelivered",
        "run.published": "RunPublished",
        "run.failed": "FailureInfo",
        "run.cancelled": "EmptyPayload",
        "run.cost": "RunUsage",
    }
    events = {activity["type"]: activity}
    for kind, name in payload_names.items():
        phase = {
            "run.published": "published",
            "run.failed": "failed",
            "run.cancelled": "cancelled",
            "run.gate_opened": "awaiting_researcher",
        }.get(kind, "drafting")
        events[kind] = dict(
            source_seq=1,
            type=kind,
            event_class="lifecycle",
            phase=phase,
            step_key="work",
            payload=samples[name],
            occurred_at=now,
        )
    return samples, events


_PAYLOADS = {
    "run.phase_changed": PhaseChanged,
    "run.step_changed": StepChanged,
    "run.gate_opened": c.Gate,
    "run.gate_closed": c.GateClosed,
    "review.completed": c.ReviewCompleted,
    "artifact.delivered": c.ArtifactDelivered,
    "run.published": c.RunPublished,
    "run.failed": c.FailureInfo,
    "run.cancelled": EmptyPayload,
    "run.cost": c.RunUsage,
}


def wire_schema(model: type[c.ContractModel]) -> dict[str, Any]:
    schema = model.model_json_schema(by_alias=True)
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = f"urn:research-contract:{model.__name__}"
    envelope = schema if model is c.EventEnvelope else schema.get("$defs", {}).get("EventEnvelope")
    if envelope is not None:
        definitions = schema.setdefault("$defs", {})
        rules = []
        for kind, payload_model in _PAYLOADS.items():
            payload_schema = payload_model.model_json_schema(by_alias=True)
            definitions.update(payload_schema.pop("$defs", {}))
            definitions[payload_model.__name__] = payload_schema
            then = {
                "properties": {"payload": {"$ref": f"#/$defs/{payload_model.__name__}"}},
                "required": ["payload"],
            }
            if kind in {"run.phase_changed", "run.gate_opened"}:
                then["required"].append("phase")
                then["properties"]["phase"] = {"$ref": "#/$defs/Phase"}
            if kind == "run.step_changed":
                then["required"].append("step_key")
                then["properties"]["step_key"] = {"type": "string", "minLength": 1}
            if kind in {"run.published", "run.failed", "run.cancelled"}:
                then["required"].append("phase")
                then["properties"]["phase"] = {"const": kind.split(".")[1]}
            rules.append(
                {
                    "if": {"properties": {"type": {"const": kind}}, "required": ["type"]},
                    "then": then,
                }
            )
        envelope["allOf"] = rules
    return schema


def render_contract() -> dict[str, str]:
    samples, events = example_payloads()
    if set(samples) != set(WIRE_MODELS):
        raise ValueError(f"Example/model mismatch: {set(samples) ^ set(WIRE_MODELS)}")
    output = {}

    def render(value):
        return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    # Schema ids carry no version, so a version bump changes only this file.
    output["manifest.json"] = render({"contract_version": c.CONTRACT_VERSION})
    for name, model in sorted(WIRE_MODELS.items()):
        example = model.model_validate(samples[name]).model_dump(mode="json", by_alias=True)
        output[f"{folder(model)}schema/{name}.json"] = render(wire_schema(model))
        output[f"{folder(model)}examples/{name}.json"] = render(example)
    for kind, event in sorted(events.items()):
        output[f"examples/event-{kind}.json"] = render(
            c.EventEnvelope.model_validate(event).model_dump(mode="json", by_alias=True)
        )
    # Content events: one schema and one example per kind, named by the activity type.
    for engine_key, kinds in sorted(CONTENT_KINDS.items()):
        for kind, model in sorted(kinds.items()):
            name = f"{engine_key}.{kind}"
            schema = model.model_json_schema(by_alias=True)
            schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
            schema["$id"] = f"urn:research-contract:{name}"
            example = model.model_validate(model.EXAMPLE).model_dump(
                mode="json", by_alias=True, exclude_none=True
            )
            output[f"activity/schema/{name}.json"] = render(schema)
            output[f"activity/examples/{name}.json"] = render(example)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check generated files without writing"
    )
    args = parser.parse_args()
    output = render_contract()
    existing = {
        p.relative_to(CONTRACT).as_posix()
        for directory in DIRECTORIES
        for p in (CONTRACT / directory).glob("*.json")
    }
    if args.check:
        stale = existing != set(output) or any(
            not (CONTRACT / name).exists()
            or (CONTRACT / name).read_text(encoding="utf-8") != content
            for name, content in output.items()
        )
        if stale:
            parser.exit(
                1, "Contract export is stale; run: uv run python scripts/export_contract.py\n"
            )
    else:
        for name in existing - set(output):
            (CONTRACT / name).unlink()
        for name, content in output.items():
            target = CONTRACT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8", newline="\n")
    print(f"Contract {c.CONTRACT_VERSION}: {len(WIRE_MODELS)} models, {len(output)} files")


if __name__ == "__main__":
    main()
