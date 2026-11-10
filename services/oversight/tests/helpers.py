"""Test doubles: a scripted LLM and a fake Platform (artifact downloads and the result callback)."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
from logos_contract import CONTRACT_VERSION, ConsultationRequest
from logos_engine import Reply, TokenBudget, ToolCall, Usage

from logos_oversight.llm import Meter


def job_meter(tokens: int = 3_000_000) -> Meter:
    """A Meter on a job budget, like the one ``Jobs`` builds from ``request.token_budget``."""
    return Meter(TokenBudget(tokens, name="consultation", binding="run"))


KEY = "k" * 40
PLATFORM = "http://platform.test"

HYPOTHESES = {
    "hypotheses": [
        {
            "id": "H1",
            "statement": "Retrieval of misleading passages raises error by 5 points.",
            "falsification_criteria": "Increase below 5 points.",
            "risk": "medium",
        },
        {"id": "H2", "statement": "Reranking reduces the effect.", "risk": "high"},
        {"id": "H3", "statement": "Larger models are less affected.", "risk": "low"},
    ]
}
FINDINGS_PASSED = {
    "round": 1,
    "reviewed_artifact_id": "a1",
    "reviewer_model": "r",
    "passed": True,
    "findings": [
        {
            "finding_id": "F1",
            "anchor": {"locator": "H2"},
            "severity": "minor",
            "issue": "Vague",
            "author": "reviewer",
            "kind": "fix",
        }
    ],
}
FINDINGS_BLOCKED = FINDINGS_PASSED | {
    "passed": False,
    "findings": [
        {
            "finding_id": "F2",
            "anchor": {"locator": "H1"},
            "severity": "blocking",
            "issue": "Leakage",
            "author": "reviewer",
            "kind": "fix",
        }
    ],
}


def blob(doc: Any) -> bytes:
    return json.dumps(doc).encode()


class FakePlatform:
    def __init__(self, artifacts: dict[str, bytes]):
        self.artifacts = artifacts
        self.results: list[dict] = []
        self.seen_keys: list[str | None] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.seen_keys.append(request.headers.get("X-Service-Key"))
        path = request.url.path
        if path.startswith("/artifacts/"):
            body = self.artifacts.get(path.rsplit("/", 1)[1])
            return httpx.Response(200, content=body) if body is not None else httpx.Response(404)
        if path.startswith("/callback/"):
            self.results.append(json.loads(request.content))
            return httpx.Response(200, json={})
        return httpx.Response(404)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


def ref(artifact_id: str, content: bytes, *, schema: str, role: str, version: int = 1) -> dict:
    return {
        "artifact_id": artifact_id,
        "schema": schema,
        "version": version,
        "sha256": hashlib.sha256(content).hexdigest(),
        "download_url": f"{PLATFORM}/artifacts/{artifact_id}",
        "role": role,
        "stage_key": "hypothesis",
    }


CASE = {
    "version": 1,
    "status": "settled",
    "intent": {"kind": "test", "text": "Decide whether to fund a retrieval-hardening project."},
    "problem": {
        "text": "Do misleading retrieved passages raise QA error in small models?",
        "source": "researcher",
    },
    "context": "We deploy small QA models behind a retriever.",
    "constraints": ["Use only public data.", "At most one GPU-day per experiment."],
    "references": [{"citation": "10.1000/xyz123", "note": "closest prior work"}],
    "domains": ["ml"],
}

CHARTER = {
    "objectives": ["Falsifiable hypotheses", "A reviewed experiment plan"],
    "success_criteria": ["Each hypothesis names a dataset, baseline and metric"],
    "kill_criteria": ["No public dataset measures the outcome"],
}


#: Settings that give a stage outcome the agent loop, so a test can drive the tools and guards
#: of the loop at a stage outcome. `request(settings={})` gives the Platform's default: one step.
LOOP_SETTINGS = {"pi_steps_by_kind": {"stage_outcome": 24}}


def request(kind: str = "stage_outcome", **overrides) -> ConsultationRequest:
    model = {
        "provider": "openai_compatible",
        "base_url": "http://llm.test/v1",
        "model": "m",
        "api_key": "secret-key-value",
    }
    data = {
        "contract_version": CONTRACT_VERSION,
        "consultation_id": "c-0001",
        "platform_run_id": "run-1",
        "kind": kind,
        "interaction_mode": "auto",
        "authority": "decide",
        "case": overrides.pop("case", CASE) | {"charter": overrides.pop("charter", CHARTER)},
        "situation": {
            "stage_key": "hypothesis",
            "stage_run_id": "s1",
            "iteration": 1,
            "max_iterations": 3,
            "pipeline": [
                {
                    "stage_key": "hypothesis",
                    "engine": "hypothesis",
                    "status": "COMPLETED",
                },
                {
                    "stage_key": "experiment_design",
                    "engine": "experiment_design",
                    "loop_back_to": ["hypothesis"],
                },
            ],
            "budget": {"limit_tokens": 4_000_000, "spent_tokens": 120_000},
        },
        "allowed": [
            {"action": "accept", "selection_key": "hypothesis_ids"},
            {"action": "send_back", "targets": ["hypothesis"]},
            {"action": "stop"},
        ],
        "artifacts": [],
        "notebook": [],
        "models": {"lead": model},
        "settings": LOOP_SETTINGS,
        "token_budget": 3_000_000,
        "callback_url": f"{PLATFORM}/callback/c-0001",
    }
    data.update(overrides)
    return ConsultationRequest.model_validate(data)


def decision(action: str, **fields) -> dict:
    return {
        "decision": {"action": action, **fields},
        "rationale": "H1 and H3 fit charter:success_criteria[0].",
        "confidence": 0.8,
        "options_considered": [{"action": "stop", "summary": "End", "why_not": "Too early"}],
        "evidence": [{"ref": "H1", "point": "falsifiable"}],
        "assumptions": ["Data exists"],
        "would_change_my_mind": ["No dataset"],
        "escalate": None,
        "handoff": ["Prioritise H1"],
        "notebook": [{"kind": "lesson", "text": "One hypothesis is too risky"}],
        "brief": "Accepted H1 and H3.",
    }


def call(name: str, **args) -> Reply:
    """A model reply that calls one tool."""
    call.counter += 1
    return Reply(content="", tool_calls=(ToolCall(f"t{call.counter}", name, json.dumps(args)),))


call.counter = 0


def say(text: str) -> Reply:
    return Reply(content=text)


class ScriptedLLM:
    """Returns queued replies in order and records every message list it saw."""

    def __init__(self, replies: list[Reply], *, role: str, meter: Meter):
        self.replies = list(replies)
        self.role = role
        self.meter = meter
        self.max_tokens = 4096
        self.calls: list[list[dict]] = []
        self.tool_names: list[list[str]] = []
        self.choices: list[str | dict | None] = []

    async def complete(
        self, messages: list[dict], tools: list[dict], *, tool_choice=None, **kwargs
    ) -> Reply:
        self.calls.append([dict(m) for m in messages])
        self.tool_names.append([t["function"]["name"] for t in tools])
        self.choices.append(tool_choice)
        if not self.replies:
            raise AssertionError(f"{self.role} called more often than scripted")
        # Like the real client: the usage is on the reply; the agent loop charges it.
        return replace(self.replies.pop(0), usage=Usage(100, 10))

    def observations(self) -> list[str]:
        """Tool results the agent saw, in order, from the last call."""
        return [m["content"] for m in self.calls[-1] if m["role"] == "tool"]


class FakeWeb:
    """OpenAlex and the HuggingFace Hub."""

    def __init__(self):
        self.queries: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.queries.append(str(request.url))
        if "openalex" in request.url.host:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "display_name": "Misleading retrieval hurts small QA models",
                            "publication_year": 2024,
                            "cited_by_count": 12,
                            "doi": "10.1/x",
                            "primary_location": {"source": {"display_name": "ACL"}},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json=[
                {
                    "id": "google-research-datasets/natural_questions",
                    "downloads": 9000,
                    "likes": 50,
                    "gated": False,
                    "private": False,
                    "tags": ["license:cc-by-sa-3.0"],
                }
            ],
        )

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


def tmp_store(tmp_path: Path):
    from logos_oversight.store import Store

    return Store(tmp_path / "store")
