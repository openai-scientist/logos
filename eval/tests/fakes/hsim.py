"""A fake Platform for the simulated-human kit: one run with a question gate and a review gate,
served through ``httpx.MockTransport``. It records every request."""

from __future__ import annotations

import json
from typing import Any

import httpx

PROJECT = "proj-1"
RUN = "run-1"

QUESTION_PROMPT = "\n".join(
    [
        "Decision: Which missing-value rule should the analysis use?",
        "The data shows: 12 of 200 rows have no outcome.",
        "Suggested: drop the rows without an outcome because imputing an outcome invents data.",
        "If you choose otherwise: imputed outcomes enter the estimate and the interval is too "
        "narrow.",
        "Why it matters: the estimate rests on the rows kept.",
    ]
)


class FakeRun:
    """Two stages: the first has an open question, the second an open review. The run is
    ``completed`` once both are answered."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.posted: list[tuple[str, dict[str, Any]]] = []
        self.open: dict[str, dict[str, Any] | None] = {
            "sr-1": {
                "gate_id": "g-1",
                "kind": "question",
                "prompt": QUESTION_PROMPT,
                "options": [
                    {"option_id": "drop", "label": "Drop them"},
                    {"option_id": "impute", "label": "Impute them"},
                    {"option_id": "other", "label": "Something else"},
                ],
                "default_option_id": "drop",
            },
            "sr-2": {
                "gate_id": "g-2",
                "kind": "artifact_review",
                "prompt": "Review the plan.",
                "options": [],
                "default_option_id": None,
            },
        }
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        base = f"/projects/{PROJECT}/runs/{RUN}"
        path = request.url.path
        if request.method == "GET" and path == base:
            done = all(gate is None for gate in self.open.values())
            return _data({"status": "completed" if done else "running", "tokens_used": 1234})
        if request.method == "GET" and path == f"{base}/stages":
            return _data(
                [
                    {"stage_run_id": sid, "stage_key": key, "open_gate": self.open[sid]}
                    for sid, key in (("sr-1", "hypothesis"), ("sr-2", "experiment_design"))
                ]
            )
        if request.method == "POST" and path.startswith(f"{base}/stages/"):
            sid = path.split("/")[-3]
            self.posted.append((sid, json.loads(request.content)))
            self.open[sid] = None
            return _data({})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND"}, "message": path})


def _data(body: Any) -> httpx.Response:
    return httpx.Response(200, json={"data": body})
