"""Walk a run as a role: read each open gate through the API, let the role answer, post the answer
and record the decision with its score. The walk uses `run`, `stages` and `answer_gate` of the
Platform client and nothing else."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from logos_eval.e2e import FINISHED, Platform
from logos_eval.hsim import LABEL
from logos_eval.hsim.roles import Explanation, Role
from logos_eval.hsim.scoring import Gold, Understanding, gold_of, understanding

END_FINISHED = "finished"
END_MAX_POLLS = "max_polls"


@dataclass
class Decision:
    stage_key: str
    gate_id: str
    prompt: str
    chars_read: int
    body: dict[str, Any]
    explanation: Explanation
    gold: Gold | None
    understanding: Understanding
    #: ``Understanding.score`` kept as a plain field for the JSON.
    understanding_score: float | None


@dataclass
class Report:
    role: str
    end_reason: str
    decisions: list[Decision] = field(default_factory=list)
    chars_read: int = 0
    elapsed_seconds: float = 0.0
    #: The run's ``tokens_used`` when the API shows it, else ``None``.
    tokens: int | None = None
    label: str = LABEL

    @property
    def decision_count(self) -> int:
        return len(self.decisions)

    def to_json(self) -> str:
        data = asdict(self)
        data["decision_count"] = self.decision_count
        return json.dumps(data, indent=2, sort_keys=True)


def _chars(gate: dict[str, Any]) -> int:
    options = gate.get("options") or []
    return len(gate.get("prompt") or "") + sum(len(o.get("label") or "") for o in options)


def dry_run(
    platform: Platform,
    project_id: str,
    run_id: str,
    role: Role,
    *,
    max_polls: int,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 0.0,
) -> Report:
    """Answer each open gate once with ``role`` until the run finishes or ``max_polls`` polls are
    used; the report says which."""
    report = Report(role=role.key, end_reason=END_MAX_POLLS)
    started = time.monotonic()
    answered: set[tuple[str, str]] = set()
    for _ in range(max_polls):
        run = platform.run(project_id, run_id)
        for stage in platform.stages(project_id, run_id):
            gate = stage.get("open_gate")
            sid = stage["stage_run_id"]
            if not gate or (sid, gate["gate_id"]) in answered:
                continue
            given = role.answer(gate)
            platform.answer_gate(project_id, run_id, sid, gate["gate_id"], given.body)
            answered.add((sid, gate["gate_id"]))
            gold = gold_of(gate)
            check = understanding(given.explanation, given.body, gold)
            chars = _chars(gate)
            report.chars_read += chars
            report.decisions.append(
                Decision(
                    stage_key=stage["stage_key"],
                    gate_id=gate["gate_id"],
                    prompt=gate.get("prompt") or "",
                    chars_read=chars,
                    body=given.body,
                    explanation=given.explanation,
                    gold=gold,
                    understanding=check,
                    understanding_score=check.score,
                )
            )
        report.tokens = run.get("tokens_used", report.tokens)
        if run["status"] in FINISHED:
            report.end_reason = END_FINISHED
            break
        sleep(poll_seconds)
    report.elapsed_seconds = time.monotonic() - started
    return report
