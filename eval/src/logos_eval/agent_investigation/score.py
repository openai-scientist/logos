"""Scoring of the arms and the bar that decides which arm is kept.

The bar is a JSON file fixed before any run; its hash (over the canonical JSON, so line endings
do not matter) is stored beside it, and loading a bar that does not match its hash fails.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logos_eval.agent_investigation.tasks import KINDS, Task, constant_rule

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "agent_investigation"
BAR_PATH = FIXTURES / "bar.json"
BAR_HASH_PATH = FIXTURES / "bar.sha256"
CONSTANT = "constant_rule"


@dataclass(frozen=True)
class Record:
    task_id: str
    arm: str
    repeat: int
    choice: str | None
    tokens: int = 0
    calls: int = 0
    invalid: bool = False


def bar_digest(bar: dict[str, Any]) -> str:
    text = json.dumps(bar, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def load_bar(path: Path = BAR_PATH, hash_path: Path = BAR_HASH_PATH) -> dict[str, Any]:
    """The bar, refused when it differs from the hash written when it was fixed."""
    bar = json.loads(path.read_text(encoding="utf-8"))
    expected = hash_path.read_text(encoding="utf-8").strip()
    if bar_digest(bar) != expected:
        raise ValueError(f"{path.name} changed after its hash {expected} was written")
    return bar


def points(task: Task, choice: str | None, bar: dict[str, Any]) -> int:
    scale = bar["score"]
    if choice is None:
        return scale["no_answer"]
    return scale["correct"] if choice == task.answer else scale["wrong"]


def constant_records(tasks: Sequence[Task]) -> list[Record]:
    """The records of the constant rule: no reading, one answer per kind."""
    rule = constant_rule(list(tasks))
    return [
        Record(t.id, CONSTANT, 0, rule[t.kind] if rule.get(t.kind) in t.options else None)
        for t in tasks
    ]


def task_scores(
    tasks: Sequence[Task], records: Sequence[Record], bar: dict[str, Any]
) -> list[float]:
    """The mean score of each task over the repeats of the arm, in the order of ``tasks``."""
    by_task: dict[str, list[int]] = defaultdict(list)
    by_id = {t.id: t for t in tasks}
    for r in records:
        by_task[r.task_id].append(points(by_id[r.task_id], r.choice, bar))
    return [sum(by_task[t.id]) / len(by_task[t.id]) for t in tasks]


def _stability(records: Sequence[Record]) -> float | None:
    by_task: dict[str, list[str | None]] = defaultdict(list)
    for r in records:
        by_task[r.task_id].append(r.choice)
    repeated = [c for c in by_task.values() if len(c) > 1]
    if not repeated:
        return None
    return sum(Counter(c).most_common(1)[0][1] / len(c) for c in repeated) / len(repeated)


def metrics(
    tasks: Sequence[Task], records: Sequence[Record], bar: dict[str, Any]
) -> dict[str, Any]:
    """Every metric of the bar for one arm, and the mean score by kind."""
    by_id = {t.id: t for t in tasks}
    n = len(records)
    answered = [r for r in records if r.choice is not None]
    right = sum(r.choice == by_id[r.task_id].answer for r in answered)
    scores = task_scores(tasks, records, bar)
    kind_scores: dict[str, list[float]] = defaultdict(list)
    for task, score in zip(tasks, scores, strict=True):
        kind_scores[task.kind].append(score)
    return {
        "tasks": len(tasks),
        "records": n,
        "mean_score": sum(scores) / len(scores),
        "answered_rate": len(answered) / n,
        "precision": right / len(answered) if answered else None,
        "wrong_rate": (len(answered) - right) / n,
        "invalid_rate": sum(r.invalid for r in records) / n,
        "tokens_per_task": sum(r.tokens for r in records) / n,
        "calls_per_task": sum(r.calls for r in records) / n,
        "stability": _stability(records),
        "by_kind": {
            k: {"n": len(v), "mean_score": sum(v) / len(v)} for k, v in kind_scores.items()
        },
    }  # fmt: skip


def gain_interval(
    better: Sequence[float], worse: Sequence[float], resamples: int, seed: int, level: float
) -> tuple[float, float, float]:
    """The mean paired difference over tasks and its bootstrap interval."""
    diffs = [a - b for a, b in zip(better, worse, strict=True)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1 - level) / 2
    return sum(diffs) / n, means[int(tail * resamples)], means[int((1 - tail) * resamples) - 1]


def decide(
    tasks: Sequence[Task], by_arm: dict[str, Sequence[Record]], bar: dict[str, Any]
) -> dict[str, Any]:
    """For each arm in the bar's order after the first: kept, or not and why. An arm is kept only
    when it beats every cheaper arm that ran and the constant rule."""
    rules = bar["keep_over_cheaper"]
    boot = bar["bootstrap"]
    all_arms = {CONSTANT: constant_records(tasks), **by_arm}
    stats = {name: metrics(tasks, recs, bar) for name, recs in all_arms.items()}
    scores = {name: task_scores(tasks, recs, bar) for name, recs in all_arms.items()}
    out: dict[str, Any] = {}
    order = bar["order"]
    for i, name in enumerate(order):
        if name not in by_arm:
            out[name] = {"status": "not_run", "kept": False}
            continue
        cheaper = [c for c in order[:i] if c in by_arm]
        rivals = [*cheaper, *([CONSTANT] if rules["beat_constant_rule"] else [])]
        if not rivals:
            out[name] = {"status": "baseline", "kept": False}
            continue
        rival = max(rivals, key=lambda r: stats[r]["mean_score"])
        gain, low, high = gain_interval(
            scores[name], scores[rival], boot["resamples"], boot["seed"], rules["ci_level"]
        )
        failed = []
        if len(tasks) < bar["min_tasks"]:
            failed.append(f"underpowered: {len(tasks)} tasks, the bar needs {bar['min_tasks']}")
        if gain < rules["min_mean_score_gain"]:
            failed.append(f"gain {gain:.3f} < {rules['min_mean_score_gain']} over {rival}")
        if low <= rules["ci_lower_above"]:
            failed.append(f"interval lower end {low:.3f} <= {rules['ci_lower_above']}")
        if (
            stats[name]["wrong_rate"]
            > stats[rival]["wrong_rate"] + rules["max_wrong_rate_increase"]
        ):
            failed.append(f"wrong rate above {rival}")
        stability = stats[name]["stability"]
        if stability is None:
            failed.append("stability not measured: run the arm more than once")
        elif stability < rules["min_stability"]:
            failed.append(f"stability {stability:.2f} < {rules['min_stability']}")
        out[name] = {
            "status": "kept" if not failed else "not_kept",
            "kept": not failed,
            "against": rival,
            "gain": gain,
            "interval": [low, high],
            "failed": failed,
        }
    return {"arms": stats, "decisions": out, "kinds": list(KINDS)}
