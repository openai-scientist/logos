"""The model judges (one per dimension of ``items``) and the report of how far they agree with
human raters.

A judge reads the passages of one item and answers through one tool: a label (one of the
dimension's two, or ``unknown``), the points the label rests on (each a position of the item and
a few words), and a reason. A label other than ``unknown`` with no point, or a point at a position
the item does not have, is not accepted: the answer is kept as ``unknown`` and marked ``invalid``.
A judge never writes a number of a result; it only labels text.

``judge`` calls a model: it spends quota and is run by hand. The model and key come from the run
env (``--env-file``), the review model by default so the judge is not the model under test.
``calibrate`` calls no model: it reads the judges' answers and the raters' labels.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from logos_eval.env import ModelEnv
from logos_eval.suite import kappa as K
from logos_eval.suite.items import DIMENSIONS, UNKNOWN, Item, read_labels, write_lines

SYSTEM = (
    "You label one item for one question, using only the numbered passages. Question: {ask} "
    "Rubric: {rubric} Answer with the judge tool. Use '{unknown}' when the passages do not let "
    "you decide; do not guess. Cite, in points, the positions of the passages your label rests on."
)


def tool_of(name: str) -> dict[str, Any]:
    dim = DIMENSIONS[name]
    return {
        "type": "function",
        "function": {
            "name": "judge",
            "description": "Label the item.",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": [*dim.labels, UNKNOWN]},
                    "points": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "position": {"type": "string"},
                                "note": {"type": "string"},
                            },
                            "required": ["position", "note"],
                        },
                    },
                    "reason": {"type": "string"},
                },
                "required": ["label", "points", "reason"],
            },
        },
    }


def render(item: Item) -> str:
    return "\n\n".join(f"[{m['position']}] {m['text']}" for m in item.material)


def client_of(model: ModelEnv, max_tokens: int = 2048) -> Any:
    from logos_engine.llm import LLMConfig, OpenAIClient  # noqa: PLC0415

    cfg = LLMConfig(
        base_url=model.base_url, model=model.model, max_tokens=max_tokens, timeout_sec=300
    )
    return OpenAIClient(cfg, model.api_key)


def accept(item: Item, answer: dict[str, Any]) -> dict[str, Any]:
    """The answer of a judge as it is kept: valid, or ``unknown`` with the reason it was not."""
    dim = DIMENSIONS[item.dimension]
    label = answer.get("label")
    points = [p for p in answer.get("points") or [] if isinstance(p, dict)]
    problem = None
    if label not in (*dim.labels, UNKNOWN):
        problem = f"label {label!r} is not one of the dimension's"
    elif label != UNKNOWN and not points:
        problem = "a label with no point"
    elif any(p.get("position") not in item.positions() for p in points):
        problem = "a point at a position the item does not have"
    kept = {"label": UNKNOWN if problem else label, "points": [] if problem else points}
    return {**kept, "reason": str(answer.get("reason") or "")[:600], "invalid": problem}


def judge_item(client: Any, item: Item) -> dict[str, Any]:
    dim = DIMENSIONS[item.dimension]
    messages = [
        {
            "role": "system",
            "content": SYSTEM.format(ask=dim.ask, rubric=dim.rubric, unknown=UNKNOWN),
        },
        {"role": "user", "content": render(item)},
    ]
    reply = client.complete(
        messages, [tool_of(item.dimension)], tool_choice="required", metered=False
    )
    calls = [c for c in reply.tool_calls if c.name == "judge"]
    if not calls:
        return {**accept(item, {}), "invalid": "no judge call"}
    args = calls[0].arguments
    return accept(item, args if isinstance(args, dict) else json.loads(args or "{}"))


def run_judges(client: Any, items: dict[str, list[Item]], out: Path, model: str) -> dict[str, int]:
    """Judge every item once; one file ``judge-<dimension>.jsonl`` each. A provider failure
    stops the run with the answers so far kept in the files."""
    counts = {}
    for name, group in items.items():
        lines = []
        try:
            for item in group:
                lines.append(
                    json.dumps(
                        {"id": item.id, "model": model, **judge_item(client, item)},
                        ensure_ascii=False,
                    )
                )
        finally:
            write_lines(out / f"judge-{name}.jsonl", "".join(x + "\n" for x in lines))
        counts[name] = len(lines)
    return counts


def read_judge(path: Path) -> dict[str, str]:
    return {
        r["id"]: r["label"]
        for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())
    }


def compare(judge: dict[str, str], rater: dict[str, str]) -> dict[str, Any]:
    """Kappa of a judge against one rater over the items both labelled with a real label."""
    shared = sorted(set(judge) & set(rater))
    used = [i for i in shared if UNKNOWN not in (judge[i], rater[i])]
    base = {
        "shared": len(shared),
        "judge_unknown": sum(judge[i] == UNKNOWN for i in shared),
        "rater_unknown": sum(rater[i] == UNKNOWN for i in shared),
    }
    if not used:
        return {
            **base,
            "n": 0,
            "kappa": float("nan"),
            "low": float("nan"),
            "high": float("nan"),
            "skipped": 0,
        }
    got = K.kappa_ci([judge[i] for i in used], [rater[i] for i in used])
    return {**base, **got}


def calibrate(judge: dict[str, str], raters: dict[str, dict[str, str]]) -> dict[str, Any]:
    """The judge against every rater, the raters against each other, and the verdict: usable only
    when it meets the bars against every rater given, otherwise reference only."""
    against = {name: compare(judge, labels) for name, labels in raters.items()}
    names = sorted(raters)
    between = {
        f"{a} vs {b}": compare(raters[a], raters[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
    verdicts = [K.verdict(r["kappa"], r["low"], r["n"]) for r in against.values()]
    final = K.USABLE if verdicts and all(v == K.USABLE for v in verdicts) else K.REFERENCE_ONLY
    return {"verdict": final, "against": against, "between_raters": between}


def report(dimensions: Sequence[str], run: Path, raters: dict[str, Path]) -> str:
    """``calibration.md``: per dimension, the items labelled, kappa with its interval against each
    rater, and whether the judge may decide. Raters are given as name to the folder that holds
    ``<dimension>-labels.csv``."""
    lines = [
        "# Calibration of the model judges",
        "",
        f"Cohen's kappa, 95% percentile bootstrap over items ({K.REPS} resamples, seed {K.SEED}); "
        "an item counts only where the judge and the rater both gave a real label (not unknown). "
        f"A judge may decide only with at least {K.MIN_ITEMS} such items, kappa >= {K.MIN_KAPPA} "
        f"and a lower bound >= {K.MIN_LOW}, against every rater; otherwise it is reference only.",
        "",
        "| dimension | rater | shared | used | judge unknown | rater unknown | kappa [95% CI] "
        "| verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in dimensions:
        judge_file = run / f"judge-{name}.jsonl"
        if not judge_file.is_file():
            lines.append(f"| {name} | - | no judge answers | | | | | reference_only |")
            continue
        labels = {
            r: read_labels(folder / f"{name}-labels.csv", name)
            for r, folder in raters.items()
            if (folder / f"{name}-labels.csv").is_file()
        }
        got = calibrate(read_judge(judge_file), labels)
        if not labels:
            lines.append(f"| {name} | none | | 0 | | | | reference_only |")
        for r, c in got["against"].items():
            ci = f"{c['kappa']:.2f} [{c['low']:.2f}, {c['high']:.2f}]"
            lines.append(
                f"| {name} | {r} | {c['shared']} | {c['n']} | {c['judge_unknown']} | "
                f"{c['rater_unknown']} | {ci} | {K.verdict(c['kappa'], c['low'], c['n'])} |"
            )
        for pair, c in got["between_raters"].items():
            lines.append(
                f"| {name} | {pair} (raters) | {c['shared']} | {c['n']} | | | "
                f"{c['kappa']:.2f} [{c['low']:.2f}, {c['high']:.2f}] | |"
            )
        lines.append(f"| **{name}** | | | | | | | **{got['verdict']}** |")
    return "\n".join(lines) + "\n"
