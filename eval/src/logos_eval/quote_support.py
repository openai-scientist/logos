"""Score the quote-support judge of the hypothesis stage against a hand-written gold set.

Each gold pair holds a claim, a quote and the verdict a careful reader gives (supports, partial or
no). The bench sends every pair through the stage's own prompt and parser (one call per pair) to
the model named in a Platform-style model entry, then reports precision and recall per verdict and
a confusion table. The scoring is plain counting: no seed, no model. The bench spends model
quota, so run it only on purpose. The key comes from the model file or from deploy/.env.

    python -m logos_eval.quote_support --model-file model.json

``model.json`` holds one model entry of a run-create request:
``{"provider": "openai_compatible", "model": "...", "base_url": "...", "api_key": "..."}``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logos_contract import ModelConfig, ModelRole
from logos_engine import BudgetExhausted, StageCapReached, TokenBudget, UsageMeter
from logos_engine.host import StandaloneHost
from logos_hypothesis.evidence.support import Item, judge
from logos_hypothesis.llm.factory import client_factory
from logos_hypothesis.settings import HypothesisSettings

from logos_eval.env import EnvError, bench_model

LABELS = ("supports", "partial", "no")
#: The column of a pair the model gave no valid answer for.
UNANSWERED = "unanswered"
DEFAULT_GOLD = Path(__file__).resolve().parents[2] / "fixtures" / "quote_support" / "gold.jsonl"
#: Most tokens one bench run may spend (a pair costs about 400).
DEFAULT_BUDGET = 400_000


class GoldError(ValueError):
    pass


@dataclass(frozen=True)
class Pair:
    id: str
    label: str
    kind: str
    claim: str
    quote: str


def load_gold(path: Path) -> list[Pair]:
    pairs: list[Pair] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            pair = Pair(raw["id"], raw["label"], raw["kind"], raw["claim"], raw["quote"])
        except (ValueError, KeyError) as exc:
            raise GoldError(f"{path.name} line {number}: {type(exc).__name__}: {exc}") from exc
        if pair.label not in LABELS:
            raise GoldError(f"{path.name} line {number}: label {pair.label!r} is not in {LABELS}")
        pairs.append(pair)
    if len({p.id for p in pairs}) != len(pairs):
        raise GoldError(f"{path.name}: pair ids are not distinct")
    return pairs


def score(pairs: Sequence[Pair], predicted: Mapping[str, str | None]) -> dict[str, Any]:
    """Precision and recall per verdict, accuracy and the confusion table (rows are the gold
    verdicts, columns the answers). A pair with no answer counts in the ``unanswered`` column, so
    it lowers recall and accuracy. Precision is ``None`` for a verdict the model never gave."""
    columns = (*LABELS, UNANSWERED)
    confusion = {g: dict.fromkeys(columns, 0) for g in LABELS}
    for pair in pairs:
        answer = predicted.get(pair.id)
        confusion[pair.label][answer if answer in LABELS else UNANSWERED] += 1
    per_class: dict[str, dict[str, Any]] = {}
    for label in LABELS:
        true_positive = confusion[label][label]
        given = sum(confusion[g][label] for g in LABELS)
        gold = sum(confusion[label].values())
        per_class[label] = {
            "precision": true_positive / given if given else None,
            "recall": true_positive / gold if gold else None,
            "gold": gold,
            "given": given,
        }
    total = sum(sum(row.values()) for row in confusion.values())
    correct = sum(confusion[label][label] for label in LABELS)
    return {
        "pairs": total,
        "accuracy": correct / total if total else None,
        "unanswered": sum(row[UNANSWERED] for row in confusion.values()),
        "per_class": per_class,
        "confusion": confusion,
    }


async def predict(
    host: Any, pairs: Sequence[Pair], *, role: str = "review"
) -> tuple[dict[str, str | None], str]:
    """One call per pair through the stage's own judge. Returns the answers (``None`` where the
    model gave no valid answer) and why the run stopped early, if it did."""
    predicted: dict[str, str | None] = {}
    for pair in pairs:
        try:
            result = await judge(
                host, f"quote-support-{pair.id}", [Item("1", pair.claim, pair.quote)], role=role
            )
        except (BudgetExhausted, StageCapReached) as exc:
            return predicted, f"stopped at {pair.id}: {type(exc).__name__}"
        predicted[pair.id] = (
            result.output.judgments[0].verdict if result.output is not None else None
        )
    return predicted, ""


def render(report: Mapping[str, Any]) -> str:
    def cell(value: float | None) -> str:
        return "  n/a" if value is None else f"{value:5.2f}"

    lines = [
        f"pairs {report['pairs']}  accuracy {cell(report['accuracy'])}  "
        f"unanswered {report['unanswered']}",
        "",
        "class      precision recall  gold given",
    ]
    for label, row in report["per_class"].items():
        lines.append(
            f"{label:10} {cell(row['precision'])}     {cell(row['recall'])}   "
            f"{row['gold']:4} {row['given']:5}"
        )
    columns = (*LABELS, UNANSWERED)
    lines += ["", "gold \\ answer  " + "  ".join(f"{c:>10}" for c in columns)]
    for gold, row in report["confusion"].items():
        lines.append(f"{gold:14} " + "  ".join(f"{row[c]:>10}" for c in columns))
    return "\n".join(lines)


def _model_config(path: Path | None) -> ModelConfig:
    try:
        return bench_model(path)
    except (OSError, ValueError, EnvError) as exc:
        raise GoldError(f"cannot read the model entry: {type(exc).__name__}") from exc


def build_host(config: ModelConfig, budget_tokens: int) -> tuple[StandaloneHost, UsageMeter]:
    budget = TokenBudget(budget_tokens, name="review")
    usage = UsageMeter(budget=budget)
    llm = client_factory()(ModelRole.review, config, usage, HypothesisSettings())
    return StandaloneHost(llm, budget=budget, usage=usage, engine_key="hypothesis"), usage


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="logos_eval.quote_support", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        help="JSON file with one Platform-style model entry; without it, the review model of "
        "deploy/.env, held in memory only",
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="the gold pairs (JSONL)")
    parser.add_argument("--out", type=Path, help="write the report as JSON to this file")
    parser.add_argument(
        "--budget", type=int, default=DEFAULT_BUDGET, help="most tokens the run may spend"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        pairs = load_gold(args.gold)
        host, usage = build_host(_model_config(args.model_file), args.budget)
    except (GoldError, OSError) as exc:
        print(f"quote_support: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - an unusable model entry is a usage error
        print(
            f"quote_support: the model entry is not usable: {type(exc).__name__}", file=sys.stderr
        )
        return 2
    predicted, stopped = asyncio.run(predict(host, pairs))
    report = {**score(pairs, predicted), "tokens": usage.total, "stopped": stopped}
    print(render(report))
    print(f"tokens {report['tokens']}" + (f"  {stopped}" if stopped else ""))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
