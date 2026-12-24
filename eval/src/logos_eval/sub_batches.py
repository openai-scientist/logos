"""The rule that splits the development tables left after the small batch into sub-batches.

The tables are shuffled with a fixed seed, then ordered so the rarest outcome types and domains
come first (the shuffle breaks ties). Each table in turn goes to the sub-batch, not yet full,
that holds the fewest tables of its outcome type plus its domain; then the one where the larger
of the two counts is smaller; then the smallest; then the first. Last, two tables of different
sub-batches swap places while that makes the spread more even. No table is placed by hand."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

Json = dict[str, Any]
HERE = Path(__file__).resolve().parents[2] / "tables"
SEED = 20261221
#: the tables of the small batch, which the sub-batches leave out
SMALL = ("concrete", "wine_quality", "bcw_diag", "tetouan_power", "uci_bank")


def split(parts: int = 3, seed: int = SEED, leave_out: tuple[str, ...] = SMALL) -> list[list[str]]:
    spec = {t["table"]: t for t in json.loads((HERE / "spec.json").read_text("utf-8"))["tables"]}
    tables = json.loads((HERE / "split.json").read_text("utf-8"))["development"]
    left = sorted(t for t in tables if t not in leave_out)
    rng = random.Random(seed)
    order = list(left)
    rng.shuffle(order)
    # the rarest outcome types and domains are placed first, so they spread before others fill
    seen = [(spec[n].get("outcome_type") or "", spec[n].get("domain") or "") for n in left]
    rare = {k: sum(1 for s in seen if k in s) for pair in seen for k in pair}
    order.sort(key=lambda n: min(rare[spec[n].get("outcome_type") or ""],
                                 rare[spec[n].get("domain") or ""]))  # fmt: skip
    size = -(-len(left) // parts)
    out: list[list[str]] = [[] for _ in range(parts)]
    for name in order:
        kind, field = spec[name].get("outcome_type") or "", spec[name].get("domain") or ""

        def crowd(i: int, kind: str = kind, field: str = field) -> tuple[int, int, int, int]:
            held = out[i]
            fields = sum((spec[t].get("domain") or "") == field for t in held)
            kinds = sum(spec[t].get("outcome_type") == kind for t in held)
            return (fields + kinds, max(fields, kinds), len(held), i)

        out[min((i for i in range(parts) if len(out[i]) < size), key=crowd)].append(name)

    # then swap pairs of tables while a swap makes the spread more even (sum of squared counts
    # of each outcome type and each domain in each sub-batch); the first best swap is taken
    def spread(parts_: list[list[str]]) -> int:
        total = 0
        for held in parts_:
            for key in ("outcome_type", "domain"):
                counts: dict[str, int] = {}
                for t in held:
                    v = spec[t].get(key) or ""
                    counts[v] = counts.get(v, 0) + 1
                total += sum(c * c for c in counts.values())
        return total

    better = True
    while better:
        better, now = False, spread(out)
        for a_ in range(parts):
            for b_ in range(a_ + 1, parts):
                for i_ in range(len(out[a_])):
                    for j_ in range(len(out[b_])):
                        out[a_][i_], out[b_][j_] = out[b_][j_], out[a_][i_]
                        tried = spread(out)
                        if tried < now:
                            better, now = True, tried
                        else:
                            out[a_][i_], out[b_][j_] = out[b_][j_], out[a_][i_]
    return [sorted(p) for p in out]


def describe(parts: list[list[str]]) -> list[Json]:
    spec = {t["table"]: t for t in json.loads((HERE / "spec.json").read_text("utf-8"))["tables"]}
    return [{"sub_batch": i + 1, "tables": p,
             "outcome_types": sorted(spec[t].get("outcome_type") for t in p),
             "domains": sorted(spec[t].get("domain") or "not given" for t in p)}
            for i, p in enumerate(parts)]  # fmt: skip


if __name__ == "__main__":
    print(json.dumps(describe(split()), ensure_ascii=False, indent=1))
